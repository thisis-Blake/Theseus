"""Standalone ~45M GPT architecture, Muon optimizer, and head-ablation masker for Phase 2.

Architecture adapted from ``routh-audit/model.py`` (``ExactSymmetryGPT``):
  - Default Phase 2 config: 8 layers, 8 heads/layer (64 heads total), d_model=512 (d_head=64),
    mlp_ratio=3 (hidden=1536), vocab_size=50257 (GPT-2), seq_len=256, RoPE positional encoding,
    tied wte/lm_head, zero biases on Q/K/V/O/MLP -> 46.72M total params (20.99M non-embedding).
  - Separate ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj`` Linear layers so Muon orthogonalizes
    each 2D projection cleanly and ``TinyGPTHeadMasker`` intercepts exact per-head outputs
    immediately before ``o_proj`` with zero cross-head bleed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from head_census.core.interfaces import MaskEvaluator, MaskScore, UnitTopology
from head_census.science import validate_binary_mask
from head_census.tasks.induction import InductionBatch
from head_census.tasks.prose import ProseBatch

AblationMode = Literal["mean", "zero"]


@dataclass
class TinyGPTConfig:
    """Configuration for the Phase 2 ~45M GPT model."""

    vocab_size: int = 50257
    seq_len: int = 256
    n_layer: int = 8
    n_head: int = 8
    d_model: int = 512
    mlp_ratio: int = 3
    use_rope: bool = True
    rope_theta: float = 10000.0
    attn_bias: bool = False
    mlp_bias: bool = False
    dropout: float = 0.0
    tie_weights: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.use_rope and (self.d_head % 2 != 0):
            raise ValueError(f"d_head ({self.d_head}) must be even when use_rope=True")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_rope_cache(
    seq_len: int,
    d_head: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = d_head // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    sin = emb.sin().to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class MultiHeadCausalAttention(nn.Module):
    """Multi-head causal self-attention with separate Q, K, V, O linear projections."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_model = config.d_model
        self.d_head = config.d_head
        self.use_rope = config.use_rope
        self.attn_dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)

        if self.use_rope:
            if rope_cos_sin is None:
                raise ValueError("rope_cos_sin required when use_rope=True")
            cos, sin = rope_cos_sin
            q, k = _apply_rope(q, k, cos[:, :, :seq_len, :], sin[:, :, :seq_len, :])

        drop_p = self.attn_dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(y)


class GELUMLP(nn.Module):
    """Standard 2-layer GELU feed-forward block."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        hidden = config.d_model * config.mlp_ratio
        self.fc1 = nn.Linear(config.d_model, hidden, bias=config.mlp_bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, config.d_model, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadCausalAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = GELUMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), rope_cos_sin=rope_cos_sin)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    """Clean ~45M causal LM supporting identical-seed AdamW vs. Muon training and head masking."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.wpe = None if config.use_rope else nn.Embedding(config.seq_len, config.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        if config.tie_weights:
            self.lm_head.weight = self.wte.weight

        if config.use_rope:
            cos, sin = _build_rope_cache(
                config.seq_len,
                config.d_head,
                config.rope_theta,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def count_parameters(self, non_embedding: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            if non_embedding and (name.startswith("wte.") or name.startswith("wpe.")):
                continue
            total += p.numel()
        return total

    def get_muon_and_adamw_param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Partition into 2D hidden block Linear weights (Muon) vs. embeddings/norms (AdamW)."""
        muon_params: list[nn.Parameter] = []
        adamw_params: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if name.startswith("blocks.") and p.ndim == 2:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.seq_len:
            raise ValueError(
                f"Input seq_len ({seq_len}) exceeds model max seq_len ({self.config.seq_len})"
            )
        x = self.wte(input_ids)
        if self.wpe is not None:
            pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            x = x + self.wpe(pos).unsqueeze(0)

        rope_cos_sin = None
        if self.config.use_rope:
            assert self.rope_cos is not None and self.rope_sin is not None
            rope_cos_sin = (self.rope_cos.to(dtype=x.dtype), self.rope_sin.to(dtype=x.dtype))

        for block in self.blocks:
            x = block(x, rope_cos_sin=rope_cos_sin)
        return self.ln_f(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = self.forward_hidden(input_ids)
        logits = self.lm_head(hidden)
        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


# ---------------------------------------------------------------------------
# Muon Optimizer (5-step Newton-Schulz polar factor + auxiliary AdamW)
# ---------------------------------------------------------------------------


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute approximate polar factor UV^T of 2D matrix G via 5-step quintic Newton-Schulz."""
    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = (
        torch.float64
        if G.dtype == torch.float64
        else (torch.bfloat16 if G.is_cuda else torch.float32)
    )
    X = G.to(dtype=compute_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class MuonWithAuxAdamW:
    """Muon on 2D attention/MLP weights + AdamW on embeddings/lm_head/LayerNorms."""

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adamw_params: list[nn.Parameter],
        lr: float = 2e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_lr: float = 1e-3,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_weight_decay: float = 0.01,
        adamw_eps: float = 1e-8,
    ) -> None:
        self.muon_params = list(muon_params)
        self.base_lr = float(lr)
        self.lr = float(lr)
        self.base_adamw_lr = float(adamw_lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.weight_decay = float(weight_decay)
        self.state: dict[nn.Parameter, dict[str, torch.Tensor]] = {}

        self.adamw = (
            torch.optim.AdamW(
                adamw_params,
                lr=self.base_adamw_lr,
                betas=adamw_betas,
                eps=adamw_eps,
                weight_decay=adamw_weight_decay,
            )
            if len(adamw_params) > 0
            else None
        )

    def set_lr_scale(self, scale: float) -> None:
        self.lr = self.base_lr * float(scale)
        if self.adamw is not None:
            for pg in self.adamw.param_groups:
                pg["lr"] = self.base_adamw_lr * float(scale)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        for p in self.muon_params:
            g = p.grad
            if g is None:
                continue
            st = self.state.get(p)
            if st is None:
                st = {"momentum_buffer": torch.zeros_like(g)}
                self.state[p] = st
            buf = st["momentum_buffer"]
            buf.mul_(self.momentum).add_(g)
            update = g.add(buf, alpha=self.momentum) if self.nesterov else buf
            orth = zeropower_via_newtonschulz5(update, steps=self.ns_steps)
            scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            if self.weight_decay != 0.0:
                p.mul_(1.0 - self.lr * self.weight_decay)
            p.add_(orth, alpha=-self.lr * scale)

        if self.adamw is not None:
            self.adamw.step()


# ---------------------------------------------------------------------------
# Head Masking Hook & Evaluators for TinyGPT (45M)
# ---------------------------------------------------------------------------


@dataclass
class TinyGPTHeadMasker:
    """Attach per-layer ``attn.o_proj`` forward pre-hooks to a ``TinyGPT`` model.

    Identical mathematical contract to ``GPT2HeadMasker``:
    - All-ones mask is bit-for-bit identical to the unhooked model.
    - Masking head ``(l, h)`` replaces slice ``h`` immediately before ``o_proj`` with either
      ``0`` (zero ablation) or its calibrated prose mean ``mu[l, h]`` (mean ablation),
      with zero cross-head bleed.
    """

    model: TinyGPT
    ablation_mode: AblationMode = "mean"
    mean_activations: torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.model.eval()
        cfg = self.model.config
        self.num_layers = int(cfg.n_layer)
        self.num_heads = int(cfg.n_head)
        self.embed_dim = int(cfg.d_model)
        self.head_dim = int(cfg.d_head)
        self.topology = UnitTopology.uniform(self.num_layers, self.num_heads, unit_prefix="H")
        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype

        if self.ablation_mode not in ("mean", "zero"):
            raise ValueError(f"ablation_mode must be 'mean' or 'zero', got {self.ablation_mode!r}")

        self._zero_cache = torch.zeros(
            (self.num_layers, self.num_heads, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        if self.mean_activations is not None:
            self.set_mean_activations(self.mean_activations)

        self._active_mask_bool: torch.Tensor | None = None
        self._mask_batch_size: int | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._install_hooks()

    def set_mean_activations(self, means: torch.Tensor | np.ndarray) -> None:
        expected = (self.num_layers, self.num_heads, self.head_dim)
        tensor = torch.as_tensor(means, device=self.device, dtype=self.dtype).detach().clone()
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"Expected mean_activations of shape {expected}, got {tuple(tensor.shape)}"
            )
        self.mean_activations = tensor

    def set_ablation_mode(self, mode: AblationMode) -> None:
        if mode not in ("mean", "zero"):
            raise ValueError(f"ablation_mode must be 'mean' or 'zero', got {mode!r}")
        if mode == "mean" and self.mean_activations is None:
            raise RuntimeError("Cannot switch to 'mean' ablation before calibrate_means().")
        self.ablation_mode = mode

    def _replacement_for_layer(self, layer_idx: int) -> torch.Tensor:
        if self.ablation_mode == "zero":
            return self._zero_cache[layer_idx]
        if self.mean_activations is None:
            raise RuntimeError("ablation_mode='mean' requires calibrated mean_activations.")
        return self.mean_activations[layer_idx]

    def _install_hooks(self) -> None:
        self.remove_hooks()
        for layer_idx in range(self.num_layers):
            o_proj = self.model.blocks[layer_idx].attn.o_proj
            self._handles.append(o_proj.register_forward_pre_hook(self._make_pre_hook(layer_idx)))

    def _make_pre_hook(self, layer_idx: int):
        n_heads = self.num_heads
        d_head = self.head_dim

        def pre_hook(_module, args):
            if self._active_mask_bool is None:
                return args
            x = args[0]  # (B_total, T, d_model)
            bsz, seq_len, _ = x.shape
            x_heads = x.view(bsz, seq_len, n_heads, d_head)
            repl = self._replacement_for_layer(layer_idx).to(dtype=x.dtype)

            if self._mask_batch_size is None:
                layer_mask = self._active_mask_bool[layer_idx].view(1, 1, n_heads, 1)
                masked = torch.where(layer_mask, x_heads, repl.view(1, 1, n_heads, d_head))
            else:
                num_masks = self._mask_batch_size
                seq_batch = bsz // num_masks
                x_grouped = x_heads.view(num_masks, seq_batch, seq_len, n_heads, d_head)
                layer_mask = self._active_mask_bool[:, layer_idx, :].view(
                    num_masks, 1, 1, n_heads, 1
                )
                masked = torch.where(
                    layer_mask, x_grouped, repl.view(1, 1, 1, n_heads, d_head)
                ).view(bsz, seq_len, n_heads, d_head)

            return (masked.reshape(bsz, seq_len, n_heads * d_head), *args[1:])

        return pre_hook

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def clear_mask(self) -> None:
        self._active_mask_bool = None
        self._mask_batch_size = None

    def set_mask(self, mask: np.ndarray | None) -> None:
        if mask is None:
            self.clear_mask()
            return
        checked = validate_binary_mask(mask, self.topology.num_units)
        grid = checked.reshape(self.num_layers, self.num_heads)
        self._active_mask_bool = torch.as_tensor(grid == 1, device=self.device, dtype=torch.bool)
        self._mask_batch_size = None

    def set_mask_batch(self, masks: np.ndarray) -> None:
        arr = np.asarray(masks)
        if arr.ndim != 2 or arr.shape[1] != self.topology.num_units:
            raise ValueError(
                f"Expected 2D masks of shape (M, {self.topology.num_units}), got {arr.shape}"
            )
        checked = np.stack(
            [validate_binary_mask(arr[i], self.topology.num_units) for i in range(arr.shape[0])],
            axis=0,
        )
        grid = checked.reshape(arr.shape[0], self.num_layers, self.num_heads)
        self._active_mask_bool = torch.as_tensor(grid == 1, device=self.device, dtype=torch.bool)
        self._mask_batch_size = int(arr.shape[0])

    @torch.no_grad()
    def calibrate_means(self, calibration_batches: Iterable[torch.Tensor]) -> torch.Tensor:
        self.clear_mask()
        sums = torch.zeros(
            (self.num_layers, self.num_heads, self.head_dim),
            device=self.device,
            dtype=torch.float64,
        )
        total_tokens = 0
        capture_handles: list[torch.utils.hooks.RemovableHandle] = []

        def make_collector(layer_idx: int):
            def collector(_module, args):
                x = args[0]
                x_heads = x.view(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
                sums[layer_idx] += x_heads.to(torch.float64).sum(dim=(0, 1))

            return collector

        try:
            for layer_idx in range(self.num_layers):
                o_proj = self.model.blocks[layer_idx].attn.o_proj
                capture_handles.append(o_proj.register_forward_pre_hook(make_collector(layer_idx)))

            for batch in calibration_batches:
                input_ids = batch.to(self.device)
                if input_ids.ndim != 2:
                    raise ValueError(
                        f"Expected 2D token batch (B, T), got {tuple(input_ids.shape)}"
                    )
                _ = self.model.forward_hidden(input_ids)
                total_tokens += int(input_ids.shape[0] * input_ids.shape[1])
        finally:
            for h in capture_handles:
                h.remove()

        if total_tokens == 0:
            raise ValueError("calibration_batches yielded 0 tokens.")
        means = (sums / float(total_tokens)).to(self.dtype)
        self.set_mean_activations(means)
        return self.mean_activations


class TinyGPTInductionEvaluator(MaskEvaluator):
    """Evaluate binary head masks on ``[BOS + A + A]`` induction for ``TinyGPT``."""

    def __init__(
        self,
        masker: TinyGPTHeadMasker,
        batch: InductionBatch,
        *,
        mask_chunk_size: int = 8,
    ) -> None:
        self.masker = masker
        self.topology = masker.topology
        self.task_name = "induction"
        self.batch = batch
        self.mask_chunk_size = max(1, int(mask_chunk_size))
        self._input_ids = batch.input_ids.to(masker.device)
        half = batch.half_len
        if half < 2:
            raise ValueError(f"half_len must be >= 2 for induction scoring, got {half}")
        self._logit_slice = slice(half + 1, 2 * half)
        self._targets = self._input_ids[:, half + 2 : 2 * half + 1]
        with torch.no_grad():
            self.masker.clear_mask()
            intact_h = self.masker.model.forward_hidden(self._input_ids)[:, self._logit_slice, :]
            intact_logits = self.masker.model.lm_head(intact_h).float()
            self._intact_top1 = intact_logits.argmax(dim=-1)
            del intact_h, intact_logits

    @torch.no_grad()
    def evaluate(self, mask: np.ndarray) -> MaskScore:
        checked = self.validate_mask(mask)
        self.masker.set_mask(checked)
        try:
            hidden = self.masker.model.forward_hidden(self._input_ids)
            pred_logits = self.masker.model.lm_head(hidden[:, self._logit_slice, :])
        finally:
            self.masker.clear_mask()
        return self._score_from_pred_logits(pred_logits)

    @torch.no_grad()
    def evaluate_batch(self, masks: np.ndarray) -> list[MaskScore]:
        arr = np.asarray(masks)
        if arr.ndim != 2 or arr.shape[1] != self.num_units:
            raise ValueError(f"Expected 2D masks (M, {self.num_units}), got {arr.shape}")
        checked = np.stack([self.validate_mask(arr[i]) for i in range(arr.shape[0])], axis=0)
        results: list[MaskScore] = []
        bsz, seq_len = self._input_ids.shape
        n_scored = self._targets.shape[1]
        for start in range(0, checked.shape[0], self.mask_chunk_size):
            sub = checked[start : start + self.mask_chunk_size]
            m_cnt = sub.shape[0]
            if m_cnt == 1:
                results.append(self.evaluate(sub[0]))
                continue
            tiled = (
                self._input_ids.unsqueeze(0)
                .expand(m_cnt, bsz, seq_len)
                .reshape(m_cnt * bsz, seq_len)
            )
            self.masker.set_mask_batch(sub)
            try:
                hidden_all = self.masker.model.forward_hidden(tiled)
            finally:
                self.masker.clear_mask()
            hidden_scored = hidden_all[:, self._logit_slice, :].view(m_cnt, bsz, n_scored, -1)
            for idx in range(m_cnt):
                pred_logits = self.masker.model.lm_head(hidden_scored[idx])
                results.append(self._score_from_pred_logits(pred_logits))
        return results

    def _score_from_pred_logits(self, pred_logits: torch.Tensor) -> MaskScore:
        logits_f = pred_logits.float()
        log_probs = F.log_softmax(logits_f, dim=-1)
        target_lp = log_probs.gather(-1, self._targets.unsqueeze(-1)).squeeze(-1)
        preds = logits_f.argmax(dim=-1)
        mean_lp = float(target_lp.mean().item())
        ce_loss = -mean_lp
        ppl = float(math.exp(min(ce_loss, 30.0)))
        acc = float((preds == self._targets).to(torch.float32).mean().item())
        top1_agree = float((preds == self._intact_top1).to(torch.float32).mean().item())
        mean_prob = float(target_lp.exp().mean().item())

        top2_vals, top2_idx = logits_f.topk(2, dim=-1)
        target_logits = logits_f.gather(-1, self._targets.unsqueeze(-1)).squeeze(-1)
        max_other = torch.where(
            top2_idx[..., 0] == self._targets, top2_vals[..., 1], top2_vals[..., 0]
        )
        logit_margin = float((target_logits - max_other).mean().item())
        return MaskScore(
            score=mean_lp,
            metrics={
                "mean_log_prob": mean_lp,
                "ce_loss": ce_loss,
                "ppl": ppl,
                "accuracy": acc,
                "top1_agreement": top1_agree,
                "logit_margin": logit_margin,
                "mean_prob": mean_prob,
            },
        )


class TinyGPTProseEvaluator(MaskEvaluator):
    """Evaluate binary head masks on held-out prose for ``TinyGPT`` (negative CE + exact KLD)."""

    def __init__(
        self,
        masker: TinyGPTHeadMasker,
        batch: ProseBatch,
        *,
        mask_chunk_size: int = 8,
    ) -> None:
        self.masker = masker
        self.topology = masker.topology
        self.task_name = "prose"
        self.batch = batch
        self.mask_chunk_size = max(1, int(mask_chunk_size))
        self._input_ids = batch.input_ids.to(masker.device)
        if self._input_ids.shape[1] < 2:
            raise ValueError("ProseBatch seq_len must be >= 2.")
        self._targets = self._input_ids[:, 1:].contiguous()

        with torch.no_grad():
            self.masker.clear_mask()
            intact_h = self.masker.model.forward_hidden(self._input_ids)[:, :-1, :]
            intact_logits = self.masker.model.lm_head(intact_h).float()
            intact_lp = F.log_softmax(intact_logits, dim=-1)
            self._intact_probs = intact_lp.exp()
            self._intact_neg_entropy = (self._intact_probs * intact_lp).sum(dim=-1)
            self._intact_top1 = intact_logits.argmax(dim=-1)
            del intact_logits, intact_lp

    @torch.no_grad()
    def evaluate(self, mask: np.ndarray) -> MaskScore:
        checked = self.validate_mask(mask)
        self.masker.set_mask(checked)
        try:
            hidden = self.masker.model.forward_hidden(self._input_ids)
        finally:
            self.masker.clear_mask()
        pred_logits = self.masker.model.lm_head(hidden[:, :-1, :])
        return self._score_from_pred_logits(pred_logits)

    @torch.no_grad()
    def evaluate_batch(self, masks: np.ndarray) -> list[MaskScore]:
        arr = np.asarray(masks)
        if arr.ndim != 2 or arr.shape[1] != self.num_units:
            raise ValueError(f"Expected 2D masks (M, {self.num_units}), got {arr.shape}")
        checked = np.stack([self.validate_mask(arr[i]) for i in range(arr.shape[0])], axis=0)
        results: list[MaskScore] = []
        bsz, seq_len = self._input_ids.shape
        for start in range(0, checked.shape[0], self.mask_chunk_size):
            sub = checked[start : start + self.mask_chunk_size]
            m_cnt = sub.shape[0]
            if m_cnt == 1:
                results.append(self.evaluate(sub[0]))
                continue
            tiled = (
                self._input_ids.unsqueeze(0)
                .expand(m_cnt, bsz, seq_len)
                .reshape(m_cnt * bsz, seq_len)
            )
            self.masker.set_mask_batch(sub)
            try:
                hidden_all = self.masker.model.forward_hidden(tiled)
            finally:
                self.masker.clear_mask()
            hidden_grouped = hidden_all.view(m_cnt, bsz, seq_len, -1)[:, :, :-1, :]
            for idx in range(m_cnt):
                pred_logits = self.masker.model.lm_head(hidden_grouped[idx])
                results.append(self._score_from_pred_logits(pred_logits))
        return results

    def _score_from_pred_logits(self, pred_logits: torch.Tensor) -> MaskScore:
        bsz = pred_logits.shape[0]
        total_nll = 0.0
        total_ce_intact = 0.0
        total_agree = 0.0
        total_acc = 0.0
        total_margin = 0.0
        total_tokens = float(pred_logits.shape[0] * pred_logits.shape[1])

        for b0 in range(0, bsz, 8):
            b1 = min(bsz, b0 + 8)
            chunk = pred_logits[b0:b1].float()
            tgt = self._targets[b0:b1]
            lp = F.log_softmax(chunk, dim=-1)
            nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            total_nll += float(nll.sum().item())
            ce_intact = -(self._intact_probs[b0:b1] * lp).sum(dim=-1)
            total_ce_intact += float(ce_intact.sum().item())
            preds = chunk.argmax(dim=-1)
            agree = (preds == self._intact_top1[b0:b1]).to(torch.float32)
            total_agree += float(agree.sum().item())
            acc = (preds == tgt).to(torch.float32)
            total_acc += float(acc.sum().item())

            top2_vals, top2_idx = chunk.topk(2, dim=-1)
            target_logits = chunk.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            max_other = torch.where(top2_idx[..., 0] == tgt, top2_vals[..., 1], top2_vals[..., 0])
            total_margin += float((target_logits - max_other).sum().item())

        ce_loss = total_nll / total_tokens
        ppl = float(math.exp(min(ce_loss, 30.0)))
        intact_neg_ent_sum = float(self._intact_neg_entropy.sum().item())
        kld = max(0.0, (intact_neg_ent_sum + total_ce_intact) / total_tokens)
        top1_agree = total_agree / total_tokens
        accuracy = total_acc / total_tokens
        logit_margin = total_margin / total_tokens
        return MaskScore(
            score=-ce_loss,
            metrics={
                "ce_loss": ce_loss,
                "ppl": ppl,
                "kld": kld,
                "accuracy": accuracy,
                "top1_agreement": top1_agree,
                "logit_margin": logit_margin,
            },
        )
