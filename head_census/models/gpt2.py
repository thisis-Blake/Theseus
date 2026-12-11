"""GPT-2 attention head ablation hooks (mean ablation and zero ablation)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2LMHeadModel

from head_census.core.interfaces import UnitTopology
from head_census.hygiene import enforce_hf_home
from head_census.science import validate_binary_mask

AblationMode = Literal["mean", "zero"]


@dataclass
class GPT2HeadMasker:
    """Attach per-layer ``attn.c_proj`` forward pre-hooks to a ``GPT2LMHeadModel``.

    In ``GPT2Attention``, per-head outputs of shape ``(B, T, n_head, d_head)`` are flattened
    to ``(B, T, n_head * d_head)`` immediately before ``self.c_proj(attn_output)``. Because
    ``c_proj`` is an affine map ``x @ W + b``, replacing slice ``h`` in ``x`` with ``0`` (zero
    ablation) or with its calibration mean ``mu[l, h]`` (mean ablation) replaces head ``(l, h)``'s
    residual-stream write ``x_h @ W_h`` with ``0`` or ``E[x_h] @ W_h`` respectively while keeping
    all active heads bit-for-bit identical via ``torch.where``.
    """

    model: GPT2LMHeadModel
    ablation_mode: AblationMode = "mean"
    mean_activations: torch.Tensor | None = None  # shape: (n_layer, n_head, d_head)

    def __post_init__(self) -> None:
        self.model.eval()
        cfg = self.model.config
        self.num_layers = int(cfg.n_layer)
        self.num_heads = int(cfg.n_head)
        self.embed_dim = int(cfg.n_embd)
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(f"n_embd={self.embed_dim} not divisible by n_head={self.num_heads}")
        self.head_dim = self.embed_dim // self.num_heads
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

        self._active_mask_bool: torch.Tensor | None = (
            None  # (n_layer, n_head) or (M, n_layer, n_head)
        )
        self._mask_batch_size: int | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._install_hooks()

    def set_mean_activations(self, means: torch.Tensor | np.ndarray) -> None:
        """Set calibration mean activations of shape ``(n_layer, n_head, d_head)``."""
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
            raise RuntimeError(
                "Cannot switch to 'mean' ablation before mean_activations are calibrated."
            )
        self.ablation_mode = mode

    def _replacement_for_layer(self, layer_idx: int) -> torch.Tensor:
        if self.ablation_mode == "zero":
            return self._zero_cache[layer_idx]
        if self.mean_activations is None:
            raise RuntimeError(
                "ablation_mode='mean' requires calibrated mean_activations; call calibrate_means()."
            )
        return self.mean_activations[layer_idx]

    def _install_hooks(self) -> None:
        self.remove_hooks()
        for layer_idx in range(self.num_layers):
            c_proj = self.model.transformer.h[layer_idx].attn.c_proj
            handle = c_proj.register_forward_pre_hook(self._make_pre_hook(layer_idx))
            self._handles.append(handle)

    def _make_pre_hook(self, layer_idx: int):
        n_heads = self.num_heads
        d_head = self.head_dim

        def pre_hook(_module, args):
            if self._active_mask_bool is None:
                return args
            x = args[0]  # (B_total, T, n_embd)
            bsz, seq_len, _ = x.shape
            x_heads = x.view(bsz, seq_len, n_heads, d_head)
            repl = self._replacement_for_layer(layer_idx)  # (n_head, d_head)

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
        """Activate a single 1D binary mask of length ``num_layers * num_heads`` (or ``None``)."""
        if mask is None:
            self.clear_mask()
            return
        checked = validate_binary_mask(mask, self.topology.num_units)
        grid = checked.reshape(self.num_layers, self.num_heads)
        self._active_mask_bool = torch.as_tensor(grid == 1, device=self.device, dtype=torch.bool)
        self._mask_batch_size = None

    def set_mask_batch(self, masks: np.ndarray) -> None:
        """Activate ``M`` masks simultaneously for a tiled input batch ``(M * B, T)``."""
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
        """Compute token-averaged per-head pre-``c_proj`` activations over calibration prose.

        Args:
            calibration_batches: Iterable of ``int64`` token tensors of shape ``(B, T)``.

        Returns:
            Tensor of shape ``(n_layer, n_head, d_head)`` stored on ``self.mean_activations``.
        """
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
                x = args[0]  # (B, T, n_embd)
                x_heads = x.view(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
                sums[layer_idx] += x_heads.to(torch.float64).sum(dim=(0, 1))

            return collector

        try:
            for layer_idx in range(self.num_layers):
                c_proj = self.model.transformer.h[layer_idx].attn.c_proj
                capture_handles.append(c_proj.register_forward_pre_hook(make_collector(layer_idx)))

            for batch in calibration_batches:
                input_ids = batch.to(self.device)
                if input_ids.ndim != 2:
                    raise ValueError(
                        f"Expected 2D token batch (B, T), got {tuple(input_ids.shape)}"
                    )
                _ = self.model(input_ids=input_ids, use_cache=False)
                total_tokens += int(input_ids.shape[0] * input_ids.shape[1])
        finally:
            for h in capture_handles:
                h.remove()

        if total_tokens == 0:
            raise ValueError("calibration_batches yielded 0 tokens.")
        means = (sums / float(total_tokens)).to(self.dtype)
        self.set_mean_activations(means)
        return self.mean_activations


def load_gpt2_small(device: torch.device, *, dtype: torch.dtype = torch.float32):
    """Load ``gpt2`` (124M, 12x12 heads) and its tokenizer strictly under ``/mnt/backup`` cache."""
    cache_root = enforce_hf_home()
    tokenizer = AutoTokenizer.from_pretrained("gpt2", cache_dir=str(cache_root / "hub"))
    model = AutoModelForCausalLM.from_pretrained(
        "gpt2",
        cache_dir=str(cache_root / "hub"),
        dtype=dtype,
    )
    model.to(device)
    model.eval()
    return model, tokenizer
