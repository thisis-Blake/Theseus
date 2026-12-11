"""Early Expert Splitting (Track 7): NEAT-Style Online MoE Mitosis Inside vs. After the Plastic Window.

Tests whether starting a small MoE with few experts (4/layer, top-2) and splitting overloaded
experts during the early plastic lock-in window (4->8 at step 500, 8->16 at step 1,500) with
PCA subcluster steering + a NEAT-style speciation grace window beats:
  1. uniform_cold_16       — standard 16-expert top-2 MoE trained from step 0 (matched params & FLOPs)
  2. late_mitosis          — identical 4->8->16 mitosis shifted AFTER lock-in (steps 5,000 & 6,500)
  3. early_uniform_upcycle — early 4->8->16 at steps 500 & 1,500 WITHOUT PCA steering or grace window

Architecture: TinyMoE (8 layers, d_model=512, 8 heads, RoPE, top-2 SwiGLU MoE with E_max=16,
d_ff_expert=768 -> 2*768=1,536 active hidden dim matching 45M TinyGPT; ~88M total / ~46M active).
Active FFN FLOPs per token are identical across all 4 arms at every step (always top-2).

Trained on exact 80/20 FineWeb-Edu Prose + Python Code (10,000 steps, 163.84M tokens, 2 seeds).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_track1_common import (  # noqa: E402
    FastShuffledTokenStream,
    cosine_warmup_scale,
)
from run_track1_part1c_bis import (  # noqa: E402
    build_windowed_two_domain_schedule,
    stream_order_seeds_for_init_seed,
)
from run_track1_part1c_critical_period import (  # noqa: E402
    build_code_eval_splits,
    prepare_python_code_tokens,
)

from head_census.hygiene import enforce_hf_home  # noqa: E402
from head_census.models.tiny_gpt import (  # noqa: E402
    MultiHeadCausalAttention,
    TinyGPTConfig,
    _build_rope_cache,
)
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import build_wikitext2_splits  # noqa: E402

RTX_4090_UUID = "GPU-PRIMARY-4090-UUID"
RTX_3090_A_UUID = "GPU-SECONDARY-3090A-UUID"
FORBIDDEN_3090_B_UUID = "GPU-RESERVED-3090B-UUID"


@dataclass
class TinyMoEConfig:
    vocab_size: int = 50257
    seq_len: int = 256
    n_layer: int = 8
    n_head: int = 8
    d_model: int = 512
    n_experts_max: int = 16
    top_k: int = 2
    d_ff_expert: int = 768
    rope_theta: float = 10000.0
    tie_weights: bool = True
    init_std: float = 0.02

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head

    def to_tinygpt_attn_cfg(self) -> TinyGPTConfig:
        return TinyGPTConfig(
            vocab_size=self.vocab_size,
            seq_len=self.seq_len,
            n_layer=self.n_layer,
            n_head=self.n_head,
            d_model=self.d_model,
            use_rope=True,
            rope_theta=self.rope_theta,
            attn_bias=False,
            mlp_bias=False,
            dropout=0.0,
            tie_weights=self.tie_weights,
            init_std=self.init_std,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SwiGLUMoELayer(nn.Module):
    """Top-K SwiGLU MoE layer with dynamic active_count <= n_experts_max and optional grace bias."""

    def __init__(self, cfg: TinyMoEConfig, *, active_count: int = 16) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_experts_max = cfg.n_experts_max
        self.top_k = cfg.top_k
        self.d_ff = cfg.d_ff_expert
        self.active_count = int(active_count)

        self.gate = nn.Linear(cfg.d_model, cfg.n_experts_max, bias=False)
        # Batched expert weights: (E_max, d_model, 2 * d_ff) and (E_max, d_ff, d_model)
        self.w_gate_up = nn.Parameter(torch.empty(cfg.n_experts_max, cfg.d_model, 2 * self.d_ff))
        self.w_down = nn.Parameter(torch.empty(cfg.n_experts_max, self.d_ff, cfg.d_model))

        # Non-persistent runtime helpers (grace bias & optional eval mute mask)
        self.register_buffer("grace_bias", torch.zeros(cfg.n_experts_max), persistent=False)
        self.register_buffer("eval_mute_mask", torch.zeros(cfg.n_experts_max, dtype=torch.bool), persistent=False)
        self.reset_parameters(cfg.init_std)

    def reset_parameters(self, std: float = 0.02) -> None:
        nn.init.normal_(self.gate.weight, mean=0.0, std=std)
        nn.init.normal_(self.w_gate_up, mean=0.0, std=std)
        nn.init.normal_(self.w_down, mean=0.0, std=std / math.sqrt(2.0 * 8))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (moe_out, aux_lb_loss, topk_idx, router_probs)."""
        bsz, seq_len, dim = x.shape
        flat_x = x.reshape(-1, dim)  # (T, D)
        n_tok = flat_x.shape[0]
        e_act = self.active_count

        logits = self.gate(flat_x)[:, :e_act]  # (T, E_act)
        if self.training:
            logits = logits + self.grace_bias[:e_act].to(dtype=logits.dtype)
        if self.eval_mute_mask[:e_act].any():
            logits = logits.masked_fill(self.eval_mute_mask[:e_act].unsqueeze(0), float("-inf"))

        probs = F.softmax(logits.float(), dim=-1)  # (T, E_act)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (T, K)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x.dtype)

        # Switch-style load balancing loss over active experts
        one_hot = F.one_hot(topk_idx, num_classes=e_act).float()  # (T, K, E_act)
        f_i = one_hot.mean(dim=(0, 1)) * e_act  # mean = 1.0
        p_i = probs.mean(dim=0) * e_act  # mean = 1.0
        aux_loss = (f_i * p_i).mean()

        # Fast dispatch over active experts (E_act <= 16 -> tiny Python loop, zero wasted FLOPs)
        out = torch.zeros_like(flat_x)
        w_gu = self.w_gate_up
        w_dn = self.w_down
        for e in range(e_act):
            # Find tokens where expert e is selected in any of the top_k slots
            slot_mask = topk_idx == e  # (T, K)
            if not slot_mask.any():
                continue
            tok_idx, slot_idx = torch.where(slot_mask)
            x_e = flat_x.index_select(0, tok_idx)  # (M, D)
            h_gu = x_e @ w_gu[e]  # (M, 2*d_ff)
            h_gate, h_up = h_gu.chunk(2, dim=-1)
            h_mid = F.silu(h_gate) * h_up  # (M, d_ff)
            y_e = h_mid @ w_dn[e]  # (M, D)
            w_e = topk_weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, (y_e * w_e).to(out.dtype))

        return out.view(bsz, seq_len, dim), aux_loss, topk_idx, probs


class TinyMoEBlock(nn.Module):
    def __init__(self, cfg: TinyMoEConfig, *, active_count: int = 16) -> None:
        super().__init__()
        attn_cfg = cfg.to_tinygpt_attn_cfg()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadCausalAttention(attn_cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.moe = SwiGLUMoELayer(cfg, active_count=active_count)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln1(x), rope_cos_sin=rope_cos_sin)
        moe_out, aux_loss, _, _ = self.moe(self.ln2(x))
        x = x + moe_out
        return x, aux_loss


class TinyMoE(nn.Module):
    def __init__(self, cfg: TinyMoEConfig, *, active_count: int = 16) -> None:
        super().__init__()
        self.config = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TinyMoEBlock(cfg, active_count=active_count) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight

        cos, sin = _build_rope_cache(cfg.seq_len, cfg.d_head, cfg.rope_theta, torch.device("cpu"), torch.float32)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self) -> None:
        std = self.config.init_std
        nn.init.normal_(self.wte.weight, mean=0.0, std=std)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)
        for blk in self.blocks:
            for lin in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj):
                nn.init.normal_(lin.weight, mean=0.0, std=std)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=std / math.sqrt(2.0 * self.config.n_layer))

    def set_active_count(self, active_count: int) -> None:
        for blk in self.blocks:
            blk.moe.active_count = int(active_count)

    def set_grace_bias(self, daughter_start: int, daughter_end: int, bias_val: float) -> None:
        for blk in self.blocks:
            blk.moe.grace_bias.zero_()
            if bias_val != 0.0:
                blk.moe.grace_bias[daughter_start:daughter_end] = float(bias_val)

    def clear_eval_mute_masks(self) -> None:
        for blk in self.blocks:
            blk.moe.eval_mute_mask.zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        aux_coef: float = 0.01,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        x = self.wte(input_ids)
        rope = (
            self.rope_cos[:, :, :seq_len, :].to(dtype=x.dtype),
            self.rope_sin[:, :, :seq_len, :].to(dtype=x.dtype),
        )
        total_aux = x.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            x, aux = blk(x, rope)
            total_aux = total_aux + aux
        mean_aux = total_aux / float(len(self.blocks))
        logits = self.lm_head(self.ln_f(x))
        ce_loss: torch.Tensor | None = None
        if targets is not None:
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, ce_loss, mean_aux


# ---------------------------------------------------------------------------
# NEAT-Style Mitosis Splitting (PCA Subcluster Steering + Optimizer Hygiene)
# ---------------------------------------------------------------------------


def _top_pc1(h_mat: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Top unit principal direction of centered rows of h_mat (N, D)."""
    if h_mat.shape[0] < 4:
        v = torch.randn(h_mat.shape[-1], generator=rng, dtype=torch.float32)
        return F.normalize(v, dim=0, eps=1e-8)
    centered = h_mat.float() - h_mat.float().mean(dim=0, keepdim=True)
    # 8 power iterations (fast, deterministic, zero SVD instability)
    v = torch.randn(centered.shape[-1], generator=rng, dtype=torch.float32).to(centered.device)
    v = F.normalize(v, dim=0, eps=1e-8)
    for _ in range(8):
        v = centered.T @ (centered @ v)
        norm = v.norm()
        if norm < 1e-8:
            break
        v = v / norm
    return F.normalize(v, dim=0, eps=1e-8)


@torch.no_grad()
def split_experts_doubling_(
    model: TinyMoE,
    optimizer: torch.optim.Optimizer | None,
    cal_input_ids: torch.Tensor,
    *,
    use_pca_steering: bool = True,
    steer_alpha: float = 0.08,
    noise_scale: float = 0.01,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Double active_count K -> 2K across all layers, cloning parent p -> daughter p + K.

    When use_pca_steering=True (NEAT-style mitosis):
      - Captures pre-MoE hidden states H_{l,p} routed to each parent p on cal_input_ids.
      - Computes top principal direction v1 of centered H_{l,p}.
      - Splits router symmetrically:
          g[p]     = g_orig[p] + steer_alpha * ||g_orig[p]|| * v1
          g[p + K] = g_orig[p] - steer_alpha * ||g_orig[p]|| * v1
      - Clones w_gate_up[p + K] = w_gate_up[p] + noise_scale * std * eps, w_down[p + K] = w_down[p].
    When use_pca_steering=False (naive Sparse Upcycling ablation):
      - Clones g[p + K] = g[p] + 0.01 * std * eps (no PCA direction steering).
    Resets AdamW momentum/variance for newly activated daughter slots K..2K-1 cleanly.
    """
    device = next(model.parameters()).device
    old_k = model.blocks[0].moe.active_count
    new_k = old_k * 2
    if new_k > model.config.n_experts_max:
        raise ValueError(f"Cannot double {old_k} -> {new_k} > n_experts_max={model.config.n_experts_max}")

    was_training = model.training
    model.eval()

    # Measure pre-split CE on calibration batch
    x_cal = cal_input_ids[:, :-1].to(device=device)
    y_cal = cal_input_ids[:, 1:].to(device=device)
    _, ce_before, _ = model(x_cal, targets=y_cal)
    assert ce_before is not None

    # Capture per-layer pre-MoE hidden states and parent top-k selections
    hidden_by_layer: list[torch.Tensor] = []
    idx_by_layer: list[torch.Tensor] = []
    x = model.wte(x_cal)
    rope = (
        model.rope_cos[:, :, : x_cal.shape[1], :].to(dtype=x.dtype),
        model.rope_sin[:, :, : x_cal.shape[1], :].to(dtype=x.dtype),
    )
    for blk in model.blocks:
        x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
        h_in = blk.ln2(x)
        moe_out, _, topk_idx, _ = blk.moe(h_in)
        hidden_by_layer.append(h_in.reshape(-1, h_in.shape[-1]).detach().float())
        idx_by_layer.append(topk_idx.detach())
        x = x + moe_out

    rng_cpu = torch.Generator(device="cpu").manual_seed(seed + old_k * 97)

    for l_idx, blk in enumerate(model.blocks):
        moe = blk.moe
        H_l = hidden_by_layer[l_idx]
        idx_l = idx_by_layer[l_idx]

        g_w = moe.gate.weight.data
        gu_w = moe.w_gate_up.data
        dn_w = moe.w_down.data

        for p in range(old_k):
            c = p + old_k
            # Clone FFN weights with tiny symmetry-breaking noise on gate_up
            gu_p = gu_w[p].float()
            eps_gu = torch.randn(gu_p.shape, generator=rng_cpu, dtype=torch.float32).to(device)
            gu_w[c].copy_((gu_p + noise_scale * float(gu_p.std().item()) * eps_gu).to(gu_w.dtype))
            dn_w[c].copy_(dn_w[p])

            g_p = g_w[p].float().clone()
            if use_pca_steering:
                mask_p = (idx_l == p).any(dim=-1)
                v1 = _top_pc1(H_l[mask_p], rng_cpu).to(device)
                delta = steer_alpha * float(g_p.norm().clamp_min(1e-6).item()) * v1
                g_w[p].copy_((g_p + delta).to(g_w.dtype))
                g_w[c].copy_((g_p - delta).to(g_w.dtype))
            else:
                eps_g = torch.randn(g_p.shape, generator=rng_cpu, dtype=torch.float32).to(device)
                g_w[c].copy_((g_p + noise_scale * float(g_p.std().item()) * eps_g).to(g_w.dtype))

        moe.active_count = new_k

        # Reset AdamW state for newly created daughter slices [old_k:new_k]
        if optimizer is not None:
            for param in (moe.gate.weight, moe.w_gate_up, moe.w_down):
                st = optimizer.state.get(param)
                if not st:
                    continue
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in st and isinstance(st[key], torch.Tensor):
                        st[key][old_k:new_k].zero_()

    # Measure post-split CE on exact same calibration batch
    _, ce_after, _ = model(x_cal, targets=y_cal)
    assert ce_after is not None
    if was_training:
        model.train()

    return {
        "old_k": old_k,
        "new_k": new_k,
        "use_pca_steering": use_pca_steering,
        "ce_before": round(float(ce_before.item()), 5),
        "ce_after": round(float(ce_after.item()), 5),
        "dCE_nats": round(float(ce_after.item() - ce_before.item()), 5),
    }


# ---------------------------------------------------------------------------
# Evaluation & Mechanistic Telemetry
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_moe_val(
    model: TinyMoE,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float]:
    was_train = model.training
    model.eval()
    total_loss = 0.0
    total_tok = 0
    for i in range(0, val_x.shape[0], batch_size):
        xb = val_x[i : i + batch_size].to(device=device)
        yb = val_y[i : i + batch_size].to(device=device)
        with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16):
            _, ce, _ = model(xb, targets=yb)
            assert ce is not None
        n = int(yb.numel())
        total_loss += float(ce.item()) * n
        total_tok += n
    if was_train:
        model.train()
    mean_loss = total_loss / max(1, total_tok)
    return mean_loss, math.exp(min(mean_loss, 20.0))


@torch.no_grad()
def evaluate_moe_induction(
    model: TinyMoE,
    ind_batch: Any,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    ids = ind_batch.input_ids.to(device=device)
    half = int(ind_batch.half_len)
    with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16):
        logits, _, _ = model(ids)
    # Exact same slice as TinyGPTInductionEvaluator (predicting A_1..A_{L-1} in second half)
    sub_logits = logits[:, half + 1 : 2 * half, :].float()
    sub_y = ids[:, half + 2 : 2 * half + 1]
    loss = float(F.cross_entropy(sub_logits.reshape(-1, sub_logits.size(-1)), sub_y.reshape(-1)).item())
    acc = float((sub_logits.argmax(dim=-1) == sub_y).float().mean().item())
    return {
        "ce_nats": round(loss, 5),
        "ppl": round(math.exp(min(loss, 20.0)), 3),
        "accuracy_pct": round(100.0 * acc, 2),
    }


@torch.no_grad()
def collect_domain_routing_rates(
    model: TinyMoE,
    input_ids: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Return (n_layer, E_act) selection frequency per expert (sum across E_act = top_k)."""
    model.eval()
    n_layer = len(model.blocks)
    e_act = model.blocks[0].moe.active_count
    counts = np.zeros((n_layer, e_act), dtype=np.float64)
    total_tok = 0
    for i in range(0, input_ids.shape[0], batch_size):
        xb = input_ids[i : i + batch_size].to(device=device)
        x = model.wte(xb)
        rope = (
            model.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
            model.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
        )
        for l_idx, blk in enumerate(model.blocks):
            x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
            moe_out, _, topk_idx, _ = blk.moe(blk.ln2(x))
            bc = torch.bincount(topk_idx.reshape(-1), minlength=e_act).cpu().numpy()
            counts[l_idx] += bc
            x = x + moe_out
        total_tok += int(xb.numel())
    return counts / max(1, total_tok)


@torch.no_grad()
def measure_daughter_divergence(model: TinyMoE) -> dict[str, Any]:
    """Measure weight & router cosine distance between parent-daughter pairs (4->8 and 8->16)."""
    e_act = model.blocks[0].moe.active_count
    out: dict[str, Any] = {}
    for label, base_k in [("split_4_to_8", 4), ("split_8_to_16", 8)]:
        if e_act < base_k * 2:
            continue
        dn_dists: list[float] = []
        gu_dists: list[float] = []
        rt_dists: list[float] = []
        for blk in model.blocks:
            moe = blk.moe
            dn = moe.w_down.detach().float().reshape(moe.n_experts_max, -1)
            gu = moe.w_gate_up.detach().float().reshape(moe.n_experts_max, -1)
            rt = moe.gate.weight.detach().float()
            for p in range(base_k):
                c = p + base_k
                dn_dists.append(1.0 - float(F.cosine_similarity(dn[p : p + 1], dn[c : c + 1]).item()))
                gu_dists.append(1.0 - float(F.cosine_similarity(gu[p : p + 1], gu[c : c + 1]).item()))
                rt_dists.append(1.0 - float(F.cosine_similarity(rt[p : p + 1], rt[c : c + 1]).item()))
        out[label] = {
            "mean_down_cos_dist": round(float(np.mean(dn_dists)), 4),
            "mean_gate_up_cos_dist": round(float(np.mean(gu_dists)), 4),
            "mean_router_cos_dist": round(float(np.mean(rt_dists)), 4),
        }
    return out


@torch.no_grad()
def evaluate_cold_muting_25pct(
    model: TinyMoE,
    rates: np.ndarray,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Mute the 25% (4/16) coldest experts per layer on the target domain and measure PPL ratio."""
    model.clear_eval_mute_masks()
    intact_ce, intact_ppl = evaluate_moe_val(model, val_x, val_y, device)
    e_act = model.blocks[0].moe.active_count
    k_mute = max(1, e_act // 4)
    for l_idx, blk in enumerate(model.blocks):
        cold_idx = np.argsort(rates[l_idx])[:k_mute]
        for idx in cold_idx:
            blk.moe.eval_mute_mask[int(idx)] = True
    muted_ce, muted_ppl = evaluate_moe_val(model, val_x, val_y, device)
    model.clear_eval_mute_masks()
    return {
        "intact_ppl": round(intact_ppl, 3),
        "muted25_ppl": round(muted_ppl, 3),
        "ppl_ratio": round(muted_ppl / max(intact_ppl, 1e-8), 4),
        "delta_nats": round(muted_ce - intact_ce, 5),
    }


# ---------------------------------------------------------------------------
# Arm Specifications & Training Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplittingArmSpec:
    arm_id: str
    init_active: int
    split_steps: tuple[int, ...]
    use_pca_steering: bool
    grace_steps: int
    grace_bias_init: float


SPLITTING_ARMS: tuple[SplittingArmSpec, ...] = (
    SplittingArmSpec(
        arm_id="uniform_cold_16",
        init_active=16,
        split_steps=(),
        use_pca_steering=False,
        grace_steps=0,
        grace_bias_init=0.0,
    ),
    SplittingArmSpec(
        arm_id="early_mitosis",
        init_active=4,
        split_steps=(500, 1500),
        use_pca_steering=True,
        grace_steps=250,
        grace_bias_init=0.15,
    ),
    SplittingArmSpec(
        arm_id="late_mitosis",
        init_active=4,
        split_steps=(5000, 6500),
        use_pca_steering=True,
        grace_steps=250,
        grace_bias_init=0.15,
    ),
    SplittingArmSpec(
        arm_id="early_uniform_upcycle",
        init_active=4,
        split_steps=(500, 1500),
        use_pca_steering=False,
        grace_steps=0,
        grace_bias_init=0.0,
    ),
)


def make_shared_moe_init_state(cfg: TinyMoEConfig, seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    m = TinyMoE(cfg, active_count=cfg.n_experts_max)
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def resolve_safe_gpu(gpu_choice: str) -> torch.device:
    expected = RTX_4090_UUID if gpu_choice == "4090" else RTX_3090_A_UUID
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if FORBIDDEN_3090_B_UUID in vis:
        raise RuntimeError("Forbidden 3090_B UUID detected in CUDA_VISIBLE_DEVICES.")
    if expected not in vis:
        raise RuntimeError(f"Expected {expected} in CUDA_VISIBLE_DEVICES, got {vis!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    return torch.device("cuda:0")


def train_splitting_arm(
    spec: SplittingArmSpec,
    *,
    seed: int,
    arm_dir: Path,
    cfg: TinyMoEConfig,
    init_sd: dict[str, torch.Tensor],
    prose_tokens: np.ndarray,
    code_tokens: np.ndarray,
    prose_val_x: torch.Tensor,
    prose_val_y: torch.Tensor,
    code_val_x: torch.Tensor,
    code_val_y: torch.Tensor,
    wikitext_b_x: torch.Tensor,
    wikitext_b_y: torch.Tensor,
    code_b_x: torch.Tensor,
    code_b_y: torch.Tensor,
    ind_batch_b: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / "arm_result.json"
    ckpt_path = arm_dir / f"step_{args.total_steps:06d}.pt"
    if args.resume and result_path.exists():
        print(f"[Resume | seed={seed}] Loaded {spec.arm_id}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    schedule = build_windowed_two_domain_schedule(
        f"seed{seed}_{spec.arm_id}",
        window_start=0,
        window_end=0,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        code_frac=0.20,
    )
    prose_seed, code_seed = stream_order_seeds_for_init_seed(seed)
    prose_stream = FastShuffledTokenStream(prose_tokens, schedule.seq_len, order_seed=prose_seed)
    code_stream = FastShuffledTokenStream(code_tokens, schedule.seq_len, order_seed=code_seed)

    # Fixed small calibration batch for split PCA direction (drawn from start of mixed stream, disjoint from val)
    cal_p = prose_stream.fetch_sequences(0, 26)
    cal_c = code_stream.fetch_sequences(0, 6)
    cal_batch = torch.from_numpy(np.concatenate([cal_p, cal_c], axis=0).copy())

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()

    model = TinyMoE(cfg, active_count=spec.init_active).to(device=device, dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats(device)
    model.load_state_dict({k: v.clone() for k, v in init_sd.items()})
    model.set_active_count(spec.init_active)

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.adamw_wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.adamw_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    warmup_steps = max(1, int(round(args.total_steps * 0.05)))
    tokens_per_step = args.batch_size * args.seq_len
    log_steps = {500, 1500, 2500, 5000, 6500, 8000, args.total_steps}

    print(
        f"\n=== [Early Expert Splitting | seed={seed} | {spec.arm_id}] "
        f"init_E={spec.init_active} splits={spec.split_steps} pca={spec.use_pca_steering} grace={spec.grace_steps} ===",
        flush=True,
    )

    p_cur = 0
    c_cur = 0
    split_events: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    active_grace: tuple[int, int, int, int] | None = None  # (start_step, end_step, d_start, d_end)
    t_start = time.perf_counter()
    model.train()

    for step in range(1, args.total_steps + 1):
        # Trigger mitosis split at scheduled step BEFORE optimizer step
        if step in spec.split_steps:
            ev = split_experts_doubling_(
                model,
                opt,
                cal_batch,
                use_pca_steering=spec.use_pca_steering,
                steer_alpha=0.08,
                noise_scale=0.01,
                seed=seed * 1000 + step,
            )
            ev["step"] = step
            split_events.append(ev)
            print(
                f"  [SPLIT @ step {step}] {ev['old_k']}->{ev['new_k']} "
                f"ce={ev['ce_before']:.4f}->{ev['ce_after']:.4f} (dCE={ev['dCE_nats']:+.4f} nats)",
                flush=True,
            )
            if spec.grace_steps > 0:
                active_grace = (step, step + spec.grace_steps, ev["old_k"], ev["new_k"])

        # Update NEAT speciation grace bias & softened aux coefficient
        aux_coef = args.aux_coef
        if active_grace is not None:
            g_start, g_end, d_start, d_end = active_grace
            if step < g_end:
                frac = 1.0 - float(step - g_start) / float(max(1, g_end - g_start))
                model.set_grace_bias(d_start, d_end, spec.grace_bias_init * frac)
                aux_coef = args.aux_coef * (0.2 + 0.8 * (1.0 - frac))
            else:
                model.set_grace_bias(0, 0, 0.0)
                active_grace = None

        lr_scale = cosine_warmup_scale(step, args.total_steps, warmup_steps, args.min_lr_ratio)
        cur_lr = args.adamw_lr * lr_scale
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        n_p = int(schedule.prose_per_step[step - 1])
        n_c = int(schedule.code_per_step[step - 1])
        parts: list[np.ndarray] = []
        if n_p > 0:
            parts.append(prose_stream.fetch_sequences(p_cur, n_p))
            p_cur += n_p
        if n_c > 0:
            parts.append(code_stream.fetch_sequences(c_cur, n_c))
            c_cur += n_c
        chunk = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        xb = torch.from_numpy(chunk[:, :-1].copy()).to(device=device, non_blocking=True)
        yb = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, ce_loss, aux_loss = model(xb, targets=yb, aux_coef=aux_coef)
            assert ce_loss is not None
            total_loss = ce_loss + aux_coef * aux_loss
        total_loss.backward()
        if not math.isfinite(float(ce_loss.item())):
            raise RuntimeError(f"Run seed={seed} {spec.arm_id} diverged at step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in log_steps:
            p_vl, p_ppl = evaluate_moe_val(model, prose_val_x, prose_val_y, device)
            c_vl, c_ppl = evaluate_moe_val(model, code_val_x, code_val_y, device)
            elapsed = time.perf_counter() - t_start
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            history.append(
                {
                    "step": step,
                    "active_experts": model.blocks[0].moe.active_count,
                    "prose_val_loss": round(p_vl, 5),
                    "prose_val_ppl": round(p_ppl, 3),
                    "code_val_loss": round(c_vl, 5),
                    "code_val_ppl": round(c_ppl, 3),
                    "aux_loss": round(float(aux_loss.item()), 4),
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [s{seed} {spec.arm_id:22s}] step {step:5d}/{args.total_steps} E={model.blocks[0].moe.active_count:2d} | "
                f"prose={p_ppl:5.2f} code={c_ppl:4.2f} | aux={float(aux_loss.item()):.3f} | "
                f"{tok_s/1e3:.1f}k tok/s | {elapsed:.0f}s",
                flush=True,
            )

    model.set_grace_bias(0, 0, 0.0)
    model.eval()

    # Final held-out evaluations + mechanistic routing & specialization telemetry
    p_vl, p_ppl = evaluate_moe_val(model, prose_val_x, prose_val_y, device)
    c_vl, c_ppl = evaluate_moe_val(model, code_val_x, code_val_y, device)
    wt_vl, wt_ppl = evaluate_moe_val(model, wikitext_b_x, wikitext_b_y, device)
    cb_vl, cb_ppl = evaluate_moe_val(model, code_b_x, code_b_y, device)
    ind_eval = evaluate_moe_induction(model, ind_batch_b, device)

    prose_rates = collect_domain_routing_rates(model, prose_val_x, device)  # (L, 16)
    code_rates = collect_domain_routing_rates(model, code_val_x, device)  # (L, 16)
    comb_rates = 0.8 * prose_rates + 0.2 * code_rates

    # Normalized routing entropy per layer (1.0 = perfectly uniform across 16 experts)
    probs_norm = comb_rates / np.maximum(comb_rates.sum(axis=-1, keepdims=True), 1e-12)
    ent = -np.sum(probs_norm * np.log(np.maximum(probs_norm, 1e-12)), axis=-1) / math.log(16)
    dead_count = int(np.sum(comb_rates < 0.01))  # <0.5% of top-2 share
    selectivity = float(np.mean(np.abs(code_rates - prose_rates)))
    divergence = measure_daughter_divergence(model)
    code_mute25 = evaluate_cold_muting_25pct(model, code_rates, code_val_x, code_val_y, device)
    prose_mute25 = evaluate_cold_muting_25pct(model, prose_rates, prose_val_x, prose_val_y, device)

    torch.save(
        {
            "config": cfg.to_dict(),
            "arm_id": spec.arm_id,
            "seed": seed,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    result = {
        "arm_id": spec.arm_id,
        "seed": seed,
        "spec": asdict(spec),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
        "val": {
            "prose_loss": round(p_vl, 5),
            "prose_ppl": round(p_ppl, 3),
            "code_loss": round(c_vl, 5),
            "code_ppl": round(c_ppl, 3),
            "combined_loss": round(0.8 * p_vl + 0.2 * c_vl, 5),
            "combined_ppl": round(math.exp(0.8 * p_vl + 0.2 * c_vl), 3),
            "wikitext2_ppl": round(wt_ppl, 3),
            "code_batch_b_ppl": round(cb_ppl, 3),
            "induction": ind_eval,
        },
        "routing": {
            "mean_norm_entropy": round(float(np.mean(ent)), 4),
            "dead_experts_under_1pct": dead_count,
            "total_experts": int(comb_rates.size),
            "domain_selectivity_l1": round(selectivity, 5),
            "min_load": round(float(np.min(comb_rates)), 4),
            "max_load": round(float(np.max(comb_rates)), 4),
        },
        "daughter_divergence": divergence,
        "cold_muting_25pct": {
            "code": code_mute25,
            "prose": prose_mute25,
        },
        "split_events": split_events,
        "history": history,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model, opt
    torch.cuda.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Early Expert Splitting (Track 7) on TinyMoE.")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--gpu", choices=("4090", "3090_a"), required=True)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track7-early-expert-splitting"),
    )
    p.add_argument(
        "--fineweb-data-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2-45m/data"),
    )
    p.add_argument(
        "--code-cache-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-hf/datasets/track1_code_tokens"),
    )
    p.add_argument("--total-steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--adamw-lr", type=float, default=1e-3)
    p.add_argument("--adamw-wd", type=float, default=0.1)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--aux-coef", type=float, default=0.01)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    seed_dir = args.out_dir / f"seed{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_safe_gpu(args.gpu)

    prepare_python_code_tokens(
        args.code_cache_dir, train_tokens=42_000_000, val_tokens=2_000_000, seq_len=args.seq_len
    )
    prose_tokens = np.memmap(args.fineweb_data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    prose_val_probe = torch.load(args.fineweb_data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    code_tokens = np.memmap(args.code_cache_dir / "code_train_tokens.bin", dtype=np.uint16, mode="r")
    code_val_tokens = np.memmap(args.code_cache_dir / "code_val_tokens.bin", dtype=np.uint16, mode="r")
    code_val_probe = torch.load(args.code_cache_dir / "code_val_probe.pt", map_location="cpu", weights_only=True)

    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))
    eval_rng = np.random.default_rng(20261209)
    split_rng, _ = eval_rng.spawn(2)
    pr_rng, ind_rng = split_rng.spawn(2)
    prose_corpus = build_wikitext2_splits(
        tokenizer, pr_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    ind_splits = build_induction_splits(
        vocab_size=50257,
        bos_token_id=int(tokenizer.eos_token_id),
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )
    code_rng = np.random.default_rng(20261211)
    _, code_batch_b, _ = build_code_eval_splits(
        code_val_tokens, code_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )

    wt_ids = prose_corpus.eval_splits.batch_b.input_ids
    cb_ids = code_batch_b.input_ids

    cfg = TinyMoEConfig(seq_len=args.seq_len)
    init_sd = make_shared_moe_init_state(cfg, args.seed)

    results: dict[str, Any] = {}
    for spec in SPLITTING_ARMS:
        results[spec.arm_id] = train_splitting_arm(
            spec,
            seed=args.seed,
            arm_dir=seed_dir / spec.arm_id,
            cfg=cfg,
            init_sd=init_sd,
            prose_tokens=prose_tokens,
            code_tokens=code_tokens,
            prose_val_x=prose_val_probe["input_ids"],
            prose_val_y=prose_val_probe["targets"],
            code_val_x=code_val_probe["input_ids"],
            code_val_y=code_val_probe["targets"],
            wikitext_b_x=wt_ids[:, :-1],
            wikitext_b_y=wt_ids[:, 1:],
            code_b_x=cb_ids[:, :-1],
            code_b_y=cb_ids[:, 1:],
            ind_batch_b=ind_splits.batch_b,
            device=device,
            args=args,
        )

    summary = {
        "experiment": "track7_early_expert_splitting",
        "seed": args.seed,
        "gpu": args.gpu,
        "config": cfg.to_dict(),
        "arms": results,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = seed_dir / "seed_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Done | seed={args.seed}] Wrote {out_json} in {summary['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
