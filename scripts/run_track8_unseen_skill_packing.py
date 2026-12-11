"""Track 8: Unseen Skill Expert Packing / Neurogenesis & Twin MoE Expert Transplanting.

Tests whether Expert Packing / Neurogenesis beats standard continual training and LoRA when
learning a genuinely UNSEEN skill (zero exposure during pretraining), AND tests Twin MoE Expert
Transplanting between forked domain twins.

Phases:
  0. Spanish Dataset Cache:
     Stream & GPT-2 tokenize 42M train + 2M val clean Spanish Wikipedia (`wikimedia/wikipedia`,
     `20231101.es`) into uint16 memmap under `/mnt/backup/models/census-hf/datasets/track8_spanish_tokens/`.
  1. Shared 100% English Pretrained Base (`seed=501`, steps `0 -> 5,000`, `81.92M` tokens):
     Train one `TinyMoE` (`8L, d_model=512, 8 heads, RoPE, E_max=16, top-2, d_ff_expert=768`)
     on 100% FineWeb-Edu English Prose using `early_uniform_upcycle` (`4->8` at step 500,
     `8->16` at step 1,500). Save step-5,000 weights + AdamW state + 4/16 coldest English slots/layer.
  2. Fork at Step `5,000 -> 10,000` (`81.92M` tokens, `50/50` English Prose + Unseen Target)
     on TWO unseen domains (`spanish`, then `python`), 5 resumable arms each:
       - `static_16`: Standard continual training of all 16 experts together.
       - `co_adaptive_neurogenesis`: Evict 4 cold slots/layer, rebirth with fresh orthogonal
         `W_gate_up` + `W_down = 0` (`dCE == 0.0` rebirth shock) + fresh AdamW state + 500-step
         high-LR warmup (`1e-3`) on ONLY those 4 slots + their 4 router rows, while the 12 core
         Prose experts + attention + embeddings train gently at `0.2x` LR.
       - `frozen_core_packing`: Exact same 4 blank-slate `W_down = 0` slots + 4 router rows with
         high-LR warmup, while the 12 core Prose experts + 12 core router rows + attention +
         embeddings stay 100% bit-for-bit frozen (strict zero-forgetting swappable cartridge).
       - `late_mitosis_fixed`: Cull the 4 cold slots and split 4 overloaded experts using fixed
         centroid + 1-sigma router bias `z_{p±}(h) = w_p^T h ± beta * u^T(h - mu_p) - beta * sigma_u`.
       - `lora_matched`: Freeze base weights and train matched-compute pure-PyTorch LoRA
         (attention `q/k/v/o` `r=32` + all 16 experts `r=8` + unfrozen router).
  3. Twin MoE Expert Transplant Finale (zero training):
       - Cartridge Swap (`frozen_core_packing`): plug Spanish 4 packed experts + 4 router rows
         into Python twin (and vice versa).
       - 3-Skill Hybrid MoE (`16E`): combine top-8 English core + 4 Spanish packed + 4 Python packed
         into a single 16E model and evaluate English, Spanish, and Python PPL simultaneously.
       - Co-Adaptive Twin Transplant (`co_adaptive_neurogenesis`): raw swap vs. layerwise orthogonal
         Procrustes-aligned swap across co-adapted domain twins.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Hardware & allocator hygiene (must happen before torch import).
# Note: On the live host with an NVML minor-version mismatch, PyTorch 2.15's
# `expandable_segments:True` triggers `nvmlInit_v2_()` inside PeerToPeerAccess.cpp:83.
# Setting `max_split_size_mb:128` avoids that NVML path while keeping peak VRAM < 5.5 GB.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_early_expert_splitting import (  # noqa: E402
    TinyMoEConfig,
    _top_pc1,
    evaluate_moe_induction,
    split_experts_doubling_,
)
from run_track1_common import (  # noqa: E402
    FastShuffledTokenStream,
    cosine_warmup_scale,
)
from run_track1_part1c_critical_period import (  # noqa: E402
    prepare_python_code_tokens,
)
from run_track1_part1e_procrustes import (  # noqa: E402
    relative_alignment_residual,
    solve_orthogonal_procrustes,
)

from head_census.hygiene import (  # noqa: E402
    FORBIDDEN_3090_B_UUID,
    RTX_3090_A_UUID,
    RTX_4090_UUID,
    enforce_hf_home,
    resolve_4090_device,
)
from head_census.models.tiny_gpt import (  # noqa: E402
    MultiHeadCausalAttention,
    _build_rope_cache,
)
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import build_wikitext2_splits  # noqa: E402

ARM_IDS: tuple[str, ...] = (
    "static_16",
    "co_adaptive_neurogenesis",
    "frozen_core_packing",
    "late_mitosis_fixed",
    "lora_matched",
)


# ---------------------------------------------------------------------------
# Strict GPU Guard (RTX 4090 UUID ONLY; refuses 3090_A and forbidden 3090_B)
# ---------------------------------------------------------------------------


def resolve_track8_gpu(*, allow_cpu: bool = False) -> torch.device:
    """Strictly pin to RTX 4090 by UUID; explicitly forbid 3090_B and 3090_A."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if FORBIDDEN_3090_B_UUID in vis:
        raise RuntimeError(f"Refusing to touch forbidden GPU 3090_B ({FORBIDDEN_3090_B_UUID}).")
    if RTX_3090_A_UUID in vis:
        raise RuntimeError(f"Refusing to touch leased GPU 3090_A ({RTX_3090_A_UUID}); Track 8 is pinned to RTX 4090.")
    if not torch.cuda.is_available():
        if allow_cpu:
            return torch.device("cpu")
        raise RuntimeError(f"CUDA not available; run with CUDA_VISIBLE_DEVICES={RTX_4090_UUID}.")
    return resolve_4090_device(allow_cpu=allow_cpu)


# ---------------------------------------------------------------------------
# Fast TinyMoE Architecture (Exact Track 7 Spec + Optional router_bias + grouped_mm)
# ---------------------------------------------------------------------------


def _dispatch_swiglu_experts(
    flat_x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    e_act: int,
) -> torch.Tensor:
    """Dispatch top-k SwiGLU experts via F.grouped_mm on CUDA bf16, or exact loop on CPU/fp32."""
    n_tok, dim = flat_x.shape
    top_k = topk_idx.shape[1]

    in_bf16_autocast = (
        flat_x.is_cuda
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
    use_gmm = (
        flat_x.is_cuda
        and (flat_x.dtype == torch.bfloat16 or in_bf16_autocast)
        and hasattr(F, "grouped_mm")
        and w_gu.shape[1] % 8 == 0
        and w_gu.shape[2] % 8 == 0
    )
    if use_gmm:
        flat_e = topk_idx.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        order = torch.argsort(flat_e, stable=False)
        sorted_e = flat_e[order]
        sorted_tok = torch.div(order, top_k, rounding_mode="floor")
        sorted_w = flat_w[order]
        sorted_x = flat_x.index_select(0, sorted_tok).to(torch.bfloat16)
        counts = torch.bincount(sorted_e, minlength=e_act)
        offs = counts.cumsum(dim=0).to(torch.int32)
        h_gu = F.grouped_mm(sorted_x, w_gu[:e_act].to(torch.bfloat16), offs=offs)
        h_gate, h_up = h_gu.chunk(2, dim=-1)
        h_mid = F.silu(h_gate) * h_up
        y_sorted = F.grouped_mm(h_mid, w_dn[:e_act].to(torch.bfloat16), offs=offs)
        out = torch.zeros((n_tok, dim), device=flat_x.device, dtype=y_sorted.dtype)
        out.index_add_(0, sorted_tok, y_sorted * sorted_w.unsqueeze(-1).to(y_sorted.dtype))
        return out.to(flat_x.dtype)

    out = torch.zeros_like(flat_x)
    w_gu_dt = w_gu.to(flat_x.dtype)
    w_dn_dt = w_dn.to(flat_x.dtype)
    for e in range(e_act):
        slot_mask = topk_idx == e
        if not slot_mask.any():
            continue
        tok_idx, slot_idx = torch.where(slot_mask)
        x_e = flat_x.index_select(0, tok_idx)
        h_gu = x_e @ w_gu_dt[e]
        h_gate, h_up = h_gu.chunk(2, dim=-1)
        h_mid = F.silu(h_gate) * h_up
        y_e = h_mid @ w_dn_dt[e]
        w_e = topk_weights[tok_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, (y_e * w_e).to(out.dtype))
    return out


class Track8SwiGLUMoELayer(nn.Module):
    """Top-K SwiGLU MoE layer compatible with Track 7 TinyMoE + optional router_bias + grouped_mm."""

    def __init__(self, cfg: TinyMoEConfig, *, active_count: int = 16) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_experts_max = cfg.n_experts_max
        self.top_k = cfg.top_k
        self.d_ff = cfg.d_ff_expert
        self.active_count = int(active_count)

        self.gate = nn.Linear(cfg.d_model, cfg.n_experts_max, bias=False)
        # Optional affine router bias (frozen at 0.0 except in late_mitosis_fixed or safety guards)
        self.router_bias = nn.Parameter(torch.zeros(cfg.n_experts_max), requires_grad=False)
        self.w_gate_up = nn.Parameter(torch.empty(cfg.n_experts_max, cfg.d_model, 2 * self.d_ff))
        self.w_down = nn.Parameter(torch.empty(cfg.n_experts_max, self.d_ff, cfg.d_model))

        self.register_buffer("grace_bias", torch.zeros(cfg.n_experts_max), persistent=False)
        self.register_buffer("eval_mute_mask", torch.zeros(cfg.n_experts_max, dtype=torch.bool), persistent=False)
        self.reset_parameters(cfg.init_std)

    def reset_parameters(self, std: float = 0.02) -> None:
        nn.init.normal_(self.gate.weight, mean=0.0, std=std)
        nn.init.zeros_(self.router_bias)
        nn.init.normal_(self.w_gate_up, mean=0.0, std=std)
        nn.init.normal_(self.w_down, mean=0.0, std=std / math.sqrt(2.0 * 8))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        flat_x = x.reshape(-1, dim)
        e_act = self.active_count

        logits = self.gate(flat_x)[:, :e_act] + self.router_bias[:e_act].to(dtype=flat_x.dtype)
        if self.training:
            logits = logits + self.grace_bias[:e_act].to(dtype=logits.dtype)
        if self.eval_mute_mask[:e_act].any():
            logits = logits.masked_fill(self.eval_mute_mask[:e_act].unsqueeze(0), float("-inf"))

        probs = F.softmax(logits.float(), dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x.dtype)

        one_hot = F.one_hot(topk_idx, num_classes=e_act).float()
        f_i = one_hot.mean(dim=(0, 1)) * e_act
        p_i = probs.mean(dim=0) * e_act
        aux_loss = (f_i * p_i).mean()

        out = _dispatch_swiglu_experts(flat_x, topk_idx, topk_weights, self.w_gate_up, self.w_down, e_act)
        return out.view(bsz, seq_len, dim), aux_loss, topk_idx, probs


class Track8TinyMoEBlock(nn.Module):
    def __init__(self, cfg: TinyMoEConfig, *, active_count: int = 16) -> None:
        super().__init__()
        attn_cfg = cfg.to_tinygpt_attn_cfg()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadCausalAttention(attn_cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.moe: nn.Module = Track8SwiGLUMoELayer(cfg, active_count=active_count)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.ln1(x), rope_cos_sin=rope_cos_sin)
        moe_out, aux_loss, _, _ = self.moe(self.ln2(x))
        x = x + moe_out
        return x, aux_loss


def chunked_lm_head_ce(
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    n_chunks: int = 4,
) -> torch.Tensor:
    """Exact cross-entropy over LM head computed in token chunks to keep peak VRAM < 5.5 GB."""
    h_flat = h.reshape(-1, h.shape[-1])
    y_flat = targets.reshape(-1)
    total = h.new_zeros((), dtype=torch.float32)

    def _ce_fn(hc: torch.Tensor, yc: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(F.linear(hc, w), yc, reduction="sum")

    for hc, yc in zip(h_flat.chunk(n_chunks, dim=0), y_flat.chunk(n_chunks, dim=0)):
        if torch.is_grad_enabled() and (hc.requires_grad or weight.requires_grad):
            total = total + checkpoint(_ce_fn, hc, yc, weight, use_reentrant=False)
        else:
            total = total + _ce_fn(hc, yc, weight)
    return total / float(y_flat.numel())


class Track8TinyMoE(nn.Module):
    def __init__(self, cfg: TinyMoEConfig, *, active_count: int = 16) -> None:
        super().__init__()
        self.config = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Track8TinyMoEBlock(cfg, active_count=active_count) for _ in range(cfg.n_layer)])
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

    def clear_eval_mute_masks(self) -> None:
        for blk in self.blocks:
            blk.moe.eval_mute_mask.zero_()

    def forward_loss_only(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        n_ce_chunks: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory-efficient training forward returning (ce_loss, mean_aux) with chunked LM-head CE."""
        seq_len = input_ids.shape[1]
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
        ce_loss = chunked_lm_head_ce(self.ln_f(x), self.lm_head.weight, targets, n_chunks=n_ce_chunks)
        return ce_loss, mean_aux

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        aux_coef: float = 0.01,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        del aux_coef
        seq_len = input_ids.shape[1]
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
# Split-Slot MoE Wrapper (Clean Separate Params for 12 Core vs 4 Packed Slots)
# ---------------------------------------------------------------------------


class SplitSlotSwiGLUMoELayer(nn.Module):
    """Wraps a 16-expert Track8SwiGLUMoELayer with physically separate core (12) and packed (4) params.

    Benefits:
      - `frozen_core_packing`: `core_*` has `requires_grad=False` and is NEVER passed to AdamW
        (guaranteed 0.000000 bit drift, zero weight decay, zero momentum updates on core).
      - `co_adaptive_neurogenesis`: `core_*` keeps exact resumed step-5,000 AdamW state at 0.2x LR,
        while `packed_*` gets a brand-new AdamW group (step=0) with 500-step local high-LR warmup.
      - Exports back cleanly to an identical standard `Track8SwiGLUMoELayer` at original slot indices.
    """

    def __init__(
        self,
        base_moe: Track8SwiGLUMoELayer,
        packed_indices: list[int],
        *,
        freeze_core: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = base_moe.d_model
        self.n_experts_max = base_moe.n_experts_max
        self.top_k = base_moe.top_k
        self.d_ff = base_moe.d_ff
        self.active_count = int(base_moe.active_count)

        packed_set = set(int(i) for i in packed_indices)
        self.packed_indices = sorted(packed_set)
        self.core_indices = [i for i in range(self.active_count) if i not in packed_set]
        if len(self.packed_indices) + len(self.core_indices) != self.active_count:
            raise ValueError("Invalid packed_indices partition.")

        perm = self.core_indices + self.packed_indices
        inv_perm = [0] * self.active_count
        for new_pos, orig_idx in enumerate(perm):
            inv_perm[orig_idx] = new_pos
        dev = base_moe.gate.weight.device
        self.register_buffer("perm", torch.tensor(perm, dtype=torch.long, device=dev), persistent=False)
        self.register_buffer("inv_perm", torch.tensor(inv_perm, dtype=torch.long, device=dev), persistent=False)
        self.register_buffer(
            "eval_mute_mask", torch.zeros(self.n_experts_max, dtype=torch.bool, device=dev), persistent=False
        )

        c_idx = self.core_indices
        p_idx = self.packed_indices
        req_core = not freeze_core

        self.core_gate = nn.Parameter(base_moe.gate.weight.detach()[c_idx].clone(), requires_grad=req_core)
        self.core_router_bias = nn.Parameter(
            base_moe.router_bias.detach()[c_idx].clone(), requires_grad=False
        )
        self.core_w_gate_up = nn.Parameter(base_moe.w_gate_up.detach()[c_idx].clone(), requires_grad=req_core)
        self.core_w_down = nn.Parameter(base_moe.w_down.detach()[c_idx].clone(), requires_grad=req_core)

        self.packed_gate = nn.Parameter(base_moe.gate.weight.detach()[p_idx].clone(), requires_grad=True)
        self.packed_router_bias = nn.Parameter(
            base_moe.router_bias.detach()[p_idx].clone(),
            requires_grad=bool(base_moe.router_bias.detach()[p_idx].abs().max().item() > 0.0),
        )
        self.packed_w_gate_up = nn.Parameter(base_moe.w_gate_up.detach()[p_idx].clone(), requires_grad=True)
        self.packed_w_down = nn.Parameter(base_moe.w_down.detach()[p_idx].clone(), requires_grad=True)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        flat_x = x.reshape(-1, dim)
        e_act = self.active_count
        dt = flat_x.dtype

        gate_cat = torch.cat([self.core_gate.to(dt), self.packed_gate.to(dt)], dim=0)
        bias_cat = torch.cat([self.core_router_bias.to(dt), self.packed_router_bias.to(dt)], dim=0)
        w_gu_cat = torch.cat([self.core_w_gate_up.to(dt), self.packed_w_gate_up.to(dt)], dim=0)
        w_dn_cat = torch.cat([self.core_w_down.to(dt), self.packed_w_down.to(dt)], dim=0)

        logits_perm = F.linear(flat_x, gate_cat) + bias_cat
        if self.eval_mute_mask[:e_act].any():
            mute_perm = self.eval_mute_mask[self.perm]
            logits_perm = logits_perm.masked_fill(mute_perm.unsqueeze(0), float("-inf"))

        probs_perm = F.softmax(logits_perm.float(), dim=-1)
        topk_vals, topk_idx_perm = torch.topk(probs_perm, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(dt)

        one_hot = F.one_hot(topk_idx_perm, num_classes=e_act).float()
        f_i = one_hot.mean(dim=(0, 1)) * e_act
        p_i = probs_perm.mean(dim=0) * e_act
        aux_loss = (f_i * p_i).mean()

        out = _dispatch_swiglu_experts(flat_x, topk_idx_perm, topk_weights, w_gu_cat, w_dn_cat, e_act)
        # Map topk_idx & probs back to canonical original slot IDs 0..e_act-1
        topk_idx_orig = self.perm[topk_idx_perm]
        probs_orig = probs_perm[:, self.inv_perm]
        return out.view(bsz, seq_len, dim), aux_loss, topk_idx_orig, probs_orig

    @torch.no_grad()
    def to_standard_moe(self, cfg: TinyMoEConfig) -> Track8SwiGLUMoELayer:
        dev = self.core_gate.device
        std = Track8SwiGLUMoELayer(cfg, active_count=self.active_count).to(dev)
        std.gate.weight.data[self.core_indices] = self.core_gate.detach().to(std.gate.weight.dtype)
        std.gate.weight.data[self.packed_indices] = self.packed_gate.detach().to(std.gate.weight.dtype)
        std.router_bias.data[self.core_indices] = self.core_router_bias.detach().to(std.router_bias.dtype)
        std.router_bias.data[self.packed_indices] = self.packed_router_bias.detach().to(std.router_bias.dtype)
        std.w_gate_up.data[self.core_indices] = self.core_w_gate_up.detach().to(std.w_gate_up.dtype)
        std.w_gate_up.data[self.packed_indices] = self.packed_w_gate_up.detach().to(std.w_gate_up.dtype)
        std.w_down.data[self.core_indices] = self.core_w_down.detach().to(std.w_down.dtype)
        std.w_down.data[self.packed_indices] = self.packed_w_down.detach().to(std.w_down.dtype)
        return std


def wrap_model_split_slots_(
    model: Track8TinyMoE,
    packed_indices_by_layer: list[list[int]],
    *,
    freeze_core: bool = False,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Replace each block's MoE layer with SplitSlotSwiGLUMoELayer; return (packed_params, core_params)."""
    if freeze_core:
        for p in model.parameters():
            p.requires_grad_(False)

    packed_params: list[nn.Parameter] = []
    for l_idx, blk in enumerate(model.blocks):
        assert isinstance(blk.moe, Track8SwiGLUMoELayer)
        split_moe = SplitSlotSwiGLUMoELayer(
            blk.moe, packed_indices_by_layer[l_idx], freeze_core=freeze_core
        )
        blk.moe = split_moe
        packed_params.extend([split_moe.packed_gate, split_moe.packed_w_gate_up, split_moe.packed_w_down])
        if split_moe.packed_router_bias.requires_grad:
            packed_params.append(split_moe.packed_router_bias)

    packed_ids = {id(p) for p in packed_params}
    core_params = [p for p in model.parameters() if p.requires_grad and id(p) not in packed_ids]
    return packed_params, core_params


@torch.no_grad()
def unwrap_model_split_slots_(model: Track8TinyMoE) -> None:
    """Convert all SplitSlotSwiGLUMoELayer blocks back to standard Track8SwiGLUMoELayer."""
    for blk in model.blocks:
        if isinstance(blk.moe, SplitSlotSwiGLUMoELayer):
            blk.moe = blk.moe.to_standard_moe(model.config)


# ---------------------------------------------------------------------------
# Pure-PyTorch LoRA for Track8TinyMoE (Attention q/k/v/o r=32 + 16 Experts r=8 + Router)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA wrapper around nn.Linear with exact merge_into_base_()."""

    def __init__(self, base: nn.Linear, *, r: int = 32, alpha: float = 64.0, seed: int = 0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=torch.float32))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.empty((self.r, base.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
        self.lora_A.data.copy_(a_init.to(device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        dt = x.dtype
        delta = F.linear(F.linear(x, self.lora_A.to(dt)), self.lora_B.to(dt)) * self.scaling
        return base_out + delta

    @torch.no_grad()
    def merge_into_base_(self) -> nn.Linear:
        delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base.weight.data.copy_((self.base.weight.data.float() + delta_w).to(self.base.weight.dtype))
        return self.base


class LoRASwiGLUMoELayer(nn.Module):
    """Pure-PyTorch per-expert LoRA (all 16 experts, rank r=8) + unfrozen router on Track8SwiGLUMoELayer."""

    def __init__(
        self,
        base: Track8SwiGLUMoELayer,
        *,
        r: int = 8,
        alpha: float = 16.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.w_gate_up.requires_grad_(False)
        self.base.w_down.requires_grad_(False)
        self.base.router_bias.requires_grad_(False)
        self.base.gate.weight.requires_grad_(True)

        self.d_model = base.d_model
        self.n_experts_max = base.n_experts_max
        self.top_k = base.top_k
        self.d_ff = base.d_ff
        self.active_count = int(base.active_count)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.register_buffer("eval_mute_mask", base.eval_mute_mask.clone(), persistent=False)

        dev = base.w_gate_up.device
        e_max = self.n_experts_max
        # Shapes match right-multiply convention: x @ A @ B where w_gate_up is (E, D, 2*d_ff), w_down is (E, d_ff, D)
        self.gu_lora_A = nn.Parameter(torch.empty((e_max, self.d_model, self.r), device=dev, dtype=torch.float32))
        self.gu_lora_B = nn.Parameter(torch.zeros((e_max, self.r, 2 * self.d_ff), device=dev, dtype=torch.float32))
        self.dn_lora_A = nn.Parameter(torch.empty((e_max, self.d_ff, self.r), device=dev, dtype=torch.float32))
        self.dn_lora_B = nn.Parameter(torch.zeros((e_max, self.r, self.d_model), device=dev, dtype=torch.float32))

        gen = torch.Generator(device="cpu").manual_seed(seed)
        gu_init = torch.empty((e_max, self.d_model, self.r), dtype=torch.float32)
        dn_init = torch.empty((e_max, self.d_ff, self.r), dtype=torch.float32)
        for e in range(e_max):
            # Transpose Kaiming init to match (in_dim, r) right-multiply orientation
            a_gu = torch.empty((self.r, self.d_model), dtype=torch.float32)
            nn.init.kaiming_uniform_(a_gu, a=math.sqrt(5), generator=gen)
            gu_init[e] = a_gu.T
            a_dn = torch.empty((self.r, self.d_ff), dtype=torch.float32)
            nn.init.kaiming_uniform_(a_dn, a=math.sqrt(5), generator=gen)
            dn_init[e] = a_dn.T
        self.gu_lora_A.data.copy_(gu_init.to(device=dev))
        self.dn_lora_A.data.copy_(dn_init.to(device=dev))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        flat_x = x.reshape(-1, dim)
        n_tok = flat_x.shape[0]
        e_act = self.active_count
        dt = flat_x.dtype

        logits = self.base.gate(flat_x)[:, :e_act] + self.base.router_bias[:e_act].to(dtype=dt)
        if self.eval_mute_mask[:e_act].any():
            logits = logits.masked_fill(self.eval_mute_mask[:e_act].unsqueeze(0), float("-inf"))

        probs = F.softmax(logits.float(), dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(dt)

        one_hot = F.one_hot(topk_idx, num_classes=e_act).float()
        f_i = one_hot.mean(dim=(0, 1)) * e_act
        p_i = probs.mean(dim=0) * e_act
        aux_loss = (f_i * p_i).mean()

        in_bf16_autocast = (
            flat_x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        use_gmm = (
            flat_x.is_cuda
            and (dt == torch.bfloat16 or in_bf16_autocast)
            and hasattr(F, "grouped_mm")
            and self.r % 8 == 0
        )
        if use_gmm:
            gmm_dt = torch.bfloat16
            flat_e = topk_idx.reshape(-1)
            flat_w = topk_weights.reshape(-1)
            order = torch.argsort(flat_e, stable=False)
            sorted_e = flat_e[order]
            sorted_tok = torch.div(order, self.top_k, rounding_mode="floor")
            sorted_w = flat_w[order]
            sorted_x = flat_x.index_select(0, sorted_tok).to(gmm_dt)
            counts = torch.bincount(sorted_e, minlength=e_act)
            offs = counts.cumsum(dim=0).to(torch.int32)

            h_gu = F.grouped_mm(sorted_x, self.base.w_gate_up[:e_act].to(gmm_dt), offs=offs) + (
                F.grouped_mm(
                    F.grouped_mm(sorted_x, self.gu_lora_A[:e_act].to(gmm_dt), offs=offs),
                    self.gu_lora_B[:e_act].to(gmm_dt),
                    offs=offs,
                )
                * self.scaling
            )
            h_gate, h_up = h_gu.chunk(2, dim=-1)
            h_mid = F.silu(h_gate) * h_up
            y_sorted = F.grouped_mm(h_mid, self.base.w_down[:e_act].to(gmm_dt), offs=offs) + (
                F.grouped_mm(
                    F.grouped_mm(h_mid, self.dn_lora_A[:e_act].to(gmm_dt), offs=offs),
                    self.dn_lora_B[:e_act].to(gmm_dt),
                    offs=offs,
                )
                * self.scaling
            )
            out = torch.zeros((n_tok, dim), device=flat_x.device, dtype=y_sorted.dtype)
            out.index_add_(0, sorted_tok, y_sorted * sorted_w.unsqueeze(-1).to(y_sorted.dtype))
            return out.to(dt).view(bsz, seq_len, dim), aux_loss, topk_idx, probs

        out = torch.zeros_like(flat_x)
        w_gu = self.base.w_gate_up.to(dt)
        w_dn = self.base.w_down.to(dt)
        gu_a = self.gu_lora_A.to(dt)
        gu_b = self.gu_lora_B.to(dt)
        dn_a = self.dn_lora_A.to(dt)
        dn_b = self.dn_lora_B.to(dt)
        for e in range(e_act):
            slot_mask = topk_idx == e
            if not slot_mask.any():
                continue
            tok_idx, slot_idx = torch.where(slot_mask)
            x_e = flat_x.index_select(0, tok_idx)
            h_gu = (x_e @ w_gu[e]) + ((x_e @ gu_a[e]) @ gu_b[e]) * self.scaling
            h_gate, h_up = h_gu.chunk(2, dim=-1)
            h_mid = F.silu(h_gate) * h_up
            y_e = (h_mid @ w_dn[e]) + ((h_mid @ dn_a[e]) @ dn_b[e]) * self.scaling
            w_e = topk_weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, (y_e * w_e).to(out.dtype))
        return out.view(bsz, seq_len, dim), aux_loss, topk_idx, probs

    @torch.no_grad()
    def merge_into_base_(self) -> Track8SwiGLUMoELayer:
        for e in range(self.n_experts_max):
            d_gu = (self.gu_lora_A[e].float() @ self.gu_lora_B[e].float()) * self.scaling
            self.base.w_gate_up.data[e].copy_(
                (self.base.w_gate_up.data[e].float() + d_gu).to(self.base.w_gate_up.dtype)
            )
            d_dn = (self.dn_lora_A[e].float() @ self.dn_lora_B[e].float()) * self.scaling
            self.base.w_down.data[e].copy_(
                (self.base.w_down.data[e].float() + d_dn).to(self.base.w_down.dtype)
            )
        return self.base


def attach_tinymoe_lora_(
    model: Track8TinyMoE,
    *,
    attn_r: int = 32,
    attn_alpha: float = 64.0,
    expert_r: int = 8,
    expert_alpha: float = 16.0,
    seed: int = 20261211,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Freeze base weights and attach pure-PyTorch LoRA (attn q/k/v/o r=32 + 16 experts r=8 + router)."""
    for p in model.parameters():
        p.requires_grad_(False)

    lora_params: list[nn.Parameter] = []
    router_params: list[nn.Parameter] = []
    for l_idx, blk in enumerate(model.blocks):
        for p_idx, proj_name in enumerate(("q_proj", "k_proj", "v_proj", "o_proj")):
            orig = getattr(blk.attn, proj_name)
            wrapped = LoRALinear(orig, r=attn_r, alpha=attn_alpha, seed=seed + l_idx * 100 + p_idx)
            setattr(blk.attn, proj_name, wrapped)
            lora_params.extend([wrapped.lora_A, wrapped.lora_B])

        assert isinstance(blk.moe, Track8SwiGLUMoELayer)
        moe_wrap = LoRASwiGLUMoELayer(blk.moe, r=expert_r, alpha=expert_alpha, seed=seed + l_idx * 100 + 50)
        blk.moe = moe_wrap
        lora_params.extend([moe_wrap.gu_lora_A, moe_wrap.gu_lora_B, moe_wrap.dn_lora_A, moe_wrap.dn_lora_B])
        router_params.append(moe_wrap.base.gate.weight)

    return lora_params, router_params


@torch.no_grad()
def merge_and_unwrap_tinymoe_lora_(model: Track8TinyMoE) -> None:
    """Merge all LoRA adapters back into standard Track8TinyMoE weights."""
    for blk in model.blocks:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(blk.attn, proj_name)
            if isinstance(mod, LoRALinear):
                setattr(blk.attn, proj_name, mod.merge_into_base_())
        if isinstance(blk.moe, LoRASwiGLUMoELayer):
            blk.moe = blk.moe.merge_into_base_()


# ---------------------------------------------------------------------------
# Step-5,000 Surgery Primitives: Blank-Slate Rebirth & Fixed Centroid+1sigma Mitosis
# ---------------------------------------------------------------------------


@torch.no_grad()
def rebirth_cold_slots_(
    model: Track8TinyMoE,
    cold_indices_by_layer: list[list[int]],
    cal_input_ids: torch.Tensor,
    *,
    seed: int = 20261211,
    router_eps_scale: float = 1e-4,
) -> dict[str, Any]:
    """Evict the 4 cold slots/layer and rebirth with fresh orthogonal W_gate_up + W_down = 0.

    Initializes each rebirthed slot's router row to the mean of the 12 core router rows (+ tiny
    symmetry-breaking noise), so it sits immediately below the 12-core top-2 threshold on English
    (exact `dCE_rebirth == 0.0` vs the 12-core evicted base) while keeping healthy softmax mass
    so all 32 slots wake up smoothly during the 500-step high-LR warmup with zero dead experts.
    """
    device = next(model.parameters()).device
    was_train = model.training
    model.eval()
    model.clear_eval_mute_masks()

    x_cal = cal_input_ids[:, :-1]
    y_cal = cal_input_ids[:, 1:]

    def _batched_fp32_ce() -> float:
        tot_l = 0.0
        tot_t = 0
        for i in range(0, x_cal.shape[0], 8):
            xb = x_cal[i : i + 8].to(device=device)
            yb = y_cal[i : i + 8].to(device=device)
            ce_b, _ = model.forward_loss_only(xb, yb, n_ce_chunks=8)
            n = int(yb.numel())
            tot_l += float(ce_b.item()) * n
            tot_t += n
        return tot_l / max(1, tot_t)

    ce_intact = _batched_fp32_ce()

    # Measure 12-core evicted base CE and capture pre-MoE normalized hidden states under 12-core routing
    for l_idx, blk in enumerate(model.blocks):
        for c in cold_indices_by_layer[l_idx]:
            blk.moe.eval_mute_mask[int(c)] = True
    ce_evicted_12e = _batched_fp32_ce()

    h_bufs: list[list[torch.Tensor]] = [[] for _ in range(len(model.blocks))]
    for i in range(0, x_cal.shape[0], 16):
        xb = x_cal[i : i + 16].to(device=device)
        x = model.wte(xb)
        rope = (
            model.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
            model.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
        )
        for l_idx, blk in enumerate(model.blocks):
            x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
            h_in = blk.ln2(x)
            h_bufs[l_idx].append(h_in.reshape(-1, h_in.shape[-1]).detach().float().cpu())
            moe_out, _, _, _ = blk.moe(h_in)
            x = x + moe_out
    h_by_layer = [torch.cat(b, dim=0) for b in h_bufs]
    model.clear_eval_mute_masks()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    max_bias_corr = 0.0
    for l_idx, blk in enumerate(model.blocks):
        moe = blk.moe
        assert isinstance(moe, Track8SwiGLUMoELayer)
        e_act = moe.active_count
        cold = sorted(int(c) for c in cold_indices_by_layer[l_idx])
        core = [e for e in range(e_act) if e not in set(cold)]

        g_core = moe.gate.weight.data[core].float()
        g_mean = g_core.mean(dim=0)
        g_std = float(g_core.std().clamp_min(1e-6).item())
        core_gu_norm = float(moe.w_gate_up.data[core].float().norm(dim=(1, 2)).mean().clamp_min(1e-6).item())

        H_l = h_by_layer[l_idx].to(device=device)
        core_logits = H_l @ g_core.T + moe.router_bias.data[core].float().unsqueeze(0)
        top2_2nd = core_logits.topk(2, dim=-1).values[:, 1]

        for c in cold:
            q = torch.empty((moe.d_model, 2 * moe.d_ff), dtype=torch.float32)
            nn.init.orthogonal_(q, generator=gen)
            q = q * (core_gu_norm / max(float(q.norm().item()), 1e-8))
            moe.w_gate_up.data[c].copy_(q.to(device=device, dtype=moe.w_gate_up.dtype))
            moe.w_down.data[c].zero_()

            eps = torch.randn(moe.d_model, generator=gen, dtype=torch.float32).to(device) * (router_eps_scale * g_std)
            g_c = g_mean + eps
            moe.gate.weight.data[c].copy_(g_c.to(dtype=moe.gate.weight.dtype))
            moe.router_bias.data[c].zero_()

            # Safety guard: on trained models g_mean^T h < top2_2nd for 100% of tokens (0.0 bias);
            # on pathological random test weights, add exact negative margin so dCE_rebirth == 0.0 strictly.
            margin = float((H_l @ g_c - top2_2nd).max().item())
            if margin >= 0.0:
                corr = -(margin + 1e-3)
                moe.router_bias.data[c] = corr
                max_bias_corr = max(max_bias_corr, abs(corr))
        del H_l, core_logits, top2_2nd

    del h_by_layer, h_bufs
    ce_rebirthed_16e = _batched_fp32_ce()
    if was_train:
        model.train()

    return {
        "ce_intact_16e": round(ce_intact, 6),
        "ce_evicted_12e": round(ce_evicted_12e, 6),
        "ce_rebirthed_16e": round(ce_rebirthed_16e, 6),
        "dCE_evict_nats": round(ce_evicted_12e - ce_intact, 6),
        "dCE_rebirth_nats": round(ce_rebirthed_16e - ce_evicted_12e, 6),
        "max_router_bias_correction": round(max_bias_corr, 6),
    }


@torch.no_grad()
def apply_late_mitosis_fixed_(
    model: Track8TinyMoE,
    optimizer: torch.optim.Optimizer | None,
    cold_indices_by_layer: list[list[int]],
    hot_indices_by_layer: list[list[int]],
    cal_input_ids: torch.Tensor,
    *,
    target_beta_sigma: float = 0.75,
    noise_scale: float = 0.01,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Cull 4 cold slots and split 4 overloaded experts with fixed centroid + 1-sigma router bias:

      z_{p+}(h) = w_p^T h + beta * u^T (h - mu_p) - beta * sigma_u
                = (w_p + beta * u)^T h + (-beta * u^T mu_p - beta * sigma_u)
      z_{p-}(h) = w_p^T h - beta * u^T (h - mu_p) - beta * sigma_u
                = (w_p - beta * u)^T h + (+beta * u^T mu_p - beta * sigma_u)

    where beta = target_beta_sigma / sigma_u (default target_beta_sigma = 0.75), suppressing
    top-2 twin-capture ~8x while keeping exact parent logit at +/- 1*sigma along PC1.
    """
    device = next(model.parameters()).device
    was_train = model.training
    model.eval()
    model.clear_eval_mute_masks()

    x_cal = cal_input_ids[:, :-1]
    y_cal = cal_input_ids[:, 1:]

    def _batched_ce() -> float:
        tot_l = 0.0
        tot_t = 0
        for i in range(0, x_cal.shape[0], 8):
            xb = x_cal[i : i + 8].to(device=device)
            yb = y_cal[i : i + 8].to(device=device)
            ce_b, _ = model.forward_loss_only(xb, yb, n_ce_chunks=8)
            n = int(yb.numel())
            tot_l += float(ce_b.item()) * n
            tot_t += n
        return tot_l / max(1, tot_t)

    ce_before = _batched_ce()

    h_bufs: list[list[torch.Tensor]] = [[] for _ in range(len(model.blocks))]
    idx_bufs: list[list[torch.Tensor]] = [[] for _ in range(len(model.blocks))]
    for i in range(0, x_cal.shape[0], 16):
        xb = x_cal[i : i + 16].to(device=device)
        x = model.wte(xb)
        rope = (
            model.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
            model.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
        )
        for l_idx, blk in enumerate(model.blocks):
            x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
            h_in = blk.ln2(x)
            moe_out, _, topk_idx, _ = blk.moe(h_in)
            h_bufs[l_idx].append(h_in.reshape(-1, h_in.shape[-1]).detach().float().cpu())
            idx_bufs[l_idx].append(topk_idx.detach().cpu())
            x = x + moe_out
    h_by_layer = [torch.cat(b, dim=0) for b in h_bufs]
    idx_by_layer = [torch.cat(b, dim=0) for b in idx_bufs]

    rng = torch.Generator(device="cpu").manual_seed(seed)
    betas: list[float] = []
    sigmas: list[float] = []
    co_select_rates: list[float] = []

    for l_idx, blk in enumerate(model.blocks):
        moe = blk.moe
        assert isinstance(moe, Track8SwiGLUMoELayer)
        moe.router_bias.requires_grad_(True)
        H_l = h_by_layer[l_idx].to(device=device)
        idx_l = idx_by_layer[l_idx].to(device=device)

        hot = [int(i) for i in hot_indices_by_layer[l_idx]]
        cold = [int(i) for i in cold_indices_by_layer[l_idx]]
        if set(hot) & set(cold):
            raise ValueError(f"Layer {l_idx}: hot {hot} and cold {cold} must be disjoint.")

        g_w = moe.gate.weight.data
        r_b = moe.router_bias.data
        gu_w = moe.w_gate_up.data
        dn_w = moe.w_down.data

        for p, c in zip(hot, cold):
            # Clone FFN weights p -> c with tiny symmetry-breaking noise on gate_up
            gu_p = gu_w[p].float()
            eps_gu = torch.randn(gu_p.shape, generator=rng, dtype=torch.float32).to(device)
            gu_w[c].copy_((gu_p + noise_scale * float(gu_p.std().item()) * eps_gu).to(gu_w.dtype))
            dn_w[c].copy_(dn_w[p])

            mask_p = (idx_l == p).any(dim=-1)
            Hp = H_l[mask_p] if int(mask_p.sum().item()) >= 4 else H_l
            mu_p = Hp.mean(dim=0)
            u = _top_pc1(Hp, rng).to(device)
            proj = (Hp - mu_p) @ u
            sigma_u = float(proj.std(unbiased=False).clamp_min(1e-4).item())
            beta = float(target_beta_sigma) / sigma_u
            u_dot_mu = float((u @ mu_p).item())

            w_p = g_w[p].float().clone()
            b_p_orig = float(r_b[p].item())
            g_w[p].copy_((w_p + beta * u).to(g_w.dtype))
            g_w[c].copy_((w_p - beta * u).to(g_w.dtype))
            r_b[p] = b_p_orig - beta * u_dot_mu - beta * sigma_u
            r_b[c] = b_p_orig + beta * u_dot_mu - beta * sigma_u

            betas.append(beta)
            sigmas.append(sigma_u)

        # Measure immediate post-split twin co-selection rate on calibration batch
        logits_new = H_l @ g_w[: moe.active_count].float().T + r_b[: moe.active_count].float().unsqueeze(0)
        top2_new = logits_new.topk(moe.top_k, dim=-1).indices
        for p, c in zip(hot, cold):
            has_p = (top2_new == p).any(dim=-1)
            has_c = (top2_new == c).any(dim=-1)
            either = float((has_p | has_c).sum().item())
            both = float((has_p & has_c).sum().item())
            co_select_rates.append(both / max(either, 1.0))

        del H_l, idx_l, logits_new, top2_new

        # Reset AdamW momentum/variance for newly cloned daughter slots c
        if optimizer is not None:
            for param in (moe.gate.weight, moe.w_gate_up, moe.w_down):
                st = optimizer.state.get(param)
                if not st:
                    continue
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in st and isinstance(st[key], torch.Tensor):
                        for c in cold:
                            st[key][c].zero_()

    del h_by_layer, idx_by_layer, h_bufs, idx_bufs
    ce_after = _batched_ce()
    if was_train:
        model.train()

    return {
        "target_beta_sigma": float(target_beta_sigma),
        "mean_beta": round(float(np.mean(betas)), 5),
        "mean_sigma_u": round(float(np.mean(sigmas)), 5),
        "post_split_twin_co_select_rate": round(float(np.mean(co_select_rates)), 5),
        "ce_before": round(ce_before, 6),
        "ce_after": round(ce_after, 6),
        "dCE_nats": round(ce_after - ce_before, 6),
    }


# ---------------------------------------------------------------------------
# Spanish Dataset Cache (Disjoint Train/Val, Resumable, GPT-2 Tokenizer)
# ---------------------------------------------------------------------------


def prepare_spanish_tokens(
    spanish_cache_dir: Path,
    *,
    train_tokens: int = 42_000_000,
    val_tokens: int = 2_000_000,
    seq_len: int = 256,
    val_probe_seqs: int = 128,
) -> dict[str, Any]:
    """Stream & GPT-2 tokenize clean Spanish Wikipedia (`wikimedia/wikipedia`, `20231101.es`)."""
    cache_root = enforce_hf_home()
    spanish_cache_dir.mkdir(parents=True, exist_ok=True)
    train_bin = spanish_cache_dir / "spanish_train_tokens.bin"
    val_bin = spanish_cache_dir / "spanish_val_tokens.bin"
    probe_path = spanish_cache_dir / "spanish_val_probe.pt"
    meta_path = spanish_cache_dir / "spanish_meta.json"

    if train_bin.exists() and val_bin.exists() and probe_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("train_tokens", 0)) >= train_tokens and int(meta.get("val_tokens", 0)) >= val_tokens:
            print(
                f"[spanish-data] Reusing cached Spanish dataset: {meta['source']} "
                f"({meta['train_tokens']:,} train + {meta['val_tokens']:,} val tokens)",
                flush=True,
            )
            return meta

    from datasets import load_dataset

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(cache_root / "hub"))
    eos_id = int(tokenizer.eos_token_id)

    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.es",
        split="train",
        streaming=True,
        cache_dir=str(cache_root / "datasets"),
    )

    val_chunks: list[np.ndarray] = []
    train_chunks: list[np.ndarray] = []
    val_collected = 0
    train_collected = 0
    in_train = False
    batch_texts: list[str] = []
    n_docs_val = 0
    n_docs_train = 0

    print(
        f"[spanish-data] Streaming & GPT-2 tokenizing Spanish Wikipedia (20231101.es): "
        f"{val_tokens:,} val + {train_tokens:,} train tokens -> {spanish_cache_dir}...",
        flush=True,
    )

    def _flush_batch(texts: list[str]) -> None:
        nonlocal val_collected, train_collected, in_train, n_docs_val, n_docs_train
        enc = tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        for ids in enc:
            if not ids:
                continue
            arr = np.asarray(ids + [eos_id], dtype=np.uint16)
            if not in_train:
                val_chunks.append(arr)
                val_collected += arr.size
                n_docs_val += 1
                if val_collected >= val_tokens:
                    in_train = True  # Strictly document-disjoint boundary!
            else:
                train_chunks.append(arr)
                train_collected += arr.size
                n_docs_train += 1
                if train_collected >= train_tokens:
                    return

    last_report = 0
    for row in ds:
        text = (row.get("text") or "").strip()
        if len(text) < 200:
            continue
        batch_texts.append(text)
        if len(batch_texts) >= 256:
            _flush_batch(batch_texts)
            batch_texts.clear()
            total_now = val_collected + train_collected
            if total_now - last_report >= 5_000_000:
                last_report = total_now
                print(
                    f"[spanish-data]   collected val={val_collected:,}/{val_tokens:,} "
                    f"train={train_collected:,}/{train_tokens:,} "
                    f"({n_docs_val + n_docs_train:,} articles, {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
            if train_collected >= train_tokens:
                break

    if batch_texts and train_collected < train_tokens:
        _flush_batch(batch_texts)
        batch_texts.clear()

    if val_collected < val_tokens or train_collected < train_tokens:
        raise RuntimeError(
            f"Insufficient Spanish tokens collected: val={val_collected:,}, train={train_collected:,}."
        )

    val_arr = np.concatenate(val_chunks)[:val_tokens]
    train_arr = np.concatenate(train_chunks)[:train_tokens]
    val_arr.tofile(val_bin)
    train_arr.tofile(train_bin)

    stride = seq_len + 1
    probe_slice = val_arr[: val_probe_seqs * stride].astype(np.int64).reshape(val_probe_seqs, stride)
    torch.save(
        {
            "input_ids": torch.from_numpy(probe_slice[:, :-1].copy()),
            "targets": torch.from_numpy(probe_slice[:, 1:].copy()),
        },
        probe_path,
    )

    meta = {
        "source": "wikimedia/wikipedia:20231101.es",
        "tokenizer": "gpt2",
        "vocab_size": int(tokenizer.vocab_size),
        "train_tokens": int(train_arr.size),
        "val_tokens": int(val_arr.size),
        "num_docs_val": int(n_docs_val),
        "num_docs_train": int(n_docs_train),
        "document_disjoint_split": True,
        "probe_shape": [int(val_probe_seqs), int(seq_len)],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[spanish-data] Cached {val_arr.size:,} val ({n_docs_val:,} docs) + "
        f"{train_arr.size:,} train ({n_docs_train:,} docs) in {meta['elapsed_sec']}s -> {spanish_cache_dir}",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# Evaluation, Routing Telemetry, and Divergence Metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_val_ppl(
    model: Track8TinyMoE,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[float, float]:
    was_train = model.training
    model.eval()
    total_loss = 0.0
    total_tok = 0
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    for i in range(0, val_x.shape[0], batch_size):
        xb = val_x[i : i + batch_size].to(device=device)
        yb = val_y[i : i + batch_size].to(device=device)
        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
            ce, _ = model.forward_loss_only(xb, yb, n_ce_chunks=2)
        n = int(yb.numel())
        total_loss += float(ce.item()) * n
        total_tok += n
    if was_train:
        model.train()
    mean_loss = total_loss / max(1, total_tok)
    return mean_loss, math.exp(min(mean_loss, 20.0))


@torch.no_grad()
def collect_routing_rates(
    model: Track8TinyMoE,
    input_ids: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    """Return (n_layer, E_act) selection frequency per expert (sum across E_act == top_k)."""
    was_train = model.training
    model.eval()
    n_layer = len(model.blocks)
    e_act = model.blocks[0].moe.active_count
    counts = np.zeros((n_layer, e_act), dtype=np.float64)
    total_tok = 0
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    for i in range(0, input_ids.shape[0], batch_size):
        xb = input_ids[i : i + batch_size].to(device=device)
        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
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
    if was_train:
        model.train()
    return counts / max(1, total_tok)


@torch.no_grad()
def measure_pair_divergence_and_co_select(
    model: Track8TinyMoE,
    hot_indices_by_layer: list[list[int]],
    cold_indices_by_layer: list[list[int]],
    input_ids: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, float]:
    """Measure parent-daughter weight/router cosine distance & top-2 twin co-selection rate."""
    was_train = model.training
    model.eval()
    dn_dists: list[float] = []
    gu_dists: list[float] = []
    rt_dists: list[float] = []
    for l_idx, blk in enumerate(model.blocks):
        moe = blk.moe
        assert isinstance(moe, Track8SwiGLUMoELayer)
        dn = moe.w_down.detach().float().reshape(moe.n_experts_max, -1)
        gu = moe.w_gate_up.detach().float().reshape(moe.n_experts_max, -1)
        rt = moe.gate.weight.detach().float()
        for p, c in zip(hot_indices_by_layer[l_idx], cold_indices_by_layer[l_idx]):
            dn_dists.append(1.0 - float(F.cosine_similarity(dn[p : p + 1], dn[c : c + 1]).item()))
            gu_dists.append(1.0 - float(F.cosine_similarity(gu[p : p + 1], gu[c : c + 1]).item()))
            rt_dists.append(1.0 - float(F.cosine_similarity(rt[p : p + 1], rt[c : c + 1]).item()))

    both_cnt = np.zeros((len(model.blocks), len(hot_indices_by_layer[0])), dtype=np.float64)
    either_cnt = np.zeros_like(both_cnt)
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    for i in range(0, input_ids.shape[0], batch_size):
        xb = input_ids[i : i + batch_size].to(device=device)
        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
            x = model.wte(xb)
            rope = (
                model.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
                model.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
            )
            for l_idx, blk in enumerate(model.blocks):
                x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
                moe_out, _, topk_idx, _ = blk.moe(blk.ln2(x))
                for k_i, (p, c) in enumerate(zip(hot_indices_by_layer[l_idx], cold_indices_by_layer[l_idx])):
                    has_p = (topk_idx == p).any(dim=-1)
                    has_c = (topk_idx == c).any(dim=-1)
                    both_cnt[l_idx, k_i] += float((has_p & has_c).sum().item())
                    either_cnt[l_idx, k_i] += float((has_p | has_c).sum().item())
                x = x + moe_out
    if was_train:
        model.train()

    co_rates = both_cnt / np.maximum(either_cnt, 1.0)
    return {
        "mean_down_cos_dist": round(float(np.mean(dn_dists)), 4),
        "mean_gate_up_cos_dist": round(float(np.mean(gu_dists)), 4),
        "mean_router_cos_dist": round(float(np.mean(rt_dists)), 4),
        "mean_twin_co_select_rate": round(float(np.mean(co_rates)), 4),
    }


def evaluate_full_suite(
    model: Track8TinyMoE,
    *,
    target_domain: str | None,
    cold_indices_by_layer: list[list[int]],
    eval_bundle: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run standardized held-out evaluations + routing selectivity + dead expert telemetry."""
    en_ce, en_ppl = evaluate_val_ppl(model, eval_bundle["en_x"], eval_bundle["en_y"], device)
    wt_ce, wt_ppl = evaluate_val_ppl(model, eval_bundle["wt_x"], eval_bundle["wt_y"], device)
    es_ce, es_ppl = evaluate_val_ppl(model, eval_bundle["es_x"], eval_bundle["es_y"], device)
    py_ce, py_ppl = evaluate_val_ppl(model, eval_bundle["py_x"], eval_bundle["py_y"], device)
    ind_eval = evaluate_moe_induction(model, eval_bundle["ind_batch"], device)

    en_rates = collect_routing_rates(model, eval_bundle["en_x"], device)  # (L, 16)
    es_rates = collect_routing_rates(model, eval_bundle["es_x"], device)
    py_rates = collect_routing_rates(model, eval_bundle["py_x"], device)

    if target_domain == "spanish":
        tgt_rates = es_rates
        tgt_ce, tgt_ppl = es_ce, es_ppl
        comb_rates = 0.5 * en_rates + 0.5 * es_rates
    elif target_domain == "python":
        tgt_rates = py_rates
        tgt_ce, tgt_ppl = py_ce, py_ppl
        comb_rates = 0.5 * en_rates + 0.5 * py_rates
    else:
        tgt_rates = en_rates
        tgt_ce, tgt_ppl = en_ce, en_ppl
        comb_rates = en_rates

    n_layer, e_act = comb_rates.shape
    top_k = float(model.config.top_k)

    # Traffic share of the 4 packed/evicted slots on Target vs English (fraction of total top-2 routing)
    packed_share_en_per_layer = [
        round(float(en_rates[l, cold_indices_by_layer[l]].sum() / top_k), 4) for l in range(n_layer)
    ]
    packed_share_tgt_per_layer = [
        round(float(tgt_rates[l, cold_indices_by_layer[l]].sum() / top_k), 4) for l in range(n_layer)
    ]
    p_packed_en = float(np.mean(packed_share_en_per_layer))
    p_packed_tgt = float(np.mean(packed_share_tgt_per_layer))

    dead_all = int(np.sum(comb_rates < 0.01))
    dead_packed = sum(
        int(comb_rates[l, c] < 0.01) for l in range(n_layer) for c in cold_indices_by_layer[l]
    )
    probs_norm = comb_rates / np.maximum(comb_rates.sum(axis=-1, keepdims=True), 1e-12)
    norm_entropy = float(np.mean(-np.sum(probs_norm * np.log(np.maximum(probs_norm, 1e-12)), axis=-1) / math.log(e_act)))

    out: dict[str, Any] = {
        "val": {
            "english_fineweb_loss": round(en_ce, 5),
            "english_fineweb_ppl": round(en_ppl, 3),
            "wikitext2_loss": round(wt_ce, 5),
            "wikitext2_ppl": round(wt_ppl, 3),
            "spanish_loss": round(es_ce, 5),
            "spanish_ppl": round(es_ppl, 3),
            "python_loss": round(py_ce, 5),
            "python_ppl": round(py_ppl, 3),
            "target_domain": target_domain or "english",
            "target_loss": round(tgt_ce, 5),
            "target_ppl": round(tgt_ppl, 3),
            "induction": ind_eval,
        },
        "routing": {
            "p_packed_given_target": round(p_packed_tgt, 4),
            "p_packed_given_english": round(p_packed_en, 4),
            "packed_selectivity_diff": round(p_packed_tgt - p_packed_en, 4),
            "packed_selectivity_ratio": round(p_packed_tgt / max(p_packed_en, 1e-5), 3),
            "packed_share_target_by_layer": packed_share_tgt_per_layer,
            "packed_share_english_by_layer": packed_share_en_per_layer,
            "domain_selectivity_l1": round(float(np.mean(np.abs(tgt_rates - en_rates))), 5),
            "mean_norm_entropy": round(norm_entropy, 4),
            "dead_experts_all": dead_all,
            "total_experts": int(comb_rates.size),
            "dead_experts_packed": dead_packed,
            "total_packed_experts": sum(len(x) for x in cold_indices_by_layer),
            "min_load": round(float(np.min(comb_rates)), 4),
            "max_load": round(float(np.max(comb_rates)), 4),
        },
    }
    return out


# ---------------------------------------------------------------------------
# Phase 1: Shared 100% English Pretrained Base (seed=501, 0 -> 5,000)
# ---------------------------------------------------------------------------


def build_base_adamw(model: Track8TinyMoE, *, lr: float, wd: float) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=next(model.parameters()).is_cuda,
    )


def run_phase1_english_base(
    *,
    seed: int,
    base_dir: Path,
    cfg: TinyMoEConfig,
    prose_tokens: np.ndarray,
    eval_bundle: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Train shared 100% English Prose base (0 -> 5,000 steps) using early_uniform_upcycle (4->8->16)."""
    base_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = base_dir / f"base_step_{args.phase1_steps:06d}.pt"
    result_path = base_dir / "phase1_result.json"

    if args.resume and ckpt_path.exists() and result_path.exists():
        print(f"[Resume | Phase 1] Reusing English base {ckpt_path}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    prose_seed = seed * 1000 + 17
    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=prose_seed)
    # Fixed calibration batch drawn from start of English stream (disjoint from FineWeb val_probe)
    cal_en_np = prose_stream.fetch_sequences(0, 128)
    cal_en = torch.from_numpy(cal_en_np.copy())

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()

    torch.manual_seed(seed)
    model = Track8TinyMoE(cfg, active_count=4).to(device=device, dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats(device)

    opt = build_base_adamw(model, lr=args.adamw_lr, wd=args.adamw_wd)

    split_steps = (500, 1500)
    warmup_steps = max(1, int(round(args.total_schedule_steps * 0.05)))  # 500 steps on 10k cosine
    micro_batch = args.micro_batch
    grad_accum = args.grad_accum
    eff_batch = micro_batch * grad_accum
    assert eff_batch == args.batch_size
    tokens_per_step = eff_batch * cfg.seq_len
    log_steps = {500, 1500, 2500, 3750, args.phase1_steps}

    print(
        f"\n=== [Track 8 Phase 1 | seed={seed} | 100% English Base (early_uniform_upcycle 4->8->16)] "
        f"steps=0->{args.phase1_steps} mb={micro_batch}x{grad_accum} ===",
        flush=True,
    )

    p_cur = 0
    split_events: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()

    for step in range(1, args.phase1_steps + 1):
        if step in split_steps:
            ev = split_experts_doubling_(
                model,
                opt,
                cal_en[:16],
                use_pca_steering=False,
                steer_alpha=0.0,
                noise_scale=0.01,
                seed=seed * 1000 + step,
            )
            ev["step"] = step
            split_events.append(ev)
            print(
                f"  [Phase 1 SPLIT @ step {step}] {ev['old_k']}->{ev['new_k']} "
                f"ce={ev['ce_before']:.4f}->{ev['ce_after']:.4f} (dCE={ev['dCE_nats']:+.4f} nats)",
                flush=True,
            )

        lr_scale = cosine_warmup_scale(step, args.total_schedule_steps, warmup_steps, args.min_lr_ratio)
        cur_lr = args.adamw_lr * lr_scale
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        chunk = prose_stream.fetch_sequences(p_cur, eff_batch)
        p_cur += eff_batch

        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        aux_accum = 0.0
        for mb in range(grad_accum):
            s = mb * micro_batch
            e = s + micro_batch
            xb = torch.from_numpy(chunk[s:e, :-1].copy()).to(device=device, non_blocking=True)
            yb = torch.from_numpy(chunk[s:e, 1:].copy()).to(device=device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ce_loss, aux_loss = model.forward_loss_only(xb, yb, n_ce_chunks=8)
                loss = (ce_loss + args.aux_coef * aux_loss) / float(grad_accum)
            loss.backward()
            ce_accum += float(ce_loss.item()) / float(grad_accum)
            aux_accum += float(aux_loss.item()) / float(grad_accum)

        if not math.isfinite(ce_accum):
            raise RuntimeError(f"Phase 1 diverged at step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in log_steps:
            en_vl, en_ppl = evaluate_val_ppl(model, eval_bundle["en_x"], eval_bundle["en_y"], device)
            es_vl, es_ppl = evaluate_val_ppl(model, eval_bundle["es_x"], eval_bundle["es_y"], device)
            py_vl, py_ppl = evaluate_val_ppl(model, eval_bundle["py_x"], eval_bundle["py_y"], device)
            elapsed = time.perf_counter() - t0
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
            history.append(
                {
                    "step": step,
                    "active_experts": model.blocks[0].moe.active_count,
                    "lr": round(cur_lr, 6),
                    "english_val_ppl": round(en_ppl, 3),
                    "spanish_val_ppl": round(es_ppl, 3),
                    "python_val_ppl": round(py_ppl, 3),
                    "aux_loss": round(aux_accum, 4),
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [Phase1] step {step:5d}/{args.phase1_steps} E={model.blocks[0].moe.active_count:2d} | "
                f"en={en_ppl:5.2f} es={es_ppl:6.1f} py={py_ppl:5.2f} | aux={aux_accum:.3f} | "
                f"{tok_s/1e3:.1f}k tok/s | vram={peak_gb:.2f}GB | {elapsed:.0f}s",
                flush=True,
            )

    model.eval()
    # Identify 4/16 coldest English Prose experts per layer on English calibration batch (disjoint from val)
    cal_en_rates = collect_routing_rates(model, cal_en[:, :-1], device)
    cold_indices_by_layer = [sorted(int(i) for i in np.argsort(cal_en_rates[l])[:4]) for l in range(cfg.n_layer)]
    hot_indices_by_layer = [sorted(int(i) for i in np.argsort(cal_en_rates[l])[-4:]) for l in range(cfg.n_layer)]
    en_ranked_by_layer = [[int(i) for i in np.argsort(cal_en_rates[l])[::-1]] for l in range(cfg.n_layer)]

    # Measure 25% cold-expert eviction resilience on English FineWeb Val
    en_ce_intact, en_ppl_intact = evaluate_val_ppl(model, eval_bundle["en_x"], eval_bundle["en_y"], device)
    for l_idx, blk in enumerate(model.blocks):
        for c in cold_indices_by_layer[l_idx]:
            blk.moe.eval_mute_mask[c] = True
    en_ce_muted, en_ppl_muted = evaluate_val_ppl(model, eval_bundle["en_x"], eval_bundle["en_y"], device)
    model.clear_eval_mute_masks()

    base_eval = evaluate_full_suite(
        model,
        target_domain=None,
        cold_indices_by_layer=cold_indices_by_layer,
        eval_bundle=eval_bundle,
        device=device,
    )

    # Save step-5,000 checkpoint + full AdamW optimizer state (on CPU)
    opt_sd_cpu: dict[str, Any] = {
        "param_groups": copy.deepcopy(opt.state_dict()["param_groups"]),
        "state": {
            k: {sk: (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
            for k, v in opt.state_dict()["state"].items()
        },
    }
    param_names = [n for n, p in model.named_parameters() if p.requires_grad]
    torch.save(
        {
            "config": cfg.to_dict(),
            "seed": seed,
            "step": args.phase1_steps,
            "p_cur": p_cur,
            "prose_seed": prose_seed,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": opt_sd_cpu,
            "optimizer_param_names_decay": [n for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2],
            "optimizer_param_names_no_decay": [n for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2],
            "param_names": param_names,
            "cold_indices_by_layer": cold_indices_by_layer,
            "hot_indices_by_layer": hot_indices_by_layer,
            "en_ranked_by_layer": en_ranked_by_layer,
            "cal_en_rates": cal_en_rates.tolist(),
        },
        ckpt_path,
    )

    result = {
        "phase": "phase1_english_base",
        "seed": seed,
        "steps": args.phase1_steps,
        "tokens": args.phase1_steps * tokens_per_step,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
        "cold_indices_by_layer": cold_indices_by_layer,
        "hot_indices_by_layer": hot_indices_by_layer,
        "en_ranked_by_layer": en_ranked_by_layer,
        "cold_eviction_25pct_english": {
            "intact_ppl": round(en_ppl_intact, 3),
            "muted25_ppl": round(en_ppl_muted, 3),
            "ppl_ratio": round(en_ppl_muted / max(en_ppl_intact, 1e-8), 4),
            "delta_nats": round(en_ce_muted - en_ce_intact, 5),
        },
        "eval": base_eval,
        "split_events": split_events,
        "history": history,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[Phase 1 Done] Saved {ckpt_path} | English PPL={en_ppl_intact:.2f} "
        f"(25%-cold-evict={en_ppl_muted/en_ppl_intact:.3f}x) | Spanish PPL={base_eval['val']['spanish_ppl']:.1f} | "
        f"Python PPL={base_eval['val']['python_ppl']:.2f}",
        flush=True,
    )
    return result


# ---------------------------------------------------------------------------
# Optimizer State Slicing Helper (for exact step-5,000 AdamW continuation)
# ---------------------------------------------------------------------------


def _map_base_opt_state_by_name(base_ckpt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map parameter name -> saved AdamW state dict from Phase 1 checkpoint."""
    opt_sd = base_ckpt["optimizer_state_dict"]
    ordered_names = list(base_ckpt["optimizer_param_names_decay"]) + list(base_ckpt["optimizer_param_names_no_decay"])
    out: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(ordered_names):
        if idx in opt_sd["state"]:
            out[name] = opt_sd["state"][idx]
    return out


def load_sliced_core_adamw_state_(
    opt: torch.optim.Optimizer,
    model: Track8TinyMoE,
    base_ckpt: dict[str, Any],
    device: torch.device,
) -> int:
    """Restore exact step-5,000 AdamW state into core parameters of a SplitSlot-wrapped model."""
    state_by_name = _map_base_opt_state_by_name(base_ckpt)
    restored = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        src_name = name
        row_indices: list[int] | None = None
        if ".moe.core_gate" in name:
            src_name = name.replace(".moe.core_gate", ".moe.gate.weight")
            l_idx = int(name.split(".")[1])
            blk_moe = model.blocks[l_idx].moe
            assert isinstance(blk_moe, SplitSlotSwiGLUMoELayer)
            row_indices = blk_moe.core_indices
        elif ".moe.core_w_gate_up" in name:
            src_name = name.replace(".moe.core_w_gate_up", ".moe.w_gate_up")
            l_idx = int(name.split(".")[1])
            blk_moe = model.blocks[l_idx].moe
            assert isinstance(blk_moe, SplitSlotSwiGLUMoELayer)
            row_indices = blk_moe.core_indices
        elif ".moe.core_w_down" in name:
            src_name = name.replace(".moe.core_w_down", ".moe.w_down")
            l_idx = int(name.split(".")[1])
            blk_moe = model.blocks[l_idx].moe
            assert isinstance(blk_moe, SplitSlotSwiGLUMoELayer)
            row_indices = blk_moe.core_indices

        if src_name not in state_by_name:
            continue
        src_st = state_by_name[src_name]
        new_st: dict[str, Any] = {}
        for k, v in src_st.items():
            if isinstance(v, torch.Tensor):
                t = v[row_indices].clone() if (row_indices is not None and v.ndim >= 1) else v.clone()
                # AdamW `step` scalar tensor stays on CPU or matches fused CUDA expectation
                if k == "step":
                    new_st[k] = t.to(device=device if opt.defaults.get("fused", False) else torch.device("cpu"))
                else:
                    new_st[k] = t.to(device=device)
            else:
                new_st[k] = v
        opt.state[param] = new_st
        restored += 1
    return restored


def load_full_adamw_state_(
    opt: torch.optim.Optimizer,
    model: Track8TinyMoE,
    base_ckpt: dict[str, Any],
    device: torch.device,
) -> int:
    """Restore exact step-5,000 AdamW state into a standard Track8TinyMoE (static_16 & late_mitosis_fixed)."""
    state_by_name = _map_base_opt_state_by_name(base_ckpt)
    restored = 0
    for name, param in model.named_parameters():
        if not param.requires_grad or name not in state_by_name:
            continue
        src_st = state_by_name[name]
        new_st: dict[str, Any] = {}
        for k, v in src_st.items():
            if isinstance(v, torch.Tensor):
                if k == "step":
                    new_st[k] = v.clone().to(
                        device=device if opt.defaults.get("fused", False) else torch.device("cpu")
                    )
                else:
                    new_st[k] = v.clone().to(device=device)
            else:
                new_st[k] = v
        opt.state[param] = new_st
        restored += 1
    return restored


# ---------------------------------------------------------------------------
# Phase 2: 5 Resumable Continual Arms (5,000 -> 10,000, 50/50 English + Target)
# ---------------------------------------------------------------------------


def train_phase2_arm(
    *,
    domain: str,
    arm_id: str,
    arm_dir: Path,
    base_ckpt: dict[str, Any],
    prose_tokens: np.ndarray,
    target_tokens: np.ndarray,
    eval_bundle: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run one Phase 2 continual arm from exact step-5,000 English base to step 10,000."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / "arm_result.json"
    ckpt_path = arm_dir / f"step_{args.phase1_steps + args.phase2_steps:06d}.pt"

    if args.resume and result_path.exists() and ckpt_path.exists():
        print(f"[Resume | {domain} | {arm_id}] Loaded {result_path}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    cfg = TinyMoEConfig(**base_ckpt["config"])
    seed = int(base_ckpt["seed"])
    cold_indices_by_layer: list[list[int]] = base_ckpt["cold_indices_by_layer"]
    hot_indices_by_layer: list[list[int]] = base_ckpt["hot_indices_by_layer"]

    # Deterministic, exact-parity 50/50 data streams across all 5 arms for this domain
    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    domain_salt = 101 if domain == "spanish" else 202
    target_stream = FastShuffledTokenStream(target_tokens, cfg.seq_len, order_seed=seed * 1000 + domain_salt)

    # Fixed calibration batches drawn strictly from train streams (disjoint from all val splits)
    cal_en = torch.from_numpy(prose_stream.fetch_sequences(0, 64).copy())
    cal_tgt = torch.from_numpy(target_stream.fetch_sequences(0, 64).copy())
    cal_mixed = torch.cat([cal_en[:32], cal_tgt[:32]], dim=0)

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gc.collect()
    torch.cuda.empty_cache()

    model = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(device=device, dtype=torch.float32)
    model.load_state_dict({k: v.clone() for k, v in base_ckpt["state_dict"].items()})
    torch.cuda.reset_peak_memory_stats(device)

    # Keep CPU snapshot of base weights for frozen_core_packing bit-for-bit verification
    base_sd_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if arm_id == "frozen_core_packing" else None

    surgery_info: dict[str, Any] = {}
    fused = device.type == "cuda"

    # Configure arm-specific surgery and optimizer param groups
    if arm_id == "static_16":
        opt = build_base_adamw(model, lr=args.adamw_lr, wd=args.adamw_wd)
        restored = load_full_adamw_state_(opt, model, base_ckpt, device)
        surgery_info = {"type": "static_16", "restored_opt_tensors": restored}

    elif arm_id == "co_adaptive_neurogenesis":
        rebirth_ev = rebirth_cold_slots_(
            model,
            cold_indices_by_layer,
            cal_en,
            seed=seed * 1000 + domain_salt + 1,
        )
        packed_params, core_params = wrap_model_split_slots_(model, cold_indices_by_layer, freeze_core=False)
        packed_decay = [p for p in packed_params if p.ndim >= 2]
        packed_no_decay = [p for p in packed_params if p.ndim < 2]
        core_decay = [p for p in core_params if p.ndim >= 2]
        core_no_decay = [p for p in core_params if p.ndim < 2]
        groups: list[dict[str, Any]] = [
            {"params": packed_decay, "weight_decay": args.adamw_wd, "role": "packed"},
            {"params": core_decay, "weight_decay": args.adamw_wd, "role": "core"},
            {"params": core_no_decay, "weight_decay": 0.0, "role": "core"},
        ]
        if packed_no_decay:
            groups.insert(1, {"params": packed_no_decay, "weight_decay": 0.0, "role": "packed"})
        opt = torch.optim.AdamW(groups, lr=args.adamw_lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)
        restored = load_sliced_core_adamw_state_(opt, model, base_ckpt, device)
        surgery_info = {"type": "co_adaptive_neurogenesis", "rebirth": rebirth_ev, "restored_core_opt_tensors": restored}

    elif arm_id == "frozen_core_packing":
        rebirth_ev = rebirth_cold_slots_(
            model,
            cold_indices_by_layer,
            cal_en,
            seed=seed * 1000 + domain_salt + 1,
        )
        packed_params, core_params = wrap_model_split_slots_(model, cold_indices_by_layer, freeze_core=True)
        assert len(core_params) == 0, "frozen_core_packing must have zero trainable core parameters"
        packed_decay = [p for p in packed_params if p.ndim >= 2]
        packed_no_decay = [p for p in packed_params if p.ndim < 2]
        groups = [{"params": packed_decay, "weight_decay": args.adamw_wd, "role": "packed"}]
        if packed_no_decay:
            groups.append({"params": packed_no_decay, "weight_decay": 0.0, "role": "packed"})
        opt = torch.optim.AdamW(groups, lr=args.adamw_lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)
        surgery_info = {"type": "frozen_core_packing", "rebirth": rebirth_ev}

    elif arm_id == "late_mitosis_fixed":
        # Enable router_bias BEFORE building AdamW so router_bias gets no_decay group
        for blk in model.blocks:
            assert isinstance(blk.moe, Track8SwiGLUMoELayer)
            blk.moe.router_bias.requires_grad_(True)
        opt = build_base_adamw(model, lr=args.adamw_lr, wd=args.adamw_wd)
        restored = load_full_adamw_state_(opt, model, base_ckpt, device)
        split_ev = apply_late_mitosis_fixed_(
            model,
            opt,
            cold_indices_by_layer,
            hot_indices_by_layer,
            cal_mixed,
            target_beta_sigma=0.75,
            noise_scale=0.01,
            seed=seed * 1000 + domain_salt + 2,
        )
        surgery_info = {"type": "late_mitosis_fixed", "split": split_ev, "restored_opt_tensors": restored}

    elif arm_id == "lora_matched":
        lora_params, router_params = attach_tinymoe_lora_(
            model,
            attn_r=32,
            attn_alpha=64.0,
            expert_r=8,
            expert_alpha=16.0,
            seed=seed * 1000 + domain_salt + 3,
        )
        # Verify exact zero shock at step 5,000 before training
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "weight_decay": 0.01, "role": "lora"},
                {"params": router_params, "weight_decay": args.adamw_wd, "role": "router"},
            ],
            lr=args.adamw_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=fused,
        )
        surgery_info = {
            "type": "lora_matched",
            "attn_r": 32,
            "expert_r": 8,
            "trainable_params": int(sum(p.numel() for p in lora_params + router_params)),
        }
    else:
        raise ValueError(f"Unknown arm_id: {arm_id!r}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable_params))

    micro_batch = args.micro_batch
    grad_accum = args.grad_accum
    eff_batch = micro_batch * grad_accum
    half_mb = micro_batch // 2  # 8 English + 8 Target per micro-batch of 16 -> exact 50/50!
    assert half_mb * 2 == micro_batch
    tokens_per_step = eff_batch * cfg.seq_len

    start_step = args.phase1_steps
    total_phase2 = args.phase2_steps
    end_step = start_step + total_phase2
    base_warmup = max(1, int(round(args.total_schedule_steps * 0.05)))
    local_warmup = 500
    log_local_steps = {250, 500, 1500, 3000, total_phase2}

    print(
        f"\n=== [Track 8 Phase 2 | {domain:7s} | {arm_id:24s}] "
        f"steps={start_step}->{end_step} trainable={n_trainable/1e6:.2f}M ===",
        flush=True,
    )
    if "rebirth" in surgery_info:
        r = surgery_info["rebirth"]
        print(
            f"  [Rebirth @ 5000] 16E={r['ce_intact_16e']:.4f} -> 12E={r['ce_evicted_12e']:.4f} "
            f"(evict={r['dCE_evict_nats']:+.4f}) -> rebirthed={r['ce_rebirthed_16e']:.4f} "
            f"(dCE_rebirth={r['dCE_rebirth_nats']:+.6f})",
            flush=True,
        )
    elif "split" in surgery_info:
        s = surgery_info["split"]
        print(
            f"  [LateMitosisFixed @ 5000] dCE={s['dCE_nats']:+.4f} "
            f"twin_co_select={s['post_split_twin_co_select_rate']:.4f} "
            f"beta={s['mean_beta']:.3f} sigma={s['mean_sigma_u']:.3f}",
            flush=True,
        )

    p_cur = int(base_ckpt["p_cur"])
    t_cur = 0
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()

    tgt_val_x = eval_bundle["es_x"] if domain == "spanish" else eval_bundle["py_x"]
    tgt_val_y = eval_bundle["es_y"] if domain == "spanish" else eval_bundle["py_y"]

    for local_step in range(1, total_phase2 + 1):
        global_step = start_step + local_step
        base_lr = args.adamw_lr * cosine_warmup_scale(
            global_step, args.total_schedule_steps, base_warmup, args.min_lr_ratio
        )
        local_lr = args.adamw_lr * cosine_warmup_scale(
            local_step, total_phase2, local_warmup, args.min_lr_ratio
        )

        if arm_id in ("static_16", "late_mitosis_fixed"):
            for pg in opt.param_groups:
                pg["lr"] = base_lr
        elif arm_id == "co_adaptive_neurogenesis":
            for pg in opt.param_groups:
                pg["lr"] = local_lr if pg["role"] == "packed" else (0.2 * base_lr)
        elif arm_id in ("frozen_core_packing", "lora_matched"):
            for pg in opt.param_groups:
                pg["lr"] = local_lr

        # Fetch exact 50/50 batch (32 English + 32 Target)
        en_chunk = prose_stream.fetch_sequences(p_cur, eff_batch // 2)
        p_cur += eff_batch // 2
        tg_chunk = target_stream.fetch_sequences(t_cur, eff_batch // 2)
        t_cur += eff_batch // 2

        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        aux_accum = 0.0
        for mb in range(grad_accum):
            s = mb * half_mb
            e = s + half_mb
            mb_chunk = np.concatenate([en_chunk[s:e], tg_chunk[s:e]], axis=0)
            xb = torch.from_numpy(mb_chunk[:, :-1].copy()).to(device=device, non_blocking=True)
            yb = torch.from_numpy(mb_chunk[:, 1:].copy()).to(device=device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ce_loss, aux_loss = model.forward_loss_only(xb, yb, n_ce_chunks=8)
                loss = (ce_loss + args.aux_coef * aux_loss) / float(grad_accum)
            loss.backward()
            ce_accum += float(ce_loss.item()) / float(grad_accum)
            aux_accum += float(aux_loss.item()) / float(grad_accum)

        if not math.isfinite(ce_accum):
            raise RuntimeError(f"Arm {domain}/{arm_id} diverged at global step {global_step}")
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if local_step in log_local_steps:
            en_vl, en_ppl = evaluate_val_ppl(model, eval_bundle["en_x"], eval_bundle["en_y"], device)
            tg_vl, tg_ppl = evaluate_val_ppl(model, tgt_val_x, tgt_val_y, device)
            elapsed = time.perf_counter() - t0
            tok_s = (local_step * tokens_per_step) / max(elapsed, 1e-6)
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
            history.append(
                {
                    "global_step": global_step,
                    "local_step": local_step,
                    "english_val_ppl": round(en_ppl, 3),
                    "target_val_ppl": round(tg_ppl, 3),
                    "aux_loss": round(aux_accum, 4),
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [{domain:7s} | {arm_id:24s}] step {global_step:5d}/{end_step} | "
                f"en={en_ppl:5.2f} {domain[:2]}={tg_ppl:5.2f} | aux={aux_accum:.3f} | "
                f"{tok_s/1e3:.1f}k tok/s | vram={peak_gb:.2f}GB | {elapsed:.0f}s",
                flush=True,
            )

    # Unwrap split-slot / LoRA cleanly into standard Track8TinyMoE for exact unified eval & saving
    model.eval()
    if arm_id in ("co_adaptive_neurogenesis", "frozen_core_packing"):
        unwrap_model_split_slots_(model)
    elif arm_id == "lora_matched":
        merge_and_unwrap_tinymoe_lora_(model)

    # Strict bit-for-bit verification for frozen_core_packing
    frozen_core_check: dict[str, Any] | None = None
    if arm_id == "frozen_core_packing" and base_sd_snap is not None:
        max_non_moe_diff = 0.0
        max_core_moe_diff = 0.0
        cur_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        for k, base_t in base_sd_snap.items():
            cur_t = cur_sd[k]
            if ".moe." in k and any(suf in k for suf in ("gate.weight", "w_gate_up", "w_down", "router_bias")):
                l_idx = int(k.split(".")[1])
                cold_set = set(cold_indices_by_layer[l_idx])
                core_idx = [i for i in range(cfg.n_experts_max) if i not in cold_set]
                diff = float((cur_t[core_idx] - base_t[core_idx]).abs().max().item())
                max_core_moe_diff = max(max_core_moe_diff, diff)
            else:
                diff = float((cur_t - base_t).abs().max().item())
                max_non_moe_diff = max(max_non_moe_diff, diff)
        frozen_core_check = {
            "max_non_moe_abs_diff": max_non_moe_diff,
            "max_core_12_moe_abs_diff": max_core_moe_diff,
            "bit_for_bit_exact": (max_non_moe_diff == 0.0 and max_core_moe_diff == 0.0),
        }
        if not frozen_core_check["bit_for_bit_exact"]:
            raise RuntimeError(f"frozen_core_packing drifted on frozen weights: {frozen_core_check}")

    eval_out = evaluate_full_suite(
        model,
        target_domain=domain,
        cold_indices_by_layer=cold_indices_by_layer,
        eval_bundle=eval_bundle,
        device=device,
    )

    extra_diag: dict[str, Any] = {}
    if arm_id == "late_mitosis_fixed":
        # Measure parent-daughter divergence and final twin co-selection on mixed val tokens
        mixed_val_x = torch.cat([eval_bundle["en_x"][:32], tgt_val_x[:32]], dim=0)
        extra_diag["mitosis_divergence"] = measure_pair_divergence_and_co_select(
            model, hot_indices_by_layer, cold_indices_by_layer, mixed_val_x, device
        )
    if frozen_core_check is not None:
        extra_diag["frozen_core_verification"] = frozen_core_check

    torch.save(
        {
            "config": cfg.to_dict(),
            "domain": domain,
            "arm_id": arm_id,
            "seed": seed,
            "step": end_step,
            "cold_indices_by_layer": cold_indices_by_layer,
            "hot_indices_by_layer": hot_indices_by_layer,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    result = {
        "domain": domain,
        "arm_id": arm_id,
        "seed": seed,
        "trainable_params": n_trainable,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
        "surgery": surgery_info,
        "eval": eval_out,
        "extra": extra_diag,
        "history": history,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Phase 3: Twin MoE Expert Transplant Finale (Zero Training)
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_pre_post_moe_activations(
    model: Track8TinyMoE,
    input_ids: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Capture per-layer post-ln2 input U_l and MoE delta output DX_l on unlabeled calibration tokens."""
    model.eval()
    n_layer = len(model.blocks)
    u_buf: list[list[torch.Tensor]] = [[] for _ in range(n_layer)]
    dx_buf: list[list[torch.Tensor]] = [[] for _ in range(n_layer)]
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    for i in range(0, input_ids.shape[0], batch_size):
        xb = input_ids[i : i + batch_size].to(device=device)
        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
            x = model.wte(xb)
            rope = (
                model.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
                model.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
            )
            for l_idx, blk in enumerate(model.blocks):
                x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
                u = blk.ln2(x)
                dx, _, _, _ = blk.moe(u)
                u_buf[l_idx].append(u.detach().reshape(-1, u.shape[-1]).float().cpu())
                dx_buf[l_idx].append(dx.detach().reshape(-1, dx.shape[-1]).float().cpu())
                x = x + dx
    return [torch.cat(b, dim=0) for b in u_buf], [torch.cat(b, dim=0) for b in dx_buf]


@torch.no_grad()
def transplant_experts_into_host(
    host_model: Track8TinyMoE,
    donor_model: Track8TinyMoE,
    slot_indices_by_layer: list[list[int]],
    *,
    r_in_by_layer: list[torch.Tensor] | None = None,
    r_out_by_layer: list[torch.Tensor] | None = None,
) -> Track8TinyMoE:
    """Return a cloned host with donor experts (+ router rows) fused at slot_indices_by_layer.

    With orthogonal Procrustes transforms (row-vector convention):
      u_D ~= u_H @ R_in   =>  g_tilde    = g_D @ R_in.T
                              W_gu_tilde = R_in @ W_gu_D
      y_H ~= y_D @ R_out  =>  W_dn_tilde = W_dn_D @ R_out
    """
    cfg = host_model.config
    dev = next(host_model.parameters()).device
    hybrid = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(dev)
    hybrid.load_state_dict({k: v.detach().clone() for k, v in host_model.state_dict().items()})

    for l_idx in range(cfg.n_layer):
        h_moe = hybrid.blocks[l_idx].moe
        d_moe = donor_model.blocks[l_idx].moe
        assert isinstance(h_moe, Track8SwiGLUMoELayer) and isinstance(d_moe, Track8SwiGLUMoELayer)
        r_in = None if r_in_by_layer is None else r_in_by_layer[l_idx].to(device=dev, dtype=torch.float64)
        r_out = None if r_out_by_layer is None else r_out_by_layer[l_idx].to(device=dev, dtype=torch.float64)

        for s in slot_indices_by_layer[l_idx]:
            g_d = d_moe.gate.weight.detach()[s].to(device=dev, dtype=torch.float64)
            gu_d = d_moe.w_gate_up.detach()[s].to(device=dev, dtype=torch.float64)
            dn_d = d_moe.w_down.detach()[s].to(device=dev, dtype=torch.float64)
            b_d = d_moe.router_bias.detach()[s].to(device=dev, dtype=h_moe.router_bias.dtype)

            if r_in is not None:
                g_d = g_d @ r_in.T
                gu_d = r_in @ gu_d
            if r_out is not None:
                dn_d = dn_d @ r_out

            h_moe.gate.weight.data[s].copy_(g_d.to(dtype=h_moe.gate.weight.dtype))
            h_moe.router_bias.data[s].copy_(b_d)
            h_moe.w_gate_up.data[s].copy_(gu_d.to(dtype=h_moe.w_gate_up.dtype))
            h_moe.w_down.data[s].copy_(dn_d.to(dtype=h_moe.w_down.dtype))

    return hybrid


@torch.no_grad()
def build_three_skill_hybrid_16e(
    base_model: Track8TinyMoE,
    es_model: Track8TinyMoE,
    py_model: Track8TinyMoE,
    *,
    en_ranked_by_layer: list[list[int]],
    cold_indices_by_layer: list[list[int]],
    r_in_es: list[torch.Tensor] | None = None,
    r_out_es: list[torch.Tensor] | None = None,
    r_in_py: list[torch.Tensor] | None = None,
    r_out_py: list[torch.Tensor] | None = None,
) -> tuple[Track8TinyMoE, dict[str, list[list[int]]]]:
    """Build ONE 16E model: top-8 English core + 4 Spanish packed + 4 Python packed."""
    cfg = base_model.config
    dev = next(base_model.parameters()).device
    hybrid = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(dev)
    hybrid.load_state_dict({k: v.detach().clone() for k, v in base_model.state_dict().items()})

    pools: dict[str, list[list[int]]] = {"english_8": [], "spanish_4": [], "python_4": []}
    for l_idx in range(cfg.n_layer):
        cold_4 = list(cold_indices_by_layer[l_idx])
        cold_set = set(cold_4)
        # Keep top-8 English experts from the 12 core slots; repurpose the next-4 coldest core slots for Python
        core_ranked = [e for e in en_ranked_by_layer[l_idx] if e not in cold_set]
        en_top_8 = core_ranked[:8]
        py_dest_4 = core_ranked[8:12]
        assert len(en_top_8) == 8 and len(py_dest_4) == 4 and len(cold_4) == 4
        pools["english_8"].append(en_top_8)
        pools["spanish_4"].append(cold_4)
        pools["python_4"].append(py_dest_4)

        h_moe = hybrid.blocks[l_idx].moe
        es_moe = es_model.blocks[l_idx].moe
        py_moe = py_model.blocks[l_idx].moe
        assert isinstance(h_moe, Track8SwiGLUMoELayer)
        assert isinstance(es_moe, Track8SwiGLUMoELayer) and isinstance(py_moe, Track8SwiGLUMoELayer)

        ri_es = None if r_in_es is None else r_in_es[l_idx].to(device=dev, dtype=torch.float64)
        ro_es = None if r_out_es is None else r_out_es[l_idx].to(device=dev, dtype=torch.float64)
        ri_py = None if r_in_py is None else r_in_py[l_idx].to(device=dev, dtype=torch.float64)
        ro_py = None if r_out_py is None else r_out_py[l_idx].to(device=dev, dtype=torch.float64)

        # Plug Spanish 4 packed experts into cold_4
        for src_s, dst_s in zip(cold_4, cold_4):
            g = es_moe.gate.weight.detach()[src_s].to(device=dev, dtype=torch.float64)
            gu = es_moe.w_gate_up.detach()[src_s].to(device=dev, dtype=torch.float64)
            dn = es_moe.w_down.detach()[src_s].to(device=dev, dtype=torch.float64)
            if ri_es is not None:
                g = g @ ri_es.T
                gu = ri_es @ gu
            if ro_es is not None:
                dn = dn @ ro_es
            h_moe.gate.weight.data[dst_s].copy_(g.to(h_moe.gate.weight.dtype))
            h_moe.router_bias.data[dst_s].copy_(es_moe.router_bias.detach()[src_s].to(dev))
            h_moe.w_gate_up.data[dst_s].copy_(gu.to(h_moe.w_gate_up.dtype))
            h_moe.w_down.data[dst_s].copy_(dn.to(h_moe.w_down.dtype))

        # Plug Python 4 packed experts into py_dest_4
        for src_s, dst_s in zip(cold_4, py_dest_4):
            g = py_moe.gate.weight.detach()[src_s].to(device=dev, dtype=torch.float64)
            gu = py_moe.w_gate_up.detach()[src_s].to(device=dev, dtype=torch.float64)
            dn = py_moe.w_down.detach()[src_s].to(device=dev, dtype=torch.float64)
            if ri_py is not None:
                g = g @ ri_py.T
                gu = ri_py @ gu
            if ro_py is not None:
                dn = dn @ ro_py
            h_moe.gate.weight.data[dst_s].copy_(g.to(h_moe.gate.weight.dtype))
            h_moe.router_bias.data[dst_s].copy_(py_moe.router_bias.detach()[src_s].to(dev))
            h_moe.w_gate_up.data[dst_s].copy_(gu.to(h_moe.w_gate_up.dtype))
            h_moe.w_down.data[dst_s].copy_(dn.to(h_moe.w_down.dtype))

    return hybrid, pools


def _eval_three_domain_compact(
    model: Track8TinyMoE,
    eval_bundle: dict[str, Any],
    device: torch.device,
    *,
    pools: dict[str, list[list[int]]] | None = None,
    focus_slots: list[list[int]] | None = None,
) -> dict[str, Any]:
    en_ce, en_ppl = evaluate_val_ppl(model, eval_bundle["en_x"], eval_bundle["en_y"], device)
    wt_ce, wt_ppl = evaluate_val_ppl(model, eval_bundle["wt_x"], eval_bundle["wt_y"], device)
    es_ce, es_ppl = evaluate_val_ppl(model, eval_bundle["es_x"], eval_bundle["es_y"], device)
    py_ce, py_ppl = evaluate_val_ppl(model, eval_bundle["py_x"], eval_bundle["py_y"], device)
    ind = evaluate_moe_induction(model, eval_bundle["ind_batch"], device)
    out: dict[str, Any] = {
        "english_fineweb_ppl": round(en_ppl, 3),
        "english_fineweb_loss": round(en_ce, 5),
        "wikitext2_ppl": round(wt_ppl, 3),
        "spanish_ppl": round(es_ppl, 3),
        "spanish_loss": round(es_ce, 5),
        "python_ppl": round(py_ppl, 3),
        "python_loss": round(py_ce, 5),
        "induction": ind,
    }
    if pools is not None or focus_slots is not None:
        rates_by_dom = {
            "english": collect_routing_rates(model, eval_bundle["en_x"], device),
            "spanish": collect_routing_rates(model, eval_bundle["es_x"], device),
            "python": collect_routing_rates(model, eval_bundle["py_x"], device),
        }
        top_k = float(model.config.top_k)
        if pools is not None:
            matrix: dict[str, dict[str, float]] = {}
            for dom, rates in rates_by_dom.items():
                matrix[dom] = {}
                for pool_name, idx_by_l in pools.items():
                    share = float(np.mean([rates[l, idx_by_l[l]].sum() / top_k for l in range(len(idx_by_l))]))
                    matrix[dom][pool_name] = round(share, 4)
            out["pool_routing_matrix"] = matrix
        if focus_slots is not None:
            out["focus_slot_share"] = {
                dom: round(
                    float(np.mean([rates[l, focus_slots[l]].sum() / top_k for l in range(len(focus_slots))])), 4
                )
                for dom, rates in rates_by_dom.items()
            }
    return out


def _load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[Track8TinyMoE, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = TinyMoEConfig(**ckpt["config"])
    model = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def run_phase3_twin_transplants(
    *,
    seed_dir: Path,
    base_ckpt_path: Path,
    prose_tokens: np.ndarray,
    spanish_tokens: np.ndarray,
    python_tokens: np.ndarray,
    eval_bundle: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute all 3 zero-training Twin MoE Expert Transplant experiments."""
    p3_dir = seed_dir / "phase3_transplant"
    p3_dir.mkdir(parents=True, exist_ok=True)
    out_path = p3_dir / "phase3_results.json"

    t0 = time.perf_counter()
    step_tag = f"step_{args.phase1_steps + args.phase2_steps:06d}.pt"

    base_model, base_ckpt = _load_model_from_ckpt(base_ckpt_path, device)
    cfg = base_model.config
    seed = int(base_ckpt["seed"])
    cold_by_layer: list[list[int]] = base_ckpt["cold_indices_by_layer"]
    en_ranked_by_layer: list[list[int]] = base_ckpt["en_ranked_by_layer"]

    es_frozen, _ = _load_model_from_ckpt(seed_dir / "spanish" / "frozen_core_packing" / step_tag, device)
    py_frozen, _ = _load_model_from_ckpt(seed_dir / "python" / "frozen_core_packing" / step_tag, device)

    print("\n=== [Track 8 Phase 3A | Cartridge Swap (frozen_core_packing)] ===", flush=True)
    py_host_es_cart = transplant_experts_into_host(py_frozen, es_frozen, cold_by_layer)
    es_host_py_cart = transplant_experts_into_host(es_frozen, py_frozen, cold_by_layer)

    max_diff_es_swap = max(
        float((p1 - p2).abs().max().item()) for p1, p2 in zip(py_host_es_cart.parameters(), es_frozen.parameters())
    )
    max_diff_py_swap = max(
        float((p1 - p2).abs().max().item()) for p1, p2 in zip(es_host_py_cart.parameters(), py_frozen.parameters())
    )

    intact_es_frozen_eval = _eval_three_domain_compact(es_frozen, eval_bundle, device, focus_slots=cold_by_layer)
    intact_py_frozen_eval = _eval_three_domain_compact(py_frozen, eval_bundle, device, focus_slots=cold_by_layer)
    py_host_es_eval = _eval_three_domain_compact(py_host_es_cart, eval_bundle, device, focus_slots=cold_by_layer)
    es_host_py_eval = _eval_three_domain_compact(es_host_py_cart, eval_bundle, device, focus_slots=cold_by_layer)

    cartridge_swap = {
        "max_param_diff_py_host_plus_es_vs_intact_es": max_diff_es_swap,
        "max_param_diff_es_host_plus_py_vs_intact_py": max_diff_py_swap,
        "intact_spanish_frozen": intact_es_frozen_eval,
        "intact_python_frozen": intact_py_frozen_eval,
        "py_host_plus_es_cartridge": py_host_es_eval,
        "es_host_plus_py_cartridge": es_host_py_eval,
    }
    print(
        f"  [3A] py_host+es_cartridge: es={py_host_es_eval['spanish_ppl']:.2f} "
        f"(intact es={intact_es_frozen_eval['spanish_ppl']:.2f}, max_diff={max_diff_es_swap:.1e}) | "
        f"es_host+py_cartridge: py={es_host_py_eval['python_ppl']:.2f} "
        f"(intact py={intact_py_frozen_eval['python_ppl']:.2f}, max_diff={max_diff_py_swap:.1e})",
        flush=True,
    )
    del py_host_es_cart, es_host_py_cart

    print("\n=== [Track 8 Phase 3B | 3-Skill Hybrid MoE (16E: 8 English + 4 Spanish + 4 Python)] ===", flush=True)
    hybrid_frozen, pools = build_three_skill_hybrid_16e(
        base_model,
        es_frozen,
        py_frozen,
        en_ranked_by_layer=en_ranked_by_layer,
        cold_indices_by_layer=cold_by_layer,
    )
    hybrid_frozen_eval = _eval_three_domain_compact(hybrid_frozen, eval_bundle, device, pools=pools)

    # Control: Base step-5,000 with ONLY top-8 English experts active (bottom-8 muted)
    for l_idx, blk in enumerate(base_model.blocks):
        keep_set = set(pools["english_8"][l_idx])
        for e in range(cfg.n_experts_max):
            if e not in keep_set:
                blk.moe.eval_mute_mask[e] = True
    base_top8_only_eval = _eval_three_domain_compact(base_model, eval_bundle, device)
    base_model.clear_eval_mute_masks()
    base_16e_eval = _eval_three_domain_compact(base_model, eval_bundle, device)

    three_skill_hybrid = {
        "pools_summary": {"english_count": 8, "spanish_count": 4, "python_count": 4},
        "base_step5000_16e": base_16e_eval,
        "base_step5000_top8_only": base_top8_only_eval,
        "hybrid_16e_frozen_core": hybrid_frozen_eval,
    }
    print(
        f"  [3B] Hybrid 16E (frozen): en={hybrid_frozen_eval['english_fineweb_ppl']:.2f} "
        f"(WT2={hybrid_frozen_eval['wikitext2_ppl']:.1f}) | "
        f"es={hybrid_frozen_eval['spanish_ppl']:.2f} | py={hybrid_frozen_eval['python_ppl']:.2f} | "
        f"ind={hybrid_frozen_eval['induction']['accuracy_pct']:.1f}%",
        flush=True,
    )
    print(f"       Routing matrix: {hybrid_frozen_eval['pool_routing_matrix']}", flush=True)
    del es_frozen, py_frozen, hybrid_frozen
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== [Track 8 Phase 3C | Co-Adaptive Twin Transplant (Raw vs Layerwise Orthogonal Procrustes)] ===", flush=True)
    es_coadapt, _ = _load_model_from_ckpt(seed_dir / "spanish" / "co_adaptive_neurogenesis" / step_tag, device)
    py_coadapt, _ = _load_model_from_ckpt(seed_dir / "python" / "co_adaptive_neurogenesis" / step_tag, device)

    # Unlabeled calibration tokens for Procrustes drawn strictly from train streams (disjoint from val!)
    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    es_stream = FastShuffledTokenStream(spanish_tokens, cfg.seq_len, order_seed=seed * 1000 + 101)
    py_stream = FastShuffledTokenStream(python_tokens, cfg.seq_len, order_seed=seed * 1000 + 202)
    cal_procrustes = torch.from_numpy(
        np.concatenate(
            [
                prose_stream.fetch_sequences(0, 48),
                es_stream.fetch_sequences(0, 48),
                py_stream.fetch_sequences(0, 48),
            ],
            axis=0,
        )[:, :-1].copy()
    )

    u_py, dx_py = collect_pre_post_moe_activations(py_coadapt, cal_procrustes, device)
    u_es, dx_es = collect_pre_post_moe_activations(es_coadapt, cal_procrustes, device)
    u_base, dx_base = collect_pre_post_moe_activations(base_model, cal_procrustes, device)

    def _fit_procrustes_pair(
        u_host: list[torch.Tensor],
        dx_host: list[torch.Tensor],
        u_donor: list[torch.Tensor],
        dx_donor: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[dict[str, float]]]:
        r_in_list: list[torch.Tensor] = []
        r_in_t_list: list[torch.Tensor] = []
        r_out_list: list[torch.Tensor] = []
        layer_diag: list[dict[str, float]] = []
        eye_d = torch.eye(cfg.d_model, dtype=torch.float64)
        for l_idx in range(cfg.n_layer):
            r_in, alpha_in, _ = solve_orthogonal_procrustes(u_host[l_idx], u_donor[l_idx])
            r_out, alpha_out, _ = solve_orthogonal_procrustes(dx_donor[l_idx], dx_host[l_idx])
            raw_u = relative_alignment_residual(u_host[l_idx], u_donor[l_idx], None)
            aln_u = relative_alignment_residual(u_host[l_idx], u_donor[l_idx], r_in)
            raw_dx = relative_alignment_residual(dx_donor[l_idx], dx_host[l_idx], None)
            aln_dx = relative_alignment_residual(dx_donor[l_idx], dx_host[l_idx], r_out)
            drift_in = float(torch.linalg.matrix_norm(r_in - eye_d, ord="fro").item() / math.sqrt(cfg.d_model))
            r_in_list.append(r_in)
            r_in_t_list.append(r_in.T)
            r_out_list.append(r_out)
            layer_diag.append(
                {
                    "layer": l_idx,
                    "raw_u_rel_res": round(raw_u, 4),
                    "procrustes_u_rel_res": round(aln_u, 4),
                    "raw_dx_rel_res": round(raw_dx, 4),
                    "procrustes_dx_rel_res": round(aln_dx, 4),
                    "r_in_drift_from_I": round(drift_in, 4),
                    "alpha_in": round(alpha_in, 4),
                    "alpha_out": round(alpha_out, 4),
                }
            )
        return r_in_list, r_in_t_list, r_out_list, layer_diag

    # Primary direction: Spanish donor (4 packed experts + router) -> Python host
    r_in_es2py, r_in_t_es2py, r_out_es2py, diag_es2py = _fit_procrustes_pair(u_py, dx_py, u_es, dx_es)
    raw_es2py = transplant_experts_into_host(py_coadapt, es_coadapt, cold_by_layer)
    proc_single_es2py = transplant_experts_into_host(
        py_coadapt, es_coadapt, cold_by_layer, r_in_by_layer=r_in_es2py, r_out_by_layer=r_in_t_es2py
    )
    proc_if_es2py = transplant_experts_into_host(
        py_coadapt, es_coadapt, cold_by_layer, r_in_by_layer=r_in_es2py, r_out_by_layer=r_out_es2py
    )

    py_coadapt_eval = _eval_three_domain_compact(py_coadapt, eval_bundle, device, focus_slots=cold_by_layer)
    es_coadapt_eval = _eval_three_domain_compact(es_coadapt, eval_bundle, device, focus_slots=cold_by_layer)
    raw_es2py_eval = _eval_three_domain_compact(raw_es2py, eval_bundle, device, focus_slots=cold_by_layer)
    proc_single_es2py_eval = _eval_three_domain_compact(proc_single_es2py, eval_bundle, device, focus_slots=cold_by_layer)
    proc_if_es2py_eval = _eval_three_domain_compact(proc_if_es2py, eval_bundle, device, focus_slots=cold_by_layer)
    del raw_es2py, proc_single_es2py, proc_if_es2py

    print(
        f"  [3C ES->PY] host_py es={py_coadapt_eval['spanish_ppl']:.2f} | "
        f"raw_swap es={raw_es2py_eval['spanish_ppl']:.2f} (en={raw_es2py_eval['english_fineweb_ppl']:.2f}) | "
        f"procrustes_single es={proc_single_es2py_eval['spanish_ppl']:.2f} (en={proc_single_es2py_eval['english_fineweb_ppl']:.2f}) | "
        f"procrustes_if es={proc_if_es2py_eval['spanish_ppl']:.2f} (en={proc_if_es2py_eval['english_fineweb_ppl']:.2f}) | "
        f"donor_es es={es_coadapt_eval['spanish_ppl']:.2f}",
        flush=True,
    )

    # Reverse direction: Python donor -> Spanish host
    r_in_py2es, r_in_t_py2es, r_out_py2es, diag_py2es = _fit_procrustes_pair(u_es, dx_es, u_py, dx_py)
    raw_py2es = transplant_experts_into_host(es_coadapt, py_coadapt, cold_by_layer)
    proc_single_py2es = transplant_experts_into_host(
        es_coadapt, py_coadapt, cold_by_layer, r_in_by_layer=r_in_py2es, r_out_by_layer=r_in_t_py2es
    )
    proc_if_py2es = transplant_experts_into_host(
        es_coadapt, py_coadapt, cold_by_layer, r_in_by_layer=r_in_py2es, r_out_by_layer=r_out_py2es
    )
    raw_py2es_eval = _eval_three_domain_compact(raw_py2es, eval_bundle, device, focus_slots=cold_by_layer)
    proc_single_py2es_eval = _eval_three_domain_compact(proc_single_py2es, eval_bundle, device, focus_slots=cold_by_layer)
    proc_if_py2es_eval = _eval_three_domain_compact(proc_if_py2es, eval_bundle, device, focus_slots=cold_by_layer)
    del raw_py2es, proc_single_py2es, proc_if_py2es

    print(
        f"  [3C PY->ES] host_es py={es_coadapt_eval['python_ppl']:.2f} | "
        f"raw_swap py={raw_py2es_eval['python_ppl']:.2f} (en={raw_py2es_eval['english_fineweb_ppl']:.2f}) | "
        f"procrustes_single py={proc_single_py2es_eval['python_ppl']:.2f} | "
        f"procrustes_if py={proc_if_py2es_eval['python_ppl']:.2f} | "
        f"donor_py py={py_coadapt_eval['python_ppl']:.2f}",
        flush=True,
    )

    # Bonus diagnostic: 3-Skill Hybrid 16E built from co_adaptive_neurogenesis twins (raw vs Procrustes into base)
    r_in_es2b, _, r_out_es2b, _ = _fit_procrustes_pair(u_base, dx_base, u_es, dx_es)
    r_in_py2b, _, r_out_py2b, _ = _fit_procrustes_pair(u_base, dx_base, u_py, dx_py)
    hybrid_coadapt_raw, _ = build_three_skill_hybrid_16e(
        base_model, es_coadapt, py_coadapt, en_ranked_by_layer=en_ranked_by_layer, cold_indices_by_layer=cold_by_layer
    )
    hybrid_coadapt_proc, _ = build_three_skill_hybrid_16e(
        base_model,
        es_coadapt,
        py_coadapt,
        en_ranked_by_layer=en_ranked_by_layer,
        cold_indices_by_layer=cold_by_layer,
        r_in_es=r_in_es2b,
        r_out_es=r_out_es2b,
        r_in_py=r_in_py2b,
        r_out_py=r_out_py2b,
    )
    three_skill_hybrid["bonus_hybrid_16e_coadapt_raw"] = _eval_three_domain_compact(
        hybrid_coadapt_raw, eval_bundle, device, pools=pools
    )
    three_skill_hybrid["bonus_hybrid_16e_coadapt_procrustes"] = _eval_three_domain_compact(
        hybrid_coadapt_proc, eval_bundle, device, pools=pools
    )

    del base_model, es_coadapt, py_coadapt, hybrid_coadapt_raw, hybrid_coadapt_proc
    gc.collect()
    torch.cuda.empty_cache()

    phase3_res = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "cartridge_swap_frozen_core": cartridge_swap,
        "three_skill_hybrid_16e": three_skill_hybrid,
        "coadaptive_twin_transplant": {
            "spanish_donor_into_python_host": {
                "host_intact_python": py_coadapt_eval,
                "donor_intact_spanish": es_coadapt_eval,
                "raw_swap": raw_es2py_eval,
                "procrustes_single_ortho": proc_single_es2py_eval,
                "procrustes_interface_ortho": proc_if_es2py_eval,
                "layer_alignment_diagnostics": diag_es2py,
            },
            "python_donor_into_spanish_host": {
                "host_intact_spanish": es_coadapt_eval,
                "donor_intact_python": py_coadapt_eval,
                "raw_swap": raw_py2es_eval,
                "procrustes_single_ortho": proc_single_py2es_eval,
                "procrustes_interface_ortho": proc_if_py2es_eval,
                "layer_alignment_diagnostics": diag_py2es,
            },
        },
    }
    out_path.write_text(json.dumps(phase3_res, indent=2), encoding="utf-8")
    print(f"[Phase 3 Done] Wrote {out_path} in {phase3_res['elapsed_sec']:.1f}s", flush=True)
    return phase3_res


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 8: Unseen Skill Expert Packing & Twin MoE Transplanting.")
    p.add_argument("--seed", type=int, default=501)
    p.add_argument(
        "--stage",
        choices=("all", "data", "phase1", "phase2_spanish", "phase2_python", "phase3"),
        default="all",
    )
    p.add_argument("--arm", choices=ARM_IDS, default=None, help="Optional single Phase 2 arm filter.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track8-unseen-skill-packing"),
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
    p.add_argument(
        "--spanish-cache-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-hf/datasets/track8_spanish_tokens"),
    )
    p.add_argument("--phase1-steps", type=int, default=5000)
    p.add_argument("--phase2-steps", type=int, default=5000)
    p.add_argument("--total-schedule-steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--adamw-lr", type=float, default=1e-3)
    p.add_argument("--adamw-wd", type=float, default=0.1)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--aux-coef", type=float, default=0.01)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    return p.parse_args()


def build_eval_bundle(
    *,
    hf_root: Path,
    fineweb_data_dir: Path,
    spanish_cache_dir: Path,
    code_cache_dir: Path,
) -> dict[str, Any]:
    en_probe = torch.load(fineweb_data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    es_probe = torch.load(spanish_cache_dir / "spanish_val_probe.pt", map_location="cpu", weights_only=True)
    py_probe = torch.load(code_cache_dir / "code_val_probe.pt", map_location="cpu", weights_only=True)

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
    wt_ids = prose_corpus.eval_splits.batch_b.input_ids
    return {
        "en_x": en_probe["input_ids"],
        "en_y": en_probe["targets"],
        "es_x": es_probe["input_ids"],
        "es_y": es_probe["targets"],
        "py_x": py_probe["input_ids"],
        "py_y": py_probe["targets"],
        "wt_x": wt_ids[:, :-1],
        "wt_y": wt_ids[:, 1:],
        "ind_batch": ind_splits.batch_b,
    }


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    seed_dir = args.out_dir / f"seed{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # Step 0: Ensure Spanish and Python datasets are cached
    spanish_meta = prepare_spanish_tokens(
        args.spanish_cache_dir, train_tokens=42_000_000, val_tokens=2_000_000, seq_len=args.seq_len
    )
    python_meta = prepare_python_code_tokens(
        args.code_cache_dir, train_tokens=42_000_000, val_tokens=2_000_000, seq_len=args.seq_len
    )
    if args.stage == "data":
        print(f"[Data Stage Done] Spanish & Python caches ready.", flush=True)
        return

    device = resolve_track8_gpu()
    free_gb, total_gb = (x / 1e9 for x in torch.cuda.mem_get_info(0))
    print(f"[GPU] {torch.cuda.get_device_name(0)} | free={free_gb:.2f}GB / total={total_gb:.2f}GB", flush=True)

    prose_tokens = np.memmap(args.fineweb_data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    spanish_tokens = np.memmap(args.spanish_cache_dir / "spanish_train_tokens.bin", dtype=np.uint16, mode="r")
    python_tokens = np.memmap(args.code_cache_dir / "code_train_tokens.bin", dtype=np.uint16, mode="r")
    eval_bundle = build_eval_bundle(
        hf_root=hf_root,
        fineweb_data_dir=args.fineweb_data_dir,
        spanish_cache_dir=args.spanish_cache_dir,
        code_cache_dir=args.code_cache_dir,
    )

    cfg = TinyMoEConfig(seq_len=args.seq_len)
    base_dir = seed_dir / "phase1_base"
    base_ckpt_path = base_dir / f"base_step_{args.phase1_steps:06d}.pt"

    phase1_result: dict[str, Any] | None = None
    if args.stage in ("all", "phase1"):
        phase1_result = run_phase1_english_base(
            seed=args.seed,
            base_dir=base_dir,
            cfg=cfg,
            prose_tokens=prose_tokens,
            eval_bundle=eval_bundle,
            device=device,
            args=args,
        )
        if args.stage == "phase1":
            return

    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"Phase 1 checkpoint missing: {base_ckpt_path}")
    if phase1_result is None and (base_dir / "phase1_result.json").exists():
        phase1_result = json.loads((base_dir / "phase1_result.json").read_text(encoding="utf-8"))

    arms_to_run = (args.arm,) if args.arm is not None else ARM_IDS

    spanish_results: dict[str, Any] = {}
    if args.stage in ("all", "phase2_spanish"):
        base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        for arm_id in arms_to_run:
            spanish_results[arm_id] = train_phase2_arm(
                domain="spanish",
                arm_id=arm_id,
                arm_dir=seed_dir / "spanish" / arm_id,
                base_ckpt=base_ckpt,
                prose_tokens=prose_tokens,
                target_tokens=spanish_tokens,
                eval_bundle=eval_bundle,
                device=device,
                args=args,
            )
        del base_ckpt
        gc.collect()
        if args.stage == "phase2_spanish":
            return

    python_results: dict[str, Any] = {}
    if args.stage in ("all", "phase2_python"):
        base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        for arm_id in arms_to_run:
            python_results[arm_id] = train_phase2_arm(
                domain="python",
                arm_id=arm_id,
                arm_dir=seed_dir / "python" / arm_id,
                base_ckpt=base_ckpt,
                prose_tokens=prose_tokens,
                target_tokens=python_tokens,
                eval_bundle=eval_bundle,
                device=device,
                args=args,
            )
        del base_ckpt
        gc.collect()
        if args.stage == "phase2_python":
            return

    phase3_result: dict[str, Any] | None = None
    if args.stage in ("all", "phase3"):
        phase3_result = run_phase3_twin_transplants(
            seed_dir=seed_dir,
            base_ckpt_path=base_ckpt_path,
            prose_tokens=prose_tokens,
            spanish_tokens=spanish_tokens,
            python_tokens=python_tokens,
            eval_bundle=eval_bundle,
            device=device,
            args=args,
        )

    # Assemble full unified JSON summary from disk so partial/resumed runs always produce complete JSON
    for dom, target_dict in (("spanish", spanish_results), ("python", python_results)):
        for arm_id in ARM_IDS:
            rp = seed_dir / dom / arm_id / "arm_result.json"
            if arm_id not in target_dict and rp.exists():
                target_dict[arm_id] = json.loads(rp.read_text(encoding="utf-8"))
    if phase3_result is None and (seed_dir / "phase3_transplant" / "phase3_results.json").exists():
        phase3_result = json.loads((seed_dir / "phase3_transplant" / "phase3_results.json").read_text(encoding="utf-8"))

    summary = {
        "experiment": "track8_unseen_skill_packing_and_twin_experts",
        "seed": args.seed,
        "config": cfg.to_dict(),
        "datasets": {"spanish": spanish_meta, "python": python_meta},
        "phase1_english_base": phase1_result,
        "phase2_spanish": spanish_results,
        "phase2_python": python_results,
        "phase3_transplant": phase3_result,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    summary_path = seed_dir / "track8_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Track 8 Complete] Wrote {summary_path} in {summary['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
