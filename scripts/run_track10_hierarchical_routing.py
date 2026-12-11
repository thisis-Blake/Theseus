"""Track 10 (Project Theseus): Hierarchical Cartridge Routing — 2-Level Switchboard + Private Local Routers.

Replaces the flat all-vs-all MoE softmax with a 2-level hierarchy:
  - Level 2 (Private Local Router per cartridge c): q^(c)(e | h) = softmax(W^(c) h + b^(c))
      Guarantees exact 0.0 intra-cartridge routing disturbance when appending new cartridges.
  - Level 1 (Top-Level Cartridge Switchboard): P(c | h) = softmax(S(h))
      Exact joint probability conservation: sum_c sum_{e in c} P(c|h) * q^(c)(e|h) == 1.0.
      Exact top-2 active expert dispatch per token (100% FLOP-matched with flat top-2 MoE).

Part 10A — Zero-Weight-Retrain Hierarchical Switchboard on Track 8's 4 Saved Pools (24E = 12 En + 4 Es + 4 Py + 4 Fr):
  (a) Zero-shot LogSumExp & Max Switchboards (0 training)
  (b) Prototype / Cosine-Centroid Switchboard (0 grad steps, 2 KB/cartridge/layer on 1k train tokens/domain)
  (c) Tiny Switchboard-Only Fit (250 steps, 8 x 4 x 512 = 16,384 params; all 24 experts + local routers frozen 0.0 drift)

Part 10B — Native 2-Level Hierarchical Cartridges Trained From Birth (Spanish & French, 5k -> 10k, seed=501):
  - Independently train Spanish and French native hierarchical cartridges ([4 newborn W_down=0 experts +
    1 private 4-way local router + 1 top-level Switchboard trigger vector] on bit-for-bit frozen 12-core base).
  - Snap En 12E + Es 4E + Fr 4E = 20E together with ZERO retraining and compare head-to-head against
    flat-router En 12E + Es 4E + Fr 4E (plus optional 250-step Switchboard-only calibration on native cartridges).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Hardware & allocator hygiene (MUST precede torch import; NEVER use expandable_segments)
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_early_expert_splitting import TinyMoEConfig, evaluate_moe_induction  # noqa: E402
from run_track1_common import FastShuffledTokenStream, cosine_warmup_scale  # noqa: E402
from run_track8_fortification import (  # noqa: E402
    assert_vram_under_cap,
    build_multi_skill_hybrid,
    ce_nats_to_bpb,
    compute_bpt_map,
    evaluate_domains_ppl_bpb,
    fit_router_pool_bias_coord_search,
)
from run_track8_unseen_skill_packing import (  # noqa: E402
    Track8SwiGLUMoELayer,
    Track8TinyMoE,
    Track8TinyMoEBlock,
    _dispatch_swiglu_experts,
    _load_model_from_ckpt,
    build_eval_bundle,
    chunked_lm_head_ce,
    resolve_track8_gpu,
)

from head_census.hygiene import enforce_hf_home  # noqa: E402
from head_census.models.tiny_gpt import _build_rope_cache  # noqa: E402


# ---------------------------------------------------------------------------
# Hierarchical Cartridge MoE Layer (2-Level Switchboard + Private Local Routers)
# ---------------------------------------------------------------------------


class PrivateCartridgePool(nn.Module):
    """Self-contained expert pool: [n_experts SwiGLU FFNs + private n_experts-way local router]."""

    def __init__(
        self,
        name: str,
        n_experts: int,
        d_model: int,
        d_ff: int,
        *,
        trainable: bool = False,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.name = str(name)
        self.n_experts = int(n_experts)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)

        self.local_gate = nn.Parameter(
            torch.empty(self.n_experts, self.d_model, device=device, dtype=torch.float32),
            requires_grad=trainable,
        )
        self.local_bias = nn.Parameter(
            torch.zeros(self.n_experts, device=device, dtype=torch.float32),
            requires_grad=False,
        )
        self.w_gate_up = nn.Parameter(
            torch.empty(self.n_experts, self.d_model, 2 * self.d_ff, device=device, dtype=torch.float32),
            requires_grad=trainable,
        )
        self.w_down = nn.Parameter(
            torch.empty(self.n_experts, self.d_ff, self.d_model, device=device, dtype=torch.float32),
            requires_grad=trainable,
        )

    def local_logits_and_probs(self, flat_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (local_logits (T, n_e), local_probs (T, n_e)) strictly independent of other cartridges."""
        dt = flat_x.dtype
        logits = F.linear(flat_x, self.local_gate.to(dt)) + self.local_bias.to(dt)
        probs = F.softmax(logits.float(), dim=-1)
        return logits.float(), probs


class HierarchicalMoELayer(nn.Module):
    """2-Level Hierarchical MoE Layer: Top-Level Cartridge Switchboard + Private Local Routers.

    Switchboard modes (`sw_mode`):
      - 'lse':        S_c(h) = logsumexp(local_logits_c)
      - 'lse_norm':   S_c(h) = logsumexp(local_logits_c) - log(n_experts_c)  (size-normalized)
      - 'max':        S_c(h) = max(local_logits_c)
      - 'centroid':   S_c(h) = sw_temp * cos(h, sw_centroids[c]) + sw_bias[c]
      - 'linear':     S_c(h) = (sw_weight @ h)_c + sw_bias[c]   (all M cartridges have trigger rows)
      - 'base_zero_linear': S_0(h) = 0.0 (frozen Base reference), S_c(h) = w_c^T h + b_c for c >= 1
                            (each native specialist cartridge carries its own self-contained trigger (w_c, b_c)!)

    Dispatch modes (`dispatch_mode`, ALL strictly <= 2 active experts per token = exact top-2 FLOP parity):
      - 'joint_top2':           top-2 over factorized joint distribution P_hier(c, e) = P_sw(c) * q^(c)(e)
      - 'top2_cart_adaptive':   top-2 cartridges (c1, c2); if P_sw(c1) >= dom_thresh -> top-2 inside c1,
                                else 1 top local expert from c1 + 1 top local expert from c2 (weighted by P_sw)
      - 'base_plus_top1_joint': restrict candidate cartridges to {Base (0), argmax_{c>=1} S_c(h)} and take
                                exact joint_top2 inside {Base, c*} (automatically does 2 Base, 1+1 blend, or 2 Spec)
      - 'base_plus_top1_adaptive': pair Base (0) with c* = argmax_{c>=1} S_c(h); renormalize P_2 = softmax(S_0, S_{c*});
                                   if max(P_2) >= dom_thresh -> top-2 inside winner, else 1 Base + 1 c*
    """

    def __init__(
        self,
        pools: list[PrivateCartridgePool],
        *,
        d_model: int,
        top_k: int = 2,
        sw_mode: str = "max",
        dispatch_mode: str = "joint_top2",
        dom_thresh: float = 0.65,
        sw_temp: float = 10.0,
        sw_trainable: bool = False,
        sw_use_bias: bool = False,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.pools = nn.ModuleList(pools)
        self.d_model = int(d_model)
        self.top_k = int(top_k)
        self.sw_mode = str(sw_mode)
        self.dispatch_mode = str(dispatch_mode)
        self.dom_thresh = float(dom_thresh)
        self.sw_temp = float(sw_temp)

        self.pool_sizes = [p.n_experts for p in pools]
        self.pool_offsets = [0]
        for sz in self.pool_sizes[:-1]:
            self.pool_offsets.append(self.pool_offsets[-1] + sz)
        self.total_experts = int(sum(self.pool_sizes))
        self.n_pools = len(pools)

        # Top-level Switchboard parameters (used by 'linear', 'base_zero_linear', or 'centroid')
        # For 'base_zero_linear', store per-cartridge triggers cleanly in a ParameterList (row 0 unused / 0.0)
        self.sw_weight = nn.Parameter(
            torch.zeros(self.n_pools, self.d_model, device=device, dtype=torch.float32),
            requires_grad=bool(sw_trainable and sw_mode == "linear"),
        )
        self.sw_bias = nn.Parameter(
            torch.zeros(self.n_pools, device=device, dtype=torch.float32),
            requires_grad=bool(sw_trainable and sw_use_bias and sw_mode == "linear"),
        )
        # Self-contained per-cartridge triggers for native hierarchical cartridges ('base_zero_linear')
        self.cart_triggers_w = nn.ParameterList(
            [
                nn.Parameter(
                    torch.zeros(self.d_model, device=device, dtype=torch.float32),
                    requires_grad=bool(sw_trainable and sw_mode == "base_zero_linear" and idx > 0),
                )
                for idx in range(self.n_pools)
            ]
        )
        self.cart_triggers_b = nn.ParameterList(
            [
                nn.Parameter(
                    torch.zeros((), device=device, dtype=torch.float32),
                    requires_grad=bool(sw_trainable and sw_mode == "base_zero_linear" and idx > 0),
                )
                for idx in range(self.n_pools)
            ]
        )
        self.register_buffer(
            "sw_centroids",
            torch.zeros(self.n_pools, self.d_model, device=device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "sw_centroid_origin",
            torch.zeros(self.d_model, device=device, dtype=torch.float32),
            persistent=True,
        )

    def compute_switchboard_and_locals(
        self, flat_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Compute (sw_logits (T, M), sw_probs (T, M), local_probs_list, joint_probs (T, E_total))."""
        local_logits_list: list[torch.Tensor] = []
        local_probs_list: list[torch.Tensor] = []
        for pool in self.pools:
            ll, lp = pool.local_logits_and_probs(flat_x)
            local_logits_list.append(ll)
            local_probs_list.append(lp)

        if self.sw_mode == "lse":
            sw_scores = torch.stack([torch.logsumexp(ll, dim=-1) for ll in local_logits_list], dim=-1)
            sw_logits = sw_scores + self.sw_bias.float().unsqueeze(0)
        elif self.sw_mode == "lse_norm":
            sw_scores = torch.stack(
                [torch.logsumexp(ll, dim=-1) - math.log(float(ll.shape[-1])) for ll in local_logits_list], dim=-1
            )
            sw_logits = sw_scores + self.sw_bias.float().unsqueeze(0)
        elif self.sw_mode == "max":
            sw_scores = torch.stack([ll.max(dim=-1).values for ll in local_logits_list], dim=-1)
            sw_logits = sw_scores + self.sw_bias.float().unsqueeze(0)
        elif self.sw_mode == "centroid":
            x_norm = F.normalize(flat_x.float(), p=2, dim=-1)
            c_norm = F.normalize(self.sw_centroids.float(), p=2, dim=-1)
            sw_logits = self.sw_temp * (x_norm @ c_norm.T) + self.sw_bias.float().unsqueeze(0)
        elif self.sw_mode == "centroid_centered":
            orig = self.sw_centroid_origin.float().unsqueeze(0)
            x_norm = F.normalize(flat_x.float() - orig, p=2, dim=-1)
            c_norm = F.normalize(self.sw_centroids.float() - orig, p=2, dim=-1)
            sw_logits = self.sw_temp * (x_norm @ c_norm.T) + self.sw_bias.float().unsqueeze(0)
        elif self.sw_mode == "linear":
            sw_logits = F.linear(flat_x.float(), self.sw_weight.float()) + self.sw_bias.float().unsqueeze(0)
        elif self.sw_mode == "base_zero_linear":
            cols = [flat_x.new_zeros((flat_x.shape[0],), dtype=torch.float32)]
            xf = flat_x.float()
            for idx in range(1, self.n_pools):
                cols.append(xf @ self.cart_triggers_w[idx].float() + self.cart_triggers_b[idx].float())
            sw_logits = torch.stack(cols, dim=-1)
        else:
            raise ValueError(f"Unknown sw_mode={self.sw_mode!r}")

        sw_probs = F.softmax(sw_logits, dim=-1)  # (T, M), sums to 1.0
        joint_chunks = [sw_probs[:, c : c + 1] * local_probs_list[c] for c in range(self.n_pools)]
        joint_probs = torch.cat(joint_chunks, dim=-1)  # (T, E_total), exact sum == 1.0!
        return sw_logits, sw_probs, local_probs_list, joint_probs

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (moe_out, aux_loss, topk_idx_global (T,2), sw_probs (T,M), joint_probs (T,E))."""
        bsz, seq_len, dim = x.shape
        flat_x = x.reshape(-1, dim)
        n_tok = flat_x.shape[0]
        dt = flat_x.dtype

        sw_logits, sw_probs, local_probs_list, joint_probs = self.compute_switchboard_and_locals(flat_x)

        if self.dispatch_mode == "joint_top2":
            topk_vals, topk_idx = torch.topk(joint_probs, k=self.top_k, dim=-1)
            topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(dt)

        elif self.dispatch_mode == "base_plus_top1_joint":
            # Restrict to {Base (0), best specialist c* >= 1}; exact 2-cartridge renormalized joint_top2
            if self.n_pools == 1:
                topk_vals, topk_idx = torch.topk(joint_probs, k=self.top_k, dim=-1)
                topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(dt)
            else:
                spec_logits = sw_logits[:, 1:]  # (T, M-1)
                best_spec = spec_logits.argmax(dim=-1) + 1  # (T,) in 1..M-1
                # Mask out all cartridges except 0 and best_spec
                allowed_cart = torch.zeros_like(sw_probs, dtype=torch.bool)
                allowed_cart[:, 0] = True
                allowed_cart.scatter_(1, best_spec.unsqueeze(1), True)
                sw_2_logits = sw_logits.masked_fill(~allowed_cart, float("-inf"))
                sw_2_probs = F.softmax(sw_2_logits, dim=-1)
                j2 = torch.cat(
                    [sw_2_probs[:, c : c + 1] * local_probs_list[c] for c in range(self.n_pools)], dim=-1
                )
                topk_vals, topk_idx = torch.topk(j2, k=self.top_k, dim=-1)
                topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(dt)

        elif self.dispatch_mode in ("top2_cart_adaptive", "base_plus_top1_adaptive"):
            if self.dispatch_mode == "top2_cart_adaptive":
                top2_p, top2_c = torch.topk(sw_probs, k=min(2, self.n_pools), dim=-1)
                c1 = top2_c[:, 0]
                c2 = top2_c[:, 1] if self.n_pools >= 2 else top2_c[:, 0]
                p1_raw = top2_p[:, 0]
                p2_raw = top2_p[:, 1] if self.n_pools >= 2 else torch.zeros_like(p1_raw)
                p1_dom_metric = p1_raw
            else:
                # Base (0) + best specialist c* >= 1
                best_spec = sw_logits[:, 1:].argmax(dim=-1) + 1
                s0 = sw_logits[:, 0]
                s_sp = sw_logits.gather(1, best_spec.unsqueeze(1)).squeeze(1)
                pair_probs = F.softmax(torch.stack([s0, s_sp], dim=-1), dim=-1)
                base_wins = pair_probs[:, 0] >= pair_probs[:, 1]
                c1 = torch.where(base_wins, torch.zeros_like(best_spec), best_spec)
                c2 = torch.where(base_wins, best_spec, torch.zeros_like(best_spec))
                p1_raw = torch.where(base_wins, pair_probs[:, 0], pair_probs[:, 1])
                p2_raw = torch.where(base_wins, pair_probs[:, 1], pair_probs[:, 0])
                p1_dom_metric = p1_raw

            # Precompute local top-2 global indices & normalized top-2 local weights for every pool
            local_t2_idx = torch.empty((n_tok, self.n_pools, 2), device=flat_x.device, dtype=torch.long)
            local_t2_w = torch.empty((n_tok, self.n_pools, 2), device=flat_x.device, dtype=torch.float32)
            for c_i, lp in enumerate(local_probs_list):
                lv, li = torch.topk(lp, k=2, dim=-1)
                local_t2_idx[:, c_i, :] = li + self.pool_offsets[c_i]
                local_t2_w[:, c_i, :] = lv / lv.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            idx_row = torch.arange(n_tok, device=flat_x.device)
            dom_mask = p1_dom_metric >= self.dom_thresh  # (T,)
            # Dominant case: top-2 inside c1 with local normalized weights
            dom_idx = local_t2_idx[idx_row, c1, :]  # (T, 2)
            dom_w = local_t2_w[idx_row, c1, :]  # (T, 2)
            # Blend case: top-1 from c1 + top-1 from c2 with Switchboard weights
            blend_idx = torch.stack([local_t2_idx[idx_row, c1, 0], local_t2_idx[idx_row, c2, 0]], dim=-1)
            denom = (p1_raw + p2_raw).clamp_min(1e-9)
            blend_w = torch.stack([p1_raw / denom, p2_raw / denom], dim=-1)

            topk_idx = torch.where(dom_mask.unsqueeze(-1), dom_idx, blend_idx)
            topk_weights = torch.where(dom_mask.unsqueeze(-1), dom_w, blend_w).to(dt)
        else:
            raise ValueError(f"Unknown dispatch_mode={self.dispatch_mode!r}")

        # Concatenate pool expert tensors for fast grouped_mm / unified dispatch
        w_gu_all = torch.cat([p.w_gate_up.to(dt) for p in self.pools], dim=0)
        w_dn_all = torch.cat([p.w_down.to(dt) for p in self.pools], dim=0)
        out = _dispatch_swiglu_experts(flat_x, topk_idx, topk_weights, w_gu_all, w_dn_all, self.total_experts)

        # Hierarchical Switchboard + Local load-balancing aux loss
        # Map topk_idx -> cartridge ID per slot
        cart_of_expert = flat_x.new_empty((self.total_experts,), dtype=torch.long)
        for c_i, (off, sz) in enumerate(zip(self.pool_offsets, self.pool_sizes)):
            cart_of_expert[off : off + sz] = c_i
        topk_cart = cart_of_expert[topk_idx]  # (T, 2)
        one_hot_c = F.one_hot(topk_cart, num_classes=self.n_pools).float()
        f_c = one_hot_c.mean(dim=(0, 1)) * self.n_pools
        p_c = sw_probs.mean(dim=0) * self.n_pools
        aux_sw = (f_c * p_c).mean()

        # Local expert balance inside trainable non-base cartridges (keeps all 4 local experts alive!)
        aux_loc_terms: list[torch.Tensor] = []
        for c_i in range(1, self.n_pools):
            pool = self.pools[c_i]
            if pool.local_gate.requires_grad:
                lp = local_probs_list[c_i]
                top1_loc = lp.argmax(dim=-1)
                f_loc = F.one_hot(top1_loc, num_classes=pool.n_experts).float().mean(dim=0) * pool.n_experts
                p_loc = lp.mean(dim=0) * pool.n_experts
                aux_loc_terms.append((f_loc * p_loc).mean())
        aux_loss = 0.5 * aux_sw + 0.5 * torch.stack(aux_loc_terms).mean() if aux_loc_terms else aux_sw

        return out.view(bsz, seq_len, dim), aux_loss, topk_idx, sw_probs, joint_probs


class Track10HierarchicalBlock(nn.Module):
    def __init__(self, base_block: Track8TinyMoEBlock, hmoe: HierarchicalMoELayer) -> None:
        super().__init__()
        self.ln1 = base_block.ln1
        self.attn = base_block.attn
        self.ln2 = base_block.ln2
        self.moe = hmoe

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
        *,
        return_routing: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        x = x + self.attn(self.ln1(x), rope_cos_sin=rope_cos_sin)
        moe_out, aux_loss, topk_idx, sw_probs, joint_probs = self.moe(self.ln2(x))
        x = x + moe_out
        if return_routing:
            return x, aux_loss, {"topk_idx": topk_idx, "sw_probs": sw_probs, "joint_probs": joint_probs}
        return x, aux_loss


class Track10HierarchicalTinyMoE(nn.Module):
    def __init__(self, base_model: Track8TinyMoE, hmoe_by_layer: list[HierarchicalMoELayer]) -> None:
        super().__init__()
        self.config = base_model.config
        self.wte = base_model.wte
        self.blocks = nn.ModuleList(
            [Track10HierarchicalBlock(base_model.blocks[l], hmoe_by_layer[l]) for l in range(len(base_model.blocks))]
        )
        self.ln_f = base_model.ln_f
        self.lm_head = base_model.lm_head
        if self.config.tie_weights:
            self.lm_head.weight = self.wte.weight

        cos, sin = _build_rope_cache(
            self.config.seq_len,
            self.config.d_head,
            self.config.rope_theta,
            device=base_model.wte.weight.device,
            dtype=torch.float32,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def set_routing_mode(
        self,
        *,
        sw_mode: str | None = None,
        dispatch_mode: str | None = None,
        dom_thresh: float | None = None,
        sw_temp: float | None = None,
    ) -> None:
        for blk in self.blocks:
            if sw_mode is not None:
                blk.moe.sw_mode = sw_mode
            if dispatch_mode is not None:
                blk.moe.dispatch_mode = dispatch_mode
            if dom_thresh is not None:
                blk.moe.dom_thresh = float(dom_thresh)
            if sw_temp is not None:
                blk.moe.sw_temp = float(sw_temp)

    def forward_loss_only(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        n_ce_chunks: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
# Builders & Evaluation Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_hierarchical_from_track8_pools(
    base_model: Track8TinyMoE,
    cartridges: list[tuple[str, Track8TinyMoE]],
    *,
    en_ranked_by_layer: list[list[int]],
    cold_indices_by_layer: list[list[int]],
    n_english_keep: int = 12,
    sw_mode: str = "max",
    dispatch_mode: str = "joint_top2",
    sw_trainable: bool = False,
) -> Track10HierarchicalTinyMoE:
    """Wrap Track 8 base (12E English core) + K saved frozen-core cartridges into Track10HierarchicalTinyMoE."""
    cfg = base_model.config
    dev = next(base_model.parameters()).device

    # Clone base_model cleanly so original is never mutated
    base_clone = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(dev)
    base_clone.load_state_dict({k: v.detach().clone() for k, v in base_model.state_dict().items()})
    for p in base_clone.parameters():
        p.requires_grad_(False)

    hmoe_by_layer: list[HierarchicalMoELayer] = []
    for l_idx in range(cfg.n_layer):
        b_moe = base_clone.blocks[l_idx].moe
        assert isinstance(b_moe, Track8SwiGLUMoELayer)
        cold_4 = list(cold_indices_by_layer[l_idx])
        cold_set = set(cold_4)
        en_keep = [e for e in en_ranked_by_layer[l_idx] if e not in cold_set][:n_english_keep]

        en_pool = PrivateCartridgePool(
            f"english_{n_english_keep}", n_english_keep, cfg.d_model, cfg.d_ff_expert, trainable=False, device=dev
        )
        en_pool.local_gate.data.copy_(b_moe.gate.weight.detach()[en_keep])
        en_pool.local_bias.data.copy_(b_moe.router_bias.detach()[en_keep])
        en_pool.w_gate_up.data.copy_(b_moe.w_gate_up.detach()[en_keep])
        en_pool.w_down.data.copy_(b_moe.w_down.detach()[en_keep])

        layer_pools = [en_pool]
        for cname, cmodel in cartridges:
            c_moe = cmodel.blocks[l_idx].moe
            assert isinstance(c_moe, Track8SwiGLUMoELayer)
            cp = PrivateCartridgePool(cname, len(cold_4), cfg.d_model, cfg.d_ff_expert, trainable=False, device=dev)
            cp.local_gate.data.copy_(c_moe.gate.weight.detach()[cold_4])
            cp.local_bias.data.copy_(c_moe.router_bias.detach()[cold_4])
            cp.w_gate_up.data.copy_(c_moe.w_gate_up.detach()[cold_4])
            cp.w_down.data.copy_(c_moe.w_down.detach()[cold_4])
            layer_pools.append(cp)

        hmoe = HierarchicalMoELayer(
            layer_pools,
            d_model=cfg.d_model,
            top_k=cfg.top_k,
            sw_mode=sw_mode,
            dispatch_mode=dispatch_mode,
            sw_trainable=sw_trainable,
            sw_use_bias=False,
            device=dev,
        )
        hmoe_by_layer.append(hmoe)

    model = Track10HierarchicalTinyMoE(base_clone, hmoe_by_layer).to(dev)
    model.eval()
    return model


@torch.no_grad()
def fit_cosine_centroids_(
    model: Track10HierarchicalTinyMoE,
    cal_x_by_pool_order: list[torch.Tensor],
    device: torch.device,
    *,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Fit 1 cosine-normalized hidden-state centroid per cartridge per layer (2 KB/cartridge, 0 grad steps)."""
    model.eval()
    n_layer = len(model.blocks)
    n_pools = model.blocks[0].moe.n_pools
    assert len(cal_x_by_pool_order) == n_pools
    dev_type = "cuda" if device.type == "cuda" else "cpu"

    # Compute exact pre-MoE normalized hidden states under Base-only routing (or frozen base forward)
    # Using Base-only forward ensures centroids live in the exact shared frozen-core residual stream!
    orig_sw = [blk.moe.sw_mode for blk in model.blocks]
    orig_dp = [blk.moe.dispatch_mode for blk in model.blocks]
    centroids_by_layer = [torch.zeros((n_pools, model.config.d_model), dtype=torch.float64) for _ in range(n_layer)]

    for p_idx, x_cal in enumerate(cal_x_by_pool_order):
        # Advance each domain through its clean {Base (0), pool p_idx} specialist trajectory
        # by setting sw_bias = -1e9 on all other cartridges during centroid collection.
        saved_biases = [blk.moe.sw_bias.detach().clone() for blk in model.blocks]
        for blk in model.blocks:
            blk.moe.sw_mode = "lse"
            blk.moe.dispatch_mode = "joint_top2"
            blk.moe.sw_bias.data.fill_(-1e9)
            blk.moe.sw_bias.data[0] = 0.0
            blk.moe.sw_bias.data[p_idx] = 0.0

        sums = [torch.zeros(model.config.d_model, dtype=torch.float64) for _ in range(n_layer)]
        count = 0
        for i in range(0, x_cal.shape[0], batch_size):
            xb = x_cal[i : i + batch_size].to(device)
            with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                x = model.wte(xb)
                rope = (
                    model.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
                    model.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
                )
                for l_idx, blk in enumerate(model.blocks):
                    x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
                    h = blk.ln2(x)
                    h_unit = F.normalize(h.reshape(-1, h.shape[-1]).float(), p=2, dim=-1)
                    sums[l_idx] += h_unit.sum(dim=0).double().cpu()
                    moe_out, _, _, _, _ = blk.moe(h)
                    x = x + moe_out
            count += int(xb.numel())
        for l_idx in range(n_layer):
            mu = sums[l_idx] / max(1, count)
            mu = mu / mu.norm().clamp_min(1e-12)
            centroids_by_layer[l_idx][p_idx] = mu
            model.blocks[l_idx].moe.sw_bias.data.copy_(saved_biases[l_idx])

    for l_idx, blk in enumerate(model.blocks):
        blk.moe.sw_centroids.copy_(centroids_by_layer[l_idx].to(device=device, dtype=torch.float32))
        blk.moe.sw_centroid_origin.copy_(centroids_by_layer[l_idx].mean(dim=0).to(device=device, dtype=torch.float32))
        blk.moe.sw_mode = orig_sw[l_idx]
        blk.moe.dispatch_mode = orig_dp[l_idx]

    # Measure pairwise centroid cosine similarities (averaged across layers) for diagnostics
    cos_mats = []
    for l_idx in range(n_layer):
        c = centroids_by_layer[l_idx]
        cos_mats.append((c @ c.T).numpy())
    mean_cos = np.mean(cos_mats, axis=0)
    return {
        "bytes_per_cartridge_per_layer": model.config.d_model * 4,
        "mean_pairwise_centroid_cosine": np.round(mean_cos, 4).tolist(),
    }


@torch.no_grad()
def evaluate_hierarchical_suite(
    model: Track10HierarchicalTinyMoE,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    *,
    domains: tuple[tuple[str, str], ...],
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate PPL/BPB on specified domains + WT-2 + Induction + full KxK top-2 routing & Switchboard matrices."""
    was_train = model.training
    model.eval()
    dev_type = "cuda" if device.type == "cuda" else "cpu"

    out: dict[str, Any] = {}
    all_eval_doms = list(domains) + [("wikitext2", "wt")]
    for dom_name, pref in all_eval_doms:
        vx = eval_bundle[f"{pref}_x"]
        vy = eval_bundle[f"{pref}_y"]
        tot_l = 0.0
        tot_t = 0
        for i in range(0, vx.shape[0], batch_size):
            xb = vx[i : i + batch_size].to(device)
            yb = vy[i : i + batch_size].to(device)
            with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                ce, _ = model.forward_loss_only(xb, yb, n_ce_chunks=2)
            n = int(yb.numel())
            tot_l += float(ce.item()) * n
            tot_t += n
        ce_m = tot_l / max(1, tot_t)
        out[dom_name] = {
            "loss": round(ce_m, 5),
            "ppl": round(math.exp(min(ce_m, 20.0)), 3),
            "bpb": round(ce_nats_to_bpb(ce_m, bpt_map[dom_name]), 4),
        }
    out["induction"] = evaluate_moe_induction(model, eval_bundle["ind_batch"], device)

    # Full KxK active top-2 routing matrix AND top-level Switchboard mean probability matrix
    pool_names = [p.name for p in model.blocks[0].moe.pools]
    n_layer = len(model.blocks)
    n_pools = len(pool_names)
    pool_offsets = model.blocks[0].moe.pool_offsets
    pool_sizes = model.blocks[0].moe.pool_sizes
    top_k = float(model.config.top_k)

    route_mat: dict[str, dict[str, float]] = {}
    sw_mat: dict[str, dict[str, float]] = {}

    for dom_name, pref in domains:
        vx = eval_bundle[f"{pref}_x"]
        sel_counts = np.zeros((n_layer, n_pools), dtype=np.float64)
        sw_sums = np.zeros((n_layer, n_pools), dtype=np.float64)
        tot_t = 0
        for i in range(0, vx.shape[0], batch_size):
            xb = vx[i : i + batch_size].to(device)
            n_b = int(xb.numel())
            with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                x = model.wte(xb)
                rope = (
                    model.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
                    model.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
                )
                for l_idx, blk in enumerate(model.blocks):
                    x, _, rt = blk(x, rope, return_routing=True)
                    tk = rt["topk_idx"]
                    swp = rt["sw_probs"]
                    sw_sums[l_idx] += swp.sum(dim=0).float().cpu().numpy()
                    for c_i, (off, sz) in enumerate(zip(pool_offsets, pool_sizes)):
                        sel_counts[l_idx, c_i] += float(((tk >= off) & (tk < off + sz)).sum().item())
            tot_t += n_b
        route_mat[dom_name] = {
            pool_names[c_i]: round(float(np.mean(sel_counts[:, c_i] / (tot_t * top_k))), 4) for c_i in range(n_pools)
        }
        sw_mat[dom_name] = {
            pool_names[c_i]: round(float(np.mean(sw_sums[:, c_i] / tot_t)), 4) for c_i in range(n_pools)
        }

    out["pool_routing_matrix"] = route_mat
    out["switchboard_prob_matrix"] = sw_mat
    if was_train:
        model.train()
    return out


# ---------------------------------------------------------------------------
# Part 10A: Zero-Weight-Retrain Hierarchical Switchboard on 4 Saved Pools (24E)
# ---------------------------------------------------------------------------


def run_part10a(
    *,
    t8_seed_dir: Path,
    t10_seed_dir: Path,
    base_ckpt_path: Path,
    prose_tokens: np.ndarray,
    spanish_tokens: np.ndarray,
    python_tokens: np.ndarray,
    french_tokens: np.ndarray,
    eval_bundle_4d: dict[str, Any],
    bpt_map_4d: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    p10a_dir = t10_seed_dir / "part10a_switchboard_24e"
    p10a_dir.mkdir(parents=True, exist_ok=True)
    out_path = p10a_dir / "part10a_results.json"
    if args.resume and out_path.exists():
        print(f"[Resume | Part 10A] Loaded {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("\n================ [PART 10A: Hierarchical Switchboard on 4 Saved Pools (24E)] ================", flush=True)
    step_tag = "step_010000.pt"
    base_model, base_ckpt = _load_model_from_ckpt(base_ckpt_path, device)
    cfg = base_model.config
    seed = int(base_ckpt["seed"])
    cold_by_layer = base_ckpt["cold_indices_by_layer"]
    en_ranked_by_layer = base_ckpt["en_ranked_by_layer"]

    es_m, _ = _load_model_from_ckpt(t8_seed_dir / "spanish" / "frozen_core_packing" / step_tag, device)
    py_m, _ = _load_model_from_ckpt(t8_seed_dir / "python" / "frozen_core_packing" / step_tag, device)
    fr_m, _ = _load_model_from_ckpt(t8_seed_dir / "french" / "frozen_core_packing" / step_tag, device)

    carts = [("spanish_4", es_m), ("python_4", py_m), ("french_4", fr_m)]
    doms_4 = (("english", "en"), ("spanish", "es"), ("python", "py"), ("french", "fr"))

    # Reference: Prompt 1 Flat 24E (uncalibrated & 4-scalar bias-calibrated, loaded or re-evaluated)
    p3_path = t8_seed_dir / "fortification" / "priority3_french_and_4skill_hybrids.json"
    p3_json = json.loads(p3_path.read_text(encoding="utf-8"))
    flat_24e_ref = {
        "flat_24e_zero_shot": p3_json["hybrids_4skill"]["full_core_24e"]["before_bias"],
        "flat_24e_4scalar_bias": p3_json["hybrids_4skill"]["full_core_24e"]["after_bias"],
    }

    hmodel = build_hierarchical_from_track8_pools(
        base_model,
        carts,
        en_ranked_by_layer=en_ranked_by_layer,
        cold_indices_by_layer=cold_by_layer,
        n_english_keep=12,
        sw_mode="lse",
        dispatch_mode="top2_cart_adaptive",
        sw_trainable=False,
    )

    # --- 10A(a): Zero-shot LogSumExp & Max Switchboards (0 training) ---
    print("[10A-a] Zero-shot LogSumExp & Max Switchboards (0 training)...", flush=True)
    part_a: dict[str, Any] = {}
    for label, sw_m, dp_m, dt_th in (
        ("lse_top2_cart_adaptive", "lse", "top2_cart_adaptive", 0.65),
        ("lse_norm_joint_top2", "lse_norm", "joint_top2", 0.65),
        ("max_joint_top2", "max", "joint_top2", 0.65),
        ("max_top2_cart_adaptive", "max", "top2_cart_adaptive", 0.65),
        ("max_base_plus_top1_joint", "max", "base_plus_top1_joint", 0.65),
    ):
        hmodel.set_routing_mode(sw_mode=sw_m, dispatch_mode=dp_m, dom_thresh=dt_th)
        ev = evaluate_hierarchical_suite(hmodel, eval_bundle_4d, bpt_map_4d, device, domains=doms_4)
        part_a[label] = ev
        print(
            f"  [10A-a | {label:26s}] EN={ev['english']['ppl']:5.2f} ES={ev['spanish']['ppl']:5.2f} "
            f"PY={ev['python']['ppl']:5.2f} FR={ev['french']['ppl']:5.2f} | "
            f"en_leak={(1-ev['pool_routing_matrix']['english']['english_12'])*100:4.1f}% "
            f"es->fr={ev['pool_routing_matrix']['spanish']['french_4']*100:4.1f}% "
            f"fr->es={ev['pool_routing_matrix']['french']['spanish_4']*100:4.1f}%",
            flush=True,
        )

    # --- 10A(b): Prototype / Cosine-Centroid Switchboard (0 grad steps, 2 KB/cartridge/layer) ---
    print("[10A-b] Cosine-Centroid Switchboard (0 grad steps, 1k unlabeled train tokens/domain)...", flush=True)
    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    es_stream = FastShuffledTokenStream(spanish_tokens, cfg.seq_len, order_seed=seed * 1000 + 101)
    py_stream = FastShuffledTokenStream(python_tokens, cfg.seq_len, order_seed=seed * 1000 + 202)
    fr_stream = FastShuffledTokenStream(french_tokens, cfg.seq_len, order_seed=seed * 1000 + 303)

    cal_seqs = [
        torch.from_numpy(prose_stream.fetch_sequences(1000, 4).copy()),
        torch.from_numpy(es_stream.fetch_sequences(1000, 4).copy()),
        torch.from_numpy(py_stream.fetch_sequences(1000, 4).copy()),
        torch.from_numpy(fr_stream.fetch_sequences(1000, 4).copy()),
    ]
    # Fit centroids under flat/lse forward (exact frozen base stream representation)
    hmodel.set_routing_mode(sw_mode="lse", dispatch_mode="joint_top2")
    centroid_meta = fit_cosine_centroids_(hmodel, [c[:, :-1] for c in cal_seqs], device)

    # Pick best temperature zero-grad on the exact same 1k train calibration tokens
    best_temp = 15.0
    best_cal_loss = float("inf")
    temp_grid = (5.0, 10.0, 15.0, 20.0, 30.0, 45.0)
    hmodel.set_routing_mode(sw_mode="centroid", dispatch_mode="joint_top2")
    for temp in temp_grid:
        hmodel.set_routing_mode(sw_temp=temp)
        losses_t = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for cs in cal_seqs:
                ce, _ = hmodel.forward_loss_only(cs[:, :-1].to(device), cs[:, 1:].to(device), n_ce_chunks=2)
                losses_t.append(float(ce.item()))
        m_l = float(np.mean(losses_t))
        if m_l < best_cal_loss:
            best_cal_loss = m_l
            best_temp = temp

    part_b: dict[str, Any] = {
        "centroid_meta": centroid_meta,
        "selected_temp_zero_grad": best_temp,
        "cal_tokens_per_domain": 1024,
    }
    for label, sw_m, dp_m in (
        ("centroid_joint_top2", "centroid", "joint_top2"),
        ("centroid_base_plus_top1_joint", "centroid", "base_plus_top1_joint"),
        ("centroid_top2_cart_adaptive", "centroid", "top2_cart_adaptive"),
        ("centroid_base_plus_top1_adaptive", "centroid", "base_plus_top1_adaptive"),
        ("centroid_centered_base_plus_top1", "centroid_centered", "base_plus_top1_adaptive"),
        ("centroid_centered_top2_adaptive", "centroid_centered", "top2_cart_adaptive"),
    ):
        hmodel.set_routing_mode(sw_mode=sw_m, dispatch_mode=dp_m, sw_temp=best_temp, dom_thresh=0.65)
        ev = evaluate_hierarchical_suite(hmodel, eval_bundle_4d, bpt_map_4d, device, domains=doms_4)
        part_b[label] = ev
        print(
            f"  [10A-b | {label:32s}] EN={ev['english']['ppl']:5.2f} ES={ev['spanish']['ppl']:5.2f} "
            f"PY={ev['python']['ppl']:5.2f} FR={ev['french']['ppl']:5.2f} | "
            f"en_leak={(1-ev['pool_routing_matrix']['english']['english_12'])*100:4.1f}% "
            f"es->fr={ev['pool_routing_matrix']['spanish']['french_4']*100:4.1f}% "
            f"fr->es={ev['pool_routing_matrix']['french']['spanish_4']*100:4.1f}%",
            flush=True,
        )

    # --- 10A(c): Tiny Switchboard-Only Fit (250 steps, 8 x 4 x 512 = 16,384 params, all 24E + local routers frozen!) ---
    # Note: Since all 24 experts are already trained & frozen, use pure CE (aux=0.0) so we do NOT artificially
    # push English 12E down toward 25% load when Spanish/Python/French tokens share English core experts!
    print("[10A-c] Tiny Switchboard-Only Fit (250 steps, 16,384 params, pure CE, all 24E + local routers frozen)...", flush=True)
    del hmodel
    gc.collect()
    torch.cuda.empty_cache()

    sw_model = build_hierarchical_from_track8_pools(
        base_model,
        carts,
        en_ranked_by_layer=en_ranked_by_layer,
        cold_indices_by_layer=cold_by_layer,
        n_english_keep=12,
        sw_mode="linear",
        dispatch_mode="joint_top2",
        sw_trainable=True,
    )
    # Set fixed non-trainable size-prior log(|E_c|) = [log(12), log(4), log(4), log(4)] on sw_bias so
    # step-0 joint_top2 starts with exact uniform expert prior across all 24 experts (trainable params still exact 16,384!)
    size_prior = torch.tensor([math.log(12.0), math.log(4.0), math.log(4.0), math.log(4.0)], device=device)
    for blk in sw_model.blocks:
        blk.moe.sw_bias.data.copy_(size_prior)
    # Snapshot ALL frozen weights (everything except sw_weight) for strict bit-for-bit verification
    frozen_snap = {
        k: v.detach().cpu().clone() for k, v in sw_model.named_parameters() if not v.requires_grad
    }
    sw_params = [p for p in sw_model.parameters() if p.requires_grad]
    n_sw_params = int(sum(p.numel() for p in sw_params))
    assert n_sw_params == cfg.n_layer * 4 * cfg.d_model, f"Expected 16384 sw params, got {n_sw_params}"

    torch.cuda.reset_peak_memory_stats(device)
    opt = torch.optim.AdamW(sw_params, lr=5e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    sw_steps = args.sw_fit_steps
    sw_warmup = max(1, sw_steps // 10)
    micro_batch = args.micro_batch  # 16 = 4 seqs per domain per micro-batch!
    grad_accum = args.grad_accum  # 4 -> 64 seqs = 16 per domain per step!
    per_dom_mb = micro_batch // 4
    assert per_dom_mb * 4 == micro_batch

    streams = [prose_stream, es_stream, py_stream, fr_stream]
    cursors = [int(base_ckpt["p_cur"]) + 50_000, 50_000, 50_000, 50_000]  # fresh disjoint offset
    t_sw0 = time.perf_counter()
    sw_model.train()
    sw_history: list[dict[str, Any]] = []

    for step in range(1, sw_steps + 1):
        lr_now = 5e-3 * cosine_warmup_scale(step, sw_steps, sw_warmup, 0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        dom_chunks = []
        for d_i in range(4):
            ch = streams[d_i].fetch_sequences(cursors[d_i], grad_accum * per_dom_mb)
            cursors[d_i] += grad_accum * per_dom_mb
            dom_chunks.append(ch)

        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        aux_acc = 0.0
        for mb in range(grad_accum):
            s = mb * per_dom_mb
            e = s + per_dom_mb
            mb_arr = np.concatenate([dc[s:e] for dc in dom_chunks], axis=0)
            xb = torch.from_numpy(mb_arr[:, :-1].copy()).to(device, non_blocking=True)
            yb = torch.from_numpy(mb_arr[:, 1:].copy()).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce_l, aux_l = sw_model.forward_loss_only(xb, yb, n_ce_chunks=8)
                # Pure CE on Switchboard-only fit (no artificial 25% penalty on English 12E!)
                loss = ce_l / float(grad_accum)
            loss.backward()
            ce_acc += float(ce_l.item()) / float(grad_accum)
            aux_acc += float(aux_l.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(sw_params, 1.0)
        opt.step()

        if step in (50, 125, sw_steps):
            peak_gb = assert_vram_under_cap(device, f"10A-c@step{step}")
            sw_history.append(
                {"step": step, "train_ce": round(ce_acc, 4), "aux": round(aux_acc, 4), "peak_vram_gb": round(peak_gb, 3)}
            )
            print(
                f"  [10A-c Switchboard] step {step:3d}/{sw_steps} | ce={ce_acc:.4f} aux={aux_acc:.3f} | "
                f"vram={peak_gb:.2f}GB | {time.perf_counter()-t_sw0:.1f}s",
                flush=True,
            )

    sw_model.eval()
    # Strict bit-for-bit verification that ALL 24 experts & ALL 24 local routers stayed 0.0 drift!
    max_frozen_drift = 0.0
    for k, v0 in frozen_snap.items():
        cur_v = dict(sw_model.named_parameters())[k].detach().cpu()
        max_frozen_drift = max(max_frozen_drift, float((cur_v - v0).abs().max().item()))
    if max_frozen_drift != 0.0:
        raise RuntimeError(f"10A-c Switchboard fit drifted on frozen weights: {max_frozen_drift}")

    part_c: dict[str, Any] = {
        "trainable_params": n_sw_params,
        "steps": sw_steps,
        "elapsed_sec": round(time.perf_counter() - t_sw0, 2),
        "peak_vram_gb": round(assert_vram_under_cap(device, "10A-c@end"), 3),
        "max_frozen_weight_drift": max_frozen_drift,
        "bit_for_bit_frozen_experts_and_locals": (max_frozen_drift == 0.0),
        "history": sw_history,
    }
    for label, dp_m in (
        ("sw_fit_joint_top2", "joint_top2"),
        ("sw_fit_base_plus_top1_joint", "base_plus_top1_joint"),
        ("sw_fit_top2_cart_adaptive", "top2_cart_adaptive"),
    ):
        sw_model.set_routing_mode(dispatch_mode=dp_m, dom_thresh=0.65)
        ev = evaluate_hierarchical_suite(sw_model, eval_bundle_4d, bpt_map_4d, device, domains=doms_4)
        part_c[label] = ev
        print(
            f"  [10A-c | {label:28s}] EN={ev['english']['ppl']:5.2f} ES={ev['spanish']['ppl']:5.2f} "
            f"PY={ev['python']['ppl']:5.2f} FR={ev['french']['ppl']:5.2f} | "
            f"en_leak={(1-ev['pool_routing_matrix']['english']['english_12'])*100:4.1f}% "
            f"es->fr={ev['pool_routing_matrix']['spanish']['french_4']*100:4.1f}% "
            f"fr->es={ev['pool_routing_matrix']['french']['spanish_4']*100:4.1f}%",
            flush=True,
        )

    torch.save(
        {
            "sw_weights": [blk.moe.sw_weight.detach().cpu() for blk in sw_model.blocks],
            "steps": sw_steps,
            "trainable_params": n_sw_params,
        },
        p10a_dir / "switchboard_24e_250steps.pt",
    )

    del sw_model, base_model, es_m, py_m, fr_m, opt
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "stage": "part10a_zero_weight_retrain_switchboard_24e",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bytes_per_token_4d": bpt_map_4d,
        "flat_24e_reference": flat_24e_ref,
        "part_a_zero_shot": part_a,
        "part_b_cosine_centroid": part_b,
        "part_c_tiny_switchboard_fit": part_c,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Part 10A Complete] Wrote {out_path} in {res['elapsed_sec']:.1f}s", flush=True)
    return res


# ---------------------------------------------------------------------------
# Part 10B: Native 2-Level Hierarchical Cartridges Trained From Birth (Spanish & French)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_native_hierarchical_cartridge_model(
    base_model: Track8TinyMoE,
    cold_indices_by_layer: list[list[int]],
    en_ranked_by_layer: list[list[int]],
    cal_en: torch.Tensor,
    *,
    cart_name: str,
    seed: int,
) -> tuple[Track10HierarchicalTinyMoE, list[nn.Parameter], dict[str, Any]]:
    """Build native 2-level hierarchical model on bit-for-bit frozen 12-core base:
      - Pool 0: 12 frozen English core experts + 12 frozen local router rows (S_0 = 0.0 reference)
      - Pool 1: 4 newborn orthogonal W_gate_up, W_down=0 experts + 4-way private local router +
                1 top-level Switchboard trigger vector (w_c, b_c) initialized below English top-2 margin
                so dCE_birth == 0.000000 exact!
    """
    cfg = base_model.config
    dev = next(base_model.parameters()).device

    base_clone = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(dev)
    base_clone.load_state_dict({k: v.detach().clone() for k, v in base_model.state_dict().items()})
    for p in base_clone.parameters():
        p.requires_grad_(False)

    # Measure evicted 12-core base CE & capture per-layer pre-MoE hidden states on cal_en
    for l_idx, blk in enumerate(base_clone.blocks):
        for c in cold_indices_by_layer[l_idx]:
            blk.moe.eval_mute_mask[int(c)] = True
    base_clone.eval()
    x_cal = cal_en[:, :-1]
    y_cal = cal_en[:, 1:]

    tot_l = 0.0
    tot_t = 0
    h_bufs: list[list[torch.Tensor]] = [[] for _ in range(cfg.n_layer)]
    for i in range(0, x_cal.shape[0], 8):
        xb = x_cal[i : i + 8].to(dev)
        yb = y_cal[i : i + 8].to(dev)
        x = base_clone.wte(xb)
        rope = (
            base_clone.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
            base_clone.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
        )
        for l_idx, blk in enumerate(base_clone.blocks):
            x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
            h_in = blk.ln2(x)
            h_bufs[l_idx].append(h_in.reshape(-1, h_in.shape[-1]).detach().float().cpu())
            moe_out, _, _, _ = blk.moe(h_in)
            x = x + moe_out
        ce_b = chunked_lm_head_ce(base_clone.ln_f(x), base_clone.lm_head.weight, yb, n_chunks=4)
        n = int(yb.numel())
        tot_l += float(ce_b.item()) * n
        tot_t += n
    ce_evicted_12e = tot_l / max(1, tot_t)
    h_by_layer = [torch.cat(b, dim=0) for b in h_bufs]
    base_clone.clear_eval_mute_masks()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    hmoe_by_layer: list[HierarchicalMoELayer] = []
    trainable_params: list[nn.Parameter] = []

    for l_idx in range(cfg.n_layer):
        b_moe = base_clone.blocks[l_idx].moe
        assert isinstance(b_moe, Track8SwiGLUMoELayer)
        cold_4 = list(cold_indices_by_layer[l_idx])
        cold_set = set(cold_4)
        en_12 = [e for e in en_ranked_by_layer[l_idx] if e not in cold_set]
        assert len(en_12) == 12 and len(cold_4) == 4

        en_pool = PrivateCartridgePool("english_12", 12, cfg.d_model, cfg.d_ff_expert, trainable=False, device=dev)
        en_pool.local_gate.data.copy_(b_moe.gate.weight.detach()[en_12])
        en_pool.local_bias.data.copy_(b_moe.router_bias.detach()[en_12])
        en_pool.w_gate_up.data.copy_(b_moe.w_gate_up.detach()[en_12])
        en_pool.w_down.data.copy_(b_moe.w_down.detach()[en_12])

        # Newborn 4-expert private cartridge pool: orthogonal W_gate_up, W_down=0, tiny orthogonal local router
        cart_pool = PrivateCartridgePool(cart_name, 4, cfg.d_model, cfg.d_ff_expert, trainable=True, device=dev)
        core_gu_norm = float(en_pool.w_gate_up.detach().float().norm(dim=(1, 2)).mean().clamp_min(1e-6).item())
        for s in range(4):
            q = torch.empty((cfg.d_model, 2 * cfg.d_ff_expert), dtype=torch.float32)
            nn.init.orthogonal_(q, generator=gen)
            q = q * (core_gu_norm / max(float(q.norm().item()), 1e-8))
            cart_pool.w_gate_up.data[s].copy_(q.to(device=dev))
        cart_pool.w_down.data.zero_()
        # Small symmetry-breaking orthogonal local router (starts near uniform 4-way split = 0.25 each!)
        loc_g = torch.empty((4, cfg.d_model), dtype=torch.float32)
        nn.init.orthogonal_(loc_g, generator=gen)
        loc_g = loc_g * 0.02
        cart_pool.local_gate.data.copy_(loc_g.to(device=dev))
        cart_pool.local_bias.data.zero_()

        hmoe = HierarchicalMoELayer(
            [en_pool, cart_pool],
            d_model=cfg.d_model,
            top_k=cfg.top_k,
            sw_mode="base_zero_linear",
            dispatch_mode="joint_top2",
            sw_trainable=True,
            sw_use_bias=True,
            device=dev,
        )

        # Compute exact safe negative initial bias b_c so on cal_en:
        #   P_sw(1) * max(q_cart) < P_sw(0) * q_base_2nd  for 100% of tokens => exact dCE_birth == 0.000000!
        H_l = h_by_layer[l_idx].to(dev)
        _, q_base = en_pool.local_logits_and_probs(H_l)
        _, q_cart = cart_pool.local_logits_and_probs(H_l)
        q_base_2nd = q_base.topk(2, dim=-1).values[:, 1]
        q_cart_1st = q_cart.max(dim=-1).values
        # Condition: exp(b_c) * q_cart_1st < q_base_2nd  <=>  b_c < min_t log(q_base_2nd / q_cart_1st)
        log_ratio_min = float(torch.log((q_base_2nd.clamp_min(1e-6)) / q_cart_1st.clamp_min(1e-6)).min().item())
        init_b = min(-2.0, log_ratio_min - 0.15)
        hmoe.cart_triggers_w[1].data.zero_()
        hmoe.cart_triggers_b[1].data.fill_(init_b)

        trainable_params.extend(
            [
                cart_pool.local_gate,
                cart_pool.w_gate_up,
                cart_pool.w_down,
                hmoe.cart_triggers_w[1],
                hmoe.cart_triggers_b[1],
            ]
        )
        hmoe_by_layer.append(hmoe)
        del H_l, q_base, q_cart

    model = Track10HierarchicalTinyMoE(base_clone, hmoe_by_layer).to(dev)
    model.eval()

    # Verify exact dCE_birth == 0.000000 on cal_en
    tot_l2 = 0.0
    tot_t2 = 0
    for i in range(0, x_cal.shape[0], 8):
        xb = x_cal[i : i + 8].to(dev)
        yb = y_cal[i : i + 8].to(dev)
        ce_b, _ = model.forward_loss_only(xb, yb, n_ce_chunks=4)
        n = int(yb.numel())
        tot_l2 += float(ce_b.item()) * n
        tot_t2 += n
    ce_birth = tot_l2 / max(1, tot_t2)

    birth_info = {
        "ce_evicted_12e": round(ce_evicted_12e, 6),
        "ce_native_hier_birth": round(ce_birth, 6),
        "dCE_birth_nats": round(ce_birth - ce_evicted_12e, 6),
        "init_switchboard_biases": [round(float(blk.moe.cart_triggers_b[1].item()), 4) for blk in model.blocks],
        "trainable_params": int(sum(p.numel() for p in trainable_params)),
    }
    return model, trainable_params, birth_info


def save_native_cartridge_checkpoint(
    model: Track10HierarchicalTinyMoE,
    ckpt_path: Path,
    *,
    domain: str,
    seed: int,
    step: int,
    cold_indices_by_layer: list[list[int]],
    en_ranked_by_layer: list[list[int]],
) -> None:
    """Save self-contained native hierarchical cartridge (Pool 1 + trigger vector per layer)."""
    cart_layers: list[dict[str, torch.Tensor]] = []
    for blk in model.blocks:
        p1 = blk.moe.pools[1]
        cart_layers.append(
            {
                "local_gate": p1.local_gate.detach().cpu(),
                "local_bias": p1.local_bias.detach().cpu(),
                "w_gate_up": p1.w_gate_up.detach().cpu(),
                "w_down": p1.w_down.detach().cpu(),
                "trigger_w": blk.moe.cart_triggers_w[1].detach().cpu(),
                "trigger_b": blk.moe.cart_triggers_b[1].detach().cpu(),
            }
        )
    torch.save(
        {
            "config": model.config.to_dict(),
            "domain": domain,
            "seed": seed,
            "step": step,
            "cold_indices_by_layer": cold_indices_by_layer,
            "en_ranked_by_layer": en_ranked_by_layer,
            "cart_layers": cart_layers,
        },
        ckpt_path,
    )


@torch.no_grad()
def assemble_native_hierarchical_hybrid(
    base_model: Track8TinyMoE,
    cart_ckpts: list[tuple[str, dict[str, Any]]],
    *,
    en_ranked_by_layer: list[list[int]],
    cold_indices_by_layer: list[list[int]],
    dispatch_mode: str = "joint_top2",
) -> Track10HierarchicalTinyMoE:
    """Snap frozen Base 12E + K independently trained native hierarchical cartridges with ZERO retraining!"""
    cfg = base_model.config
    dev = next(base_model.parameters()).device
    base_clone = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(dev)
    base_clone.load_state_dict({k: v.detach().clone() for k, v in base_model.state_dict().items()})
    for p in base_clone.parameters():
        p.requires_grad_(False)

    hmoe_by_layer: list[HierarchicalMoELayer] = []
    for l_idx in range(cfg.n_layer):
        b_moe = base_clone.blocks[l_idx].moe
        assert isinstance(b_moe, Track8SwiGLUMoELayer)
        cold_set = set(cold_indices_by_layer[l_idx])
        en_12 = [e for e in en_ranked_by_layer[l_idx] if e not in cold_set]

        en_pool = PrivateCartridgePool("english_12", 12, cfg.d_model, cfg.d_ff_expert, trainable=False, device=dev)
        en_pool.local_gate.data.copy_(b_moe.gate.weight.detach()[en_12])
        en_pool.local_bias.data.copy_(b_moe.router_bias.detach()[en_12])
        en_pool.w_gate_up.data.copy_(b_moe.w_gate_up.detach()[en_12])
        en_pool.w_down.data.copy_(b_moe.w_down.detach()[en_12])

        layer_pools = [en_pool]
        for cname, ck in cart_ckpts:
            cl = ck["cart_layers"][l_idx]
            cp = PrivateCartridgePool(cname, cl["w_down"].shape[0], cfg.d_model, cfg.d_ff_expert, trainable=False, device=dev)
            cp.local_gate.data.copy_(cl["local_gate"].to(dev))
            cp.local_bias.data.copy_(cl["local_bias"].to(dev))
            cp.w_gate_up.data.copy_(cl["w_gate_up"].to(dev))
            cp.w_down.data.copy_(cl["w_down"].to(dev))
            layer_pools.append(cp)

        hmoe = HierarchicalMoELayer(
            layer_pools,
            d_model=cfg.d_model,
            top_k=cfg.top_k,
            sw_mode="base_zero_linear",
            dispatch_mode=dispatch_mode,
            sw_trainable=False,
            device=dev,
        )
        for idx, (_, ck) in enumerate(cart_ckpts, start=1):
            cl = ck["cart_layers"][l_idx]
            hmoe.cart_triggers_w[idx].data.copy_(cl["trigger_w"].to(dev))
            hmoe.cart_triggers_b[idx].data.copy_(cl["trigger_b"].to(dev))
        hmoe_by_layer.append(hmoe)

    hybrid = Track10HierarchicalTinyMoE(base_clone, hmoe_by_layer).to(dev)
    hybrid.eval()
    return hybrid


def train_native_hierarchical_cartridge(
    *,
    domain: str,
    arm_dir: Path,
    base_ckpt: dict[str, Any],
    prose_tokens: np.ndarray,
    target_tokens: np.ndarray,
    eval_bundle_4d: dict[str, Any],
    bpt_map_4d: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / "arm_result.json"
    end_step = args.phase1_steps + args.phase2_steps
    ckpt_path = arm_dir / f"native_hier_step_{end_step:06d}.pt"

    if args.resume and result_path.exists() and ckpt_path.exists():
        print(f"[Resume | 10B | {domain} | native_hier] Loaded {result_path}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    cfg = TinyMoEConfig(**base_ckpt["config"])
    seed = int(base_ckpt["seed"])
    cold_by_layer = base_ckpt["cold_indices_by_layer"]
    en_ranked_by_layer = base_ckpt["en_ranked_by_layer"]
    domain_salt = 101 if domain == "spanish" else 303

    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    target_stream = FastShuffledTokenStream(target_tokens, cfg.seq_len, order_seed=seed * 1000 + domain_salt)
    cal_en = torch.from_numpy(prose_stream.fetch_sequences(0, 64).copy())

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gc.collect()
    torch.cuda.empty_cache()

    base_model = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(device=device, dtype=torch.float32)
    base_model.load_state_dict({k: v.clone() for k, v in base_ckpt["state_dict"].items()})
    torch.cuda.reset_peak_memory_stats(device)

    model, trainable_params, birth_info = build_native_hierarchical_cartridge_model(
        base_model,
        cold_by_layer,
        en_ranked_by_layer,
        cal_en,
        cart_name=f"{domain}_4",
        seed=seed * 1000 + domain_salt + 19,
    )
    frozen_snap = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if not v.requires_grad}

    decay = [p for p in trainable_params if p.ndim >= 2]
    no_decay = [p for p in trainable_params if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.adamw_wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.adamw_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    micro_batch = args.micro_batch
    grad_accum = args.grad_accum
    eff_batch = micro_batch * grad_accum
    half_mb = micro_batch // 2
    tokens_per_step = eff_batch * cfg.seq_len
    start_step = args.phase1_steps
    total_phase2 = args.phase2_steps
    local_warmup = 500
    log_local_steps = {250, 500, 1500, 3000, total_phase2}

    print(
        f"\n=== [Track 10B Native Hierarchical | {domain:7s}] steps={start_step}->{end_step} "
        f"trainable={birth_info['trainable_params']/1e6:.2f}M | dCE_birth={birth_info['dCE_birth_nats']:+.6f} ===",
        flush=True,
    )

    p_cur = int(base_ckpt["p_cur"])
    t_cur = 0
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()

    doms_eval = (("english", "en"), ("spanish", "es"), ("french", "fr"))
    tgt_pref = "es" if domain == "spanish" else "fr"

    for local_step in range(1, total_phase2 + 1):
        global_step = start_step + local_step
        local_lr = args.adamw_lr * cosine_warmup_scale(local_step, total_phase2, local_warmup, args.min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = local_lr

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
            xb = torch.from_numpy(mb_chunk[:, :-1].copy()).to(device, non_blocking=True)
            yb = torch.from_numpy(mb_chunk[:, 1:].copy()).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce_l, aux_l = model.forward_loss_only(xb, yb, n_ce_chunks=8)
                loss = (ce_l + args.aux_coef * aux_l) / float(grad_accum)
            loss.backward()
            ce_accum += float(ce_l.item()) / float(grad_accum)
            aux_accum += float(aux_l.item()) / float(grad_accum)

        if not math.isfinite(ce_accum):
            raise RuntimeError(f"Track 10B {domain} diverged at step {global_step}")
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if local_step == 1 or local_step in log_local_steps:
            peak_gb = assert_vram_under_cap(device, f"track10b/{domain}@step{global_step}")

        if local_step in log_local_steps:
            ev_s = evaluate_hierarchical_suite(
                model, eval_bundle_4d, bpt_map_4d, device, domains=(("english", "en"), (domain, tgt_pref))
            )
            model.train()
            elapsed = time.perf_counter() - t0
            tok_s = (local_step * tokens_per_step) / max(elapsed, 1e-6)
            peak_gb = assert_vram_under_cap(device, f"track10b/{domain}@log{global_step}")
            history.append(
                {
                    "global_step": global_step,
                    "local_step": local_step,
                    "english_val_ppl": ev_s["english"]["ppl"],
                    "target_val_ppl": ev_s[domain]["ppl"],
                    "p_cart_given_target": ev_s["pool_routing_matrix"][domain][f"{domain}_4"],
                    "p_cart_given_english": ev_s["pool_routing_matrix"]["english"][f"{domain}_4"],
                    "aux_loss": round(aux_accum, 4),
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [10B | {domain:7s}] step {global_step:5d}/{end_step} | "
                f"en={ev_s['english']['ppl']:5.2f} {tgt_pref}={ev_s[domain]['ppl']:5.2f} | "
                f"rt({tgt_pref}/en)={ev_s['pool_routing_matrix'][domain][f'{domain}_4']*100:4.1f}%/"
                f"{ev_s['pool_routing_matrix']['english'][f'{domain}_4']*100:4.1f}% | "
                f"{tok_s/1e3:.1f}k tok/s | vram={peak_gb:.2f}GB | {elapsed:.0f}s",
                flush=True,
            )

    model.eval()
    max_frozen_drift = 0.0
    named_now = dict(model.named_parameters())
    for k, v0 in frozen_snap.items():
        max_frozen_drift = max(max_frozen_drift, float((named_now[k].detach().cpu() - v0).abs().max().item()))
    if max_frozen_drift != 0.0:
        raise RuntimeError(f"Track 10B {domain} drifted on frozen core: {max_frozen_drift}")

    eval_out = evaluate_hierarchical_suite(model, eval_bundle_4d, bpt_map_4d, device, domains=doms_eval)
    save_native_cartridge_checkpoint(
        model,
        ckpt_path,
        domain=domain,
        seed=seed,
        step=end_step,
        cold_indices_by_layer=cold_by_layer,
        en_ranked_by_layer=en_ranked_by_layer,
    )

    result = {
        "domain": domain,
        "seed": seed,
        "trainable_params": birth_info["trainable_params"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(assert_vram_under_cap(device, f"track10b/{domain}@end"), 3),
        "birth": birth_info,
        "max_frozen_core_drift": max_frozen_drift,
        "bit_for_bit_exact_frozen_core": (max_frozen_drift == 0.0),
        "eval": eval_out,
        "history": history,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model, base_model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_part10b(
    *,
    t8_seed_dir: Path,
    t10_seed_dir: Path,
    base_ckpt_path: Path,
    prose_tokens: np.ndarray,
    spanish_tokens: np.ndarray,
    french_tokens: np.ndarray,
    eval_bundle_4d: dict[str, Any],
    bpt_map_4d: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    p10b_dir = t10_seed_dir / "part10b_native_es_fr"
    p10b_dir.mkdir(parents=True, exist_ok=True)
    out_path = p10b_dir / "part10b_results.json"

    t0 = time.perf_counter()
    print("\n================ [PART 10B: Native 2-Level Hierarchical Cartridges (Spanish & French)] ================", flush=True)
    base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    cold_by_layer = base_ckpt["cold_indices_by_layer"]
    en_ranked_by_layer = base_ckpt["en_ranked_by_layer"]
    cfg = TinyMoEConfig(**base_ckpt["config"])
    seed = int(base_ckpt["seed"])

    es_native_res = train_native_hierarchical_cartridge(
        domain="spanish",
        arm_dir=p10b_dir / "spanish_native_hier",
        base_ckpt=base_ckpt,
        prose_tokens=prose_tokens,
        target_tokens=spanish_tokens,
        eval_bundle_4d=eval_bundle_4d,
        bpt_map_4d=bpt_map_4d,
        device=device,
        args=args,
    )
    fr_native_res = train_native_hierarchical_cartridge(
        domain="french",
        arm_dir=p10b_dir / "french_native_hier",
        base_ckpt=base_ckpt,
        prose_tokens=prose_tokens,
        target_tokens=french_tokens,
        eval_bundle_4d=eval_bundle_4d,
        bpt_map_4d=bpt_map_4d,
        device=device,
        args=args,
    )

    # Zero-Training Composition Head-to-Head: En 12E + Es 4E + Fr 4E = 20E (top-2 active)
    print("\n--- [10B Head-to-Head Zero-Training Composition: En 12E + Es 4E + Fr 4E = 20E] ---", flush=True)
    base_model, _ = _load_model_from_ckpt(base_ckpt_path, device)
    end_step = args.phase1_steps + args.phase2_steps
    es_ck = torch.load(p10b_dir / "spanish_native_hier" / f"native_hier_step_{end_step:06d}.pt", map_location="cpu", weights_only=False)
    fr_ck = torch.load(p10b_dir / "french_native_hier" / f"native_hier_step_{end_step:06d}.pt", map_location="cpu", weights_only=False)

    doms_3 = (("english", "en"), ("spanish", "es"), ("french", "fr"))

    # 1. Native Hierarchical 20E Zero-Training Hybrids (joint_top2, base_plus_top1_joint, top2_cart_adaptive)
    native_hybrids: dict[str, Any] = {}
    for label, dp_m in (
        ("native_hier_20e_joint_top2", "joint_top2"),
        ("native_hier_20e_base_plus_top1", "base_plus_top1_joint"),
        ("native_hier_20e_top2_cart_adaptive", "top2_cart_adaptive"),
    ):
        hyb = assemble_native_hierarchical_hybrid(
            base_model,
            [("spanish_4", es_ck), ("french_4", fr_ck)],
            en_ranked_by_layer=en_ranked_by_layer,
            cold_indices_by_layer=cold_by_layer,
            dispatch_mode=dp_m,
        )
        ev = evaluate_hierarchical_suite(hyb, eval_bundle_4d, bpt_map_4d, device, domains=doms_3)
        native_hybrids[label] = ev
        print(
            f"  [10B Native | {label:34s}] EN={ev['english']['ppl']:5.2f} WT2={ev['wikitext2']['ppl']:5.1f} "
            f"ES={ev['spanish']['ppl']:5.2f} FR={ev['french']['ppl']:5.2f} | "
            f"en_leak={(1-ev['pool_routing_matrix']['english']['english_12'])*100:4.1f}% "
            f"es->fr={ev['pool_routing_matrix']['spanish']['french_4']*100:4.1f}% "
            f"fr->es={ev['pool_routing_matrix']['french']['spanish_4']*100:4.1f}%",
            flush=True,
        )
        del hyb

    # 2. Direct Flat-Router Baseline: Prompt 1's Spanish + French frozen_core_packing in exact 20E (12 En + 4 Es + 4 Fr)
    es_flat, _ = _load_model_from_ckpt(t8_seed_dir / "spanish" / "frozen_core_packing" / "step_010000.pt", device)
    fr_flat, _ = _load_model_from_ckpt(t8_seed_dir / "french" / "frozen_core_packing" / "step_010000.pt", device)
    flat_hyb_20e, flat_pools = build_multi_skill_hybrid(
        base_model,
        [("spanish_4", es_flat), ("french_4", fr_flat)],
        n_english_keep=12,
        en_ranked_by_layer=en_ranked_by_layer,
        cold_indices_by_layer=cold_by_layer,
    )
    flat_before = evaluate_domains_ppl_bpb(
        flat_hyb_20e, eval_bundle_4d, bpt_map_4d, device, include_french=True, pools=flat_pools
    )
    # Also evaluate flat 20E after 3-scalar bias sweep on 1k train tokens/domain
    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    es_stream = FastShuffledTokenStream(spanish_tokens, cfg.seq_len, order_seed=seed * 1000 + 101)
    fr_stream = FastShuffledTokenStream(french_tokens, cfg.seq_len, order_seed=seed * 1000 + 303)
    cal_3 = {
        "english": (
            torch.from_numpy(prose_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(prose_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
        "spanish": (
            torch.from_numpy(es_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(es_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
        "french": (
            torch.from_numpy(fr_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(fr_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
    }
    flat_bias_fit = fit_router_pool_bias_coord_search(flat_hyb_20e, flat_pools, cal_3, device, anchor_pool="english")
    flat_after = evaluate_domains_ppl_bpb(
        flat_hyb_20e, eval_bundle_4d, bpt_map_4d, device, include_french=True, pools=flat_pools
    )
    print(
        f"  [10B Flat   | flat_20e_zero_shot                ] EN={flat_before['english']['ppl']:5.2f} "
        f"WT2={flat_before['wikitext2']['ppl']:5.1f} ES={flat_before['spanish']['ppl']:5.2f} "
        f"FR={flat_before['french']['ppl']:5.2f} | "
        f"en_leak={(1-flat_before['pool_routing_matrix']['english']['english_12'])*100:4.1f}% "
        f"es->fr={flat_before['pool_routing_matrix']['spanish']['french_4']*100:4.1f}% "
        f"fr->es={flat_before['pool_routing_matrix']['french']['spanish_4']*100:4.1f}%",
        flush=True,
    )
    print(
        f"  [10B Flat   | flat_20e_3scalar_bias             ] EN={flat_after['english']['ppl']:5.2f} "
        f"WT2={flat_after['wikitext2']['ppl']:5.1f} ES={flat_after['spanish']['ppl']:5.2f} "
        f"FR={flat_after['french']['ppl']:5.2f}",
        flush=True,
    )

    # Bonus: 150-step tiny Switchboard-only polish (ONLY 8,208 trigger params = 8 x 2 x 513!) on native 20E
    print("  [10B Bonus] Fitting ONLY the 2 native Switchboard trigger vectors (8,208 params, 150 steps)...", flush=True)
    hyb_pol = assemble_native_hierarchical_hybrid(
        base_model,
        [("spanish_4", es_ck), ("french_4", fr_ck)],
        en_ranked_by_layer=en_ranked_by_layer,
        cold_indices_by_layer=cold_by_layer,
        dispatch_mode="joint_top2",
    )
    trig_params: list[nn.Parameter] = []
    for blk in hyb_pol.blocks:
        for idx in (1, 2):
            blk.moe.cart_triggers_w[idx].requires_grad_(True)
            blk.moe.cart_triggers_b[idx].requires_grad_(True)
            trig_params.extend([blk.moe.cart_triggers_w[idx], blk.moe.cart_triggers_b[idx]])
    n_trig_p = int(sum(p.numel() for p in trig_params))
    opt_p = torch.optim.AdamW(trig_params, lr=5e-3, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    cursors_3 = [int(base_ckpt["p_cur"]) + 80_000, 80_000, 80_000]
    streams_3 = [prose_stream, es_stream, fr_stream]
    hyb_pol.train()
    t_pol = time.perf_counter()
    for step in range(1, 151):
        lr_now = 5e-3 * cosine_warmup_scale(step, 150, 15, 0.1)
        for pg in opt_p.param_groups:
            pg["lr"] = lr_now
        # 64 seqs = 20 En + 22 Es + 22 Fr per step across 4 micro-batches of 16
        en_c = streams_3[0].fetch_sequences(cursors_3[0], 20)
        es_c = streams_3[1].fetch_sequences(cursors_3[1], 22)
        fr_c = streams_3[2].fetch_sequences(cursors_3[2], 22)
        cursors_3[0] += 20
        cursors_3[1] += 22
        cursors_3[2] += 22
        full_b = np.concatenate([en_c, es_c, fr_c], axis=0)
        opt_p.zero_grad(set_to_none=True)
        for mb in range(4):
            mb_a = full_b[mb * 16 : (mb + 1) * 16]
            xb = torch.from_numpy(mb_a[:, :-1].copy()).to(device, non_blocking=True)
            yb = torch.from_numpy(mb_a[:, 1:].copy()).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce_l, _ = hyb_pol.forward_loss_only(xb, yb, n_ce_chunks=8)
                loss = ce_l / 4.0
            loss.backward()
        torch.nn.utils.clip_grad_norm_(trig_params, 1.0)
        opt_p.step()
    hyb_pol.eval()
    native_polished_ev = evaluate_hierarchical_suite(hyb_pol, eval_bundle_4d, bpt_map_4d, device, domains=doms_3)
    native_polished_ev["trainable_trigger_params"] = n_trig_p
    native_polished_ev["steps"] = 150
    native_polished_ev["elapsed_sec"] = round(time.perf_counter() - t_pol, 2)
    print(
        f"  [10B Native+150st Trigger ({n_trig_p}p)] EN={native_polished_ev['english']['ppl']:5.2f} "
        f"WT2={native_polished_ev['wikitext2']['ppl']:5.1f} ES={native_polished_ev['spanish']['ppl']:5.2f} "
        f"FR={native_polished_ev['french']['ppl']:5.2f} | "
        f"en_leak={(1-native_polished_ev['pool_routing_matrix']['english']['english_12'])*100:4.1f}% "
        f"es->fr={native_polished_ev['pool_routing_matrix']['spanish']['french_4']*100:4.1f}% "
        f"fr->es={native_polished_ev['pool_routing_matrix']['french']['spanish_4']*100:4.1f}%",
        flush=True,
    )

    del base_model, es_flat, fr_flat, flat_hyb_20e, hyb_pol, opt_p, base_ckpt
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "stage": "part10b_native_hierarchical_spanish_french",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "spanish_native_specialist": es_native_res,
        "french_native_specialist": fr_native_res,
        "zero_training_composition_20e": {
            "flat_20e_zero_shot": flat_before,
            "flat_20e_3scalar_bias": {"bias_fit": flat_bias_fit, "eval": flat_after},
            **native_hybrids,
            "bonus_native_20e_150step_trigger_polish": native_polished_ev,
        },
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Part 10B Complete] Wrote {out_path} in {res['elapsed_sec']:.1f}s", flush=True)
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 10: Hierarchical Cartridge Routing")
    p.add_argument("--seed", type=int, default=501)
    p.add_argument("--stage", choices=("all", "10a", "10b"), default="all")
    p.add_argument(
        "--track8-dir", type=Path, default=Path("/mnt/backup/models/census-runs/track8-unseen-skill-packing")
    )
    p.add_argument(
        "--out-dir", type=Path, default=Path("/mnt/backup/models/census-runs/track10-hierarchical-routing")
    )
    p.add_argument("--fineweb-data-dir", type=Path, default=Path("/mnt/backup/models/census-runs/phase2-45m/data"))
    p.add_argument("--code-cache-dir", type=Path, default=Path("/mnt/backup/models/census-hf/datasets/track1_code_tokens"))
    p.add_argument(
        "--spanish-cache-dir", type=Path, default=Path("/mnt/backup/models/census-hf/datasets/track8_spanish_tokens")
    )
    p.add_argument(
        "--french-cache-dir", type=Path, default=Path("/mnt/backup/models/census-hf/datasets/track8_french_tokens")
    )
    p.add_argument("--phase1-steps", type=int, default=5000)
    p.add_argument("--phase2-steps", type=int, default=5000)
    p.add_argument("--sw-fit-steps", type=int, default=250)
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


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    t8_seed_dir = args.track8_dir / f"seed{args.seed}"
    t10_seed_dir = args.out_dir / f"seed{args.seed}"
    t10_seed_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt_path = t8_seed_dir / "phase1_base" / f"base_step_{args.phase1_steps:06d}.pt"
    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"Missing Track 8 base checkpoint: {base_ckpt_path}")

    device = resolve_track8_gpu()
    free_gb, total_gb = (x / 1e9 for x in torch.cuda.mem_get_info(0))
    print(f"[GPU] {torch.cuda.get_device_name(0)} | free={free_gb:.2f}GB / total={total_gb:.2f}GB", flush=True)

    prose_tokens = np.memmap(args.fineweb_data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    spanish_tokens = np.memmap(args.spanish_cache_dir / "spanish_train_tokens.bin", dtype=np.uint16, mode="r")
    python_tokens = np.memmap(args.code_cache_dir / "code_train_tokens.bin", dtype=np.uint16, mode="r")
    french_tokens = np.memmap(args.french_cache_dir / "french_train_tokens.bin", dtype=np.uint16, mode="r")

    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))
    eval_bundle = build_eval_bundle(
        hf_root=hf_root,
        fineweb_data_dir=args.fineweb_data_dir,
        spanish_cache_dir=args.spanish_cache_dir,
        code_cache_dir=args.code_cache_dir,
    )
    fr_probe = torch.load(args.french_cache_dir / "french_val_probe.pt", map_location="cpu", weights_only=True)
    eval_bundle_4d = {**eval_bundle, "fr_x": fr_probe["input_ids"], "fr_y": fr_probe["targets"]}
    bpt_map_4d = compute_bpt_map(eval_bundle_4d, tokenizer)

    res_10a = None
    res_10b = None
    if args.stage in ("all", "10a"):
        res_10a = run_part10a(
            t8_seed_dir=t8_seed_dir,
            t10_seed_dir=t10_seed_dir,
            base_ckpt_path=base_ckpt_path,
            prose_tokens=prose_tokens,
            spanish_tokens=spanish_tokens,
            python_tokens=python_tokens,
            french_tokens=french_tokens,
            eval_bundle_4d=eval_bundle_4d,
            bpt_map_4d=bpt_map_4d,
            device=device,
            args=args,
        )
    if args.stage in ("all", "10b"):
        res_10b = run_part10b(
            t8_seed_dir=t8_seed_dir,
            t10_seed_dir=t10_seed_dir,
            base_ckpt_path=base_ckpt_path,
            prose_tokens=prose_tokens,
            spanish_tokens=spanish_tokens,
            french_tokens=french_tokens,
            eval_bundle_4d=eval_bundle_4d,
            bpt_map_4d=bpt_map_4d,
            device=device,
            args=args,
        )

    # Assemble unified Track 10 summary JSON
    p10a_fp = t10_seed_dir / "part10a_switchboard_24e" / "part10a_results.json"
    p10b_fp = t10_seed_dir / "part10b_native_es_fr" / "part10b_results.json"
    if res_10a is None and p10a_fp.exists():
        res_10a = json.loads(p10a_fp.read_text(encoding="utf-8"))
    if res_10b is None and p10b_fp.exists():
        res_10b = json.loads(p10b_fp.read_text(encoding="utf-8"))

    summary = {
        "experiment": "track10_hierarchical_cartridge_routing",
        "seed": args.seed,
        "bytes_per_token_4d": bpt_map_4d,
        "part10a": res_10a,
        "part10b": res_10b,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    sum_path = t10_seed_dir / "track10_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Track 10 Complete] Wrote {sum_path} in {summary['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
