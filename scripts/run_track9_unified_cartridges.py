"""Track 9 (Project Theseus): Unified Skill Cartridges [4 Packed MoE Experts + 2 Sparsely Routed Attention Heads].

Tests whether attaching +2 zero-shock (W_O = 0) sparsely routed Attention Heads per layer to each
4-expert frozen-core cartridge closes or beats LoRA's Python Induction advantage (44.14% vs 31.90%
in Track 8) while preserving bit-for-bit zero core forgetting and zero-training multi-skill composition.

Arms (Steps 5,000 -> 10,000, exact Track 8 50/50 English + Target data, seed=501, reusing Track 8
Phase 1 100% English base checkpoint `base_step_005000.pt`):
  - `unified_coupled`:  4 packed experts + 4 router rows + 2 cartridge attention heads (d_head=64,
                        orthogonal Q/K/V, W_O=0) gated per token by the layer's MoE router
                        probability mass on that cartridge's 4 experts:
                          g_cart(x_t) = sum_{e in cart} p_moe(e | ln2(x_t + core_attn(ln1(x_t))))
                        Zero extra routing parameters; gradients flow cleanly to W_Q/K/V/O and router.
  - `unified_unrouted`: Identical 4 packed experts + 2 W_O=0 attention heads with constant gate g=1.0
                        (always-on heads control for zero-training multi-skill interference).

Phase 2 (Zero-Training Composition & 2x2 Causal Dissection):
  - 3-Skill Hybrid 16E + 12H (8 En + 4 Es + 4 Py experts; 8 Core + 2 Es + 2 Py heads)
  - 3-Skill Hybrid 20E + 12H (12 En + 4 Es + 4 Py experts; 8 Core + 2 Es + 2 Py heads)
  - Per-domain & per-layer mean head-gate activations E[g_es | domain], E[g_py | domain]
  - 2x2 Causal Dissection on trained specialists: Intact / Mute Experts Only / Mute Heads Only / Mute Both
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
    VRAM_HARD_CAP_GB,
    assert_vram_under_cap,
    audit_checkpoint_weight_drift,
    ce_nats_to_bpb,
    compute_bpt_map,
)
from run_track8_unseen_skill_packing import (  # noqa: E402
    SplitSlotSwiGLUMoELayer,
    Track8SwiGLUMoELayer,
    Track8TinyMoE,
    Track8TinyMoEBlock,
    _load_model_from_ckpt,
    build_eval_bundle,
    chunked_lm_head_ce,
    rebirth_cold_slots_,
    resolve_track8_gpu,
    unwrap_model_split_slots_,
    wrap_model_split_slots_,
)

from head_census.hygiene import enforce_hf_home  # noqa: E402
from head_census.models.tiny_gpt import _apply_rope, _build_rope_cache  # noqa: E402

TRACK9_ARMS: tuple[str, ...] = ("unified_coupled", "unified_unrouted")


# ---------------------------------------------------------------------------
# Cartridge Attention Heads & Unified Block / Model
# ---------------------------------------------------------------------------


class CartridgeAttentionHeads(nn.Module):
    """Sparsely routed (+2 heads, d_head=64, RoPE) zero-shock (W_O=0) Attention Cartridge."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 2,
        d_head: int = 64,
        *,
        expert_slots: list[int],
        routing_mode: str = "coupled",
        name: str = "cart",
    ) -> None:
        super().__init__()
        if routing_mode not in ("coupled", "unrouted"):
            raise ValueError(f"Unknown routing_mode {routing_mode!r}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.d_cart = self.n_heads * self.d_head
        self.expert_slots = [int(i) for i in expert_slots]
        self.routing_mode = str(routing_mode)
        self.name = str(name)
        self.eval_muted = False

        self.q_proj = nn.Linear(self.d_model, self.d_cart, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_cart, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_cart, bias=False)
        self.o_proj = nn.Linear(self.d_cart, self.d_model, bias=False)

    @torch.no_grad()
    def init_zero_shock_orthogonal_(
        self,
        core_attn: nn.Module,
        *,
        seed: int,
    ) -> None:
        """Initialize W_Q/W_K/W_V orthogonally (matched per-head norm to core) and W_O = 0 exactly."""
        dev = self.q_proj.weight.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        n_core_heads = int(getattr(core_attn, "n_head", 8))
        head_scale = math.sqrt(float(self.n_heads) / float(n_core_heads))

        for proj_name in ("q_proj", "k_proj", "v_proj"):
            core_w = getattr(core_attn, proj_name).weight.detach().float()
            target_norm = float(core_w.norm().clamp_min(1e-6).item()) * head_scale
            q = torch.empty((self.d_cart, self.d_model), dtype=torch.float32)
            nn.init.orthogonal_(q, generator=gen)
            q = q * (target_norm / max(float(q.norm().item()), 1e-8))
            getattr(self, proj_name).weight.data.copy_(q.to(device=dev, dtype=getattr(self, proj_name).weight.dtype))

        self.o_proj.weight.data.zero_()

    def forward(
        self,
        h: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        cos, sin = rope_cos_sin
        q, k = _apply_rope(q, k, cos[:, :, :seq_len, :], sin[:, :, :seq_len, :])
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_cart)
        return self.o_proj(y)


def compute_moe_router_probs(
    moe: nn.Module,
    h: torch.Tensor,
    *,
    apply_eval_mute_mask: bool = False,
) -> torch.Tensor:
    """Compute canonical-order router softmax probabilities (B, T, E_act) for Track8 or SplitSlot MoE."""
    bsz, seq_len, dim = h.shape
    flat_h = h.reshape(-1, dim)
    e_act = int(moe.active_count)
    dt = flat_h.dtype

    if isinstance(moe, SplitSlotSwiGLUMoELayer):
        gate_cat = torch.cat([moe.core_gate.to(dt), moe.packed_gate.to(dt)], dim=0)
        bias_cat = torch.cat([moe.core_router_bias.to(dt), moe.packed_router_bias.to(dt)], dim=0)
        logits_perm = F.linear(flat_h, gate_cat) + bias_cat
        if apply_eval_mute_mask and moe.eval_mute_mask[:e_act].any():
            mute_perm = moe.eval_mute_mask[moe.perm]
            logits_perm = logits_perm.masked_fill(mute_perm.unsqueeze(0), float("-inf"))
        probs_perm = F.softmax(logits_perm.float(), dim=-1)
        probs_orig = probs_perm[:, moe.inv_perm]
        return probs_orig.view(bsz, seq_len, e_act)

    assert isinstance(moe, Track8SwiGLUMoELayer)
    logits = moe.gate(flat_h)[:, :e_act] + moe.router_bias[:e_act].to(dtype=dt)
    if moe.training:
        logits = logits + moe.grace_bias[:e_act].to(dtype=logits.dtype)
    if apply_eval_mute_mask and moe.eval_mute_mask[:e_act].any():
        logits = logits.masked_fill(moe.eval_mute_mask[:e_act].unsqueeze(0), float("-inf"))
    probs = F.softmax(logits.float(), dim=-1)
    return probs.view(bsz, seq_len, e_act)


class Track9UnifiedBlock(nn.Module):
    """Wraps a Track8TinyMoEBlock with 0, 1, or K CartridgeAttentionHeads coupled to the layer MoE router."""

    def __init__(self, base_block: Track8TinyMoEBlock, cart_attns: list[CartridgeAttentionHeads]) -> None:
        super().__init__()
        self.ln1 = base_block.ln1
        self.attn = base_block.attn
        self.ln2 = base_block.ln2
        self.moe = base_block.moe
        self.cart_attns = nn.ModuleList(cart_attns)
        # When True, eval_mute_mask on MoE also masks router logits used for head-gating
        # (used when removing an entire cartridge in hybrid parity checks; False during experts-only 2x2 ablation!).
        self.apply_mute_to_head_gate: bool = False

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
        *,
        return_telemetry: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        h1 = self.ln1(x)
        y_core_attn = self.attn(h1, rope_cos_sin=rope_cos_sin)
        x_core_mid = x + y_core_attn

        need_coupled_probs = any(
            (not c.eval_muted) and c.routing_mode == "coupled" for c in self.cart_attns
        )
        probs_attn: torch.Tensor | None = None
        if need_coupled_probs:
            h2_core = self.ln2(x_core_mid)
            probs_attn = compute_moe_router_probs(
                self.moe, h2_core, apply_eval_mute_mask=self.apply_mute_to_head_gate
            )

        x_mid = x_core_mid
        gate_means: dict[str, float] = {}
        for cart in self.cart_attns:
            assert isinstance(cart, CartridgeAttentionHeads)
            if cart.eval_muted:
                if return_telemetry:
                    gate_means[cart.name] = 0.0
                continue
            y_cart = cart(h1, rope_cos_sin=rope_cos_sin)
            if cart.routing_mode == "coupled":
                assert probs_attn is not None
                g_cart = probs_attn[:, :, cart.expert_slots].sum(dim=-1)  # (B, T) in [0, 1]
                x_mid = x_mid + g_cart.unsqueeze(-1).to(dtype=y_cart.dtype) * y_cart
                if return_telemetry:
                    gate_means[cart.name] = float(g_cart.detach().float().mean().item())
            else:
                x_mid = x_mid + y_cart
                if return_telemetry:
                    gate_means[cart.name] = 1.0

        moe_out, aux_loss, topk_idx, probs_moe = self.moe(self.ln2(x_mid))
        x_out = x_mid + moe_out
        if return_telemetry:
            return x_out, aux_loss, {"gate_means": gate_means, "topk_idx": topk_idx, "probs_moe": probs_moe}
        return x_out, aux_loss


class Track9UnifiedTinyMoE(nn.Module):
    """TinyMoE with 0, 1, or K Unified Skill Cartridges ([4 experts + 4 router rows + 2 routed attn heads])."""

    def __init__(self, base_model: Track8TinyMoE, cart_attns_by_layer: list[list[CartridgeAttentionHeads]]) -> None:
        super().__init__()
        self.config = base_model.config
        self.wte = base_model.wte
        self.blocks = nn.ModuleList(
            [
                Track9UnifiedBlock(base_model.blocks[l_idx], cart_attns_by_layer[l_idx])
                for l_idx in range(len(base_model.blocks))
            ]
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

    def clear_all_mutes(self) -> None:
        for blk in self.blocks:
            blk.moe.eval_mute_mask.zero_()
            blk.apply_mute_to_head_gate = False
            for cart in blk.cart_attns:
                cart.eval_muted = False

    def set_cartridge_head_mute(self, cart_name: str | None, muted: bool) -> None:
        for blk in self.blocks:
            for cart in blk.cart_attns:
                if cart_name is None or cart.name == cart_name:
                    cart.eval_muted = bool(muted)

    def set_expert_mute_mask(
        self,
        slots_by_layer: list[list[int]],
        *,
        apply_to_head_gate: bool = False,
    ) -> None:
        for l_idx, blk in enumerate(self.blocks):
            blk.moe.eval_mute_mask.zero_()
            for s in slots_by_layer[l_idx]:
                blk.moe.eval_mute_mask[int(s)] = True
            blk.apply_mute_to_head_gate = bool(apply_to_head_gate)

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
# Unified Cartridge Construction, Wrapping, Unwrapping & Hybrid Assembly
# ---------------------------------------------------------------------------


def build_single_cartridge_model(
    base_model: Track8TinyMoE,
    cold_indices_by_layer: list[list[int]],
    cal_en: torch.Tensor,
    *,
    routing_mode: str,
    cart_name: str,
    n_cart_heads: int = 2,
    seed: int = 20261211,
) -> tuple[Track9UnifiedTinyMoE, list[nn.Parameter], dict[str, Any]]:
    """Rebirth 4 cold experts (W_down=0) + attach 2 zero-shock (W_O=0) cartridge heads; freeze core bit-for-bit."""
    dev = next(base_model.parameters()).device
    cfg = base_model.config

    # 1. Exact Track 8 cold-slot rebirth on base_model (W_down=0, ortho W_gate_up, mean-core router)
    rebirth_ev = rebirth_cold_slots_(base_model, cold_indices_by_layer, cal_en, seed=seed)

    # 2. Wrap MoE into SplitSlotSwiGLUMoELayer with freeze_core=True (bit-for-bit zero core drift!)
    packed_moe_params, core_params = wrap_model_split_slots_(base_model, cold_indices_by_layer, freeze_core=True)
    assert len(core_params) == 0, "Track 9 must freeze all core parameters."

    # 3. Create +2 zero-shock (W_O=0) orthogonal Q/K/V cartridge attention heads per layer
    cart_attns_by_layer: list[list[CartridgeAttentionHeads]] = []
    cart_attn_params: list[nn.Parameter] = []
    for l_idx, blk in enumerate(base_model.blocks):
        cart = CartridgeAttentionHeads(
            d_model=cfg.d_model,
            n_heads=n_cart_heads,
            d_head=cfg.d_head,
            expert_slots=cold_indices_by_layer[l_idx],
            routing_mode=routing_mode,
            name=cart_name,
        ).to(device=dev, dtype=torch.float32)
        cart.init_zero_shock_orthogonal_(blk.attn, seed=seed + 500 + l_idx)
        cart_attns_by_layer.append([cart])
        cart_attn_params.extend([cart.q_proj.weight, cart.k_proj.weight, cart.v_proj.weight, cart.o_proj.weight])

    unified = Track9UnifiedTinyMoE(base_model, cart_attns_by_layer).to(device=dev)

    # Verify exact 0.000000 birth shock vs rebirthed 16E base
    unified.eval()
    x_cal = cal_en[:, :-1]
    y_cal = cal_en[:, 1:]
    with torch.no_grad():
        tot_l = 0.0
        tot_t = 0
        for i in range(0, x_cal.shape[0], 8):
            xb = x_cal[i : i + 8].to(dev)
            yb = y_cal[i : i + 8].to(dev)
            ce_b, _ = unified.forward_loss_only(xb, yb, n_ce_chunks=8)
            n = int(yb.numel())
            tot_l += float(ce_b.item()) * n
            tot_t += n
        ce_unified_birth = tot_l / max(1, tot_t)

    birth_info = {
        **rebirth_ev,
        "ce_unified_birth": round(ce_unified_birth, 6),
        "dCE_birth_vs_evicted12_nats": round(ce_unified_birth - float(rebirth_ev["ce_evicted_12e"]), 6),
        "dCE_birth_vs_rebirthed16_nats": round(ce_unified_birth - float(rebirth_ev["ce_rebirthed_16e"]), 6),
        "packed_moe_params": int(sum(p.numel() for p in packed_moe_params)),
        "cart_attn_params": int(sum(p.numel() for p in cart_attn_params)),
        "total_trainable_params": int(sum(p.numel() for p in packed_moe_params + cart_attn_params)),
    }
    return unified, packed_moe_params + cart_attn_params, birth_info


@torch.no_grad()
def unwrap_track9_split_slots_(model: Track9UnifiedTinyMoE) -> None:
    """Convert SplitSlotSwiGLUMoELayer inside each Track9UnifiedBlock back to standard Track8SwiGLUMoELayer."""
    for blk in model.blocks:
        if isinstance(blk.moe, SplitSlotSwiGLUMoELayer):
            blk.moe = blk.moe.to_standard_moe(model.config)


def save_track9_checkpoint(
    model: Track9UnifiedTinyMoE,
    ckpt_path: Path,
    *,
    domain: str,
    arm_id: str,
    routing_mode: str,
    seed: int,
    step: int,
    cold_indices_by_layer: list[list[int]],
    n_cart_heads: int = 2,
) -> None:
    """Save standard Track8 base state_dict + lightweight cartridge attention state_dict."""
    # Extract standard Track8-compatible state dict (excluding cart_attns)
    full_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    base_equiv_sd = {k: v for k, v in full_sd.items() if ".cart_attns." not in k}
    cart_sd = {k: v for k, v in full_sd.items() if ".cart_attns." in k}
    torch.save(
        {
            "config": model.config.to_dict(),
            "domain": domain,
            "arm_id": arm_id,
            "routing_mode": routing_mode,
            "n_cart_heads": n_cart_heads,
            "seed": seed,
            "step": step,
            "cold_indices_by_layer": cold_indices_by_layer,
            "base_equiv_state_dict": base_equiv_sd,
            "cart_attn_state_dict": cart_sd,
            "state_dict": full_sd,
        },
        ckpt_path,
    )


def load_track9_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[Track9UnifiedTinyMoE, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = TinyMoEConfig(**ckpt["config"])
    base_m = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(device)
    base_m.load_state_dict(ckpt["base_equiv_state_dict"])
    cold_by_layer = ckpt["cold_indices_by_layer"]
    n_cart_heads = int(ckpt.get("n_cart_heads", 2))
    routing_mode = str(ckpt["routing_mode"])
    cart_name = str(ckpt["domain"])

    cart_attns_by_layer: list[list[CartridgeAttentionHeads]] = []
    for l_idx in range(cfg.n_layer):
        c = CartridgeAttentionHeads(
            d_model=cfg.d_model,
            n_heads=n_cart_heads,
            d_head=cfg.d_head,
            expert_slots=cold_by_layer[l_idx],
            routing_mode=routing_mode,
            name=cart_name,
        ).to(device)
        cart_attns_by_layer.append([c])

    unified = Track9UnifiedTinyMoE(base_m, cart_attns_by_layer).to(device)
    unified.load_state_dict(ckpt["state_dict"])
    unified.eval()
    return unified, ckpt


@torch.no_grad()
def build_unified_three_skill_hybrid(
    base_model: Track8TinyMoE,
    es_unified: Track9UnifiedTinyMoE,
    py_unified: Track9UnifiedTinyMoE,
    *,
    n_english_keep: int,
    en_ranked_by_layer: list[list[int]],
    cold_indices_by_layer: list[list[int]],
) -> tuple[Track9UnifiedTinyMoE, dict[str, list[list[int]]]]:
    """Assemble zero-training 3-Skill Unified Hybrid (n_en + 4 Es + 4 Py experts; 8 Core + 2 Es + 2 Py heads).

    Supports both:
      - `n_english_keep = 8`  -> 16E + 12H (squeezed to base 16E budget)
      - `n_english_keep = 12` -> 20E + 12H (full 12E English core + 4 Es + 4 Py, still top-2 experts!)
    """
    base_cfg = base_model.config
    slots_per_cart = len(cold_indices_by_layer[0])
    total_e = int(n_english_keep) + 2 * slots_per_cart
    cfg_dict = base_cfg.to_dict()
    cfg_dict["n_experts_max"] = total_e
    hyb_cfg = TinyMoEConfig(**cfg_dict)
    dev = next(base_model.parameters()).device

    hyb_base = Track8TinyMoE(hyb_cfg, active_count=total_e).to(dev)
    hyb_base.wte.weight.data.copy_(base_model.wte.weight.detach())
    hyb_base.ln_f.weight.data.copy_(base_model.ln_f.weight.detach())
    hyb_base.ln_f.bias.data.copy_(base_model.ln_f.bias.detach())

    en_pool_name = f"english_{n_english_keep}"
    pools: dict[str, list[list[int]]] = {en_pool_name: [], "spanish_4": [], "python_4": []}
    cart_attns_by_layer: list[list[CartridgeAttentionHeads]] = []

    for l_idx in range(base_cfg.n_layer):
        b_blk = base_model.blocks[l_idx]
        h_blk = hyb_base.blocks[l_idx]
        h_blk.ln1.load_state_dict(b_blk.ln1.state_dict())
        h_blk.attn.load_state_dict(b_blk.attn.state_dict())
        h_blk.ln2.load_state_dict(b_blk.ln2.state_dict())

        b_moe = b_blk.moe
        h_moe = h_blk.moe
        es_moe = es_unified.blocks[l_idx].moe
        py_moe = py_unified.blocks[l_idx].moe
        assert isinstance(b_moe, Track8SwiGLUMoELayer) and isinstance(h_moe, Track8SwiGLUMoELayer)
        assert isinstance(es_moe, Track8SwiGLUMoELayer) and isinstance(py_moe, Track8SwiGLUMoELayer)

        cold_4 = list(cold_indices_by_layer[l_idx])
        cold_set = set(cold_4)
        core_ranked = [e for e in en_ranked_by_layer[l_idx] if e not in cold_set]
        en_keep = core_ranked[:n_english_keep]

        # Slot layout: [0..n_en-1] = English core, [n_en..n_en+3] = Spanish, [n_en+4..n_en+7] = Python
        en_dst = list(range(0, n_english_keep))
        es_dst = list(range(n_english_keep, n_english_keep + slots_per_cart))
        py_dst = list(range(n_english_keep + slots_per_cart, total_e))

        pools[en_pool_name].append(en_dst)
        pools["spanish_4"].append(es_dst)
        pools["python_4"].append(py_dst)

        for src_s, dst_s in zip(en_keep, en_dst):
            h_moe.gate.weight.data[dst_s].copy_(b_moe.gate.weight.detach()[src_s])
            h_moe.router_bias.data[dst_s].copy_(b_moe.router_bias.detach()[src_s])
            h_moe.w_gate_up.data[dst_s].copy_(b_moe.w_gate_up.detach()[src_s])
            h_moe.w_down.data[dst_s].copy_(b_moe.w_down.detach()[src_s])

        for src_s, dst_s in zip(cold_4, es_dst):
            h_moe.gate.weight.data[dst_s].copy_(es_moe.gate.weight.detach()[src_s])
            h_moe.router_bias.data[dst_s].copy_(es_moe.router_bias.detach()[src_s])
            h_moe.w_gate_up.data[dst_s].copy_(es_moe.w_gate_up.detach()[src_s])
            h_moe.w_down.data[dst_s].copy_(es_moe.w_down.detach()[src_s])

        for src_s, dst_s in zip(cold_4, py_dst):
            h_moe.gate.weight.data[dst_s].copy_(py_moe.gate.weight.detach()[src_s])
            h_moe.router_bias.data[dst_s].copy_(py_moe.router_bias.detach()[src_s])
            h_moe.w_gate_up.data[dst_s].copy_(py_moe.w_gate_up.detach()[src_s])
            h_moe.w_down.data[dst_s].copy_(py_moe.w_down.detach()[src_s])

        # Clone Spanish + Python cartridge attention heads pointed at their new expert_slots!
        es_src_c = es_unified.blocks[l_idx].cart_attns[0]
        py_src_c = py_unified.blocks[l_idx].cart_attns[0]
        assert isinstance(es_src_c, CartridgeAttentionHeads) and isinstance(py_src_c, CartridgeAttentionHeads)

        es_c = CartridgeAttentionHeads(
            d_model=base_cfg.d_model,
            n_heads=es_src_c.n_heads,
            d_head=es_src_c.d_head,
            expert_slots=es_dst,
            routing_mode=es_src_c.routing_mode,
            name="spanish",
        ).to(dev)
        es_c.load_state_dict(es_src_c.state_dict())

        py_c = CartridgeAttentionHeads(
            d_model=base_cfg.d_model,
            n_heads=py_src_c.n_heads,
            d_head=py_src_c.d_head,
            expert_slots=py_dst,
            routing_mode=py_src_c.routing_mode,
            name="python",
        ).to(dev)
        py_c.load_state_dict(py_src_c.state_dict())

        cart_attns_by_layer.append([es_c, py_c])

    hybrid = Track9UnifiedTinyMoE(hyb_base, cart_attns_by_layer).to(dev)
    hybrid.eval()
    return hybrid, pools


# ---------------------------------------------------------------------------
# Track 9 Evaluation & Head-Gate / MoE-Routing Telemetry
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_unified_ppl_bpb(
    model: Track9UnifiedTinyMoE,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
    *,
    bpt: float,
    batch_size: int = 16,
) -> dict[str, float]:
    was_train = model.training
    model.eval()
    tot_l = 0.0
    tot_t = 0
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    for i in range(0, val_x.shape[0], batch_size):
        xb = val_x[i : i + batch_size].to(device)
        yb = val_y[i : i + batch_size].to(device)
        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
            ce, _ = model.forward_loss_only(xb, yb, n_ce_chunks=2)
        n = int(yb.numel())
        tot_l += float(ce.item()) * n
        tot_t += n
    if was_train:
        model.train()
    ce_m = tot_l / max(1, tot_t)
    return {
        "loss": round(ce_m, 5),
        "ppl": round(math.exp(min(ce_m, 20.0)), 3),
        "bpb": round(ce_nats_to_bpb(ce_m, bpt), 4),
    }


@torch.no_grad()
def collect_unified_routing_and_head_gates(
    model: Track9UnifiedTinyMoE,
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 16,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Return (routing_rates (L, E_act), head_gate_means_by_layer {cart_name: [L floats]})."""
    was_train = model.training
    model.eval()
    n_layer = len(model.blocks)
    e_act = int(model.blocks[0].moe.active_count)
    cart_names = [c.name for c in model.blocks[0].cart_attns]
    counts = np.zeros((n_layer, e_act), dtype=np.float64)
    gate_sums = {nm: np.zeros(n_layer, dtype=np.float64) for nm in cart_names}
    total_tok = 0
    dev_type = "cuda" if device.type == "cuda" else "cpu"

    for i in range(0, input_ids.shape[0], batch_size):
        xb = input_ids[i : i + batch_size].to(device)
        n_b = int(xb.numel())
        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
            x = model.wte(xb)
            rope = (
                model.rope_cos[:, :, : xb.shape[1], :].to(dtype=x.dtype),
                model.rope_sin[:, :, : xb.shape[1], :].to(dtype=x.dtype),
            )
            for l_idx, blk in enumerate(model.blocks):
                x, _, tele = blk(x, rope, return_telemetry=True)
                bc = torch.bincount(tele["topk_idx"].reshape(-1), minlength=e_act).cpu().numpy()
                counts[l_idx] += bc
                for nm, g_val in tele["gate_means"].items():
                    gate_sums[nm][l_idx] += float(g_val) * n_b
        total_tok += n_b

    if was_train:
        model.train()

    rates = counts / max(1, total_tok)
    gate_means = {
        nm: [round(float(v), 4) for v in (gate_sums[nm] / max(1, total_tok))] for nm in cart_names
    }
    return rates, gate_means


def evaluate_unified_suite(
    model: Track9UnifiedTinyMoE,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    *,
    pools: dict[str, list[list[int]]] | None = None,
    cold_indices_by_layer: list[list[int]] | None = None,
    target_domain: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dom, pref in (("english", "en"), ("wikitext2", "wt"), ("spanish", "es"), ("python", "py")):
        out[dom] = evaluate_unified_ppl_bpb(
            model, eval_bundle[f"{pref}_x"], eval_bundle[f"{pref}_y"], device, bpt=bpt_map[dom]
        )
    out["induction"] = evaluate_moe_induction(model, eval_bundle["ind_batch"], device)

    # Collect MoE routing rates and per-layer head-gate activations across English, Spanish, Python, and Induction!
    dom_inputs = {
        "english": eval_bundle["en_x"],
        "spanish": eval_bundle["es_x"],
        "python": eval_bundle["py_x"],
        "induction": eval_bundle["ind_batch"].input_ids,
    }
    rates_by_dom: dict[str, np.ndarray] = {}
    head_gates: dict[str, dict[str, Any]] = {}
    for d_name, x_in in dom_inputs.items():
        r_d, g_d = collect_unified_routing_and_head_gates(model, x_in, device)
        rates_by_dom[d_name] = r_d
        head_gates[d_name] = {
            nm: {"mean": round(float(np.mean(vals)), 4), "by_layer": vals} for nm, vals in g_d.items()
        }
    out["head_gate_activations"] = head_gates

    top_k = float(model.config.top_k)
    if pools is not None:
        matrix: dict[str, dict[str, float]] = {}
        for d_name in ("english", "spanish", "python", "induction"):
            matrix[d_name] = {}
            for pool_name, idx_by_l in pools.items():
                share = float(
                    np.mean([rates_by_dom[d_name][l, idx_by_l[l]].sum() / top_k for l in range(len(idx_by_l))])
                )
                matrix[d_name][pool_name] = round(share, 4)
        out["pool_routing_matrix"] = matrix

    if cold_indices_by_layer is not None and target_domain in ("spanish", "python"):
        en_r = rates_by_dom["english"]
        tg_r = rates_by_dom[target_domain]
        comb_r = 0.5 * en_r + 0.5 * tg_r
        p_en = float(np.mean([en_r[l, cold_indices_by_layer[l]].sum() / top_k for l in range(len(cold_indices_by_layer))]))
        p_tg = float(np.mean([tg_r[l, cold_indices_by_layer[l]].sum() / top_k for l in range(len(cold_indices_by_layer))]))
        out["routing"] = {
            "p_packed_given_target": round(p_tg, 4),
            "p_packed_given_english": round(p_en, 4),
            "packed_selectivity_ratio": round(p_tg / max(p_en, 1e-5), 3),
            "dead_experts_all": int(np.sum(comb_r < 0.01)),
            "dead_experts_packed": sum(
                int(comb_r[l, c] < 0.01) for l in range(len(cold_indices_by_layer)) for c in cold_indices_by_layer[l]
            ),
        }
    return out


# ---------------------------------------------------------------------------
# Phase 1: Train Unified Cartridge Arms (4 runs: 2 arms x {spanish, python})
# ---------------------------------------------------------------------------


def train_track9_arm(
    *,
    domain: str,
    arm_id: str,
    arm_dir: Path,
    base_ckpt: dict[str, Any],
    prose_tokens: np.ndarray,
    target_tokens: np.ndarray,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / "arm_result.json"
    end_step = args.phase1_steps + args.phase2_steps
    ckpt_path = arm_dir / f"step_{end_step:06d}.pt"

    if args.resume and result_path.exists() and ckpt_path.exists():
        print(f"[Resume | Track 9 | {domain} | {arm_id}] Loaded {result_path}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    routing_mode = "coupled" if arm_id == "unified_coupled" else "unrouted"
    cfg = TinyMoEConfig(**base_ckpt["config"])
    seed = int(base_ckpt["seed"])
    cold_indices_by_layer: list[list[int]] = base_ckpt["cold_indices_by_layer"]
    domain_salt = 101 if domain == "spanish" else 202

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
    base_sd_snap = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    torch.cuda.reset_peak_memory_stats(device)

    model, trainable_params, birth_info = build_single_cartridge_model(
        base_model,
        cold_indices_by_layer,
        cal_en,
        routing_mode=routing_mode,
        cart_name=domain,
        n_cart_heads=args.n_cart_heads,
        seed=seed * 1000 + domain_salt + 1,
    )
    n_trainable = int(sum(p.numel() for p in trainable_params))
    decay = [p for p in trainable_params if p.ndim >= 2]
    no_decay = [p for p in trainable_params if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": args.adamw_wd}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=args.adamw_lr, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda"))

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
        f"\n=== [Track 9 | {domain:7s} | {arm_id:17s}] steps={start_step}->{end_step} "
        f"trainable={n_trainable/1e6:.2f}M (moe={birth_info['packed_moe_params']/1e6:.2f}M + "
        f"attn={birth_info['cart_attn_params']/1e6:.2f}M) | dCE_birth={birth_info['dCE_birth_vs_evicted12_nats']:+.6f} ===",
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
            xb = torch.from_numpy(mb_chunk[:, :-1].copy()).to(device=device, non_blocking=True)
            yb = torch.from_numpy(mb_chunk[:, 1:].copy()).to(device=device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ce_loss, aux_loss = model.forward_loss_only(xb, yb, n_ce_chunks=8)
                loss = (ce_loss + args.aux_coef * aux_loss) / float(grad_accum)
            loss.backward()
            ce_accum += float(ce_loss.item()) / float(grad_accum)
            aux_accum += float(aux_loss.item()) / float(grad_accum)

        if not math.isfinite(ce_accum):
            raise RuntimeError(f"Track 9 {domain}/{arm_id} diverged at step {global_step}")
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if local_step == 1 or local_step in log_local_steps:
            peak_gb = assert_vram_under_cap(device, f"track9/{domain}/{arm_id}@step{global_step}")

        if local_step in log_local_steps:
            en_m = evaluate_unified_ppl_bpb(model, eval_bundle["en_x"], eval_bundle["en_y"], device, bpt=bpt_map["english"])
            tg_m = evaluate_unified_ppl_bpb(model, tgt_val_x, tgt_val_y, device, bpt=bpt_map[domain])
            ind_m = evaluate_moe_induction(model, eval_bundle["ind_batch"], device)
            model.train()
            elapsed = time.perf_counter() - t0
            tok_s = (local_step * tokens_per_step) / max(elapsed, 1e-6)
            peak_gb = assert_vram_under_cap(device, f"track9/{domain}/{arm_id}@log{global_step}")
            history.append(
                {
                    "global_step": global_step,
                    "local_step": local_step,
                    "english_val_ppl": en_m["ppl"],
                    "english_val_bpb": en_m["bpb"],
                    "target_val_ppl": tg_m["ppl"],
                    "target_val_bpb": tg_m["bpb"],
                    "induction_acc_pct": ind_m["accuracy_pct"],
                    "aux_loss": round(aux_accum, 4),
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [{domain:7s} | {arm_id:17s}] step {global_step:5d}/{end_step} | "
                f"en={en_m['ppl']:5.2f} {domain[:2]}={tg_m['ppl']:5.2f} ind={ind_m['accuracy_pct']:5.2f}% | "
                f"aux={aux_accum:.3f} | {tok_s/1e3:.1f}k tok/s | vram={peak_gb:.2f}GB | {elapsed:.0f}s",
                flush=True,
            )

    model.eval()
    unwrap_track9_split_slots_(model)

    # Strict bit-for-bit verification on ALL frozen core weights (8 attn heads, 12 core experts, 12 router rows, wte, ln)
    cur_base_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if ".cart_attns." not in k}
    drift_audit = audit_checkpoint_weight_drift(base_sd_snap, cur_base_sd, cold_indices_by_layer, cfg.n_experts_max)
    bit_exact = (
        drift_audit["delta_wte_max"] == 0.0
        and drift_audit["delta_attn_max"] == 0.0
        and drift_audit["delta_ln_max"] == 0.0
        and drift_audit["delta_core12_experts_max"] == 0.0
        and drift_audit["delta_core12_router_max"] == 0.0
    )
    if not bit_exact:
        raise RuntimeError(f"Track 9 {domain}/{arm_id} drifted on frozen core: {drift_audit}")

    # Log cartridge head weight norms to verify heads genuinely trained
    cart_o_norms = [
        round(float(blk.cart_attns[0].o_proj.weight.detach().float().norm().item()), 4) for blk in model.blocks
    ]

    eval_out = evaluate_unified_suite(
        model,
        eval_bundle,
        bpt_map,
        device,
        cold_indices_by_layer=cold_indices_by_layer,
        target_domain=domain,
    )

    save_track9_checkpoint(
        model,
        ckpt_path,
        domain=domain,
        arm_id=arm_id,
        routing_mode=routing_mode,
        seed=seed,
        step=end_step,
        cold_indices_by_layer=cold_indices_by_layer,
        n_cart_heads=args.n_cart_heads,
    )

    result = {
        "domain": domain,
        "arm_id": arm_id,
        "routing_mode": routing_mode,
        "n_cart_heads": args.n_cart_heads,
        "seed": seed,
        "trainable_params": n_trainable,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(assert_vram_under_cap(device, f"track9/{domain}/{arm_id}@end"), 3),
        "birth": birth_info,
        "drift_audit": drift_audit,
        "bit_for_bit_exact_frozen_core": bit_exact,
        "cart_o_proj_norms_by_layer": cart_o_norms,
        "eval": eval_out,
        "history": history,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model, base_model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Phase 2: Zero-Training 3-Skill Hybrids (16E & 20E) + 2x2 Causal Dissection
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_2x2_causal_ablation(
    model: Track9UnifiedTinyMoE,
    *,
    domain: str,
    cold_indices_by_layer: list[list[int]],
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
) -> dict[str, Any]:
    """2x2 Causal Dissection on trained Unified Cartridge:
      (a) intact
      (b) mute_experts_only (4 packed experts muted -inf; 2 cartridge heads KEEP intact g_cart!)
      (c) mute_heads_only   (2 cartridge heads zeroed; 4 packed experts intact!)
      (d) mute_both         (both muted -> reduces to 12-core evicted base!)
    """
    model.eval()
    results: dict[str, Any] = {}
    configs = (
        ("a_intact", False, False),
        ("b_mute_experts_only", True, False),
        ("c_mute_heads_only", False, True),
        ("d_mute_both", True, True),
    )
    for tag, mute_exp, mute_hd in configs:
        model.clear_all_mutes()
        if mute_exp:
            # CRITICAL: apply_to_head_gate=False so muting experts does NOT accidentally mute heads!
            model.set_expert_mute_mask(cold_indices_by_layer, apply_to_head_gate=False)
        if mute_hd:
            model.set_cartridge_head_mute(None, True)
        ev = evaluate_unified_suite(model, eval_bundle, bpt_map, device)
        results[tag] = {
            "english": ev["english"],
            "wikitext2": ev["wikitext2"],
            "spanish": ev["spanish"],
            "python": ev["python"],
            "target": ev[domain],
            "induction": ev["induction"],
            "head_gate_activations": ev["head_gate_activations"],
        }
    model.clear_all_mutes()
    return results


def run_phase2_composition_and_dissection(
    *,
    track9_seed_dir: Path,
    base_ckpt_path: Path,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    p2_dir = track9_seed_dir / "phase2_composition_dissection"
    p2_dir.mkdir(parents=True, exist_ok=True)
    out_path = p2_dir / "phase2_results.json"

    t0 = time.perf_counter()
    step_tag = f"step_{args.phase1_steps + args.phase2_steps:06d}.pt"
    base_model, base_ckpt = _load_model_from_ckpt(base_ckpt_path, device)
    cold_by_layer = base_ckpt["cold_indices_by_layer"]
    en_ranked_by_layer = base_ckpt["en_ranked_by_layer"]

    print("\n================ [Track 9 Phase 2: Zero-Training Hybrids & 2x2 Causal Dissection] ================", flush=True)

    hybrids_out: dict[str, Any] = {}
    dissection_out: dict[str, Any] = {}

    for arm_id in TRACK9_ARMS:
        es_m, _ = load_track9_checkpoint(track9_seed_dir / "spanish" / arm_id / step_tag, device)
        py_m, _ = load_track9_checkpoint(track9_seed_dir / "python" / arm_id / step_tag, device)

        # 1. Zero-training 3-Skill Hybrids: 16E + 12H and 20E + 12H
        hybrids_out[arm_id] = {}
        for label, n_en in (("hybrid_16e_12h", 8), ("hybrid_20e_12h", 12)):
            hyb, pools = build_unified_three_skill_hybrid(
                base_model,
                es_m,
                py_m,
                n_english_keep=n_en,
                en_ranked_by_layer=en_ranked_by_layer,
                cold_indices_by_layer=cold_by_layer,
            )
            ev = evaluate_unified_suite(hyb, eval_bundle, bpt_map, device, pools=pools)
            hybrids_out[arm_id][label] = ev
            g_es_es = ev["head_gate_activations"]["spanish"]["spanish"]["mean"]
            g_es_py = ev["head_gate_activations"]["python"]["spanish"]["mean"]
            g_py_py = ev["head_gate_activations"]["python"]["python"]["mean"]
            g_py_es = ev["head_gate_activations"]["spanish"]["python"]["mean"]
            g_py_ind = ev["head_gate_activations"]["induction"]["python"]["mean"]
            print(
                f"  [{arm_id:17s} | {label}] EN={ev['english']['ppl']:.2f} (WT2={ev['wikitext2']['ppl']:.1f}) "
                f"ES={ev['spanish']['ppl']:.2f} PY={ev['python']['ppl']:.2f} IND={ev['induction']['accuracy_pct']:.2f}% | "
                f"g_es(es/py)={g_es_es:.3f}/{g_es_py:.3f} g_py(py/es/ind)={g_py_py:.3f}/{g_py_es:.3f}/{g_py_ind:.3f}",
                flush=True,
            )
            del hyb
        gc.collect()
        torch.cuda.empty_cache()

        # 2. 2x2 Causal Ablation on BOTH Spanish and Python specialists
        dissection_out[arm_id] = {}
        for dom, m_sp in (("spanish", es_m), ("python", py_m)):
            ab = run_2x2_causal_ablation(
                m_sp,
                domain=dom,
                cold_indices_by_layer=cold_by_layer,
                eval_bundle=eval_bundle,
                bpt_map=bpt_map,
                device=device,
            )
            dissection_out[arm_id][dom] = ab
            print(
                f"  [2x2 | {arm_id:17s} | {dom:7s}] "
                f"Intact(tgt={ab['a_intact']['target']['ppl']:.2f}, ind={ab['a_intact']['induction']['accuracy_pct']:.2f}%) | "
                f"MuteExp(tgt={ab['b_mute_experts_only']['target']['ppl']:.2f}, ind={ab['b_mute_experts_only']['induction']['accuracy_pct']:.2f}%) | "
                f"MuteHds(tgt={ab['c_mute_heads_only']['target']['ppl']:.2f}, ind={ab['c_mute_heads_only']['induction']['accuracy_pct']:.2f}%) | "
                f"MuteBoth(tgt={ab['d_mute_both']['target']['ppl']:.2f}, ind={ab['d_mute_both']['induction']['accuracy_pct']:.2f}%)",
                flush=True,
            )

        del es_m, py_m
        gc.collect()
        torch.cuda.empty_cache()

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    peak_gb = assert_vram_under_cap(device, "track9_phase2_end")
    res = {
        "stage": "track9_phase2_composition_and_2x2_dissection",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "bytes_per_token": bpt_map,
        "three_skill_hybrids": hybrids_out,
        "causal_dissection_2x2": dissection_out,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Track 9 Phase 2 Complete] Wrote {out_path} in {res['elapsed_sec']:.1f}s", flush=True)
    return res


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 9 (Project Theseus): Unified Skill Cartridges")
    p.add_argument("--seed", type=int, default=501)
    p.add_argument("--stage", choices=("all", "train_spanish", "train_python", "phase2"), default="all")
    p.add_argument("--arm", choices=TRACK9_ARMS, default=None)
    p.add_argument(
        "--base-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track8-unseen-skill-packing/seed501/phase1_base"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track9-unified-cartridges"),
    )
    p.add_argument("--fineweb-data-dir", type=Path, default=Path("/mnt/backup/models/census-runs/phase2-45m/data"))
    p.add_argument("--code-cache-dir", type=Path, default=Path("/mnt/backup/models/census-hf/datasets/track1_code_tokens"))
    p.add_argument(
        "--spanish-cache-dir", type=Path, default=Path("/mnt/backup/models/census-hf/datasets/track8_spanish_tokens")
    )
    p.add_argument("--n-cart-heads", type=int, default=2)
    p.add_argument("--phase1-steps", type=int, default=5000)
    p.add_argument("--phase2-steps", type=int, default=5000)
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
    seed_dir = args.out_dir / f"seed{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt_path = args.base_dir / f"base_step_{args.phase1_steps:06d}.pt"
    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"Track 8 Phase 1 base checkpoint missing: {base_ckpt_path}")

    device = resolve_track8_gpu()
    free_gb, total_gb = (x / 1e9 for x in torch.cuda.mem_get_info(0))
    print(f"[GPU] {torch.cuda.get_device_name(0)} | free={free_gb:.2f}GB / total={total_gb:.2f}GB", flush=True)

    prose_tokens = np.memmap(args.fineweb_data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    spanish_tokens = np.memmap(args.spanish_cache_dir / "spanish_train_tokens.bin", dtype=np.uint16, mode="r")
    python_tokens = np.memmap(args.code_cache_dir / "code_train_tokens.bin", dtype=np.uint16, mode="r")

    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))
    eval_bundle = build_eval_bundle(
        hf_root=hf_root,
        fineweb_data_dir=args.fineweb_data_dir,
        spanish_cache_dir=args.spanish_cache_dir,
        code_cache_dir=args.code_cache_dir,
    )
    bpt_map = compute_bpt_map(eval_bundle, tokenizer)
    arms_to_run = (args.arm,) if args.arm is not None else TRACK9_ARMS

    spanish_results: dict[str, Any] = {}
    if args.stage in ("all", "train_spanish"):
        base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        for arm_id in arms_to_run:
            spanish_results[arm_id] = train_track9_arm(
                domain="spanish",
                arm_id=arm_id,
                arm_dir=seed_dir / "spanish" / arm_id,
                base_ckpt=base_ckpt,
                prose_tokens=prose_tokens,
                target_tokens=spanish_tokens,
                eval_bundle=eval_bundle,
                bpt_map=bpt_map,
                device=device,
                args=args,
            )
        del base_ckpt
        gc.collect()

    python_results: dict[str, Any] = {}
    if args.stage in ("all", "train_python"):
        base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        for arm_id in arms_to_run:
            python_results[arm_id] = train_track9_arm(
                domain="python",
                arm_id=arm_id,
                arm_dir=seed_dir / "python" / arm_id,
                base_ckpt=base_ckpt,
                prose_tokens=prose_tokens,
                target_tokens=python_tokens,
                eval_bundle=eval_bundle,
                bpt_map=bpt_map,
                device=device,
                args=args,
            )
        del base_ckpt
        gc.collect()

    phase2_res: dict[str, Any] | None = None
    if args.stage in ("all", "phase2"):
        phase2_res = run_phase2_composition_and_dissection(
            track9_seed_dir=seed_dir,
            base_ckpt_path=base_ckpt_path,
            eval_bundle=eval_bundle,
            bpt_map=bpt_map,
            device=device,
            args=args,
        )

    # Assemble unified summary JSON from disk
    for dom, target_dict in (("spanish", spanish_results), ("python", python_results)):
        for arm_id in TRACK9_ARMS:
            rp = seed_dir / dom / arm_id / "arm_result.json"
            if arm_id not in target_dict and rp.exists():
                target_dict[arm_id] = json.loads(rp.read_text(encoding="utf-8"))
    if phase2_res is None and (seed_dir / "phase2_composition_dissection" / "phase2_results.json").exists():
        phase2_res = json.loads(
            (seed_dir / "phase2_composition_dissection" / "phase2_results.json").read_text(encoding="utf-8")
        )

    summary = {
        "experiment": "track9_unified_skill_cartridges",
        "seed": args.seed,
        "base_checkpoint": str(base_ckpt_path),
        "bytes_per_token": bpt_map,
        "spanish": spanish_results,
        "python": python_results,
        "phase2_composition_dissection": phase2_res,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    summary_path = seed_dir / "track9_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Track 9 Complete] Wrote {summary_path} in {summary['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
