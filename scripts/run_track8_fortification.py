"""Track 8 Fortification (Priorities 1-3): Diagnostics, Controls, Param-Matched LoRA & 4-Skill Hybrids.

Executes all fortification stages on RTX 4090 (UUID-pinned, peak VRAM < 6 GB, never calling nvidia-smi):
  - Priority 1 (Zero-Training Diagnostics & Controls, reusing saved seed501 checkpoints):
      1. Exact trainable-parameter breakdown per arm, frozen-core drift audit, full HP/LR table.
      2. Bits-per-Byte (BPB) alongside PPL across English, WT-2, Spanish, Python (and French).
      3. Traffic-normalized muting ablation (delta log-PPL / muted gate mass) + explicit muting
         protocols (-inf pre-softmax vs. post-softmax pre-topk renorm vs. post-topk renorm vs.
         post-topk zero) + 3x shuffled eval noise floor on base step_5000.
      4. Random-cartridge hybrid controls (W_down=0 mean-router, W_down=0 matched-router,
         trained-router + W_down=0, and random non-zero matched-norm) to test WT-2 265.9 -> 259.0.
      5. Zero-grad 3-scalar router bias sweep (b_en, b_es, b_py) on 1,024 train-stream tokens/domain.
      6. Zero-training Additive LoRA Merge baseline (0.5, 0.5) & (1.0, 1.0) on lora_matched.
  - Priority 2 (Param-Matched High-Rank LoRA, ~37.6M params):
      - Train lora_param_matched (r=88 LoRA on all 16 experts' FFNs + unfrozen router, 37.55M
        trainable params, frozen attention/embeddings/norms, exact 5k steps / 50-50 / seed=501)
        on Spanish and Python + evaluate zero-training additive merge (0.5, 0.5) & (1.0, 1.0).
  - Priority 3 (Skill #4 French Wikipedia & 4-Skill Hybrid Scaling):
      - Cache wikimedia/wikipedia 20231101.fr (42M train + 2M val, document-disjoint, GPT-2 BPE).
      - Train frozen_core_packing (5k -> 10k, 50/50 English + French, bit-for-bit frozen core).
      - Evaluate 4-Skill Zero-Training Hybrids (16E squeezed, 20E appended, 24E full-core appended,
        all top-2 active) with 4x4 routing matrices, PPL & BPB before and after 4-scalar bias sweep.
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
from pathlib import Path
from typing import Any

# Hardware & allocator hygiene (MUST be set before importing torch; NEVER use expandable_segments)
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
from run_track8_unseen_skill_packing import (  # noqa: E402
    ARM_IDS,
    LoRALinear,
    LoRASwiGLUMoELayer,
    SplitSlotSwiGLUMoELayer,
    Track8SwiGLUMoELayer,
    Track8TinyMoE,
    _dispatch_swiglu_experts,
    _load_model_from_ckpt,
    attach_tinymoe_lora_,
    build_eval_bundle,
    build_three_skill_hybrid_16e,
    collect_routing_rates,
    evaluate_val_ppl,
    merge_and_unwrap_tinymoe_lora_,
    rebirth_cold_slots_,
    resolve_track8_gpu,
    unwrap_model_split_slots_,
    wrap_model_split_slots_,
)

from head_census.hygiene import enforce_hf_home  # noqa: E402

VRAM_HARD_CAP_GB = 6.0


# ---------------------------------------------------------------------------
# VRAM Guard & Byte-Level BPB Helpers
# ---------------------------------------------------------------------------


def assert_vram_under_cap(device: torch.device, label: str, cap_gb: float = VRAM_HARD_CAP_GB) -> float:
    if device.type != "cuda":
        return 0.0
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    if peak_gb >= cap_gb:
        raise RuntimeError(f"HARD VRAM SAFETY FAILURE [{label}]: peak {peak_gb:.3f} GB >= {cap_gb:.2f} GB")
    return peak_gb


def build_gpt2_token_byte_lengths(tokenizer: Any) -> np.ndarray:
    """Exact UTF-8 byte length per GPT-2 BPE token ID (0 for special EOS separator)."""
    vocab = tokenizer.get_vocab()
    eos_id = int(tokenizer.eos_token_id)
    n_vocab = max(int(tokenizer.vocab_size), max(vocab.values()) + 1)
    lengths = np.zeros(n_vocab, dtype=np.int64)
    for piece, tid in vocab.items():
        lengths[int(tid)] = 0 if int(tid) == eos_id else len(piece)
    return lengths


def compute_bytes_per_token(targets: torch.Tensor, id_to_nbytes: np.ndarray) -> float:
    arr = targets.detach().cpu().numpy().reshape(-1)
    total_bytes = int(id_to_nbytes[arr].sum())
    if total_bytes <= 0:
        raise ValueError("Total decoded bytes must be positive.")
    return float(total_bytes) / float(arr.size)


def ce_nats_to_bpb(ce_nats: float, bytes_per_token: float) -> float:
    return float(ce_nats) / (math.log(2.0) * float(bytes_per_token))


def compute_bpt_map(eval_bundle: dict[str, Any], tokenizer: Any) -> dict[str, float]:
    id_to_nb = build_gpt2_token_byte_lengths(tokenizer)
    out = {
        "english": round(compute_bytes_per_token(eval_bundle["en_y"], id_to_nb), 6),
        "wikitext2": round(compute_bytes_per_token(eval_bundle["wt_y"], id_to_nb), 6),
        "spanish": round(compute_bytes_per_token(eval_bundle["es_y"], id_to_nb), 6),
        "python": round(compute_bytes_per_token(eval_bundle["py_y"], id_to_nb), 6),
    }
    if "fr_y" in eval_bundle:
        out["french"] = round(compute_bytes_per_token(eval_bundle["fr_y"], id_to_nb), 6)
    return out


@torch.no_grad()
def evaluate_domains_ppl_bpb(
    model: Track8TinyMoE,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    *,
    include_french: bool = False,
    pools: dict[str, list[list[int]]] | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate PPL, CE (nats), BPB on English, WT-2, Spanish, Python (, French) + Induction + optional pool routing."""
    doms = [("english", "en"), ("wikitext2", "wt"), ("spanish", "es"), ("python", "py")]
    if include_french and "fr_x" in eval_bundle:
        doms.append(("french", "fr"))

    res: dict[str, Any] = {}
    for dom_name, key_prefix in doms:
        ce, ppl = evaluate_val_ppl(
            model, eval_bundle[f"{key_prefix}_x"], eval_bundle[f"{key_prefix}_y"], device, batch_size=batch_size
        )
        bpb = ce_nats_to_bpb(ce, bpt_map[dom_name])
        res[dom_name] = {
            "loss": round(ce, 5),
            "ppl": round(ppl, 3),
            "bpb": round(bpb, 4),
        }
    res["induction"] = evaluate_moe_induction(model, eval_bundle["ind_batch"], device)

    if pools is not None:
        route_doms = [("english", "en"), ("spanish", "es"), ("python", "py")]
        if include_french and "fr_x" in eval_bundle:
            route_doms.append(("french", "fr"))
        top_k = float(model.config.top_k)
        matrix: dict[str, dict[str, float]] = {}
        for dom_name, key_prefix in route_doms:
            rates = collect_routing_rates(model, eval_bundle[f"{key_prefix}_x"], device, batch_size=batch_size)
            matrix[dom_name] = {}
            for pool_name, idx_by_l in pools.items():
                share = float(np.mean([rates[l, idx_by_l[l]].sum() / top_k for l in range(len(idx_by_l))]))
                matrix[dom_name][pool_name] = round(share, 4)
        res["pool_routing_matrix"] = matrix
    return res


# ---------------------------------------------------------------------------
# Priority 1A: Exact Trainable-Parameter Breakdown, Weight Drift Audit & HP Table
# ---------------------------------------------------------------------------


def compute_exact_param_breakdown(cfg: TinyMoEConfig, *, cold_count: int = 4) -> dict[str, Any]:
    """Verify exact trainable-parameter breakdowns by constructing live model/wrapper instances."""
    cold_by_layer = [list(range(cold_count)) for _ in range(cfg.n_layer)]

    def _count_unique(params: list[nn.Parameter]) -> int:
        seen: set[int] = set()
        total = 0
        for p in params:
            if id(p) not in seen:
                seen.add(id(p))
                total += int(p.numel())
        return total

    # 1. Base / static_16
    m_static = Track8TinyMoE(cfg, active_count=cfg.n_experts_max)
    static_groups: dict[str, int] = {
        "wte_tied_lm_head": int(m_static.wte.weight.numel()),
        "layernorms": int(sum(p.numel() for n, p in m_static.named_parameters() if ".ln" in n or n.startswith("ln_f"))),
        "attention_qkvo": int(sum(p.numel() for n, p in m_static.named_parameters() if ".attn." in n)),
        "moe_router_weight": int(sum(p.numel() for n, p in m_static.named_parameters() if ".moe.gate.weight" in n)),
        "moe_router_bias_trainable": int(
            sum(p.numel() for n, p in m_static.named_parameters() if ".moe.router_bias" in n and p.requires_grad)
        ),
        "moe_w_gate_up": int(sum(p.numel() for n, p in m_static.named_parameters() if ".moe.w_gate_up" in n)),
        "moe_w_down": int(sum(p.numel() for n, p in m_static.named_parameters() if ".moe.w_down" in n)),
    }
    static_total = _count_unique([p for p in m_static.parameters() if p.requires_grad])
    assert static_total == sum(static_groups.values()), (static_total, sum(static_groups.values()))

    # 2. late_mitosis_fixed (same as static_16 + trainable router_bias = +128)
    m_mit = Track8TinyMoE(cfg, active_count=cfg.n_experts_max)
    for blk in m_mit.blocks:
        blk.moe.router_bias.requires_grad_(True)
    mit_total = _count_unique([p for p in m_mit.parameters() if p.requires_grad])

    # 3. co_adaptive_neurogenesis (all params trainable: 37.77M packed @ 1.0x local_lr + 147.44M core @ 0.2x base_lr)
    m_coad = Track8TinyMoE(cfg, active_count=cfg.n_experts_max)
    coad_packed, coad_core = wrap_model_split_slots_(m_coad, cold_by_layer, freeze_core=False)
    coad_packed_n = _count_unique(coad_packed)
    coad_core_n = _count_unique(coad_core)

    # 4. frozen_core_packing (strictly 4 experts * 8L + 4 router rows * 8L)
    m_froz = Track8TinyMoE(cfg, active_count=cfg.n_experts_max)
    froz_packed, froz_core = wrap_model_split_slots_(m_froz, cold_by_layer, freeze_core=True)
    assert len(froz_core) == 0
    froz_breakdown = {
        "packed_4_w_gate_up": int(sum(blk.moe.packed_w_gate_up.numel() for blk in m_froz.blocks)),
        "packed_4_w_down": int(sum(blk.moe.packed_w_down.numel() for blk in m_froz.blocks)),
        "packed_4_router_rows": int(sum(blk.moe.packed_gate.numel() for blk in m_froz.blocks)),
    }
    froz_total = _count_unique(froz_packed)
    assert froz_total == sum(froz_breakdown.values())

    # 5. lora_matched (attn q/k/v/o r=32 + 16 experts r=8 + router)
    m_lora = Track8TinyMoE(cfg, active_count=cfg.n_experts_max)
    lora_p, router_p = attach_tinymoe_lora_(m_lora, attn_r=32, attn_alpha=64.0, expert_r=8, expert_alpha=16.0)
    lora_matched_breakdown = {
        "attn_qkvo_lora_r32": int(
            sum(
                getattr(blk.attn, nm).lora_A.numel() + getattr(blk.attn, nm).lora_B.numel()
                for blk in m_lora.blocks
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj")
            )
        ),
        "expert_w_gate_up_lora_r8": int(
            sum(blk.moe.gu_lora_A.numel() + blk.moe.gu_lora_B.numel() for blk in m_lora.blocks)
        ),
        "expert_w_down_lora_r8": int(
            sum(blk.moe.dn_lora_A.numel() + blk.moe.dn_lora_B.numel() for blk in m_lora.blocks)
        ),
        "router_gate_unfrozen": int(sum(p.numel() for p in router_p)),
    }
    lora_matched_total = _count_unique(lora_p + router_p)
    assert lora_matched_total == sum(lora_matched_breakdown.values())

    # 6. lora_param_matched (all 16 experts r=88 + router, attention frozen)
    m_lorapm = Track8TinyMoE(cfg, active_count=cfg.n_experts_max)
    lpm_p, lpm_r = attach_flexible_tinymoe_lora_(
        m_lorapm, attn_r=0, attn_alpha=0.0, expert_r=88, expert_alpha=88.0
    )
    lpm_breakdown = {
        "attn_qkvo_lora_r0": 0,
        "expert_w_gate_up_lora_r88": int(
            sum(blk.moe.gu_lora_A.numel() + blk.moe.gu_lora_B.numel() for blk in m_lorapm.blocks)
        ),
        "expert_w_down_lora_r88": int(
            sum(blk.moe.dn_lora_A.numel() + blk.moe.dn_lora_B.numel() for blk in m_lorapm.blocks)
        ),
        "router_gate_unfrozen": int(sum(p.numel() for p in lpm_r)),
    }
    lpm_total = _count_unique(lpm_p + lpm_r)
    assert lpm_total == sum(lpm_breakdown.values())

    hp_table = {
        "shared": {
            "optimizer": "AdamW (fused=True)",
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "grad_clip": 1.0,
            "aux_coef": 0.01,
            "effective_batch_size": 64,
            "micro_batch": 16,
            "grad_accum": 4,
            "seq_len": 256,
            "phase2_steps": 5000,
            "phase2_tokens": 81_920_000,
            "data_mix": "50% English FineWeb-Edu + 50% Unseen Target",
            "seed": 501,
            "base_lr_schedule_5k_to_10k": "cosine continuation from 10k schedule (5.50e-4 -> 1.00e-4)",
            "local_lr_schedule_5k_to_10k": "500-step linear warmup (0 -> 1.00e-3) + cosine decay to 1.00e-4",
        },
        "arms": {
            "static_16": {
                "trainable_params": static_total,
                "lr_schedule": "base_lr (5.50e-4 -> 1.00e-4)",
                "weight_decay": "0.1 (2D+), 0.0 (1D)",
                "opt_state_init": "resumed exact step-5k AdamW",
                "target_modules": "all weights (router_bias frozen=0)",
            },
            "late_mitosis_fixed": {
                "trainable_params": mit_total,
                "lr_schedule": "base_lr (5.50e-4 -> 1.00e-4)",
                "weight_decay": "0.1 (2D+), 0.0 (1D + router_bias)",
                "opt_state_init": "resumed step-5k AdamW, zeroed on 4 split daughter slots",
                "target_modules": "all weights + router_bias (128)",
            },
            "co_adaptive_neurogenesis": {
                "trainable_params": coad_packed_n + coad_core_n,
                "packed_params": coad_packed_n,
                "core_params": coad_core_n,
                "lr_schedule": "packed: local_lr (0->1e-3->1e-4); core: 0.2 * base_lr (1.10e-4 -> 2.00e-5)",
                "weight_decay": "0.1 (2D+), 0.0 (1D)",
                "opt_state_init": "sliced exact step-5k AdamW on core; fresh AdamW on 4 packed slots",
                "target_modules": "4 rebirthed experts + 4 router rows (high LR) + core (0.2x LR)",
            },
            "frozen_core_packing": {
                "trainable_params": froz_total,
                "breakdown": froz_breakdown,
                "lr_schedule": "local_lr (500-step warmup 0->1e-3 -> 1e-4)",
                "weight_decay": "0.1",
                "opt_state_init": "fresh AdamW on 4 packed slots only",
                "target_modules": "4 rebirthed experts (W_gate_up, W_down) + 4 router rows per layer; core 100% frozen",
            },
            "lora_matched": {
                "trainable_params": lora_matched_total,
                "breakdown": lora_matched_breakdown,
                "ranks_and_alphas": "attn q/k/v/o r=32 alpha=64 (scale=2.0); 16 experts W_gu/W_dn r=8 alpha=16 (scale=2.0); router full",
                "lr_schedule": "local_lr (500-step warmup 0->1e-3 -> 1e-4)",
                "weight_decay": "0.01 (LoRA A/B), 0.1 (router)",
                "opt_state_init": "fresh AdamW on LoRA + router",
                "target_modules": "attn q/k/v/o + all 16 experts (W_gate_up, W_down) + all 16 router rows",
            },
            "lora_param_matched": {
                "trainable_params": lpm_total,
                "breakdown": lpm_breakdown,
                "ranks_and_alphas": "attn frozen (r=0); 16 experts W_gu/W_dn r=88 alpha=88 (scale=1.0); router full",
                "lr_schedule": "local_lr (500-step warmup 0->1e-3 -> 1e-4)",
                "weight_decay": "0.01 (LoRA A/B), 0.1 (router)",
                "opt_state_init": "fresh AdamW on LoRA + router",
                "target_modules": "all 16 experts (W_gate_up, W_down) + all 16 router rows; attn/wte/ln 100% frozen",
            },
        },
    }
    return {
        "static_16_groups": static_groups,
        "static_16_total": static_total,
        "late_mitosis_fixed_total": mit_total,
        "co_adaptive_packed": coad_packed_n,
        "co_adaptive_core": coad_core_n,
        "frozen_core_total": froz_total,
        "frozen_core_breakdown": froz_breakdown,
        "lora_matched_total": lora_matched_total,
        "lora_matched_breakdown": lora_matched_breakdown,
        "lora_param_matched_total": lpm_total,
        "lora_param_matched_breakdown": lpm_breakdown,
        "hyperparameter_table": hp_table,
    }


def audit_checkpoint_weight_drift(
    base_sd: dict[str, torch.Tensor],
    arm_sd: dict[str, torch.Tensor],
    cold_indices_by_layer: list[list[int]],
    n_experts_max: int = 16,
) -> dict[str, float]:
    """Compute exact max-abs and Frobenius weight diffs by component vs. Phase 1 base checkpoint."""
    wte_sq = 0.0
    wte_max = 0.0
    attn_sq = 0.0
    attn_max = 0.0
    ln_sq = 0.0
    ln_max = 0.0
    core_exp_sq = 0.0
    core_exp_max = 0.0
    core_rt_sq = 0.0
    core_rt_max = 0.0
    pack_exp_sq = 0.0
    pack_exp_max = 0.0
    pack_rt_sq = 0.0
    pack_rt_max = 0.0

    for k, b_t in base_sd.items():
        if k not in arm_sd:
            continue
        diff = (arm_sd[k].float() - b_t.float())
        if k in ("wte.weight", "lm_head.weight"):
            if k == "wte.weight":
                wte_sq += float((diff * diff).sum().item())
                wte_max = max(wte_max, float(diff.abs().max().item()))
        elif ".attn." in k:
            attn_sq += float((diff * diff).sum().item())
            attn_max = max(attn_max, float(diff.abs().max().item()))
        elif ".ln" in k or k.startswith("ln_f"):
            ln_sq += float((diff * diff).sum().item())
            ln_max = max(ln_max, float(diff.abs().max().item()))
        elif ".moe." in k and any(s in k for s in ("gate.weight", "w_gate_up", "w_down", "router_bias")):
            l_idx = int(k.split(".")[1])
            cold = cold_indices_by_layer[l_idx]
            cold_set = set(cold)
            core = [i for i in range(n_experts_max) if i not in cold_set]
            d_core = diff[core]
            d_pack = diff[cold]
            if "gate.weight" in k or "router_bias" in k:
                core_rt_sq += float((d_core * d_core).sum().item())
                core_rt_max = max(core_rt_max, float(d_core.abs().max().item()))
                pack_rt_sq += float((d_pack * d_pack).sum().item())
                pack_rt_max = max(pack_rt_max, float(d_pack.abs().max().item()))
            else:
                core_exp_sq += float((d_core * d_core).sum().item())
                core_exp_max = max(core_exp_max, float(d_core.abs().max().item()))
                pack_exp_sq += float((d_pack * d_pack).sum().item())
                pack_exp_max = max(pack_exp_max, float(d_pack.abs().max().item()))

    return {
        "delta_wte_fro": round(math.sqrt(wte_sq), 6),
        "delta_wte_max": wte_max,
        "delta_attn_fro": round(math.sqrt(attn_sq), 6),
        "delta_attn_max": attn_max,
        "delta_ln_fro": round(math.sqrt(ln_sq), 6),
        "delta_ln_max": ln_max,
        "delta_core12_experts_fro": round(math.sqrt(core_exp_sq), 6),
        "delta_core12_experts_max": core_exp_max,
        "delta_core12_router_fro": round(math.sqrt(core_rt_sq), 6),
        "delta_core12_router_max": core_rt_max,
        "delta_packed4_experts_fro": round(math.sqrt(pack_exp_sq), 6),
        "delta_packed4_experts_max": round(pack_exp_max, 6),
        "delta_packed4_router_fro": round(math.sqrt(pack_rt_sq), 6),
        "delta_packed4_router_max": round(pack_rt_max, 6),
    }


# ---------------------------------------------------------------------------
# Priority 1B: Explicit Muting Protocols & Traffic-Normalized Causal Impact
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_with_muting_protocol(
    model: Track8TinyMoE,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    muted_indices_by_layer: list[list[int]] | None,
    protocol: str,
    device: torch.device,
    *,
    bpt: float,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate CE/PPL/BPB under explicit MoE muting protocols & measure intact muted gate mass.

    Protocols:
      - 'intact': standard forward (also measures intact gate mass on muted_indices_by_layer).
      - 'pre_softmax_neg_inf': mask logits of muted slots to -inf before softmax & top-2 (reroutes).
      - 'post_softmax_pre_topk_renorm': softmax over all E, zero muted probs, renormalize, then top-2.
      - 'post_topk_renorm': pick top-2 over all E intact, zero muted expert weights, renorm surviving top-2 weight.
      - 'post_topk_zero_no_renorm': pick top-2 over all E intact, strictly zero muted expert outputs (no renorm).
    """
    valid = {
        "intact",
        "pre_softmax_neg_inf",
        "post_softmax_pre_topk_renorm",
        "post_topk_renorm",
        "post_topk_zero_no_renorm",
    }
    if protocol not in valid:
        raise ValueError(f"Unknown muting protocol {protocol!r}; expected one of {sorted(valid)}")

    was_train = model.training
    model.eval()
    n_layer = len(model.blocks)
    e_act = model.blocks[0].moe.active_count
    mute_masks = [torch.zeros(e_act, dtype=torch.bool, device=device) for _ in range(n_layer)]
    if muted_indices_by_layer is not None:
        for l_idx in range(n_layer):
            for idx in muted_indices_by_layer[l_idx]:
                mute_masks[l_idx][int(idx)] = True

    total_loss = 0.0
    total_tok = 0
    # Gate mass accumulators (meaningful on 'intact' pass)
    sm_mass_sum = np.zeros(n_layer, dtype=np.float64)
    tk_w_mass_sum = np.zeros(n_layer, dtype=np.float64)
    sel_share_sum = np.zeros(n_layer, dtype=np.float64)
    dev_type = "cuda" if device.type == "cuda" else "cpu"

    for i in range(0, val_x.shape[0], batch_size):
        xb = val_x[i : i + batch_size].to(device=device)
        yb = val_y[i : i + batch_size].to(device=device)
        bsz, seq_len = xb.shape
        n_batch_tok = bsz * seq_len

        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
            x = model.wte(xb)
            rope = (
                model.rope_cos[:, :, :seq_len, :].to(dtype=x.dtype),
                model.rope_sin[:, :, :seq_len, :].to(dtype=x.dtype),
            )
            for l_idx, blk in enumerate(model.blocks):
                x = x + blk.attn(blk.ln1(x), rope_cos_sin=rope)
                h = blk.ln2(x)
                moe = blk.moe
                assert isinstance(moe, Track8SwiGLUMoELayer)
                flat_h = h.reshape(-1, h.shape[-1])
                logits = moe.gate(flat_h)[:, :e_act] + moe.router_bias[:e_act].to(dtype=flat_h.dtype)
                m_l = mute_masks[l_idx]

                if protocol == "intact":
                    probs = F.softmax(logits.float(), dim=-1)
                    topk_vals, topk_idx = torch.topk(probs, k=moe.top_k, dim=-1)
                    topk_w = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(h.dtype)
                    if m_l.any():
                        sm_mass_sum[l_idx] += float(probs[:, m_l].sum(dim=-1).sum().item())
                        is_muted = m_l[topk_idx]
                        tk_w_mass_sum[l_idx] += float((topk_w.float() * is_muted.float()).sum().item())
                        sel_share_sum[l_idx] += float(is_muted.float().sum().item()) / float(moe.top_k)

                elif protocol == "pre_softmax_neg_inf":
                    if m_l.any():
                        logits = logits.masked_fill(m_l.unsqueeze(0), float("-inf"))
                    probs = F.softmax(logits.float(), dim=-1)
                    topk_vals, topk_idx = torch.topk(probs, k=moe.top_k, dim=-1)
                    topk_w = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(h.dtype)

                elif protocol == "post_softmax_pre_topk_renorm":
                    probs = F.softmax(logits.float(), dim=-1)
                    if m_l.any():
                        probs = probs.masked_fill(m_l.unsqueeze(0), 0.0)
                        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    topk_vals, topk_idx = torch.topk(probs, k=moe.top_k, dim=-1)
                    topk_w = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(h.dtype)

                elif protocol == "post_topk_renorm":
                    probs = F.softmax(logits.float(), dim=-1)
                    topk_vals, topk_idx = torch.topk(probs, k=moe.top_k, dim=-1)
                    topk_w_f = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    if m_l.any():
                        keep = (~m_l[topk_idx]).float()
                        kept_w = topk_w_f * keep
                        denom = kept_w.sum(dim=-1, keepdim=True)
                        topk_w = torch.where(denom > 1e-9, kept_w / denom.clamp_min(1e-9), torch.zeros_like(kept_w)).to(
                            h.dtype
                        )
                    else:
                        topk_w = topk_w_f.to(h.dtype)

                elif protocol == "post_topk_zero_no_renorm":
                    probs = F.softmax(logits.float(), dim=-1)
                    topk_vals, topk_idx = torch.topk(probs, k=moe.top_k, dim=-1)
                    topk_w_f = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    if m_l.any():
                        topk_w_f = topk_w_f * (~m_l[topk_idx]).float()
                    topk_w = topk_w_f.to(h.dtype)

                moe_out = _dispatch_swiglu_experts(flat_h, topk_idx, topk_w, moe.w_gate_up, moe.w_down, e_act)
                x = x + moe_out.view(bsz, seq_len, -1)

            # Chunked CE over final LM head
            h_f = model.ln_f(x).reshape(-1, x.shape[-1])
            y_f = yb.reshape(-1)
            ce_sum = 0.0
            for hc, yc in zip(h_f.chunk(2, dim=0), y_f.chunk(2, dim=0)):
                ce_sum += float(F.cross_entropy(F.linear(hc, model.lm_head.weight), yc, reduction="sum").item())
            total_loss += ce_sum
            total_tok += n_batch_tok

    if was_train:
        model.train()

    ce_mean = total_loss / max(1, total_tok)
    out: dict[str, Any] = {
        "loss": round(ce_mean, 5),
        "ppl": round(math.exp(min(ce_mean, 20.0)), 3),
        "bpb": round(ce_nats_to_bpb(ce_mean, bpt), 4),
    }
    if protocol == "intact" and muted_indices_by_layer is not None:
        out["muted_softmax_prob_mass"] = round(float(np.mean(sm_mass_sum / max(1, total_tok))), 4)
        out["muted_topk_weight_mass"] = round(float(np.mean(tk_w_mass_sum / max(1, total_tok))), 4)
        out["muted_selection_share"] = round(float(np.mean(sel_share_sum / max(1, total_tok))), 4)
        out["muted_topk_weight_mass_by_layer"] = [
            round(float(v), 4) for v in (tk_w_mass_sum / max(1, total_tok))
        ]
    return out


# ---------------------------------------------------------------------------
# Priority 1C: 3x Shuffled Eval Noise Floor on Base step_5000
# ---------------------------------------------------------------------------


@torch.no_grad()
def measure_eval_noise_floor(
    base_model: Track8TinyMoE,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    *,
    n_passes: int = 3,
) -> dict[str, Any]:
    """Run n_passes sequence-shuffled bf16 eval passes + 1 exact fp32 pass to establish eval noise floor."""
    passes: list[dict[str, Any]] = []
    for p_idx in range(n_passes):
        rng = np.random.default_rng(100 + p_idx)
        shuf_bundle: dict[str, Any] = {"ind_batch": eval_bundle["ind_batch"]}
        for pref in ("en", "wt", "es", "py"):
            n = eval_bundle[f"{pref}_x"].shape[0]
            perm = torch.from_numpy(rng.permutation(n))
            shuf_bundle[f"{pref}_x"] = eval_bundle[f"{pref}_x"][perm]
            shuf_bundle[f"{pref}_y"] = eval_bundle[f"{pref}_y"][perm]
        passes.append(evaluate_domains_ppl_bpb(base_model, shuf_bundle, bpt_map, device))

    # Exact fp32 pass (no autocast) for bf16-vs-fp32 offset check
    fp32_ref: dict[str, Any] = {}
    base_model.eval()
    for dom_name, pref in (("english", "en"), ("wikitext2", "wt"), ("spanish", "es"), ("python", "py")):
        vx = eval_bundle[f"{pref}_x"]
        vy = eval_bundle[f"{pref}_y"]
        tot_l = 0.0
        tot_t = 0
        for i in range(0, vx.shape[0], 16):
            xb = vx[i : i + 16].to(device)
            yb = vy[i : i + 16].to(device)
            ce, _ = base_model.forward_loss_only(xb, yb, n_ce_chunks=4)
            n = int(yb.numel())
            tot_l += float(ce.item()) * n
            tot_t += n
        ce_m = tot_l / max(1, tot_t)
        fp32_ref[dom_name] = {
            "loss": round(ce_m, 5),
            "ppl": round(math.exp(min(ce_m, 20.0)), 3),
            "bpb": round(ce_nats_to_bpb(ce_m, bpt_map[dom_name]), 4),
        }

    summary: dict[str, Any] = {}
    for dom in ("english", "wikitext2", "spanish", "python"):
        ppls = [p[dom]["ppl"] for p in passes]
        losses = [p[dom]["loss"] for p in passes]
        bpbs = [p[dom]["bpb"] for p in passes]
        summary[dom] = {
            "ppls": ppls,
            "ppl_mean": round(float(np.mean(ppls)), 4),
            "ppl_std": round(float(np.std(ppls)), 4),
            "ppl_range": round(float(np.max(ppls) - np.min(ppls)), 4),
            "loss_std_nats": round(float(np.std(losses)), 6),
            "bpb_std": round(float(np.std(bpbs)), 5),
            "fp32_ppl": fp32_ref[dom]["ppl"],
            "bf16_minus_fp32_ppl": round(float(np.mean(ppls)) - fp32_ref[dom]["ppl"], 4),
        }
    ind_accs = [p["induction"]["accuracy_pct"] for p in passes]
    summary["induction_acc_pct"] = {
        "values": ind_accs,
        "mean": round(float(np.mean(ind_accs)), 3),
        "std": round(float(np.std(ind_accs)), 4),
        "range": round(float(np.max(ind_accs) - np.min(ind_accs)), 4),
    }
    return {"passes": passes, "fp32_ref": fp32_ref, "summary": summary}


# ---------------------------------------------------------------------------
# Priority 1D: Random-Cartridge Hybrid Controls (WT-2 265.9 -> 259.0 check)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_random_cartridge_hybrid_16e(
    base_model: Track8TinyMoE,
    es_frozen: Track8TinyMoE,
    py_frozen: Track8TinyMoE,
    *,
    en_ranked_by_layer: list[list[int]],
    cold_indices_by_layer: list[list[int]],
    mode: str,
    seed: int = 20261211,
) -> tuple[Track8TinyMoE, dict[str, list[list[int]]]]:
    """Build Hybrid 16E random controls with exact same top-8 English core + 8 random/zeroed slots.

    Modes:
      - 'random_ortho_wdown0_mean_router': W_down=0, ortho W_gate_up, mean-core router init.
      - 'random_ortho_wdown0_matched_router': W_down=0, ortho W_gate_up, random router rows
        matched in L2 norm per layer to trained Spanish/Python packed router rows.
      - 'trained_router_wdown0_experts': EXACT trained Spanish/Python packed router rows,
        paired with W_down=0 experts (tests pure top-2 routing dilution!).
      - 'random_nonzero_matched_norm': ortho W_gate_up + random W_down matched in Frobenius norm
        to trained Spanish/Python packed experts, + matched-norm random router rows.
    """
    valid = {
        "random_ortho_wdown0_mean_router",
        "random_ortho_wdown0_matched_router",
        "trained_router_wdown0_experts",
        "random_nonzero_matched_norm",
    }
    if mode not in valid:
        raise ValueError(f"Unknown random control mode {mode!r}")

    cfg = base_model.config
    dev = next(base_model.parameters()).device
    hybrid = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(dev)
    hybrid.load_state_dict({k: v.detach().clone() for k, v in base_model.state_dict().items()})

    gen = torch.Generator(device="cpu").manual_seed(seed)
    pools: dict[str, list[list[int]]] = {"english_8": [], "rand_slot_a_4": [], "rand_slot_b_4": []}

    for l_idx in range(cfg.n_layer):
        cold_4 = list(cold_indices_by_layer[l_idx])
        cold_set = set(cold_4)
        core_ranked = [e for e in en_ranked_by_layer[l_idx] if e not in cold_set]
        en_top_8 = core_ranked[:8]
        dest_b_4 = core_ranked[8:12]
        pools["english_8"].append(en_top_8)
        pools["rand_slot_a_4"].append(cold_4)
        pools["rand_slot_b_4"].append(dest_b_4)

        h_moe = hybrid.blocks[l_idx].moe
        es_moe = es_frozen.blocks[l_idx].moe
        py_moe = py_frozen.blocks[l_idx].moe
        assert isinstance(h_moe, Track8SwiGLUMoELayer)
        assert isinstance(es_moe, Track8SwiGLUMoELayer) and isinstance(py_moe, Track8SwiGLUMoELayer)

        core_gu_norm = float(h_moe.w_gate_up.data[en_top_8].float().norm(dim=(1, 2)).mean().clamp_min(1e-6).item())
        g_core = h_moe.gate.weight.data[en_top_8].float()
        g_mean = g_core.mean(dim=0)
        g_std = float(g_core.std().clamp_min(1e-6).item())

        for donor_moe, dst_slots in ((es_moe, cold_4), (py_moe, dest_b_4)):
            for src_s, dst_s in zip(cold_4, dst_slots):
                # Orthogonal W_gate_up matched in norm
                q = torch.empty((cfg.d_model, 2 * cfg.d_ff_expert), dtype=torch.float32)
                nn.init.orthogonal_(q, generator=gen)
                if mode == "random_nonzero_matched_norm":
                    target_gu_norm = float(donor_moe.w_gate_up.detach()[src_s].float().norm().clamp_min(1e-6).item())
                else:
                    target_gu_norm = core_gu_norm
                q = q * (target_gu_norm / max(float(q.norm().item()), 1e-8))
                h_moe.w_gate_up.data[dst_s].copy_(q.to(device=dev, dtype=h_moe.w_gate_up.dtype))

                if mode == "random_nonzero_matched_norm":
                    target_dn_norm = float(donor_moe.w_down.detach()[src_s].float().norm().clamp_min(1e-6).item())
                    r_dn = torch.randn((cfg.d_ff_expert, cfg.d_model), generator=gen, dtype=torch.float32)
                    r_dn = r_dn * (target_dn_norm / max(float(r_dn.norm().item()), 1e-8))
                    h_moe.w_down.data[dst_s].copy_(r_dn.to(device=dev, dtype=h_moe.w_down.dtype))
                else:
                    h_moe.w_down.data[dst_s].zero_()

                if mode == "random_ortho_wdown0_mean_router":
                    eps = torch.randn(cfg.d_model, generator=gen, dtype=torch.float32).to(dev) * (1e-4 * g_std)
                    h_moe.gate.weight.data[dst_s].copy_((g_mean + eps).to(dtype=h_moe.gate.weight.dtype))
                elif mode == "trained_router_wdown0_experts":
                    h_moe.gate.weight.data[dst_s].copy_(
                        donor_moe.gate.weight.detach()[src_s].to(device=dev, dtype=h_moe.gate.weight.dtype)
                    )
                else:
                    # Matched L2 norm random direction to trained donor router row
                    target_g_norm = float(donor_moe.gate.weight.detach()[src_s].float().norm().clamp_min(1e-6).item())
                    rg = torch.randn(cfg.d_model, generator=gen, dtype=torch.float32)
                    rg = rg * (target_g_norm / max(float(rg.norm().item()), 1e-8))
                    h_moe.gate.weight.data[dst_s].copy_(rg.to(device=dev, dtype=h_moe.gate.weight.dtype))
                h_moe.router_bias.data[dst_s].zero_()

    return hybrid, pools


# ---------------------------------------------------------------------------
# Priority 1E / 3: Zero-Grad K-Scalar Router Bias Coordinate Search
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_pool_router_biases_(
    model: Track8TinyMoE,
    pools: dict[str, list[list[int]]],
    biases: dict[str, float],
) -> None:
    """Set per-pool scalar router_bias across all layers (zero weight training)."""
    for l_idx, blk in enumerate(model.blocks):
        moe = blk.moe
        assert isinstance(moe, Track8SwiGLUMoELayer)
        moe.router_bias.data.zero_()
        for pool_name, bias_val in biases.items():
            for slot in pools[pool_name][l_idx]:
                moe.router_bias.data[int(slot)] = float(bias_val)


@torch.no_grad()
def fit_router_pool_bias_coord_search(
    model: Track8TinyMoE,
    pools: dict[str, list[list[int]]],
    cal_xy_by_domain: dict[str, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    anchor_pool: str = "english",
    coarse_grid: tuple[float, ...] = tuple(np.linspace(-2.5, 2.5, 21).tolist()),
    fine_radii_steps: tuple[tuple[float, float], ...] = ((0.5, 0.05), (0.10, 0.01)),
    n_sweeps: int = 3,
) -> dict[str, Any]:
    """Zero-grad coordinate search for global per-pool router biases minimizing balanced unlabeled LM NLL.

    Since softmax is shift-invariant, fixes `anchor_pool` bias at 0.0 and optimizes remaining K-1 scalars.
    Strictly uses calibration sequences from training streams (zero validation leakage).
    """
    pool_names = list(pools.keys())
    anchor = next((p for p in pool_names if p.startswith(anchor_pool)), pool_names[0])
    free_pools = [p for p in pool_names if p != anchor]

    # Pre-move small calibration tensors (~1k tokens/domain = 4x256) to device for fast search
    cal_gpu = {
        dom: (x.to(device=device), y.to(device=device)) for dom, (x, y) in cal_xy_by_domain.items()
    }
    dev_type = "cuda" if device.type == "cuda" else "cpu"

    def _eval_obj(cur_biases: dict[str, float]) -> tuple[float, dict[str, float]]:
        apply_pool_router_biases_(model, pools, cur_biases)
        dom_losses: dict[str, float] = {}
        for dom, (xb, yb) in cal_gpu.items():
            with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
                ce, _ = model.forward_loss_only(xb, yb, n_ce_chunks=2)
            dom_losses[dom] = float(ce.item())
        return float(np.mean(list(dom_losses.values()))), dom_losses

    best_biases = {p: 0.0 for p in pool_names}
    init_obj, init_dom = _eval_obj(best_biases)
    best_obj, best_dom = init_obj, init_dom
    n_evals = 1

    # Stage 1: Coarse sweeps
    for _ in range(n_sweeps):
        improved = False
        for p in free_pools:
            cur_best_v = best_biases[p]
            for v in coarse_grid:
                cand = dict(best_biases)
                cand[p] = float(v)
                obj, dl = _eval_obj(cand)
                n_evals += 1
                if obj < best_obj - 1e-6:
                    best_obj, best_dom = obj, dl
                    cur_best_v = float(v)
                    improved = True
            best_biases[p] = cur_best_v
        if not improved:
            break

    # Stage 2: Fine sweeps
    for radius, step in fine_radii_steps:
        n_pts = int(round((2.0 * radius) / step)) + 1
        for _ in range(n_sweeps):
            improved = False
            for p in free_pools:
                center = best_biases[p]
                cur_best_v = center
                grid = np.linspace(center - radius, center + radius, n_pts)
                for v in grid:
                    cand = dict(best_biases)
                    cand[p] = float(v)
                    obj, dl = _eval_obj(cand)
                    n_evals += 1
                    if obj < best_obj - 1e-6:
                        best_obj, best_dom = obj, dl
                        cur_best_v = float(v)
                        improved = True
                best_biases[p] = cur_best_v
            if not improved:
                break

    apply_pool_router_biases_(model, pools, best_biases)
    return {
        "anchor_pool": anchor,
        "best_biases": {k: round(v, 4) for k, v in best_biases.items()},
        "cal_tokens_per_domain": {dom: int(y.numel()) for dom, (_, y) in cal_xy_by_domain.items()},
        "init_mean_cal_loss": round(init_obj, 5),
        "best_mean_cal_loss": round(best_obj, 5),
        "init_dom_cal_losses": {k: round(v, 5) for k, v in init_dom.items()},
        "best_dom_cal_losses": {k: round(v, 5) for k, v in best_dom.items()},
        "n_objective_evals": n_evals,
    }


# ---------------------------------------------------------------------------
# Priority 1F & 2: Additive LoRA Merge + Flexible Param-Matched High-Rank LoRA
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_additive_lora_merge(
    base_sd: dict[str, torch.Tensor],
    es_sd: dict[str, torch.Tensor],
    py_sd: dict[str, torch.Tensor],
    cfg: TinyMoEConfig,
    *,
    scale_es: float,
    scale_py: float,
    device: torch.device,
) -> tuple[Track8TinyMoE, dict[str, float]]:
    """Construct zero-training additive LoRA merge: W_base + scale_es*(W_es - W_base) + scale_py*(W_py - W_base)."""
    merged_sd: dict[str, torch.Tensor] = {}
    max_frozen_drift_es = 0.0
    max_frozen_drift_py = 0.0

    for k, b_t in base_sd.items():
        d_es = es_sd[k].float() - b_t.float()
        d_py = py_sd[k].float() - b_t.float()
        if k in ("wte.weight", "lm_head.weight") or ".ln" in k or k.startswith("ln_f") or ".router_bias" in k:
            max_frozen_drift_es = max(max_frozen_drift_es, float(d_es.abs().max().item()))
            max_frozen_drift_py = max(max_frozen_drift_py, float(d_py.abs().max().item()))
        w_new = b_t.to(torch.float64) + float(scale_es) * d_es.to(torch.float64) + float(scale_py) * d_py.to(torch.float64)
        merged_sd[k] = w_new.to(dtype=b_t.dtype)

    model = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(device)
    model.load_state_dict(merged_sd)
    model.eval()
    return model, {
        "max_frozen_drift_es": max_frozen_drift_es,
        "max_frozen_drift_py": max_frozen_drift_py,
    }


def attach_flexible_tinymoe_lora_(
    model: Track8TinyMoE,
    *,
    attn_r: int = 0,
    attn_alpha: float = 0.0,
    expert_r: int = 88,
    expert_alpha: float = 88.0,
    seed: int = 20261211,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Attach pure-PyTorch LoRA to experts (+ optionally attention if attn_r > 0) + unfrozen router."""
    for p in model.parameters():
        p.requires_grad_(False)

    lora_params: list[nn.Parameter] = []
    router_params: list[nn.Parameter] = []
    for l_idx, blk in enumerate(model.blocks):
        if attn_r > 0:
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


def train_lora_param_matched(
    *,
    domain: str,
    arm_dir: Path,
    base_ckpt: dict[str, Any],
    prose_tokens: np.ndarray,
    target_tokens: np.ndarray,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Train param-matched high-rank LoRA (expert_r=88, alpha=88, attn frozen, router unfrozen = 37.55M)."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / "arm_result.json"
    ckpt_path = arm_dir / f"step_{args.phase1_steps + args.phase2_steps:06d}.pt"

    if args.resume and result_path.exists() and ckpt_path.exists():
        print(f"[Resume | {domain} | lora_param_matched] Loaded {result_path}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    cfg = TinyMoEConfig(**base_ckpt["config"])
    seed = int(base_ckpt["seed"])
    cold_indices_by_layer: list[list[int]] = base_ckpt["cold_indices_by_layer"]
    domain_salt = 101 if domain == "spanish" else 202

    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    target_stream = FastShuffledTokenStream(target_tokens, cfg.seq_len, order_seed=seed * 1000 + domain_salt)

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gc.collect()
    torch.cuda.empty_cache()

    model = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(device=device, dtype=torch.float32)
    model.load_state_dict({k: v.clone() for k, v in base_ckpt["state_dict"].items()})
    base_sd_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.cuda.reset_peak_memory_stats(device)

    lora_params, router_params = attach_flexible_tinymoe_lora_(
        model,
        attn_r=args.lpm_attn_r,
        attn_alpha=float(2 * args.lpm_attn_r) if args.lpm_attn_r > 0 else 0.0,
        expert_r=args.lpm_expert_r,
        expert_alpha=float(args.lpm_expert_alpha),
        seed=seed * 1000 + domain_salt + 7,
    )
    trainable_params = lora_params + router_params
    n_trainable = int(sum(p.numel() for p in trainable_params))
    fused = device.type == "cuda"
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

    micro_batch = args.micro_batch
    grad_accum = args.grad_accum
    eff_batch = micro_batch * grad_accum
    half_mb = micro_batch // 2
    tokens_per_step = eff_batch * cfg.seq_len
    start_step = args.phase1_steps
    total_phase2 = args.phase2_steps
    end_step = start_step + total_phase2
    local_warmup = 500
    log_local_steps = {250, 500, 1500, 3000, total_phase2}

    print(
        f"\n=== [Track 8 Fortification P2 | {domain:7s} | lora_param_matched (r={args.lpm_expert_r}, attn_r={args.lpm_attn_r})] "
        f"steps={start_step}->{end_step} trainable={n_trainable/1e6:.2f}M ===",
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
            raise RuntimeError(f"lora_param_matched/{domain} diverged at step {global_step}")
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if local_step == 1 or local_step in log_local_steps:
            peak_gb = assert_vram_under_cap(device, f"lora_param_matched/{domain}@step{global_step}")

        if local_step in log_local_steps:
            en_vl, en_ppl = evaluate_val_ppl(model, eval_bundle["en_x"], eval_bundle["en_y"], device)
            tg_vl, tg_ppl = evaluate_val_ppl(model, tgt_val_x, tgt_val_y, device)
            elapsed = time.perf_counter() - t0
            tok_s = (local_step * tokens_per_step) / max(elapsed, 1e-6)
            peak_gb = assert_vram_under_cap(device, f"lora_param_matched/{domain}@log{global_step}")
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
                f"  [{domain:7s} | lora_param_matched] step {global_step:5d}/{end_step} | "
                f"en={en_ppl:5.2f} {domain[:2]}={tg_ppl:5.2f} | aux={aux_accum:.3f} | "
                f"{tok_s/1e3:.1f}k tok/s | vram={peak_gb:.2f}GB | {elapsed:.0f}s",
                flush=True,
            )

    model.eval()
    merge_and_unwrap_tinymoe_lora_(model)

    cur_sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    drift_audit = audit_checkpoint_weight_drift(base_sd_snap, cur_sd_cpu, cold_indices_by_layer, cfg.n_experts_max)
    if args.lpm_attn_r == 0 and (drift_audit["delta_attn_max"] != 0.0 or drift_audit["delta_wte_max"] != 0.0):
        raise RuntimeError(f"lora_param_matched drifted on frozen attention/wte: {drift_audit}")

    eval_out = evaluate_domains_ppl_bpb(model, eval_bundle, bpt_map, device)
    en_rates = collect_routing_rates(model, eval_bundle["en_x"], device)
    tgt_rates = collect_routing_rates(model, tgt_val_x, device)
    comb_rates = 0.5 * en_rates + 0.5 * tgt_rates
    top_k = float(cfg.top_k)
    p_pack_en = float(np.mean([en_rates[l, cold_indices_by_layer[l]].sum() / top_k for l in range(cfg.n_layer)]))
    p_pack_tgt = float(np.mean([tgt_rates[l, cold_indices_by_layer[l]].sum() / top_k for l in range(cfg.n_layer)]))
    routing = {
        "p_packed_given_target": round(p_pack_tgt, 4),
        "p_packed_given_english": round(p_pack_en, 4),
        "packed_selectivity_ratio": round(p_pack_tgt / max(p_pack_en, 1e-5), 3),
        "dead_experts_all": int(np.sum(comb_rates < 0.01)),
        "dead_experts_packed": sum(
            int(comb_rates[l, c] < 0.01) for l in range(cfg.n_layer) for c in cold_indices_by_layer[l]
        ),
    }

    torch.save(
        {
            "config": cfg.to_dict(),
            "domain": domain,
            "arm_id": "lora_param_matched",
            "seed": seed,
            "step": end_step,
            "cold_indices_by_layer": cold_indices_by_layer,
            "expert_r": args.lpm_expert_r,
            "expert_alpha": args.lpm_expert_alpha,
            "attn_r": args.lpm_attn_r,
            "state_dict": cur_sd_cpu,
        },
        ckpt_path,
    )

    result = {
        "domain": domain,
        "arm_id": "lora_param_matched",
        "seed": seed,
        "trainable_params": n_trainable,
        "expert_r": args.lpm_expert_r,
        "expert_alpha": args.lpm_expert_alpha,
        "attn_r": args.lpm_attn_r,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(assert_vram_under_cap(device, f"lora_param_matched/{domain}@end"), 3),
        "drift_audit": drift_audit,
        "eval": eval_out,
        "routing": routing,
        "history": history,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Priority 3: French Wikipedia Cache, Frozen-Core Training & 4-Skill Hybrids
# ---------------------------------------------------------------------------


def prepare_french_tokens(
    french_cache_dir: Path,
    *,
    train_tokens: int = 42_000_000,
    val_tokens: int = 2_000_000,
    seq_len: int = 256,
    val_probe_seqs: int = 128,
) -> dict[str, Any]:
    """Stream & GPT-2 tokenize clean French Wikipedia (wikimedia/wikipedia, 20231101.fr), document-disjoint."""
    cache_root = enforce_hf_home()
    french_cache_dir.mkdir(parents=True, exist_ok=True)
    train_bin = french_cache_dir / "french_train_tokens.bin"
    val_bin = french_cache_dir / "french_val_tokens.bin"
    probe_path = french_cache_dir / "french_val_probe.pt"
    meta_path = french_cache_dir / "french_meta.json"

    if train_bin.exists() and val_bin.exists() and probe_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("train_tokens", 0)) >= train_tokens and int(meta.get("val_tokens", 0)) >= val_tokens:
            print(
                f"[french-data] Reusing cached French dataset: {meta['source']} "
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
        "20231101.fr",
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
        f"[french-data] Streaming & GPT-2 tokenizing French Wikipedia (20231101.fr): "
        f"{val_tokens:,} val + {train_tokens:,} train tokens -> {french_cache_dir}...",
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
                    in_train = True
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
                    f"[french-data]   collected val={val_collected:,}/{val_tokens:,} "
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
        raise RuntimeError(f"Insufficient French tokens: val={val_collected:,}, train={train_collected:,}")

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
        "source": "wikimedia/wikipedia:20231101.fr",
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
        f"[french-data] Cached {val_arr.size:,} val ({n_docs_val:,} docs) + "
        f"{train_arr.size:,} train ({n_docs_train:,} docs) in {meta['elapsed_sec']}s -> {french_cache_dir}",
        flush=True,
    )
    return meta


def train_french_frozen_core(
    *,
    arm_dir: Path,
    base_ckpt: dict[str, Any],
    prose_tokens: np.ndarray,
    french_tokens: np.ndarray,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Train ONE frozen_core_packing arm (5,000 -> 10,000, 50/50 English + French, bit-for-bit frozen core)."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / "arm_result.json"
    ckpt_path = arm_dir / f"step_{args.phase1_steps + args.phase2_steps:06d}.pt"

    if args.resume and result_path.exists() and ckpt_path.exists():
        print(f"[Resume | french | frozen_core_packing] Loaded {result_path}", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    cfg = TinyMoEConfig(**base_ckpt["config"])
    seed = int(base_ckpt["seed"])
    cold_indices_by_layer: list[list[int]] = base_ckpt["cold_indices_by_layer"]
    domain_salt = 303

    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    french_stream = FastShuffledTokenStream(french_tokens, cfg.seq_len, order_seed=seed * 1000 + domain_salt)
    cal_en = torch.from_numpy(prose_stream.fetch_sequences(0, 64).copy())

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gc.collect()
    torch.cuda.empty_cache()

    model = Track8TinyMoE(cfg, active_count=cfg.n_experts_max).to(device=device, dtype=torch.float32)
    model.load_state_dict({k: v.clone() for k, v in base_ckpt["state_dict"].items()})
    base_sd_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.cuda.reset_peak_memory_stats(device)

    rebirth_ev = rebirth_cold_slots_(model, cold_indices_by_layer, cal_en, seed=seed * 1000 + domain_salt + 1)
    packed_params, core_params = wrap_model_split_slots_(model, cold_indices_by_layer, freeze_core=True)
    assert len(core_params) == 0
    packed_decay = [p for p in packed_params if p.ndim >= 2]
    packed_no_decay = [p for p in packed_params if p.ndim < 2]
    groups = [{"params": packed_decay, "weight_decay": args.adamw_wd, "role": "packed"}]
    if packed_no_decay:
        groups.append({"params": packed_no_decay, "weight_decay": 0.0, "role": "packed"})
    opt = torch.optim.AdamW(groups, lr=args.adamw_lr, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda"))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable_params))

    micro_batch = args.micro_batch
    grad_accum = args.grad_accum
    eff_batch = micro_batch * grad_accum
    half_mb = micro_batch // 2
    tokens_per_step = eff_batch * cfg.seq_len
    start_step = args.phase1_steps
    total_phase2 = args.phase2_steps
    end_step = start_step + total_phase2
    local_warmup = 500
    log_local_steps = {250, 500, 1500, 3000, total_phase2}

    print(
        f"\n=== [Track 8 Fortification P3 | french | frozen_core_packing] "
        f"steps={start_step}->{end_step} trainable={n_trainable/1e6:.2f}M ===",
        flush=True,
    )
    print(
        f"  [Rebirth @ 5000] dCE_evict={rebirth_ev['dCE_evict_nats']:+.4f} "
        f"dCE_rebirth={rebirth_ev['dCE_rebirth_nats']:+.6f}",
        flush=True,
    )

    p_cur = int(base_ckpt["p_cur"])
    t_cur = 0
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()

    for local_step in range(1, total_phase2 + 1):
        global_step = start_step + local_step
        local_lr = args.adamw_lr * cosine_warmup_scale(local_step, total_phase2, local_warmup, args.min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = local_lr

        en_chunk = prose_stream.fetch_sequences(p_cur, eff_batch // 2)
        p_cur += eff_batch // 2
        fr_chunk = french_stream.fetch_sequences(t_cur, eff_batch // 2)
        t_cur += eff_batch // 2

        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        aux_accum = 0.0
        for mb in range(grad_accum):
            s = mb * half_mb
            e = s + half_mb
            mb_chunk = np.concatenate([en_chunk[s:e], fr_chunk[s:e]], axis=0)
            xb = torch.from_numpy(mb_chunk[:, :-1].copy()).to(device=device, non_blocking=True)
            yb = torch.from_numpy(mb_chunk[:, 1:].copy()).to(device=device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ce_loss, aux_loss = model.forward_loss_only(xb, yb, n_ce_chunks=8)
                loss = (ce_loss + args.aux_coef * aux_loss) / float(grad_accum)
            loss.backward()
            ce_accum += float(ce_loss.item()) / float(grad_accum)
            aux_accum += float(aux_loss.item()) / float(grad_accum)

        if not math.isfinite(ce_accum):
            raise RuntimeError(f"french/frozen_core_packing diverged at step {global_step}")
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if local_step == 1 or local_step in log_local_steps:
            peak_gb = assert_vram_under_cap(device, f"french/frozen_core@step{global_step}")

        if local_step in log_local_steps:
            en_vl, en_ppl = evaluate_val_ppl(model, eval_bundle["en_x"], eval_bundle["en_y"], device)
            fr_vl, fr_ppl = evaluate_val_ppl(model, eval_bundle["fr_x"], eval_bundle["fr_y"], device)
            elapsed = time.perf_counter() - t0
            tok_s = (local_step * tokens_per_step) / max(elapsed, 1e-6)
            peak_gb = assert_vram_under_cap(device, f"french/frozen_core@log{global_step}")
            history.append(
                {
                    "global_step": global_step,
                    "local_step": local_step,
                    "english_val_ppl": round(en_ppl, 3),
                    "french_val_ppl": round(fr_ppl, 3),
                    "aux_loss": round(aux_accum, 4),
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [french  | frozen_core_packing] step {global_step:5d}/{end_step} | "
                f"en={en_ppl:5.2f} fr={fr_ppl:5.2f} | aux={aux_accum:.3f} | "
                f"{tok_s/1e3:.1f}k tok/s | vram={peak_gb:.2f}GB | {elapsed:.0f}s",
                flush=True,
            )

    model.eval()
    unwrap_model_split_slots_(model)

    cur_sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    drift_audit = audit_checkpoint_weight_drift(base_sd_snap, cur_sd_cpu, cold_indices_by_layer, cfg.n_experts_max)
    bit_exact = (
        drift_audit["delta_wte_max"] == 0.0
        and drift_audit["delta_attn_max"] == 0.0
        and drift_audit["delta_ln_max"] == 0.0
        and drift_audit["delta_core12_experts_max"] == 0.0
        and drift_audit["delta_core12_router_max"] == 0.0
    )
    if not bit_exact:
        raise RuntimeError(f"french/frozen_core_packing drifted on frozen core: {drift_audit}")

    eval_out = evaluate_domains_ppl_bpb(model, eval_bundle, bpt_map, device, include_french=True)
    en_rates = collect_routing_rates(model, eval_bundle["en_x"], device)
    fr_rates = collect_routing_rates(model, eval_bundle["fr_x"], device)
    comb_rates = 0.5 * en_rates + 0.5 * fr_rates
    top_k = float(cfg.top_k)
    p_pack_en = float(np.mean([en_rates[l, cold_indices_by_layer[l]].sum() / top_k for l in range(cfg.n_layer)]))
    p_pack_fr = float(np.mean([fr_rates[l, cold_indices_by_layer[l]].sum() / top_k for l in range(cfg.n_layer)]))
    routing = {
        "p_packed_given_french": round(p_pack_fr, 4),
        "p_packed_given_english": round(p_pack_en, 4),
        "packed_selectivity_ratio": round(p_pack_fr / max(p_pack_en, 1e-5), 3),
        "dead_experts_all": int(np.sum(comb_rates < 0.01)),
        "dead_experts_packed": sum(
            int(comb_rates[l, c] < 0.01) for l in range(cfg.n_layer) for c in cold_indices_by_layer[l]
        ),
    }

    torch.save(
        {
            "config": cfg.to_dict(),
            "domain": "french",
            "arm_id": "frozen_core_packing",
            "seed": seed,
            "step": end_step,
            "cold_indices_by_layer": cold_indices_by_layer,
            "state_dict": cur_sd_cpu,
        },
        ckpt_path,
    )

    result = {
        "domain": "french",
        "arm_id": "frozen_core_packing",
        "seed": seed,
        "trainable_params": n_trainable,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(assert_vram_under_cap(device, "french/frozen_core@end"), 3),
        "rebirth": rebirth_ev,
        "drift_audit": drift_audit,
        "bit_for_bit_exact": bit_exact,
        "eval": eval_out,
        "routing": routing,
        "history": history,
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return result


@torch.no_grad()
def build_multi_skill_hybrid(
    base_model: Track8TinyMoE,
    cartridges: list[tuple[str, Track8TinyMoE]],
    *,
    n_english_keep: int,
    en_ranked_by_layer: list[list[int]],
    cold_indices_by_layer: list[list[int]],
) -> tuple[Track8TinyMoE, dict[str, list[list[int]]]]:
    """Build a generalized zero-training K-skill Hybrid MoE (still top-2 active per token!).

    Packs top `n_english_keep` core English experts + 4 packed experts from each cartridge
    into a fresh Track8TinyMoE with `n_experts_max = n_english_keep + 4 * len(cartridges)`.
    """
    base_cfg = base_model.config
    n_cart = len(cartridges)
    slots_per_cart = len(cold_indices_by_layer[0])
    total_e = int(n_english_keep) + n_cart * slots_per_cart
    if n_english_keep < 1 or n_english_keep > (base_cfg.n_experts_max - slots_per_cart):
        raise ValueError(f"Invalid n_english_keep={n_english_keep} for base E={base_cfg.n_experts_max}")

    cfg_dict = base_cfg.to_dict()
    cfg_dict["n_experts_max"] = total_e
    hyb_cfg = TinyMoEConfig(**cfg_dict)
    dev = next(base_model.parameters()).device
    hybrid = Track8TinyMoE(hyb_cfg, active_count=total_e).to(dev)

    # Copy all non-MoE parameters identically from frozen base
    hybrid.wte.weight.data.copy_(base_model.wte.weight.detach())
    hybrid.ln_f.weight.data.copy_(base_model.ln_f.weight.detach())
    hybrid.ln_f.bias.data.copy_(base_model.ln_f.bias.detach())

    en_pool_name = f"english_{n_english_keep}"
    pools: dict[str, list[list[int]]] = {en_pool_name: []}
    for name, _ in cartridges:
        pools[name] = []

    for l_idx in range(base_cfg.n_layer):
        b_blk = base_model.blocks[l_idx]
        h_blk = hybrid.blocks[l_idx]
        h_blk.ln1.load_state_dict(b_blk.ln1.state_dict())
        h_blk.attn.load_state_dict(b_blk.attn.state_dict())
        h_blk.ln2.load_state_dict(b_blk.ln2.state_dict())

        b_moe = b_blk.moe
        h_moe = h_blk.moe
        assert isinstance(b_moe, Track8SwiGLUMoELayer) and isinstance(h_moe, Track8SwiGLUMoELayer)

        cold_set = set(cold_indices_by_layer[l_idx])
        core_ranked = [e for e in en_ranked_by_layer[l_idx] if e not in cold_set]
        en_keep = core_ranked[:n_english_keep]

        cursor = 0
        # 1. Copy top-`n_english_keep` English core experts into [0 .. n_english_keep-1]
        en_dst = list(range(cursor, cursor + n_english_keep))
        for src_s, dst_s in zip(en_keep, en_dst):
            h_moe.gate.weight.data[dst_s].copy_(b_moe.gate.weight.detach()[src_s])
            h_moe.router_bias.data[dst_s].copy_(b_moe.router_bias.detach()[src_s])
            h_moe.w_gate_up.data[dst_s].copy_(b_moe.w_gate_up.detach()[src_s])
            h_moe.w_down.data[dst_s].copy_(b_moe.w_down.detach()[src_s])
        pools[en_pool_name].append(en_dst)
        cursor += n_english_keep

        # 2. Append each cartridge's 4 packed experts + router rows
        cold_4 = list(cold_indices_by_layer[l_idx])
        for cart_name, cart_model in cartridges:
            c_moe = cart_model.blocks[l_idx].moe
            assert isinstance(c_moe, Track8SwiGLUMoELayer)
            dst_slots = list(range(cursor, cursor + slots_per_cart))
            for src_s, dst_s in zip(cold_4, dst_slots):
                h_moe.gate.weight.data[dst_s].copy_(c_moe.gate.weight.detach()[src_s])
                h_moe.router_bias.data[dst_s].copy_(c_moe.router_bias.detach()[src_s])
                h_moe.w_gate_up.data[dst_s].copy_(c_moe.w_gate_up.detach()[src_s])
                h_moe.w_down.data[dst_s].copy_(c_moe.w_down.detach()[src_s])
            pools[cart_name].append(dst_slots)
            cursor += slots_per_cart

        assert cursor == total_e

    hybrid.eval()
    return hybrid, pools


# ---------------------------------------------------------------------------
# Stage Orchestrators
# ---------------------------------------------------------------------------


def run_priority1(
    *,
    seed_dir: Path,
    base_ckpt_path: Path,
    prose_tokens: np.ndarray,
    spanish_tokens: np.ndarray,
    python_tokens: np.ndarray,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_dir = seed_dir / "fortification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "priority1_diagnostics.json"
    if args.resume and out_path.exists():
        print(f"[Resume | Priority 1] Loaded {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("\n================ [PRIORITY 1: Zero-Training Diagnostics & Controls] ================", flush=True)
    base_model, base_ckpt = _load_model_from_ckpt(base_ckpt_path, device)
    cfg = base_model.config
    seed = int(base_ckpt["seed"])
    cold_by_layer = base_ckpt["cold_indices_by_layer"]
    en_ranked_by_layer = base_ckpt["en_ranked_by_layer"]
    base_sd_cpu = base_ckpt["state_dict"]
    step_tag = f"step_{args.phase1_steps + args.phase2_steps:06d}.pt"

    # 1. Exact param breakdown + HP table + weight drift audit + BPB re-evaluation of all saved arms
    print("[P1.1] Parameter breakdown, weight drift audit, and BPB across all Track 8 arms...", flush=True)
    param_breakdown = compute_exact_param_breakdown(cfg, cold_count=4)

    arm_bpb_evals: dict[str, Any] = {
        "phase1_base": evaluate_domains_ppl_bpb(base_model, eval_bundle, bpt_map, device),
    }
    drift_audits: dict[str, Any] = {}
    for dom in ("spanish", "python"):
        arm_bpb_evals[dom] = {}
        drift_audits[dom] = {}
        for arm_id in ARM_IDS:
            ckpt_p = seed_dir / dom / arm_id / step_tag
            m_arm, ck_arm = _load_model_from_ckpt(ckpt_p, device)
            arm_bpb_evals[dom][arm_id] = evaluate_domains_ppl_bpb(m_arm, eval_bundle, bpt_map, device)
            if arm_id in ("frozen_core_packing", "lora_matched", "co_adaptive_neurogenesis"):
                drift_audits[dom][arm_id] = audit_checkpoint_weight_drift(
                    base_sd_cpu, ck_arm["state_dict"], cold_by_layer, cfg.n_experts_max
                )
            del m_arm, ck_arm
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"  [Drift Audit] spanish/frozen max_wte={drift_audits['spanish']['frozen_core_packing']['delta_wte_max']} "
        f"max_attn={drift_audits['spanish']['frozen_core_packing']['delta_attn_max']} "
        f"max_core12={drift_audits['spanish']['frozen_core_packing']['delta_core12_experts_max']}",
        flush=True,
    )

    # 2. Eval noise floor (3x shuffled passes + fp32 ref on base step_5000)
    print("[P1.2] Measuring 3x shuffled eval noise floor on base step_5000...", flush=True)
    noise_floor = measure_eval_noise_floor(base_model, eval_bundle, bpt_map, device, n_passes=3)
    print(
        f"  [Noise Floor] EN ppl_range={noise_floor['summary']['english']['ppl_range']:.4f} "
        f"ES ppl_range={noise_floor['summary']['spanish']['ppl_range']:.4f} "
        f"PY ppl_range={noise_floor['summary']['python']['ppl_range']:.4f}",
        flush=True,
    )

    # 3. Traffic-normalized muting ablation + explicit muting protocols
    print("[P1.3] Traffic-normalized muting ablation across 4 muting protocols...", flush=True)
    muting_results: dict[str, Any] = {}
    protocols = (
        "pre_softmax_neg_inf",
        "post_softmax_pre_topk_renorm",
        "post_topk_renorm",
        "post_topk_zero_no_renorm",
    )
    for dom in ("spanish", "python"):
        pref = "es" if dom == "spanish" else "py"
        for arm_id in ("frozen_core_packing", "co_adaptive_neurogenesis"):
            key = f"{dom}_{arm_id}"
            m_arm, _ = _load_model_from_ckpt(seed_dir / dom / arm_id / step_tag, device)
            entry: dict[str, Any] = {}
            for eval_dom, epref in ((dom, pref), ("english", "en")):
                intact = evaluate_with_muting_protocol(
                    m_arm,
                    eval_bundle[f"{epref}_x"],
                    eval_bundle[f"{epref}_y"],
                    cold_by_layer,
                    "intact",
                    device,
                    bpt=bpt_map[eval_dom],
                )
                dom_rec: dict[str, Any] = {"intact": intact, "protocols": {}}
                for proto in protocols:
                    res_p = evaluate_with_muting_protocol(
                        m_arm,
                        eval_bundle[f"{epref}_x"],
                        eval_bundle[f"{epref}_y"],
                        cold_by_layer,
                        proto,
                        device,
                        bpt=bpt_map[eval_dom],
                    )
                    d_log = res_p["loss"] - intact["loss"]
                    d_bpb = res_p["bpb"] - intact["bpb"]
                    tk_mass = max(intact["muted_topk_weight_mass"], 1e-6)
                    sel_sh = max(intact["muted_selection_share"], 1e-6)
                    sm_mass = max(intact["muted_softmax_prob_mass"], 1e-6)
                    dom_rec["protocols"][proto] = {
                        **res_p,
                        "ppl_ratio": round(res_p["ppl"] / max(intact["ppl"], 1e-8), 4),
                        "delta_log_ppl_nats": round(d_log, 5),
                        "delta_bpb": round(d_bpb, 4),
                        "delta_log_ppl_per_topk_gate_mass": round(d_log / tk_mass, 4),
                        "delta_log_ppl_per_sel_share": round(d_log / sel_sh, 4),
                        "delta_log_ppl_per_softmax_mass": round(d_log / sm_mass, 4),
                    }
                entry[eval_dom] = dom_rec
            muting_results[key] = entry
            p_inf = entry[dom]["protocols"]["pre_softmax_neg_inf"]
            p_tk = entry[dom]["protocols"]["post_topk_renorm"]
            print(
                f"  [Muting | {key:32s}] dLogPPL(pre-inf)={p_inf['delta_log_ppl_nats']:.3f} "
                f"tk_mass={entry[dom]['intact']['muted_topk_weight_mass']:.3f} "
                f"dLogPPL/mass={p_inf['delta_log_ppl_per_topk_gate_mass']:.2f} | "
                f"post_topk_renorm PPL={p_tk['ppl']:.2f}",
                flush=True,
            )
            del m_arm
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Random-cartridge hybrid controls + 3-Skill Hybrid (before & after 3-scalar bias sweep)
    print("[P1.4] Random-cartridge Hybrid 16E controls & 3-Skill Hybrid 3-scalar router bias sweep...", flush=True)
    es_frozen, _ = _load_model_from_ckpt(seed_dir / "spanish" / "frozen_core_packing" / step_tag, device)
    py_frozen, _ = _load_model_from_ckpt(seed_dir / "python" / "frozen_core_packing" / step_tag, device)

    random_controls: dict[str, Any] = {}
    for mode in (
        "random_ortho_wdown0_mean_router",
        "random_ortho_wdown0_matched_router",
        "trained_router_wdown0_experts",
        "random_nonzero_matched_norm",
    ):
        rc_model, rc_pools = build_random_cartridge_hybrid_16e(
            base_model,
            es_frozen,
            py_frozen,
            en_ranked_by_layer=en_ranked_by_layer,
            cold_indices_by_layer=cold_by_layer,
            mode=mode,
            seed=seed * 100 + 77,
        )
        random_controls[mode] = evaluate_domains_ppl_bpb(rc_model, eval_bundle, bpt_map, device, pools=rc_pools)
        print(
            f"  [RandCtrl | {mode:36s}] EN={random_controls[mode]['english']['ppl']:.2f} "
            f"WT2={random_controls[mode]['wikitext2']['ppl']:.2f} "
            f"ES={random_controls[mode]['spanish']['ppl']:.2f} PY={random_controls[mode]['python']['ppl']:.2f}",
            flush=True,
        )
        del rc_model
    gc.collect()
    torch.cuda.empty_cache()

    # 3-Skill Hybrid 16E before and after zero-grad 3-scalar router bias sweep on 1,024 train-stream tokens/domain
    hybrid_3s_16e, pools_3s_16e = build_three_skill_hybrid_16e(
        base_model,
        es_frozen,
        py_frozen,
        en_ranked_by_layer=en_ranked_by_layer,
        cold_indices_by_layer=cold_by_layer,
    )
    hybrid_3s_before = evaluate_domains_ppl_bpb(hybrid_3s_16e, eval_bundle, bpt_map, device, pools=pools_3s_16e)

    # Strictly 1,024 unlabeled train-stream tokens per domain (4 sequences x 256 tokens, disjoint from val!)
    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    es_stream = FastShuffledTokenStream(spanish_tokens, cfg.seq_len, order_seed=seed * 1000 + 101)
    py_stream = FastShuffledTokenStream(python_tokens, cfg.seq_len, order_seed=seed * 1000 + 202)
    # Offset by 1000 sequences so disjoint from rebirth cal (0..64) and val probes
    cal_3s = {
        "english": (
            torch.from_numpy(prose_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(prose_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
        "spanish": (
            torch.from_numpy(es_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(es_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
        "python": (
            torch.from_numpy(py_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(py_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
    }
    bias_fit_3s = fit_router_pool_bias_coord_search(
        hybrid_3s_16e, pools_3s_16e, cal_3s, device, anchor_pool="english"
    )
    hybrid_3s_after = evaluate_domains_ppl_bpb(hybrid_3s_16e, eval_bundle, bpt_map, device, pools=pools_3s_16e)
    print(
        f"  [3-Skill 16E Bias] biases={bias_fit_3s['best_biases']} | "
        f"EN={hybrid_3s_before['english']['ppl']:.2f}->{hybrid_3s_after['english']['ppl']:.2f} "
        f"(en_route={hybrid_3s_before['pool_routing_matrix']['english']['english_8']*100:.1f}%->"
        f"{hybrid_3s_after['pool_routing_matrix']['english']['english_8']*100:.1f}%) | "
        f"ES={hybrid_3s_before['spanish']['ppl']:.2f}->{hybrid_3s_after['spanish']['ppl']:.2f} | "
        f"PY={hybrid_3s_before['python']['ppl']:.2f}->{hybrid_3s_after['python']['ppl']:.2f}",
        flush=True,
    )
    del hybrid_3s_16e

    # Bonus: 3-Skill Appended 20E (full 12 English core + 4 Spanish + 4 Python, top-2 active)
    hybrid_3s_20e, pools_3s_20e = build_multi_skill_hybrid(
        base_model,
        [("spanish_4", es_frozen), ("python_4", py_frozen)],
        n_english_keep=12,
        en_ranked_by_layer=en_ranked_by_layer,
        cold_indices_by_layer=cold_by_layer,
    )
    hybrid_3s_20e_before = evaluate_domains_ppl_bpb(hybrid_3s_20e, eval_bundle, bpt_map, device, pools=pools_3s_20e)
    bias_fit_3s_20e = fit_router_pool_bias_coord_search(
        hybrid_3s_20e, pools_3s_20e, cal_3s, device, anchor_pool="english"
    )
    hybrid_3s_20e_after = evaluate_domains_ppl_bpb(hybrid_3s_20e, eval_bundle, bpt_map, device, pools=pools_3s_20e)
    print(
        f"  [3-Skill 20E Appended] BEFORE EN={hybrid_3s_20e_before['english']['ppl']:.2f} "
        f"WT2={hybrid_3s_20e_before['wikitext2']['ppl']:.2f} ES={hybrid_3s_20e_before['spanish']['ppl']:.2f} "
        f"PY={hybrid_3s_20e_before['python']['ppl']:.2f} | "
        f"AFTER EN={hybrid_3s_20e_after['english']['ppl']:.2f} ES={hybrid_3s_20e_after['spanish']['ppl']:.2f} "
        f"PY={hybrid_3s_20e_after['python']['ppl']:.2f}",
        flush=True,
    )
    del hybrid_3s_20e, es_frozen, py_frozen
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Additive LoRA Merge baseline on lora_matched (0.5, 0.5) and (1.0, 1.0)
    print("[P1.5] Additive LoRA Merge baseline on lora_matched (0.5, 0.5) and (1.0, 1.0)...", flush=True)
    es_lora_ckpt = torch.load(seed_dir / "spanish" / "lora_matched" / step_tag, map_location="cpu", weights_only=False)
    py_lora_ckpt = torch.load(seed_dir / "python" / "lora_matched" / step_tag, map_location="cpu", weights_only=False)
    lora_matched_merges: dict[str, Any] = {}
    for tag, (a_es, a_py) in (("scale_0.5_0.5", (0.5, 0.5)), ("scale_1.0_1.0", (1.0, 1.0))):
        m_merge, drift_info = build_additive_lora_merge(
            base_sd_cpu, es_lora_ckpt["state_dict"], py_lora_ckpt["state_dict"], cfg,
            scale_es=a_es, scale_py=a_py, device=device,
        )
        ev_m = evaluate_domains_ppl_bpb(m_merge, eval_bundle, bpt_map, device)
        ev_m["frozen_check"] = drift_info
        lora_matched_merges[tag] = ev_m
        print(
            f"  [LoRA Merge {tag}] EN={ev_m['english']['ppl']:.2f} WT2={ev_m['wikitext2']['ppl']:.2f} "
            f"ES={ev_m['spanish']['ppl']:.2f} PY={ev_m['python']['ppl']:.2f} "
            f"IND={ev_m['induction']['accuracy_pct']:.2f}%",
            flush=True,
        )
        del m_merge
    del es_lora_ckpt, py_lora_ckpt, base_model
    gc.collect()
    torch.cuda.empty_cache()

    peak_gb = assert_vram_under_cap(device, "priority1_end")
    res = {
        "stage": "priority1_zero_training_diagnostics_and_controls",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "bytes_per_token": bpt_map,
        "param_breakdown_and_hp_table": param_breakdown,
        "drift_audits": drift_audits,
        "all_saved_arms_ppl_bpb": arm_bpb_evals,
        "eval_noise_floor_base5000": noise_floor,
        "muting_ablation_protocols": muting_results,
        "random_cartridge_controls": random_controls,
        "three_skill_hybrid_16e_bias_sweep": {
            "before": hybrid_3s_before,
            "bias_fit": bias_fit_3s,
            "after": hybrid_3s_after,
        },
        "three_skill_hybrid_20e_appended": {
            "before": hybrid_3s_20e_before,
            "bias_fit": bias_fit_3s_20e,
            "after": hybrid_3s_20e_after,
        },
        "additive_lora_merge_lora_matched": lora_matched_merges,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Priority 1 Complete] Wrote {out_path} in {res['elapsed_sec']:.1f}s (peak VRAM {peak_gb:.2f} GB)", flush=True)
    return res


def run_priority2(
    *,
    seed_dir: Path,
    base_ckpt_path: Path,
    prose_tokens: np.ndarray,
    spanish_tokens: np.ndarray,
    python_tokens: np.ndarray,
    eval_bundle: dict[str, Any],
    bpt_map: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_dir = seed_dir / "fortification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "priority2_lora_param_matched.json"
    if args.resume and out_path.exists():
        print(f"[Resume | Priority 2] Loaded {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("\n================ [PRIORITY 2: Param-Matched High-Rank LoRA (~37.6M)] ================", flush=True)
    base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    cfg = TinyMoEConfig(**base_ckpt["config"])

    es_res = train_lora_param_matched(
        domain="spanish",
        arm_dir=seed_dir / "spanish" / "lora_param_matched",
        base_ckpt=base_ckpt,
        prose_tokens=prose_tokens,
        target_tokens=spanish_tokens,
        eval_bundle=eval_bundle,
        bpt_map=bpt_map,
        device=device,
        args=args,
    )
    py_res = train_lora_param_matched(
        domain="python",
        arm_dir=seed_dir / "python" / "lora_param_matched",
        base_ckpt=base_ckpt,
        prose_tokens=prose_tokens,
        target_tokens=python_tokens,
        eval_bundle=eval_bundle,
        bpt_map=bpt_map,
        device=device,
        args=args,
    )

    step_tag = f"step_{args.phase1_steps + args.phase2_steps:06d}.pt"
    es_ckpt = torch.load(seed_dir / "spanish" / "lora_param_matched" / step_tag, map_location="cpu", weights_only=False)
    py_ckpt = torch.load(seed_dir / "python" / "lora_param_matched" / step_tag, map_location="cpu", weights_only=False)

    print("[P2] Evaluating zero-training Additive LoRA Merge on lora_param_matched...", flush=True)
    merges: dict[str, Any] = {}
    for tag, (a_es, a_py) in (("scale_0.5_0.5", (0.5, 0.5)), ("scale_1.0_1.0", (1.0, 1.0))):
        m_merge, drift_info = build_additive_lora_merge(
            base_ckpt["state_dict"], es_ckpt["state_dict"], py_ckpt["state_dict"], cfg,
            scale_es=a_es, scale_py=a_py, device=device,
        )
        ev_m = evaluate_domains_ppl_bpb(m_merge, eval_bundle, bpt_map, device)
        ev_m["frozen_check"] = drift_info
        merges[tag] = ev_m
        print(
            f"  [ParamMatched LoRA Merge {tag}] EN={ev_m['english']['ppl']:.2f} "
            f"WT2={ev_m['wikitext2']['ppl']:.2f} ES={ev_m['spanish']['ppl']:.2f} "
            f"PY={ev_m['python']['ppl']:.2f} IND={ev_m['induction']['accuracy_pct']:.2f}%",
            flush=True,
        )
        del m_merge
    del base_ckpt, es_ckpt, py_ckpt
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "stage": "priority2_lora_param_matched",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "spanish": es_res,
        "python": py_res,
        "additive_lora_merge": merges,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Priority 2 Complete] Wrote {out_path} in {res['elapsed_sec']:.1f}s", flush=True)
    return res


def run_priority3(
    *,
    seed_dir: Path,
    base_ckpt_path: Path,
    prose_tokens: np.ndarray,
    spanish_tokens: np.ndarray,
    python_tokens: np.ndarray,
    french_tokens: np.ndarray,
    french_meta: dict[str, Any],
    eval_bundle_4d: dict[str, Any],
    bpt_map_4d: dict[str, float],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_dir = seed_dir / "fortification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "priority3_french_and_4skill_hybrids.json"
    if args.resume and out_path.exists():
        print(f"[Resume | Priority 3] Loaded {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("\n================ [PRIORITY 3: Skill #4 (French) & 4-Skill Hybrid Scaling] ================", flush=True)
    base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)

    fr_res = train_french_frozen_core(
        arm_dir=seed_dir / "french" / "frozen_core_packing",
        base_ckpt=base_ckpt,
        prose_tokens=prose_tokens,
        french_tokens=french_tokens,
        eval_bundle=eval_bundle_4d,
        bpt_map=bpt_map_4d,
        device=device,
        args=args,
    )

    step_tag = f"step_{args.phase1_steps + args.phase2_steps:06d}.pt"
    base_model, _ = _load_model_from_ckpt(base_ckpt_path, device)
    cfg = base_model.config
    seed = int(base_ckpt["seed"])
    cold_by_layer = base_ckpt["cold_indices_by_layer"]
    en_ranked_by_layer = base_ckpt["en_ranked_by_layer"]

    # Base 16E & Base top-4 English control on all 4 domains
    base_16e_4d = evaluate_domains_ppl_bpb(base_model, eval_bundle_4d, bpt_map_4d, device, include_french=True)
    for l_idx, blk in enumerate(base_model.blocks):
        cold_set = set(cold_by_layer[l_idx])
        top4_en = set([e for e in en_ranked_by_layer[l_idx] if e not in cold_set][:4])
        for e in range(cfg.n_experts_max):
            if e not in top4_en:
                blk.moe.eval_mute_mask[e] = True
    base_top4_4d = evaluate_domains_ppl_bpb(base_model, eval_bundle_4d, bpt_map_4d, device, include_french=True)
    base_model.clear_eval_mute_masks()

    es_frozen, _ = _load_model_from_ckpt(seed_dir / "spanish" / "frozen_core_packing" / step_tag, device)
    py_frozen, _ = _load_model_from_ckpt(seed_dir / "python" / "frozen_core_packing" / step_tag, device)
    fr_frozen, _ = _load_model_from_ckpt(seed_dir / "french" / "frozen_core_packing" / step_tag, device)

    # Also evaluate es_frozen & py_frozen on French for full specialist cross-domain baseline
    es_frozen_4d = evaluate_domains_ppl_bpb(es_frozen, eval_bundle_4d, bpt_map_4d, device, include_french=True)
    py_frozen_4d = evaluate_domains_ppl_bpb(py_frozen, eval_bundle_4d, bpt_map_4d, device, include_french=True)

    # Calibration slices: 1,024 train-stream tokens per domain (strictly disjoint from val & rebirth cal)
    prose_stream = FastShuffledTokenStream(prose_tokens, cfg.seq_len, order_seed=int(base_ckpt["prose_seed"]))
    es_stream = FastShuffledTokenStream(spanish_tokens, cfg.seq_len, order_seed=seed * 1000 + 101)
    py_stream = FastShuffledTokenStream(python_tokens, cfg.seq_len, order_seed=seed * 1000 + 202)
    fr_stream = FastShuffledTokenStream(french_tokens, cfg.seq_len, order_seed=seed * 1000 + 303)
    cal_4s = {
        "english": (
            torch.from_numpy(prose_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(prose_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
        "spanish": (
            torch.from_numpy(es_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(es_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
        "python": (
            torch.from_numpy(py_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(py_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
        "french": (
            torch.from_numpy(fr_stream.fetch_sequences(1000, 4)[:, :-1].copy()),
            torch.from_numpy(fr_stream.fetch_sequences(1000, 4)[:, 1:].copy()),
        ),
    }

    cartridges = [("spanish_4", es_frozen), ("python_4", py_frozen), ("french_4", fr_frozen)]
    hybrids_4skill: dict[str, Any] = {}
    for label, n_en in (("squeezed_16e", 4), ("appended_20e", 8), ("full_core_24e", 12)):
        hyb, pools = build_multi_skill_hybrid(
            base_model,
            cartridges,
            n_english_keep=n_en,
            en_ranked_by_layer=en_ranked_by_layer,
            cold_indices_by_layer=cold_by_layer,
        )
        ev_before = evaluate_domains_ppl_bpb(hyb, eval_bundle_4d, bpt_map_4d, device, include_french=True, pools=pools)
        bias_fit = fit_router_pool_bias_coord_search(hyb, pools, cal_4s, device, anchor_pool="english")
        ev_after = evaluate_domains_ppl_bpb(hyb, eval_bundle_4d, bpt_map_4d, device, include_french=True, pools=pools)
        hybrids_4skill[label] = {
            "total_experts": n_en + 12,
            "active_top_k": 2,
            "english_experts": n_en,
            "before_bias": ev_before,
            "bias_fit": bias_fit,
            "after_bias": ev_after,
        }
        print(
            f"  [4-Skill {label:13s}] BEFORE EN={ev_before['english']['ppl']:.2f} "
            f"WT2={ev_before['wikitext2']['ppl']:.1f} ES={ev_before['spanish']['ppl']:.2f} "
            f"PY={ev_before['python']['ppl']:.2f} FR={ev_before['french']['ppl']:.2f} | "
            f"AFTER EN={ev_after['english']['ppl']:.2f} ES={ev_after['spanish']['ppl']:.2f} "
            f"PY={ev_after['python']['ppl']:.2f} FR={ev_after['french']['ppl']:.2f}",
            flush=True,
        )
        print(f"    BEFORE 4x4 routing: {ev_before['pool_routing_matrix']}", flush=True)
        print(f"    AFTER  4x4 routing: {ev_after['pool_routing_matrix']}", flush=True)
        del hyb
        gc.collect()
        torch.cuda.empty_cache()

    del base_model, es_frozen, py_frozen, fr_frozen, base_ckpt
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "stage": "priority3_french_and_4skill_hybrids",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bytes_per_token_4d": bpt_map_4d,
        "french_dataset_meta": french_meta,
        "base_16e_4d": base_16e_4d,
        "base_top4_4d": base_top4_4d,
        "specialists_4d": {
            "spanish_frozen_core": es_frozen_4d,
            "python_frozen_core": py_frozen_4d,
            "french_frozen_core": fr_res["eval"],
        },
        "french_frozen_core_training": fr_res,
        "hybrids_4skill": hybrids_4skill,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Priority 3 Complete] Wrote {out_path} in {res['elapsed_sec']:.1f}s", flush=True)
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 8 Fortification (Priorities 1-3)")
    p.add_argument("--seed", type=int, default=501)
    p.add_argument("--stage", choices=("all", "p1", "p2", "p3"), default="all")
    p.add_argument("--out-dir", type=Path, default=Path("/mnt/backup/models/census-runs/track8-unseen-skill-packing"))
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
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--adamw-lr", type=float, default=1e-3)
    p.add_argument("--adamw-wd", type=float, default=0.1)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--aux-coef", type=float, default=0.01)
    p.add_argument("--lpm-expert-r", type=int, default=88)
    p.add_argument("--lpm-expert-alpha", type=float, default=88.0)
    p.add_argument("--lpm-attn-r", type=int, default=0)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    seed_dir = args.out_dir / f"seed{args.seed}"
    base_ckpt_path = seed_dir / "phase1_base" / f"base_step_{args.phase1_steps:06d}.pt"
    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 checkpoint: {base_ckpt_path}")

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
    print(f"[BPB] bytes/token: {bpt_map}", flush=True)

    p1_res: dict[str, Any] | None = None
    p2_res: dict[str, Any] | None = None
    p3_res: dict[str, Any] | None = None

    if args.stage in ("all", "p1"):
        p1_res = run_priority1(
            seed_dir=seed_dir,
            base_ckpt_path=base_ckpt_path,
            prose_tokens=prose_tokens,
            spanish_tokens=spanish_tokens,
            python_tokens=python_tokens,
            eval_bundle=eval_bundle,
            bpt_map=bpt_map,
            device=device,
            args=args,
        )

    if args.stage in ("all", "p2"):
        p2_res = run_priority2(
            seed_dir=seed_dir,
            base_ckpt_path=base_ckpt_path,
            prose_tokens=prose_tokens,
            spanish_tokens=spanish_tokens,
            python_tokens=python_tokens,
            eval_bundle=eval_bundle,
            bpt_map=bpt_map,
            device=device,
            args=args,
        )

    if args.stage in ("all", "p3"):
        french_meta = prepare_french_tokens(
            args.french_cache_dir, train_tokens=42_000_000, val_tokens=2_000_000, seq_len=args.seq_len
        )
        french_tokens = np.memmap(args.french_cache_dir / "french_train_tokens.bin", dtype=np.uint16, mode="r")
        fr_probe = torch.load(args.french_cache_dir / "french_val_probe.pt", map_location="cpu", weights_only=True)
        eval_bundle_4d = {**eval_bundle, "fr_x": fr_probe["input_ids"], "fr_y": fr_probe["targets"]}
        bpt_map_4d = compute_bpt_map(eval_bundle_4d, tokenizer)
        print(f"[BPB 4D] bytes/token: {bpt_map_4d}", flush=True)
        p3_res = run_priority3(
            seed_dir=seed_dir,
            base_ckpt_path=base_ckpt_path,
            prose_tokens=prose_tokens,
            spanish_tokens=spanish_tokens,
            python_tokens=python_tokens,
            french_tokens=french_tokens,
            french_meta=french_meta,
            eval_bundle_4d=eval_bundle_4d,
            bpt_map_4d=bpt_map_4d,
            device=device,
            args=args,
        )

    # Assemble unified fortification summary if all files exist
    fort_dir = seed_dir / "fortification"
    if fort_dir.exists():
        unified: dict[str, Any] = {
            "experiment": "track8_fortification",
            "seed": args.seed,
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        for key, fn in (
            ("priority1", "priority1_diagnostics.json"),
            ("priority2", "priority2_lora_param_matched.json"),
            ("priority3", "priority3_french_and_4skill_hybrids.json"),
        ):
            fp = fort_dir / fn
            if fp.exists():
                unified[key] = json.loads(fp.read_text(encoding="utf-8"))
        (fort_dir / "fortification_summary.json").write_text(json.dumps(unified, indent=2), encoding="utf-8")
        print(f"[Fortification Summary] Wrote {fort_dir / 'fortification_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
