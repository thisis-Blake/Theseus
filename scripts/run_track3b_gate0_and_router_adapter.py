"""Track 3B Follow-Up: Gate 0 Diagnostics (0B Clone Divergence, 0A Renorm Control) + 4 KB Router-Only Adapter.

Runs on ``allenai/OLMoE-1B-7B-0924-Instruct`` (16L x 64E, top-8, ``norm_topk_prob=False``):

  1. Gate 0B (Clone Divergence Check on Saved Track 3B Checkpoints, CPU-only, ~10s):
     Loads ``packed16_sft.safetensors`` for Code & Math and compares every trained packed expert
     slice (``down_proj`` and ``gate_up_proj``) against its closest intact donor in base OLMoE-1B-7B.
     Reports mean/min/median cosine similarity, cosine distance, and relative L2 movement.

  2. Gate 0A (``norm_topk_prob=False`` Renormalization Control on ``muted16_zero_train``, 0 train):
     Evaluates 3 zero-training arms on BOTH Math (300 GSM8K + Batch B PPL) and Code
     (164 HumanEval + 257 MBPP + Batch B PPL):
       - ``muted16_raw``: exact Track 3B post-softmax pre-topk masking
       - ``muted16_sum_renorm``: per-token rescaling of surviving top-8 gate weights to match
         the intact unmasked top-8 gate sum exactly
       - ``intact_global_scale``: intact 64 experts, scaling each layer's MoE output by the mean
         ``muted16_raw / intact`` gate-sum ratio measured on Batch A calibration tokens

  3. 4 KB Router-Only Domain Adapter (Code & Math):
     Freezes 100% of OLMoE expert, attention, norm, and embedding weights (preserving native CoT
     length & zero GGUF weight changes):
       - ``router_bias_4kb``: 1,024-param (16 x 64 = 4,096 B) additive per-expert router logit bias
       - ``router_gate_2m``: 16 router ``gate.weight`` matrices (~2.1M params, GPU FP32)
     Trained with domain SFT CE + KL-to-intact regularization on Prose Batch A (guarded to keep
     Prose PPL <= 1.05x intact using leak-free Prose validation batch).

Hard hardware & hygiene invariants:
  - GPU runs pin strictly to ``3090_A`` by UUID ONLY
    (``GPU-SECONDARY-3090A-UUID``); NEVER touches 4090 or forbidden 3090_B.
  - ``HF_HOME=/mnt/backup/models/census-hf``, ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``.
  - Reuses model loading, leak-free data builders, HumanEval/MBPP/GSM8K evaluators, and paired
    exact McNemar tests directly from ``scripts/run_track3b_packed_moe.py``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import safe_open, save_file  # noqa: E402
from transformers import AutoTokenizer, OlmoeForCausalLM  # noqa: E402

from head_census.hygiene import (  # noqa: E402
    FORBIDDEN_3090_B_UUID,
    RTX_3090_A_UUID,
    RTX_4090_UUID,
    enforce_hf_home,
)
from head_census.models.olmoe import OLMoEExpertMasker  # noqa: E402
from head_census.tasks.olmoe_tasks import (  # noqa: E402
    build_olmoe_math_splits,
    build_olmoe_prose_splits,
    build_olmoe_python_code_splits,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_track3_olmoe_killtest import (  # noqa: E402
    MODEL_REPO,
    MODEL_REVISION,
    PHASE3_SUMMARY_PATH,
)
from run_track3b_packed_moe import (  # noqa: E402
    SFTExample,
    _training_mode_with_ckpt,
    build_code_domain_data,
    build_math_domain_data,
    build_uniform_muted_mask,
    collate_sft_batch,
    cosine_warmup_lr_scale,
    evaluate_code_domain,
    evaluate_math_domain,
    exact_mcnemar_test,
    measure_batch_ce_and_routing_share,
    rank_layer_hot_and_cold,
)

TRACK3B_DIR = Path("/mnt/backup/models/census-runs/track3b-packed-moe")
DEFAULT_OUT_DIR = Path("/mnt/backup/models/census-runs/track3b-gate0-router-adapter")


# =============================================================================
# 1. Strict 3090_A UUID Hardware Guard
# =============================================================================


def resolve_strict_3090_a(*, min_free_gb: float = 19.0) -> tuple[torch.device, str]:
    """Pin strictly to 3090_A by UUID ONLY; refuse 4090, 3090_B, or insufficient VRAM."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if FORBIDDEN_3090_B_UUID in visible:
        raise RuntimeError(f"Refusing to touch forbidden 3090_B ({FORBIDDEN_3090_B_UUID}).")
    if RTX_4090_UUID in visible:
        raise RuntimeError(f"Refusing to touch RTX 4090 ({RTX_4090_UUID}) — in use by another session.")
    if visible != RTX_3090_A_UUID:
        raise RuntimeError(
            f"Must pin ONLY 3090_A by exact UUID ({RTX_3090_A_UUID!r}); got CUDA_VISIBLE_DEVICES={visible!r}."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable with CUDA_VISIBLE_DEVICES={visible!r}.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly 1 visible GPU (3090_A), saw {torch.cuda.device_count()}.")
    name = torch.cuda.get_device_name(0)
    if "3090" not in name:
        raise RuntimeError(f"Visible GPU 0 is {name!r}, expected RTX 3090 (3090_A).")
    free_b, total_b = torch.cuda.mem_get_info(0)
    free_gb = free_b / 1e9
    total_gb = total_b / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"3090_A ({RTX_3090_A_UUID}) has only {free_gb:.2f}/{total_gb:.2f} GB free VRAM "
            f"(required >= {min_free_gb:.1f} GB). Stopping safely."
        )
    return torch.device("cuda:0"), RTX_3090_A_UUID


class _NoOpMasker:
    """Adapter allowing reuse of Track 3B evaluators while external Gate0A/Router hooks are active."""

    def set_mask(self, _mask: np.ndarray | None) -> None:
        return None

    def clear_mask(self) -> None:
        return None


# =============================================================================
# 2. Gate 0B: Clone Divergence Check on Saved Track 3B Checkpoints (CPU-only)
# =============================================================================


class BaseOLMoESafetensorsLoader:
    """Stream base OLMoE layer tensors directly from local HF cache safetensors shards on CPU."""

    def __init__(self, snapshot_dir: Path) -> None:
        self.snapshot_dir = snapshot_dir
        index_path = snapshot_dir / "model.safetensors.index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Missing safetensors index at {index_path}")
        self.weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))[
            "weight_map"
        ]
        cfg = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_experts = int(cfg["num_experts"])

    def _load_key(self, shard_handles: dict[str, Any], key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        if shard_name not in shard_handles:
            shard_handles[shard_name] = safe_open(
                str(self.snapshot_dir / shard_name), framework="pt", device="cpu"
            )
        return shard_handles[shard_name].get_tensor(key)

    def load_layer_tensors(
        self, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(down_proj [E, D, I], gate_up_proj [E, 2*I, D], gate_weight [E, D])`` in float32."""
        shard_handles: dict[str, Any] = {}
        try:
            gate_w = self._load_key(
                shard_handles, f"model.layers.{layer_idx}.mlp.gate.weight"
            ).float()
            down_list: list[torch.Tensor] = []
            gu_list: list[torch.Tensor] = []
            for e in range(self.num_experts):
                dn = self._load_key(
                    shard_handles, f"model.layers.{layer_idx}.mlp.experts.{e}.down_proj.weight"
                ).float()
                g = self._load_key(
                    shard_handles, f"model.layers.{layer_idx}.mlp.experts.{e}.gate_proj.weight"
                ).float()
                u = self._load_key(
                    shard_handles, f"model.layers.{layer_idx}.mlp.experts.{e}.up_proj.weight"
                ).float()
                down_list.append(dn)
                gu_list.append(torch.cat([g, u], dim=0))
            return torch.stack(down_list, dim=0), torch.stack(gu_list, dim=0), gate_w
        finally:
            shard_handles.clear()


class BaseOLMoEModelLoader:
    """In-memory base loader for synthetic OlmoeForCausalLM unit tests."""

    def __init__(self, model: OlmoeForCausalLM) -> None:
        self.model = model
        self.num_layers = len(model.model.layers)
        self.num_experts = int(model.config.num_experts)

    def load_layer_tensors(
        self, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.model.model.layers[layer_idx]
        dn = layer.mlp.experts.down_proj.detach().to(device="cpu", dtype=torch.float32).clone()
        gu = layer.mlp.experts.gate_up_proj.detach().to(device="cpu", dtype=torch.float32).clone()
        gw = layer.mlp.gate.weight.detach().to(device="cpu", dtype=torch.float32).clone()
        return dn, gu, gw


def _resolve_local_olmoe_snapshot(hf_root: Path) -> Path:
    snap = (
        hf_root
        / "hub"
        / f"models--{MODEL_REPO.replace('/', '--')}"
        / "snapshots"
        / MODEL_REVISION
    )
    if not snap.exists():
        raise FileNotFoundError(f"Local OLMoE snapshot not found at {snap}")
    return snap


def _summarize_metric(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "p10": round(float(np.percentile(arr, 10)), 6),
        "median": round(float(np.median(arr)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def analyze_packed_checkpoint_vs_base(
    ckpt_path: Path,
    base_loader: BaseOLMoESafetensorsLoader | BaseOLMoEModelLoader,
) -> dict[str, Any]:
    """Compare every trained packed expert slice against its closest intact donor in base OLMoE."""
    t0 = time.perf_counter()
    num_layers = int(base_loader.num_layers)
    num_experts = int(base_loader.num_experts)

    dn_cos_all: list[float] = []
    dn_dist_all: list[float] = []
    dn_rel_l2_all: list[float] = []
    dn_norm_ratio_all: list[float] = []
    dn_vs_orig_cold_cos: list[float] = []

    gu_cos_all: list[float] = []
    gu_dist_all: list[float] = []
    gu_rel_l2_all: list[float] = []
    gu_norm_ratio_all: list[float] = []
    gu_vs_orig_cold_cos: list[float] = []

    donor_match_agree = 0
    total_slices = 0

    router_surv_cos_all: list[float] = []
    router_surv_rel_l2_all: list[float] = []
    router_packed_vs_donor_cos: list[float] = []
    router_packed_vs_orig_cos: list[float] = []

    per_layer: list[dict[str, Any]] = []

    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        for l_idx in range(num_layers):
            idxs = [int(x) for x in f.get_tensor(f"layer.{l_idx}.indices").tolist()]
            packed_dn = f.get_tensor(f"layer.{l_idx}.down_proj").float()  # (K, D, I)
            packed_gu = f.get_tensor(f"layer.{l_idx}.gate_up_proj").float()  # (K, 2*I, D)
            trained_gw = f.get_tensor(f"layer.{l_idx}.gate_weight").float()  # (E, D)

            base_dn, base_gu, base_gw = base_loader.load_layer_tensors(l_idx)
            packed_set = set(idxs)
            donor_pool = [e for e in range(num_experts) if e not in packed_set]
            donor_idx_t = torch.as_tensor(donor_pool, dtype=torch.long)

            # Flatten for fast exact cosine similarity against all intact donor candidates
            pool_dn_flat = base_dn.index_select(0, donor_idx_t).reshape(len(donor_pool), -1)
            pool_gu_flat = base_gu.index_select(0, donor_idx_t).reshape(len(donor_pool), -1)
            pool_dn_unit = F.normalize(pool_dn_flat, dim=-1, eps=1e-12)
            pool_gu_unit = F.normalize(pool_gu_flat, dim=-1, eps=1e-12)

            p_dn_flat = packed_dn.reshape(len(idxs), -1)
            p_gu_flat = packed_gu.reshape(len(idxs), -1)
            p_dn_unit = F.normalize(p_dn_flat, dim=-1, eps=1e-12)
            p_gu_unit = F.normalize(p_gu_flat, dim=-1, eps=1e-12)

            sim_dn_mat = p_dn_unit @ pool_dn_unit.T  # (K, E-K)
            sim_gu_mat = p_gu_unit @ pool_gu_unit.T  # (K, E-K)

            best_dn_pos = sim_dn_mat.argmax(dim=-1).tolist()
            best_gu_pos = sim_gu_mat.argmax(dim=-1).tolist()

            layer_dn_cos: list[float] = []
            layer_dn_l2: list[float] = []
            layer_gu_cos: list[float] = []
            layer_gu_l2: list[float] = []
            layer_agree = 0

            for j, slot_c in enumerate(idxs):
                total_slices += 1
                pos_dn = int(best_dn_pos[j])
                pos_gu = int(best_gu_pos[j])
                donor_e = donor_pool[pos_dn]
                if pos_dn == pos_gu:
                    donor_match_agree += 1
                    layer_agree += 1

                # down_proj metrics vs closest intact donor
                v_tr_dn = p_dn_flat[j]
                v_do_dn = pool_dn_flat[pos_dn]
                cos_dn = float(sim_dn_mat[j, pos_dn].item())
                rel_l2_dn = float(
                    torch.linalg.vector_norm(v_tr_dn - v_do_dn).item()
                    / max(float(torch.linalg.vector_norm(v_do_dn).item()), 1e-12)
                )
                nrat_dn = float(
                    torch.linalg.vector_norm(v_tr_dn).item()
                    / max(float(torch.linalg.vector_norm(v_do_dn).item()), 1e-12)
                )
                orig_dn_flat = base_dn[slot_c].reshape(-1)
                cos_orig_dn = float(
                    F.cosine_similarity(v_tr_dn.unsqueeze(0), orig_dn_flat.unsqueeze(0)).item()
                )

                dn_cos_all.append(cos_dn)
                dn_dist_all.append(1.0 - cos_dn)
                dn_rel_l2_all.append(rel_l2_dn)
                dn_norm_ratio_all.append(nrat_dn)
                dn_vs_orig_cold_cos.append(cos_orig_dn)
                layer_dn_cos.append(cos_dn)
                layer_dn_l2.append(rel_l2_dn)

                # gate_up_proj metrics vs matched donor (same donor_e, verified by agreement%)
                v_tr_gu = p_gu_flat[j]
                v_do_gu = pool_gu_flat[pos_dn]
                cos_gu = float(sim_gu_mat[j, pos_dn].item())
                rel_l2_gu = float(
                    torch.linalg.vector_norm(v_tr_gu - v_do_gu).item()
                    / max(float(torch.linalg.vector_norm(v_do_gu).item()), 1e-12)
                )
                nrat_gu = float(
                    torch.linalg.vector_norm(v_tr_gu).item()
                    / max(float(torch.linalg.vector_norm(v_do_gu).item()), 1e-12)
                )
                orig_gu_flat = base_gu[slot_c].reshape(-1)
                cos_orig_gu = float(
                    F.cosine_similarity(v_tr_gu.unsqueeze(0), orig_gu_flat.unsqueeze(0)).item()
                )

                gu_cos_all.append(cos_gu)
                gu_dist_all.append(1.0 - cos_gu)
                gu_rel_l2_all.append(rel_l2_gu)
                gu_norm_ratio_all.append(nrat_gu)
                gu_vs_orig_cold_cos.append(cos_orig_gu)
                layer_gu_cos.append(cos_gu)
                layer_gu_l2.append(rel_l2_gu)

                # Router row comparisons for packed slot
                r_tr = trained_gw[slot_c]
                r_do = base_gw[donor_e]
                r_orig = base_gw[slot_c]
                router_packed_vs_donor_cos.append(
                    float(F.cosine_similarity(r_tr.unsqueeze(0), r_do.unsqueeze(0)).item())
                )
                router_packed_vs_orig_cos.append(
                    float(F.cosine_similarity(r_tr.unsqueeze(0), r_orig.unsqueeze(0)).item())
                )

            # Surviving 48 router rows movement vs base
            for e in donor_pool:
                r_tr = trained_gw[e]
                r_ba = base_gw[e]
                router_surv_cos_all.append(
                    float(F.cosine_similarity(r_tr.unsqueeze(0), r_ba.unsqueeze(0)).item())
                )
                router_surv_rel_l2_all.append(
                    float(
                        torch.linalg.vector_norm(r_tr - r_ba).item()
                        / max(float(torch.linalg.vector_norm(r_ba).item()), 1e-12)
                    )
                )

            per_layer.append(
                {
                    "layer": l_idx,
                    "num_packed": len(idxs),
                    "donor_agreement_pct": round(100.0 * layer_agree / max(1, len(idxs)), 2),
                    "down_proj_cos_sim_mean": round(float(np.mean(layer_dn_cos)), 6),
                    "down_proj_cos_sim_min": round(float(np.min(layer_dn_cos)), 6),
                    "down_proj_rel_l2_mean": round(float(np.mean(layer_dn_l2)), 6),
                    "gate_up_proj_cos_sim_mean": round(float(np.mean(layer_gu_cos)), 6),
                    "gate_up_proj_cos_sim_min": round(float(np.min(layer_gu_cos)), 6),
                    "gate_up_proj_rel_l2_mean": round(float(np.mean(layer_gu_l2)), 6),
                }
            )
            del base_dn, base_gu, base_gw, packed_dn, packed_gu, trained_gw

    dn_arr = np.asarray(dn_cos_all, dtype=np.float64)
    gu_arr = np.asarray(gu_cos_all, dtype=np.float64)
    return {
        "checkpoint": str(ckpt_path),
        "total_packed_slices": total_slices,
        "donor_argmax_agreement_dn_vs_gu_pct": round(
            100.0 * donor_match_agree / max(1, total_slices), 2
        ),
        "down_proj": {
            "cos_sim": _summarize_metric(dn_cos_all),
            "cos_dist": _summarize_metric(dn_dist_all),
            "rel_l2_movement": _summarize_metric(dn_rel_l2_all),
            "norm_ratio_vs_donor": _summarize_metric(dn_norm_ratio_all),
            "cos_sim_vs_evicted_cold": _summarize_metric(dn_vs_orig_cold_cos),
            "frac_gt_0_95": round(float(np.mean(dn_arr > 0.95)), 4),
            "frac_gt_0_99": round(float(np.mean(dn_arr > 0.99)), 4),
            "frac_gt_0_999": round(float(np.mean(dn_arr > 0.999)), 4),
        },
        "gate_up_proj": {
            "cos_sim": _summarize_metric(gu_cos_all),
            "cos_dist": _summarize_metric(gu_dist_all),
            "rel_l2_movement": _summarize_metric(gu_rel_l2_all),
            "norm_ratio_vs_donor": _summarize_metric(gu_norm_ratio_all),
            "cos_sim_vs_evicted_cold": _summarize_metric(gu_vs_orig_cold_cos),
            "frac_gt_0_95": round(float(np.mean(gu_arr > 0.95)), 4),
            "frac_gt_0_99": round(float(np.mean(gu_arr > 0.99)), 4),
            "frac_gt_0_999": round(float(np.mean(gu_arr > 0.999)), 4),
        },
        "router_gate_weight": {
            "surviving_48_cos_sim": _summarize_metric(router_surv_cos_all),
            "surviving_48_rel_l2": _summarize_metric(router_surv_rel_l2_all),
            "packed_16_cos_sim_vs_donor": _summarize_metric(router_packed_vs_donor_cos),
            "packed_16_cos_sim_vs_evicted_cold": _summarize_metric(router_packed_vs_orig_cos),
        },
        "per_layer": per_layer,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_gate0b_stage(out_dir: Path, *, track3b_dir: Path = TRACK3B_DIR) -> dict[str, Any]:
    """Run Gate 0B on saved Track 3B Code and Math packed16_sft checkpoints (CPU-only)."""
    hf_root = enforce_hf_home()
    snap_dir = _resolve_local_olmoe_snapshot(hf_root)
    loader = BaseOLMoESafetensorsLoader(snap_dir)

    results: dict[str, Any] = {}
    for domain in ("code", "math"):
        ckpt = track3b_dir / domain / "checkpoints" / "packed16_sft.safetensors"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing Track 3B checkpoint: {ckpt}")
        print(f"[Gate 0B | {domain.upper()}] Comparing {ckpt} against base OLMoE...", flush=True)
        res = analyze_packed_checkpoint_vs_base(ckpt, loader)
        results[domain] = res
        print(
            f"  [Gate 0B | {domain.upper()}] down_proj cos_sim={res['down_proj']['cos_sim']['mean']:.6f} "
            f"(min={res['down_proj']['cos_sim']['min']:.6f}, rel_L2={res['down_proj']['rel_l2_movement']['mean']:.5f}) | "
            f"gate_up_proj cos_sim={res['gate_up_proj']['cos_sim']['mean']:.6f} "
            f"(min={res['gate_up_proj']['cos_sim']['min']:.6f}, rel_L2={res['gate_up_proj']['rel_l2_movement']['mean']:.5f}) | "
            f"donor_agree={res['donor_argmax_agreement_dn_vs_gu_pct']:.1f}% ({res['elapsed_sec']:.1f}s)",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gate0b_clone_divergence.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Gate 0B] Saved {out_path}", flush=True)
    return results


# =============================================================================
# 3. Gate 0A: Renormalization Control Masker & Direct Batch-B Evaluator
# =============================================================================


class Gate0AMasker:
    """Gate-hook controller supporting intact, muted16_raw, muted16_sum_renorm, intact_global_scale."""

    VALID_MODES = ("intact", "muted16_raw", "muted16_sum_renorm", "intact_global_scale")

    def __init__(self, model: OlmoeForCausalLM) -> None:
        self.model = model
        cfg = model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_experts = int(cfg.num_experts)
        self.top_k = int(cfg.num_experts_per_tok)
        self.norm_topk_prob = bool(getattr(cfg, "norm_topk_prob", False))
        self.device = next(model.parameters()).device

        self.mode: str = "intact"
        self._active_mask_bool: torch.Tensor | None = None  # (L, E) bool
        self._layer_scales: list[float] | None = None  # length L
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._install_hooks()

    def _install_hooks(self) -> None:
        self.remove_hooks()
        for layer_idx in range(self.num_layers):
            gate = self.model.model.layers[layer_idx].mlp.gate
            self._handles.append(gate.register_forward_hook(self._make_hook(layer_idx)))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def set_intact(self) -> None:
        self.mode = "intact"
        self._active_mask_bool = None
        self._layer_scales = None

    def set_muted_raw(self, mask: np.ndarray) -> None:
        grid = np.asarray(mask, dtype=np.int8).reshape(self.num_layers, self.num_experts)
        self.mode = "muted16_raw"
        self._active_mask_bool = torch.as_tensor(grid == 1, device=self.device, dtype=torch.bool)
        self._layer_scales = None

    def set_muted_sum_renorm(self, mask: np.ndarray) -> None:
        grid = np.asarray(mask, dtype=np.int8).reshape(self.num_layers, self.num_experts)
        self.mode = "muted16_sum_renorm"
        self._active_mask_bool = torch.as_tensor(grid == 1, device=self.device, dtype=torch.bool)
        self._layer_scales = None

    def set_intact_global_scale(self, layer_scales: Sequence[float]) -> None:
        if len(layer_scales) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} layer scales, got {len(layer_scales)}")
        self.mode = "intact_global_scale"
        self._active_mask_bool = None
        self._layer_scales = [float(s) for s in layer_scales]

    def _make_hook(self, layer_idx: int):
        num_experts = self.num_experts
        top_k = self.top_k
        norm_topk_prob = self.norm_topk_prob

        def hook(_module, _args, output):
            router_logits, router_scores, router_indices = output
            mode = self.mode
            if mode == "intact":
                return output

            if mode == "intact_global_scale":
                assert self._layer_scales is not None
                g_l = self._layer_scales[layer_idx]
                scaled_scores = (router_scores.float() * g_l).to(router_scores.dtype)
                return router_logits, scaled_scores, router_indices

            assert self._active_mask_bool is not None
            layer_active = self._active_mask_bool[layer_idx].to(device=router_logits.device)
            k_avail = int(layer_active.sum().item())
            if k_avail == num_experts:
                return output
            if k_avail == 0:
                return (
                    torch.full_like(router_logits, float("-inf")),
                    torch.zeros_like(router_scores),
                    torch.full_like(router_indices, num_experts),
                )

            k_select = min(top_k, k_avail)
            unmasked_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
            masked_logits = router_logits.masked_fill(~layer_active.unsqueeze(0), float("-inf"))
            _, top_idx = torch.topk(masked_logits, k_select, dim=-1)
            top_vals = unmasked_probs.gather(-1, top_idx)

            if mode == "muted16_sum_renorm":
                # Rescale surviving top-k gate weights per token so their sum equals
                # the intact unmasked top-k gate sum from the exact same router_logits.
                intact_sum = (
                    torch.topk(unmasked_probs, top_k, dim=-1).values.sum(dim=-1, keepdim=True)
                )
                muted_sum = top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                top_vals = top_vals * (intact_sum / muted_sum)
            elif norm_topk_prob:
                top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)

            if k_select < top_k:
                pad_n = top_k - k_select
                top_vals = torch.cat(
                    [
                        top_vals,
                        torch.zeros((top_vals.shape[0], pad_n), device=top_vals.device, dtype=top_vals.dtype),
                    ],
                    dim=-1,
                )
                top_idx = torch.cat(
                    [
                        top_idx,
                        torch.full((top_idx.shape[0], pad_n), num_experts, device=top_idx.device, dtype=top_idx.dtype),
                    ],
                    dim=-1,
                )

            return masked_logits, top_vals.to(router_logits.dtype), top_idx

        return hook


@torch.no_grad()
def calibrate_muted16_gate_sum_ratios(
    model: OlmoeForCausalLM,
    batch_a_ids: torch.Tensor,
    muted_mask: np.ndarray,
    *,
    micro_batch_size: int = 8,
) -> dict[str, Any]:
    """Measure per-layer intact vs muted16_raw top-k gate-sum ratios on calibration Batch A."""
    device = next(model.parameters()).device
    num_layers = len(model.model.layers)
    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)
    active_grid = torch.as_tensor(
        np.asarray(muted_mask, dtype=np.int8).reshape(num_layers, num_experts) == 1,
        dtype=torch.bool,
    )

    intact_sum_total = np.zeros(num_layers, dtype=np.float64)
    local_muted_sum_total = np.zeros(num_layers, dtype=np.float64)
    local_ratio_sum_total = np.zeros(num_layers, dtype=np.float64)
    affected_tok_total = np.zeros(num_layers, dtype=np.int64)
    e2e_muted_sum_total = np.zeros(num_layers, dtype=np.float64)
    total_tokens = 0

    # Pass 1: Intact model -> record S_intact and local S_muted on identical hidden states
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_intact_hook(l_idx: int):
        layer_active_cpu = active_grid[l_idx]

        def hook(_mod, _args, output):
            router_logits, router_scores, router_indices = output
            probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
            s_intact = router_scores.float().sum(dim=-1)
            la = layer_active_cpu.to(device=router_logits.device)
            masked_logits = router_logits.masked_fill(~la.unsqueeze(0), float("-inf"))
            _, m_idx = torch.topk(masked_logits, top_k, dim=-1)
            s_muted_loc = probs.gather(-1, m_idx).sum(dim=-1)

            intact_sum_total[l_idx] += float(s_intact.sum().item())
            local_muted_sum_total[l_idx] += float(s_muted_loc.sum().item())
            local_ratio_sum_total[l_idx] += float(
                (s_muted_loc / s_intact.clamp_min(1e-12)).sum().item()
            )
            had_muted = (~la[router_indices]).any(dim=-1)
            affected_tok_total[l_idx] += int(had_muted.sum().item())

        return hook

    try:
        for l_idx in range(num_layers):
            handles.append(model.model.layers[l_idx].mlp.gate.register_forward_hook(make_intact_hook(l_idx)))
        bsz = int(batch_a_ids.shape[0])
        for b0 in range(0, bsz, micro_batch_size):
            sub = batch_a_ids[b0 : b0 + micro_batch_size].to(device)
            _ = model.model(input_ids=sub, use_cache=False)
            total_tokens += int(sub.numel())
    finally:
        for h in handles:
            h.remove()

    # Pass 2: True end-to-end muted16_raw -> record downstream S_muted_e2e per layer
    g0a = Gate0AMasker(model)
    g0a.set_muted_raw(muted_mask)
    e2e_handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_e2e_hook(l_idx: int):
        def hook(_mod, _args, output):
            _logits, scores, _idx = output
            e2e_muted_sum_total[l_idx] += float(scores.float().sum().item())

        return hook

    try:
        for l_idx in range(num_layers):
            e2e_handles.append(
                model.model.layers[l_idx].mlp.gate.register_forward_hook(make_e2e_hook(l_idx))
            )
        bsz = int(batch_a_ids.shape[0])
        for b0 in range(0, bsz, micro_batch_size):
            sub = batch_a_ids[b0 : b0 + micro_batch_size].to(device)
            _ = model.model(input_ids=sub, use_cache=False)
    finally:
        for h in e2e_handles:
            h.remove()
        g0a.remove_hooks()

    mean_s_intact = intact_sum_total / float(max(1, total_tokens))
    mean_s_local = local_muted_sum_total / float(max(1, total_tokens))
    mean_s_e2e = e2e_muted_sum_total / float(max(1, total_tokens))
    e2e_ratios = (mean_s_e2e / np.maximum(mean_s_intact, 1e-12)).tolist()
    local_ratios = (local_ratio_sum_total / float(max(1, total_tokens))).tolist()
    affected_pct = (100.0 * affected_tok_total / float(max(1, total_tokens))).tolist()

    return {
        "total_tokens": total_tokens,
        "mean_intact_gate_sum_by_layer": [round(float(x), 6) for x in mean_s_intact],
        "mean_muted_e2e_gate_sum_by_layer": [round(float(x), 6) for x in mean_s_e2e],
        "mean_muted_local_gate_sum_by_layer": [round(float(x), 6) for x in mean_s_local],
        "e2e_scale_ratio_by_layer": [round(float(x), 6) for x in e2e_ratios],
        "local_scale_ratio_by_layer": [round(float(x), 6) for x in local_ratios],
        "pct_tokens_affected_by_layer": [round(float(x), 3) for x in affected_pct],
        "e2e_scale_ratio_mean": round(float(np.mean(e2e_ratios)), 6),
        "e2e_scale_ratio_min": round(float(np.min(e2e_ratios)), 6),
        "pct_tokens_affected_mean": round(float(np.mean(affected_pct)), 3),
    }


@dataclass
class IntactLMReference:
    """Cached intact model distributions on a fixed token batch for exact PPL/KLD/Top1 evaluation."""

    input_ids_cpu: torch.Tensor
    micro_batch_size: int
    ref_ce_loss: float
    ref_ppl: float
    chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]  # (probs_bf16, neg_ent, top1)


@torch.no_grad()
def build_intact_lm_reference(
    model: OlmoeForCausalLM,
    input_ids_cpu: torch.Tensor,
    *,
    micro_batch_size: int = 8,
) -> IntactLMReference:
    """Precompute intact reference CE/PPL/probs/top1 on a batch with zero active hooks."""
    device = next(model.parameters()).device
    ids = input_ids_cpu.contiguous()
    num_seqs, seq_len = int(ids.shape[0]), int(ids.shape[1])
    total_tokens = float(num_seqs * (seq_len - 1))
    total_nll = 0.0
    chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for b0 in range(0, num_seqs, micro_batch_size):
        sub = ids[b0 : b0 + micro_batch_size].to(device)
        targets = sub[:, 1:].contiguous()
        hidden = model.model(input_ids=sub, use_cache=False).last_hidden_state[:, :-1, :]
        logits = model.lm_head(hidden).float()
        lp = F.log_softmax(logits, dim=-1)
        probs = lp.exp()
        nll = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        total_nll += float(nll.sum().item())
        neg_ent = (probs * lp).sum(dim=-1).cpu()
        top1 = logits.argmax(dim=-1).cpu()
        chunks.append((probs.to(torch.bfloat16).cpu(), neg_ent, top1))
        del sub, targets, hidden, logits, lp, probs

    ce = total_nll / total_tokens
    return IntactLMReference(
        input_ids_cpu=ids,
        micro_batch_size=micro_batch_size,
        ref_ce_loss=ce,
        ref_ppl=float(math.exp(min(ce, 30.0))),
        chunks=chunks,
    )


@torch.no_grad()
def evaluate_lm_against_reference(
    model: OlmoeForCausalLM,
    ref: IntactLMReference,
) -> dict[str, float]:
    """Evaluate the currently configured model (hooks/adapters untouched) vs IntactLMReference."""
    device = next(model.parameters()).device
    ids = ref.input_ids_cpu
    num_seqs, seq_len = int(ids.shape[0]), int(ids.shape[1])
    total_tokens = float(num_seqs * (seq_len - 1))

    total_nll = 0.0
    total_ce_intact = 0.0
    total_neg_ent = 0.0
    total_agree = 0.0
    total_acc = 0.0

    for chunk_idx, b0 in enumerate(range(0, num_seqs, ref.micro_batch_size)):
        sub = ids[b0 : b0 + ref.micro_batch_size].to(device)
        targets = sub[:, 1:].contiguous()
        hidden = model.model(input_ids=sub, use_cache=False).last_hidden_state[:, :-1, :]
        logits = model.lm_head(hidden).float()
        lp = F.log_softmax(logits, dim=-1)

        nll = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        total_nll += float(nll.sum().item())

        probs_cpu, neg_ent_cpu, top1_cpu = ref.chunks[chunk_idx]
        probs_dev = probs_cpu.to(device=device, dtype=torch.float32)
        ce_intact = -(probs_dev * lp).sum(dim=-1)
        total_ce_intact += float(ce_intact.sum().item())
        total_neg_ent += float(neg_ent_cpu.sum().item())

        preds = logits.argmax(dim=-1)
        total_agree += float((preds == top1_cpu.to(device)).to(torch.float32).sum().item())
        total_acc += float((preds == targets).to(torch.float32).sum().item())
        del sub, targets, hidden, logits, lp, probs_dev

    ce = total_nll / total_tokens
    ppl = float(math.exp(min(ce, 30.0)))
    kld = max(0.0, (total_neg_ent + total_ce_intact) / total_tokens)
    return {
        "ce_loss": round(ce, 5),
        "nats_drop_vs_bf16": round(ce - ref.ref_ce_loss, 5),
        "ppl": round(ppl, 4),
        "ppl_ratio_vs_bf16": round(ppl / max(ref.ref_ppl, 1e-9), 4),
        "kld_vs_bf16": round(kld, 5),
        "accuracy": round(total_acc / total_tokens, 5),
        "top1_agreement_vs_bf16": round(total_agree / total_tokens, 5),
    }


# =============================================================================
# 4. 4 KB Router-Only Domain Adapter & 2M Router-Gate Adapter
# =============================================================================


class BiasedOlmoeTopKRouter(nn.Module):
    """Wraps stock OlmoeTopKRouter with ONLY an FP32 additive per-expert bias b_l (64 params/layer)."""

    def __init__(self, base_gate: nn.Module) -> None:
        super().__init__()
        self.base_gate = base_gate
        for p in self.base_gate.parameters():
            p.requires_grad_(False)
        self.top_k = int(base_gate.top_k)
        self.num_experts = int(base_gate.num_experts)
        self.norm_topk_prob = bool(base_gate.norm_topk_prob)
        self.hidden_dim = int(base_gate.hidden_dim)
        dev = base_gate.weight.device
        self.expert_bias = nn.Parameter(torch.zeros(self.num_experts, device=dev, dtype=torch.float32))

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits_f32 = F.linear(hidden_states, self.base_gate.weight).float() + self.expert_bias
        router_probs = F.softmax(router_logits_f32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(hidden_states.dtype)
        return router_logits_f32.to(hidden_states.dtype), router_scores, router_indices


class DeltaOlmoeTopKRouter(nn.Module):
    """Wraps stock OlmoeTopKRouter with FP32 trainable delta_weight (64 x D/layer) for clean merge."""

    def __init__(self, base_gate: nn.Module) -> None:
        super().__init__()
        self.base_gate = base_gate
        for p in self.base_gate.parameters():
            p.requires_grad_(False)
        self.top_k = int(base_gate.top_k)
        self.num_experts = int(base_gate.num_experts)
        self.norm_topk_prob = bool(base_gate.norm_topk_prob)
        self.hidden_dim = int(base_gate.hidden_dim)
        dev = base_gate.weight.device
        self.delta_weight = nn.Parameter(
            torch.zeros((self.num_experts, self.hidden_dim), device=dev, dtype=torch.float32)
        )

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        eff_weight = self.base_gate.weight.detach().float() + self.delta_weight
        router_logits_f32 = F.linear(hidden_states.float(), eff_weight)
        router_probs = F.softmax(router_logits_f32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_scores = router_top_value.to(hidden_states.dtype)
        return router_logits_f32.to(hidden_states.dtype), router_scores, router_indices

    @torch.no_grad()
    def merge_into_base_(self) -> nn.Module:
        merged = (self.base_gate.weight.detach().float() + self.delta_weight.detach().float()).to(
            dtype=self.base_gate.weight.dtype
        )
        self.base_gate.weight.data.copy_(merged)
        return self.base_gate


def attach_router_bias_adapter_(model: OlmoeForCausalLM) -> list[nn.Parameter]:
    """Freeze 100% of OLMoE weights and attach 1,024-param (4 KB) per-expert router logit bias."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: list[nn.Parameter] = []
    for layer in model.model.layers:
        wrapped = BiasedOlmoeTopKRouter(layer.mlp.gate)
        layer.mlp.gate = wrapped
        trainable.append(wrapped.expert_bias)
    return trainable


def unwrap_router_bias_adapter_(model: OlmoeForCausalLM) -> torch.Tensor:
    """Restore stock OlmoeTopKRouter modules and return detached (L, E) FP32 bias tensor."""
    biases: list[torch.Tensor] = []
    for layer in model.model.layers:
        if isinstance(layer.mlp.gate, BiasedOlmoeTopKRouter):
            biases.append(layer.mlp.gate.expert_bias.detach().cpu().clone())
            layer.mlp.gate = layer.mlp.gate.base_gate
    return torch.stack(biases, dim=0) if biases else torch.empty(0)


def attach_router_gate_delta_adapter_(model: OlmoeForCausalLM) -> list[nn.Parameter]:
    """Freeze 100% of OLMoE weights and attach FP32 trainable delta_weight on all 16 routers."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: list[nn.Parameter] = []
    for layer in model.model.layers:
        wrapped = DeltaOlmoeTopKRouter(layer.mlp.gate)
        layer.mlp.gate = wrapped
        trainable.append(wrapped.delta_weight)
    return trainable


def merge_and_unwrap_router_gate_delta_(model: OlmoeForCausalLM) -> torch.Tensor:
    """Merge delta_weight into stock gate.weight, unwrap modules, and return (L, E, D) deltas."""
    deltas: list[torch.Tensor] = []
    for layer in model.model.layers:
        if isinstance(layer.mlp.gate, DeltaOlmoeTopKRouter):
            deltas.append(layer.mlp.gate.delta_weight.detach().cpu().clone())
            layer.mlp.gate = layer.mlp.gate.merge_into_base_()
    return torch.stack(deltas, dim=0) if deltas else torch.empty(0)


def discard_and_unwrap_router_gate_delta_(model: OlmoeForCausalLM) -> None:
    """Unwrap DeltaOlmoeTopKRouter WITHOUT modifying base_gate.weight."""
    for layer in model.model.layers:
        if isinstance(layer.mlp.gate, DeltaOlmoeTopKRouter):
            layer.mlp.gate = layer.mlp.gate.base_gate


@torch.no_grad()
def precompute_prose_teacher_logprobs(
    model: OlmoeForCausalLM,
    prose_batch_a_ids: torch.Tensor,
    *,
    micro_batch_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute intact teacher log-probs and probs (CPU bf16) for exact Prose Batch-A KL anchor."""
    device = next(model.parameters()).device
    ids = prose_batch_a_ids.contiguous()
    lp_chunks: list[torch.Tensor] = []
    p_chunks: list[torch.Tensor] = []
    for b0 in range(0, int(ids.shape[0]), micro_batch_size):
        sub = ids[b0 : b0 + micro_batch_size].to(device)
        hidden = model.model(input_ids=sub, use_cache=False).last_hidden_state[:, :-1, :]
        logits = model.lm_head(hidden).float()
        lp = F.log_softmax(logits, dim=-1)
        p = lp.exp()
        lp_chunks.append(lp.to(torch.bfloat16).cpu())
        p_chunks.append(p.to(torch.bfloat16).cpu())
        del sub, hidden, logits, lp, p
    return torch.cat(lp_chunks, dim=0), torch.cat(p_chunks, dim=0)


def train_router_only_adapter(
    model: OlmoeForCausalLM,
    examples: Sequence[SFTExample],
    prose_batch_a_ids: torch.Tensor,
    prose_teacher_lp_cpu: torch.Tensor,
    prose_teacher_p_cpu: torch.Tensor,
    *,
    adapter_kind: str,
    pad_token_id: int,
    num_steps: int = 160,
    micro_batch: int = 2,
    grad_accum: int = 8,
    prose_kl_batch: int = 2,
    lr: float = 5e-2,
    kl_coef: float = 0.5,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    log_every: int = 20,
) -> dict[str, Any]:
    """Train ONLY router parameters (bias 4KB or gate 2M) on domain SFT CE + Prose Batch A KL.

    Leaves the trained wrapper attached for ``router_bias_4kb`` (caller evaluates then unwraps),
    and merges + unwraps ``router_gate_2m`` into stock ``gate.weight`` cleanly.
    """
    if adapter_kind not in ("router_bias_4kb", "router_gate_2m"):
        raise ValueError(f"Unsupported adapter_kind={adapter_kind!r}")

    device = next(model.parameters()).device
    eff_batch = micro_batch * grad_accum
    needed = num_steps * eff_batch
    if len(examples) < needed:
        raise ValueError(f"Need >= {needed} SFT examples, got {len(examples)}.")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if adapter_kind == "router_bias_4kb":
        trainable_params = attach_router_bias_adapter_(model)
    else:
        trainable_params = attach_router_gate_delta_adapter_(model)

    total_trainable_params = sum(int(p.numel()) for p in trainable_params)
    adapter_bytes_fp32 = total_trainable_params * 4
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    n_prose = int(prose_batch_a_ids.shape[0])
    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []

    try:
        with _training_mode_with_ckpt(model):
            for step in range(num_steps):
                optimizer.zero_grad(set_to_none=True)
                step_ce = 0.0
                base_idx = step * eff_batch

                # 1. Domain SFT CE micro-batches
                for m in range(grad_accum):
                    mb_ex = examples[base_idx + m * micro_batch : base_idx + (m + 1) * micro_batch]
                    input_ids, attention_mask, labels = collate_sft_batch(
                        mb_ex, pad_token_id=pad_token_id, device=device
                    )
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        use_cache=False,
                        output_router_logits=False,
                    )
                    ce_loss = out.loss
                    step_ce += float(ce_loss.detach().item()) / float(grad_accum)
                    (ce_loss / float(grad_accum)).backward()
                    del input_ids, attention_mask, labels, out, ce_loss

                # 2. Prose Batch A KL-to-intact regularization
                step_kl = 0.0
                if kl_coef > 0.0 and n_prose > 0:
                    p_idxs = [
                        (step * prose_kl_batch + k) % n_prose
                        for k in range(min(prose_kl_batch, n_prose))
                    ]
                    p_ids = prose_batch_a_ids[p_idxs].to(device)
                    t_lp = prose_teacher_lp_cpu[p_idxs].to(device=device, dtype=torch.float32)
                    t_p = prose_teacher_p_cpu[p_idxs].to(device=device, dtype=torch.float32)

                    p_hidden = model.model(input_ids=p_ids, use_cache=False).last_hidden_state[:, :-1, :]
                    p_logits = model.lm_head(p_hidden).float()
                    s_lp = F.log_softmax(p_logits, dim=-1)
                    # Exact KL(P_intact || P_adapted) averaged over tokens
                    kl_loss = (t_p * (t_lp - s_lp)).sum(dim=-1).mean()
                    step_kl = float(kl_loss.detach().item())
                    (kl_coef * kl_loss).backward()
                    del p_ids, t_lp, t_p, p_hidden, p_logits, s_lp, kl_loss

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item()
                )
                lr_scale = cosine_warmup_lr_scale(step, num_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * lr_scale
                optimizer.step()

                if (step + 1) == 1 or (step + 1) % log_every == 0 or (step + 1) == num_steps:
                    rec = {
                        "step": step + 1,
                        "ce_loss": round(step_ce, 4),
                        "prose_kl": round(step_kl, 5),
                        "grad_norm": round(grad_norm, 4),
                        "lr": round(lr * lr_scale, 7),
                    }
                    curve.append(rec)
                    print(
                        f"    [{adapter_kind} step {step + 1:3d}/{num_steps}] "
                        f"ce={step_ce:.4f} prose_kl={step_kl:.5f} gnorm={grad_norm:.3f} "
                        f"lr={lr * lr_scale:.2e}",
                        flush=True,
                    )
    finally:
        del optimizer
        for p in trainable_params:
            p.requires_grad_(False)
            p.grad = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    peak_res_gb = torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else 0.0
    return {
        "adapter_kind": adapter_kind,
        "num_steps": num_steps,
        "effective_batch": eff_batch,
        "total_trainable_params": total_trainable_params,
        "adapter_bytes_fp32": adapter_bytes_fp32,
        "lr": lr,
        "kl_coef": kl_coef,
        "weight_decay": weight_decay,
        "train_seconds": round(elapsed, 2),
        "peak_vram_allocated_gb": round(peak_alloc_gb, 3),
        "peak_vram_reserved_gb": round(peak_res_gb, 3),
        "loss_curve": curve,
    }


def compute_router_bias_diagnostics(
    biases_le: torch.Tensor, selection_rates_le: np.ndarray
) -> dict[str, Any]:
    """Summarize learned 16x64 router logit biases and correlation with domain selection rates."""
    b = biases_le.detach().cpu().float().numpy()
    rates = np.asarray(selection_rates_le, dtype=np.float64)
    # Center per layer (softmax is shift-invariant per layer)
    b_centered = b - b.mean(axis=-1, keepdims=True)
    b_flat = b_centered.reshape(-1)
    r_flat = rates.reshape(-1)
    corr = (
        float(np.corrcoef(b_flat, r_flat)[0, 1])
        if np.std(b_flat) > 1e-12 and np.std(r_flat) > 1e-12
        else 0.0
    )

    hot_16, cold_16 = rank_layer_hot_and_cold(rates, min(16, rates.shape[1] // 2))
    hot_vals: list[float] = []
    cold_vals: list[float] = []
    for l_idx in range(b.shape[0]):
        hot_vals.extend(float(b_centered[l_idx, e]) for e in hot_16[l_idx])
        cold_vals.extend(float(b_centered[l_idx, e]) for e in cold_16[l_idx])

    return {
        "bias_shape": list(b.shape),
        "centered_std": round(float(np.std(b_flat)), 5),
        "centered_max_abs": round(float(np.max(np.abs(b_flat))), 5),
        "l2_norm": round(float(np.linalg.norm(b_flat)), 5),
        "corr_with_domain_selection_rate": round(corr, 4),
        "mean_centered_bias_hot16": round(float(np.mean(hot_vals)), 5),
        "mean_centered_bias_cold16": round(float(np.mean(cold_vals)), 5),
        "hot16_minus_cold16_bias": round(float(np.mean(hot_vals) - np.mean(cold_vals)), 5),
    }


# =============================================================================
# 5. Track 3B Reference Loader, Generation Length Stats & Paired McNemar Helpers
# =============================================================================


def _mean_gen_tokens_from_bench(domain: str, raw_problems: dict[str, Any]) -> dict[str, float]:
    if domain == "math":
        toks = [int(p["gen_tokens"]) for p in raw_problems["gsm8k_0shot"]]
        return {"gsm8k_mean_gen_tokens": round(float(np.mean(toks)), 2)}
    he_toks = [int(p["gen_tokens"]) for p in raw_problems["humaneval"]]
    mbpp_toks = [int(p["gen_tokens"]) for p in raw_problems["mbpp"]]
    return {
        "humaneval_mean_gen_tokens": round(float(np.mean(he_toks)), 2),
        "mbpp_mean_gen_tokens": round(float(np.mean(mbpp_toks)), 2),
        "combined_mean_gen_tokens": round(float(np.mean(he_toks + mbpp_toks)), 2),
    }


def load_track3b_reference_arms(
    domain: str, *, track3b_dir: Path = TRACK3B_DIR
) -> dict[str, dict[str, Any]]:
    """Load Track 3B saved outcomes & token lengths for intact_bf16, muted16_zero_train, lora_matched."""
    refs: dict[str, dict[str, Any]] = {}
    for arm_id in ("intact_bf16", "muted16_zero_train", "lora_matched"):
        p = track3b_dir / domain / "arms" / f"{arm_id}.json"
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        entry: dict[str, Any] = {
            "primary_score_pct": raw["primary_score_pct"],
            "primary_outcomes": [bool(x) for x in raw["primary_outcomes"]],
            "gen_tokens": _mean_gen_tokens_from_bench(domain, raw["raw_problems"]),
            "batch_b": raw["batch_b"],
        }
        if domain == "code":
            entry["humaneval_outcomes"] = [bool(x) for x in raw["benchmark"]["humaneval"]["outcomes"]]
            entry["mbpp_outcomes"] = [bool(x) for x in raw["benchmark"]["mbpp"]["outcomes"]]
            entry["humaneval_pct"] = raw["benchmark"]["humaneval"]["pass_at_1_pct"]
            entry["mbpp_pct"] = raw["benchmark"]["mbpp"]["pass_at_1_pct"]
        refs[arm_id] = entry
    return refs


def compute_paired_mcnemar_vs_refs(
    domain: str,
    arm_rec: dict[str, Any],
    ref_arms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact two-sided paired McNemar tests vs reference arms (combined + HE/MBPP for Code)."""
    out: dict[str, Any] = {}
    outcomes = [bool(x) for x in arm_rec["primary_outcomes"]]
    for ref_name, ref in ref_arms.items():
        if ref_name == arm_rec.get("arm_id"):
            continue
        out[f"vs_{ref_name}"] = exact_mcnemar_test(outcomes, ref["primary_outcomes"])
        if domain == "code":
            he_o = [bool(x) for x in arm_rec["benchmark"]["humaneval"]["outcomes"]]
            mbpp_o = [bool(x) for x in arm_rec["benchmark"]["mbpp"]["outcomes"]]
            out[f"humaneval_vs_{ref_name}"] = exact_mcnemar_test(he_o, ref["humaneval_outcomes"])
            out[f"mbpp_vs_{ref_name}"] = exact_mcnemar_test(mbpp_o, ref["mbpp_outcomes"])
    return out


# =============================================================================
# 6. Full GPU Runner (Gate 0A + Router-Only Domain Adapters on 3090_A)
# =============================================================================


def _eval_domain_with_active_hooks(
    domain: str,
    model: OlmoeForCausalLM,
    tokenizer,
    domain_data: dict[str, Any],
    refs_b: dict[str, IntactLMReference],
    *,
    device: torch.device,
    eval_batch_size: int = 16,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Evaluate cross-domain Batch B PPL + domain objective benchmark + mean generation length."""
    batch_b = {
        k: evaluate_lm_against_reference(model, ref) for k, ref in refs_b.items()
    }
    noop = _NoOpMasker()
    if domain == "code":
        bench = evaluate_code_domain(
            model,
            tokenizer,
            noop,  # type: ignore[arg-type]
            None,
            domain_data,
            device=device,
            max_new_tokens=384,
            batch_size=eval_batch_size,
            timeout_sec=5.0,
        )
    else:
        bench = evaluate_math_domain(
            model,
            tokenizer,
            noop,  # type: ignore[arg-type]
            None,
            domain_data,
            device=device,
            max_new_tokens=384,
            batch_size=eval_batch_size,
            also_eval_4shot=False,
        )
    gen_len = _mean_gen_tokens_from_bench(domain, bench["raw_problems"])
    return batch_b, bench, gen_len


def _compact_arm_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        k: (
            {
                bk: ({sk: sv for sk, sv in bv.items() if sk != "outcomes"} if isinstance(bv, dict) else bv)
                for bk, bv in v.items()
            }
            if k == "benchmark"
            else v
        )
        for k, v in rec.items()
        if k not in ("primary_outcomes", "raw_problems")
    }


def run_gpu_experiments(args: argparse.Namespace) -> dict[str, Any]:
    hf_root = enforce_hf_home()
    device, gpu_uuid = resolve_strict_3090_a(min_free_gb=args.min_free_gb)
    torch.set_num_threads(max(4, int(args.cpu_threads)))

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"[Gate0A+RouterAdapter] HF_HOME={hf_root} | GPU={torch.cuda.get_device_name(0)} "
        f"(UUID={gpu_uuid}) | VRAM free={free_b / 1e9:.2f}/{total_b / 1e9:.2f} GB",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        cache_dir=str(hf_root / "hub"),
        local_files_only=True,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    t_load = time.perf_counter()
    model = OlmoeForCausalLM.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        cache_dir=str(hf_root / "hub"),
        local_files_only=True,
    ).to(device)
    model.eval()
    print(
        f"[Model] Loaded {MODEL_REPO} in {time.perf_counter() - t_load:.1f}s | "
        f"VRAM alloc={torch.cuda.memory_allocated(device) / 1e9:.2f} GB",
        flush=True,
    )

    num_layers = int(model.config.num_hidden_layers)
    num_experts = int(model.config.num_experts)

    # Save exact CPU copies of all 16 base router gate.weight tensors (~4.2 MB total) for instant restores
    base_gate_weights_cpu = [
        model.model.layers[l_idx].mlp.gate.weight.detach().to("cpu", copy=True)
        for l_idx in range(num_layers)
    ]

    def restore_base_router_weights_() -> None:
        with torch.no_grad():
            for l_idx in range(num_layers):
                w = model.model.layers[l_idx].mlp.gate.weight
                w.data.copy_(base_gate_weights_cpu[l_idx].to(device=w.device, dtype=w.dtype))

    # Exact Phase 3 seed=20261210 Batch A/B/Noise splits (strictly disjoint)
    p3 = json.loads(PHASE3_SUMMARY_PATH.read_text(encoding="utf-8"))
    master_rng = np.random.default_rng(int(p3["seed"]))
    split_rngs = master_rng.spawn(3)
    code_splits = build_olmoe_python_code_splits(
        tokenizer,
        split_rngs[0],
        seq_len=int(p3["seq_len"]),
        batch_size=int(p3["batch_size"]),
        num_noise_batches=10,
    )
    math_splits = build_olmoe_math_splits(
        tokenizer,
        split_rngs[1],
        seq_len=int(p3["seq_len"]),
        batch_size=int(p3["batch_size"]),
        num_noise_batches=10,
    )
    prose_splits = build_olmoe_prose_splits(
        tokenizer,
        split_rngs[2],
        seq_len=int(p3["seq_len"]),
        batch_size=int(p3["batch_size"]),
        num_noise_batches=10,
    )

    # Precompute Intact Batch B references (Code, Math, Prose) + leak-free Prose validation ref (noise_0)
    print("[Ref] Precomputing intact Batch B references & Prose Batch A teacher logprobs...", flush=True)
    refs_b = {
        "code": build_intact_lm_reference(model, code_splits.batch_b.input_ids, micro_batch_size=8),
        "math": build_intact_lm_reference(model, math_splits.batch_b.input_ids, micro_batch_size=8),
        "prose": build_intact_lm_reference(model, prose_splits.batch_b.input_ids, micro_batch_size=8),
    }
    prose_val_ref = build_intact_lm_reference(
        model, prose_splits.noise_batches[0].input_ids, micro_batch_size=8
    )
    prose_batch_a_ids = prose_splits.batch_a.input_ids
    prose_teacher_lp_cpu, prose_teacher_p_cpu = precompute_prose_teacher_logprobs(
        model, prose_batch_a_ids, micro_batch_size=4
    )
    print(
        f"[Ref] Intact Batch B PPL: Code={refs_b['code'].ref_ppl:.2f} | "
        f"Math={refs_b['math'].ref_ppl:.2f} | Prose={refs_b['prose'].ref_ppl:.2f} | "
        f"Prose Val(noise0)={prose_val_ref.ref_ppl:.2f}",
        flush=True,
    )

    domains = [d.strip().lower() for d in args.domains.split(",") if d.strip()]
    run_g0a = args.stage in ("all", "gate0a")
    run_ra = args.stage in ("all", "router_adapter")

    num_sft_needed = max(2560, args.num_steps * args.micro_batch * args.grad_accum)
    all_domain_results: dict[str, Any] = {}

    for domain in domains:
        if domain not in ("code", "math"):
            raise ValueError(f"Unsupported domain {domain!r}")

        dom_dir = out_dir / domain
        arms_dir = dom_dir / "arms"
        ckpt_dir = dom_dir / "checkpoints"
        arms_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if domain == "code":
            domain_data = build_code_domain_data(
                tokenizer,
                code_splits.batch_b.input_ids,
                num_sft_examples=num_sft_needed,
                cal_chunks=128,
                max_seq_len=384,
            )
        else:
            domain_data = build_math_domain_data(
                tokenizer,
                math_splits.batch_b.input_ids,
                num_sft_examples=num_sft_needed,
                test_count=300,
                cal_chunks=128,
                max_seq_len=384,
            )
        print(f"\n==================== [DOMAIN: {domain.upper()}] ====================", flush=True)
        print(f"[Data | {domain}] Hygiene: {json.dumps(domain_data['hygiene'])}", flush=True)

        # Collect intact Batch A routing stats (identical to Track 3B!)
        restore_base_router_weights_()
        tmp_masker = OLMoEExpertMasker(model, masking_mode="post_softmax")
        routing_stats = tmp_masker.collect_routing_stats([domain_data["batch_a"]], micro_batch_size=8)
        tmp_masker.remove_hooks()

        hot_16, cold_16 = rank_layer_hot_and_cold(routing_stats.selection_rates, 16)
        muted16_mask = build_uniform_muted_mask(cold_16, num_layers, num_experts)

        # Load Track 3B reference arms (intact_bf16, muted16_zero_train, lora_matched)
        t3b_refs = load_track3b_reference_arms(domain)

        # Calibrate Gate 0A gate-sum ratios on Batch A
        cal_path = dom_dir / "gate0a_calibration.json"
        if args.resume and cal_path.exists():
            gate0a_cal = json.loads(cal_path.read_text(encoding="utf-8"))
        else:
            gate0a_cal = calibrate_muted16_gate_sum_ratios(
                model, domain_data["batch_a"], muted16_mask, micro_batch_size=8
            )
            cal_path.write_text(json.dumps(gate0a_cal, indent=2), encoding="utf-8")
        print(
            f"[Gate 0A Cal | {domain}] mean e2e gate-sum ratio={gate0a_cal['e2e_scale_ratio_mean']:.5f} "
            f"(min={gate0a_cal['e2e_scale_ratio_min']:.5f}) | "
            f"mean tokens affected={gate0a_cal['pct_tokens_affected_mean']:.2f}%",
            flush=True,
        )

        arm_records: dict[str, dict[str, Any]] = {}

        # ---- Stage: Gate 0A (3 zero-training arms) ----
        gate0a_arms = ("muted16_raw", "muted16_sum_renorm", "intact_global_scale")
        if run_g0a:
            g0a_masker = Gate0AMasker(model)
            try:
                for arm_id in gate0a_arms:
                    arm_path = arms_dir / f"{arm_id}.json"
                    if args.resume and arm_path.exists():
                        saved = json.loads(arm_path.read_text(encoding="utf-8"))
                        print(
                            f"[Resume | {domain} | {arm_id}] primary={saved['primary_score_pct']:.2f}%",
                            flush=True,
                        )
                        arm_records[arm_id] = saved
                        continue

                    t_arm = time.perf_counter()
                    restore_base_router_weights_()
                    if arm_id == "muted16_raw":
                        g0a_masker.set_muted_raw(muted16_mask)
                    elif arm_id == "muted16_sum_renorm":
                        g0a_masker.set_muted_sum_renorm(muted16_mask)
                    else:
                        g0a_masker.set_intact_global_scale(gate0a_cal["e2e_scale_ratio_by_layer"])

                    print(f"\n--- [{domain.upper()} | Gate 0A | {arm_id}] ---", flush=True)
                    batch_b, bench, gen_len = _eval_domain_with_active_hooks(
                        domain,
                        model,
                        tokenizer,
                        domain_data,
                        refs_b,
                        device=device,
                        eval_batch_size=args.eval_batch_size,
                    )
                    print(
                        f"  [Batch B] Code={batch_b['code']['ppl']:.2f} ({batch_b['code']['ppl_ratio_vs_bf16']:.3f}x) | "
                        f"Math={batch_b['math']['ppl']:.2f} ({batch_b['math']['ppl_ratio_vs_bf16']:.3f}x) | "
                        f"Prose={batch_b['prose']['ppl']:.2f} ({batch_b['prose']['ppl_ratio_vs_bf16']:.3f}x)",
                        flush=True,
                    )
                    print(
                        f"  [Eval] primary={bench['primary_score_pct']:.2f}% | gen_len={gen_len}"
                        + (
                            f" (HE={bench['humaneval']['pass_at_1_pct']:.2f}%, "
                            f"MBPP={bench['mbpp']['pass_at_1_pct']:.2f}%)"
                            if domain == "code"
                            else ""
                        ),
                        flush=True,
                    )

                    rec = {
                        "domain": domain,
                        "stage": "gate0a",
                        "arm_id": arm_id,
                        "gpu_uuid": gpu_uuid,
                        "batch_b": batch_b,
                        "gen_tokens": gen_len,
                        "primary_score_pct": bench["primary_score_pct"],
                        "primary_outcomes": bench["primary_outcomes"],
                        "benchmark": {
                            k: v
                            for k, v in bench.items()
                            if k not in ("primary_score_pct", "primary_outcomes", "raw_problems")
                        },
                        "raw_problems": bench["raw_problems"],
                        "extra": {
                            "layer_scales": gate0a_cal["e2e_scale_ratio_by_layer"]
                            if arm_id == "intact_global_scale"
                            else None,
                        },
                        "elapsed_sec": round(time.perf_counter() - t_arm, 2),
                    }
                    arm_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    arm_records[arm_id] = rec
                    torch.cuda.empty_cache()
            finally:
                g0a_masker.remove_hooks()
        else:
            for arm_id in gate0a_arms:
                arm_path = arms_dir / f"{arm_id}.json"
                if arm_path.exists():
                    arm_records[arm_id] = json.loads(arm_path.read_text(encoding="utf-8"))

        # ---- Stage: 4 KB & 2M Router-Only Domain Adapters ----
        ra_arms = ("router_bias_4kb", "router_gate_2m")
        if run_ra:
            for arm_id in ra_arms:
                arm_path = arms_dir / f"{arm_id}.json"
                if args.resume and arm_path.exists():
                    saved = json.loads(arm_path.read_text(encoding="utf-8"))
                    print(
                        f"[Resume | {domain} | {arm_id}] primary={saved['primary_score_pct']:.2f}%",
                        flush=True,
                    )
                    arm_records[arm_id] = saved
                    continue

                t_arm = time.perf_counter()
                print(f"\n--- [{domain.upper()} | Router Adapter | {arm_id}] ---", flush=True)

                lr_arm = args.lr_bias if arm_id == "router_bias_4kb" else args.lr_gate
                kl_arm = args.kl_coef_bias if arm_id == "router_bias_4kb" else args.kl_coef_gate

                train_meta: dict[str, Any] = {}
                prose_val_metrics: dict[str, float] = {}
                adapter_diag: dict[str, Any] = {}
                routing_after: dict[str, Any] = {}

                # Leak-free Prose PPL <= 1.05x guard (checked on noise_batches[0], up to 2 attempts)
                for attempt in range(2):
                    restore_base_router_weights_()
                    cur_kl = kl_arm * (2.5**attempt)
                    train_meta = train_router_only_adapter(
                        model,
                        domain_data["sft_examples"],
                        prose_batch_a_ids,
                        prose_teacher_lp_cpu,
                        prose_teacher_p_cpu,
                        adapter_kind=arm_id,
                        pad_token_id=pad_id,
                        num_steps=args.num_steps,
                        micro_batch=args.micro_batch,
                        grad_accum=args.grad_accum,
                        prose_kl_batch=args.prose_kl_batch,
                        lr=lr_arm,
                        kl_coef=cur_kl,
                        weight_decay=0.01,
                        max_grad_norm=1.0,
                        log_every=max(1, args.num_steps // 8),
                    )
                    train_meta["prose_guard_attempt"] = attempt + 1

                    # For router_gate_2m, merge into base_gate.weight before evaluation
                    if arm_id == "router_gate_2m":
                        deltas = merge_and_unwrap_router_gate_delta_(model)
                    else:
                        deltas = torch.empty(0)

                    prose_val_metrics = evaluate_lm_against_reference(model, prose_val_ref)
                    print(
                        f"  [Prose Val Guard | attempt {attempt + 1}] "
                        f"noise0 PPL={prose_val_metrics['ppl']:.2f} "
                        f"({prose_val_metrics['ppl_ratio_vs_bf16']:.4f}x, kl_coef={cur_kl:.3f})",
                        flush=True,
                    )
                    if prose_val_metrics["ppl_ratio_vs_bf16"] <= 1.045 or attempt == 1:
                        if arm_id == "router_bias_4kb":
                            biases = torch.stack(
                                [
                                    layer.mlp.gate.expert_bias.detach().cpu().clone()
                                    for layer in model.model.layers
                                ],
                                dim=0,
                            )
                            adapter_diag = compute_router_bias_diagnostics(
                                biases, routing_stats.selection_rates
                            )
                            save_file(
                                {"expert_bias": biases.contiguous()},
                                str(ckpt_dir / "router_bias_4kb.safetensors"),
                            )
                        else:
                            gw_trained = torch.stack(
                                [
                                    layer.mlp.gate.weight.detach().cpu().clone()
                                    for layer in model.model.layers
                                ],
                                dim=0,
                            )
                            base_gw_stack = torch.stack(base_gate_weights_cpu, dim=0).float()
                            rel_l2 = float(
                                torch.linalg.vector_norm(gw_trained.float() - base_gw_stack).item()
                                / max(float(torch.linalg.vector_norm(base_gw_stack).item()), 1e-12)
                            )
                            adapter_diag = {
                                "delta_l2_norm": round(
                                    float(torch.linalg.vector_norm(deltas.float()).item()), 5
                                ),
                                "gate_weight_rel_l2_vs_base": round(rel_l2, 6),
                                "delta_max_abs": round(float(deltas.abs().max().item()), 6),
                            }
                            save_file(
                                {"gate_weight": gw_trained.contiguous()},
                                str(ckpt_dir / "router_gate_2m.safetensors"),
                            )
                        break
                    else:
                        # Retry with stronger Prose KL regularization
                        if arm_id == "router_bias_4kb":
                            unwrap_router_bias_adapter_(model)
                        restore_base_router_weights_()

                try:
                    routing_after = {
                        "hot16_after": measure_batch_ce_and_routing_share(
                            model, domain_data["batch_a"], hot_16
                        ),
                        "cold16_after": measure_batch_ce_and_routing_share(
                            model, domain_data["batch_a"], cold_16
                        ),
                    }
                    batch_b, bench, gen_len = _eval_domain_with_active_hooks(
                        domain,
                        model,
                        tokenizer,
                        domain_data,
                        refs_b,
                        device=device,
                        eval_batch_size=args.eval_batch_size,
                    )
                finally:
                    if arm_id == "router_bias_4kb":
                        unwrap_router_bias_adapter_(model)
                    restore_base_router_weights_()

                print(
                    f"  [Batch B] Code={batch_b['code']['ppl']:.2f} ({batch_b['code']['ppl_ratio_vs_bf16']:.3f}x) | "
                    f"Math={batch_b['math']['ppl']:.2f} ({batch_b['math']['ppl_ratio_vs_bf16']:.3f}x) | "
                    f"Prose={batch_b['prose']['ppl']:.2f} ({batch_b['prose']['ppl_ratio_vs_bf16']:.3f}x)",
                    flush=True,
                )
                print(
                    f"  [Eval] primary={bench['primary_score_pct']:.2f}% | gen_len={gen_len}"
                    + (
                        f" (HE={bench['humaneval']['pass_at_1_pct']:.2f}%, "
                        f"MBPP={bench['mbpp']['pass_at_1_pct']:.2f}%)"
                        if domain == "code"
                        else ""
                    ),
                    flush=True,
                )

                rec = {
                    "domain": domain,
                    "stage": "router_adapter",
                    "arm_id": arm_id,
                    "gpu_uuid": gpu_uuid,
                    "training": train_meta,
                    "prose_val_noise0": prose_val_metrics,
                    "adapter_diagnostics": adapter_diag,
                    "routing_telemetry": routing_after,
                    "batch_b": batch_b,
                    "gen_tokens": gen_len,
                    "primary_score_pct": bench["primary_score_pct"],
                    "primary_outcomes": bench["primary_outcomes"],
                    "benchmark": {
                        k: v
                        for k, v in bench.items()
                        if k not in ("primary_score_pct", "primary_outcomes", "raw_problems")
                    },
                    "raw_problems": bench["raw_problems"],
                    "elapsed_sec": round(time.perf_counter() - t_arm, 2),
                }
                arm_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                arm_records[arm_id] = rec
                torch.cuda.empty_cache()
        else:
            for arm_id in ra_arms:
                arm_path = arms_dir / f"{arm_id}.json"
                if arm_path.exists():
                    arm_records[arm_id] = json.loads(arm_path.read_text(encoding="utf-8"))

        # Assemble paired McNemar tests vs Track 3B references + live muted16_raw
        combined_refs = dict(t3b_refs)
        if "muted16_raw" in arm_records:
            mraw = arm_records["muted16_raw"]
            m_entry: dict[str, Any] = {
                "primary_score_pct": mraw["primary_score_pct"],
                "primary_outcomes": [bool(x) for x in mraw["primary_outcomes"]],
                "gen_tokens": mraw["gen_tokens"],
                "batch_b": mraw["batch_b"],
            }
            if domain == "code":
                m_entry["humaneval_outcomes"] = [
                    bool(x) for x in mraw["benchmark"]["humaneval"]["outcomes"]
                ]
                m_entry["mbpp_outcomes"] = [bool(x) for x in mraw["benchmark"]["mbpp"]["outcomes"]]
            combined_refs["muted16_raw"] = m_entry

        compact_arms: dict[str, Any] = {}
        for arm_id, rec in arm_records.items():
            c_rec = _compact_arm_record(rec)
            c_rec["mcnemar"] = compute_paired_mcnemar_vs_refs(domain, rec, combined_refs)
            compact_arms[arm_id] = c_rec

        t3b_compact_refs = {
            k: {
                sk: sv
                for sk, sv in v.items()
                if not sk.endswith("_outcomes")
            }
            for k, v in t3b_refs.items()
        }

        dom_summary = {
            "domain": domain,
            "hygiene": domain_data["hygiene"],
            "gate0a_calibration": gate0a_cal,
            "track3b_references": t3b_compact_refs,
            "arms": compact_arms,
        }
        (dom_dir / "domain_summary.json").write_text(
            json.dumps(dom_summary, indent=2), encoding="utf-8"
        )
        all_domain_results[domain] = dom_summary

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return all_domain_results


def aggregate_summary(out_dir: Path) -> dict[str, Any]:
    """Combine Gate 0B + Code + Math domain summaries into summary.json."""
    g0b_path = out_dir / "gate0b_clone_divergence.json"
    gate0b = json.loads(g0b_path.read_text(encoding="utf-8")) if g0b_path.exists() else {}

    domains_payload: dict[str, Any] = {}
    for domain in ("code", "math"):
        ds_path = out_dir / domain / "domain_summary.json"
        if ds_path.exists():
            domains_payload[domain] = json.loads(ds_path.read_text(encoding="utf-8"))

    summary = {
        "experiment": "track3b_gate0_and_router_only_adapter",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "gate0b_clone_divergence": gate0b,
        "domains": domains_payload,
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Aggregate] Wrote {out_path}", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track 3B Gate 0 Diagnostics (0B, 0A) + 4 KB Router-Only Domain Adapter."
    )
    p.add_argument(
        "--stage",
        choices=("all", "gate0b", "gate0a", "router_adapter", "aggregate"),
        default="all",
    )
    p.add_argument("--domains", type=str, default="math,code")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--min-free-gb", type=float, default=19.0)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=160)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--prose-kl-batch", type=int, default=2)
    p.add_argument("--lr-bias", type=float, default=5e-2)
    p.add_argument("--lr-gate", type=float, default=2e-4)
    p.add_argument("--kl-coef-bias", type=float, default=0.5)
    p.add_argument("--kl-coef-gate", type=float, default=1.0)
    p.add_argument("--cpu-threads", type=int, default=16)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "aggregate":
        aggregate_summary(args.out_dir)
        return
    if args.stage in ("all", "gate0b"):
        run_gate0b_stage(args.out_dir)
    if args.stage in ("all", "gate0a", "router_adapter"):
        run_gpu_experiments(args)
    aggregate_summary(args.out_dir)


if __name__ == "__main__":
    main()
