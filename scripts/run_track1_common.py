"""Shared utilities for Track 1 (Early Circuit Lock-In, Layer-0 Physics, Critical Period).

Strictly isolated under scripts/run_track1_*.py (never modifies head_census/).
Provides:
  - Weight-tying-aware Layer-0 / embedding / block / lm_head / ln_f swap & restore primitives
  - Embedding drift diagnostics stratified by token frequency & task token pools
  - Fast shuffled token stream (never unshuffled)
  - Exact 2-domain token-budget parity scheduler for Part 1C (Arms 1, 2, 3)
  - Full checkpoint save/load with weights + optimizer state + RNG state + cumulative LR budget
  - Single-bar essential-head mapping, top-20 all-pairs synergy, slot overlap & permutation nulls
"""

from __future__ import annotations

import copy
import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from head_census.analytics.pairwise import compute_all_pairs_top_k
from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore
from head_census.models.swap import (
    restore_all_attention_,
    restore_head_subset_,
    restore_layer_attention_,
    restore_single_head_,
    swap_all_attention_,
    swap_head_subset_,
    swap_layer_attention_,
    swap_single_head_,
)
from head_census.models.tiny_gpt import (
    MuonWithAuxAdamW,
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.prose import ProseBatch
from head_census.verifier.guild_verifier import raw_unit_for_task


# ---------------------------------------------------------------------------
# Weight-Tying-Aware Component Swapping (Part 1B & Part 1A)
# ---------------------------------------------------------------------------


def is_weight_tied(model: TinyGPT) -> bool:
    """Return True iff ``lm_head.weight`` and ``wte.weight`` share the same underlying tensor."""
    return (
        model.lm_head.weight is model.wte.weight
        or model.lm_head.weight.data_ptr() == model.wte.weight.data_ptr()
    )


def swap_components_(
    target_model: TinyGPT,
    source_model: TinyGPT,
    components: Sequence[str],
) -> dict[str, Any]:
    """Swap a named set of components from ``source_model`` into ``target_model`` in place.

    Handles weight tying between ``wte.weight`` and ``lm_head.weight`` explicitly:
      - ``"wte_tied"``: copies ``source.wte.weight`` into ``target.wte.weight`` while preserving
        tying (so both input embeddings and ``lm_head`` change together when tied).
      - ``"wte_input_only"``: temporarily unties ``target.lm_head.weight`` (cloning parent's
        ``lm_head.weight``), then swaps ONLY ``target.wte.weight`` from source.
      - ``"lm_head_only"``: temporarily unties ``target.lm_head.weight`` and swaps ONLY
        ``target.lm_head.weight`` from source, keeping parent's input ``wte.weight``.
      - ``"ln_f"``: swaps final LayerNorm ``ln_f``.
      - ``"layer_<k>_attn"`` (or ``"l<k>_attn"``): swaps ``blocks[k].attn``.
      - ``"layer_<k>_ln1"`` (or ``"l<k>_ln1"``): swaps ``blocks[k].ln1``.
      - ``"layer_<k>_mlp"`` (or ``"l<k>_mlp"``): swaps ``blocks[k].ln2`` and ``blocks[k].mlp``.
      - ``"layer_<k>_full_block"`` (or ``"l<k>_full_block"``): swaps full ``blocks[k]``
        (``ln1 + attn + ln2 + mlp``).

    Returns a backup dictionary that ``restore_components_`` uses to restore ``target_model``
    bit-for-bit (including original weight tying).
    """
    comp_set = set(components)
    if sum(c in comp_set for c in ("wte_tied", "wte_input_only", "lm_head_only")) > 1:
        raise ValueError(
            f"Mutually exclusive embedding/lm_head components requested: {sorted(comp_set)}"
        )

    was_tied = is_weight_tied(target_model)
    device = target_model.wte.weight.device
    dtype = target_model.wte.weight.dtype

    backup: dict[str, Any] = {
        "was_tied": was_tied,
        "wte_weight": None,
        "lm_head_weight": None,
        "modules": [],  # list of (module_ref, state_dict_backup)
    }

    with torch.no_grad():
        for raw_name in components:
            name = raw_name.strip().lower()
            if name == "wte_tied":
                backup["wte_weight"] = target_model.wte.weight.detach().clone()
                if not was_tied:
                    backup["lm_head_weight"] = target_model.lm_head.weight.detach().clone()
                src_w = source_model.wte.weight.to(device=device, dtype=dtype)
                target_model.wte.weight.copy_(src_w)
                if not was_tied:
                    target_model.lm_head.weight.copy_(
                        source_model.lm_head.weight.to(device=device, dtype=dtype)
                    )
            elif name == "wte_input_only":
                backup["wte_weight"] = target_model.wte.weight.detach().clone()
                parent_lm = target_model.lm_head.weight.detach().clone()
                backup["lm_head_weight"] = parent_lm
                if was_tied:
                    # Detach lm_head onto its own Parameter holding parent's weights
                    target_model.lm_head.weight = nn.Parameter(
                        parent_lm.clone(), requires_grad=target_model.wte.weight.requires_grad
                    )
                target_model.wte.weight.copy_(
                    source_model.wte.weight.to(device=device, dtype=dtype)
                )
            elif name == "lm_head_only":
                backup["wte_weight"] = target_model.wte.weight.detach().clone()
                parent_lm = target_model.lm_head.weight.detach().clone()
                backup["lm_head_weight"] = parent_lm
                if was_tied:
                    target_model.lm_head.weight = nn.Parameter(
                        parent_lm.clone(), requires_grad=target_model.wte.weight.requires_grad
                    )
                target_model.lm_head.weight.copy_(
                    source_model.lm_head.weight.to(device=device, dtype=dtype)
                )
            elif name == "ln_f":
                backup["modules"].append(
                    (
                        target_model.ln_f,
                        {k: v.detach().clone() for k, v in target_model.ln_f.state_dict().items()},
                    )
                )
                target_model.ln_f.load_state_dict(
                    {
                        k: v.to(device=device, dtype=dtype)
                        for k, v in source_model.ln_f.state_dict().items()
                    }
                )
            else:
                # Parse layer_<k>_<subpart> or l<k>_<subpart>
                norm = name[6:] if name.startswith("layer_") else (name[1:] if name.startswith("l") else "")
                parts = norm.split("_", 1)
                if len(parts) != 2 or not parts[0].isdigit():
                    raise ValueError(f"Unknown swap component {raw_name!r}")
                layer_idx = int(parts[0])
                subpart = parts[1]
                if not 0 <= layer_idx < target_model.config.n_layer:
                    raise IndexError(f"Layer index {layer_idx} out of range")
                dst_blk = target_model.blocks[layer_idx]
                src_blk = source_model.blocks[layer_idx]
                if subpart == "attn":
                    mods = [(dst_blk.attn, src_blk.attn)]
                elif subpart == "ln1":
                    mods = [(dst_blk.ln1, src_blk.ln1)]
                elif subpart == "mlp":
                    mods = [(dst_blk.ln2, src_blk.ln2), (dst_blk.mlp, src_blk.mlp)]
                elif subpart == "full_block":
                    mods = [(dst_blk, src_blk)]
                else:
                    raise ValueError(f"Unknown layer subpart {subpart!r} in {raw_name!r}")
                for dst_m, src_m in mods:
                    backup["modules"].append(
                        (dst_m, {k: v.detach().clone() for k, v in dst_m.state_dict().items()})
                    )
                    dst_m.load_state_dict(
                        {k: v.to(device=device, dtype=dtype) for k, v in src_m.state_dict().items()}
                    )

    return backup


def restore_components_(target_model: TinyGPT, backup: dict[str, Any]) -> None:
    """Restore ``target_model`` after ``swap_components_``, preserving original weight tying."""
    with torch.no_grad():
        for mod, sd in reversed(backup["modules"]):
            mod.load_state_dict(sd)

        if backup["wte_weight"] is not None:
            target_model.wte.weight.copy_(backup["wte_weight"])
            if backup["was_tied"]:
                target_model.lm_head.weight = target_model.wte.weight
            elif backup["lm_head_weight"] is not None:
                target_model.lm_head.weight.copy_(backup["lm_head_weight"])
        elif backup["lm_head_weight"] is not None:
            target_model.lm_head.weight.copy_(backup["lm_head_weight"])


def compute_embedding_drift_stats(
    parent_model: TinyGPT,
    twin_model: TinyGPT,
    *,
    token_counts: np.ndarray | None = None,
    induction_ids: torch.Tensor | None = None,
    prose_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Measure cosine similarity & relative L2 drift between parent and twin ``wte`` rows."""
    w_p = parent_model.wte.weight.detach().float().cpu()
    w_t = twin_model.wte.weight.detach().float().cpu()
    cos = F.cosine_similarity(w_p, w_t, dim=-1).numpy()
    l2_diff = (w_p - w_t).norm(dim=-1).numpy()
    l2_norm = w_p.norm(dim=-1).clamp_min(1e-8).numpy()
    rel_l2 = l2_diff / l2_norm

    def _summarize(idx: np.ndarray) -> dict[str, float]:
        if idx.size == 0:
            return {"count": 0}
        return {
            "count": int(idx.size),
            "mean_cosine": round(float(np.mean(cos[idx])), 5),
            "median_cosine": round(float(np.median(cos[idx])), 5),
            "p10_cosine": round(float(np.percentile(cos[idx], 10)), 5),
            "mean_rel_l2": round(float(np.mean(rel_l2[idx])), 5),
            "mean_l2": round(float(np.mean(l2_diff[idx])), 5),
        }

    out: dict[str, Any] = {
        "all_vocab": _summarize(np.arange(w_p.shape[0])),
        "induction_pool_1000_16000": _summarize(np.arange(1000, min(16000, w_p.shape[0]))),
    }
    if induction_ids is not None:
        uniq = np.unique(induction_ids.detach().cpu().numpy().reshape(-1))
        out["induction_batch_b_tokens"] = _summarize(uniq)
    if prose_ids is not None:
        uniq = np.unique(prose_ids.detach().cpu().numpy().reshape(-1))
        out["prose_batch_b_tokens"] = _summarize(uniq)
    if token_counts is not None:
        tc = np.asarray(token_counts)
        out["freq_zero_unseen"] = _summarize(np.where(tc == 0)[0])
        out["freq_rare_1_to_50"] = _summarize(np.where((tc >= 1) & (tc <= 50))[0])
        out["freq_mid_51_to_1000"] = _summarize(np.where((tc >= 51) & (tc <= 1000))[0])
        out["freq_common_gt_1000"] = _summarize(np.where(tc > 1000)[0])
    return out


# ---------------------------------------------------------------------------
# Shuffled Token Stream & Exact 2-Domain Budget Parity Scheduler
# ---------------------------------------------------------------------------


class FastShuffledTokenStream:
    """Fast deterministic shuffled token-sequence stream (never unshuffled!)."""

    def __init__(
        self,
        tokens: np.ndarray,
        seq_len: int,
        *,
        order_seed: int,
    ) -> None:
        self.seq_len = int(seq_len)
        self.stride = self.seq_len + 1
        self.n_seqs = (len(tokens) - 1) // self.stride
        if self.n_seqs < 1:
            raise ValueError("Token array too small for seq_len.")
        self.seqs = tokens[: self.n_seqs * self.stride].reshape(self.n_seqs, self.stride)
        rng = np.random.default_rng(int(order_seed))
        self.seq_order = rng.permutation(self.n_seqs).astype(np.int64)
        self.order_seed = int(order_seed)

    def fetch_sequences(self, start_idx: int, count: int) -> np.ndarray:
        """Return ``(count, seq_len + 1)`` int64 array starting at ``start_idx`` in shuffled order."""
        if count <= 0:
            return np.empty((0, self.stride), dtype=np.int64)
        pos = (int(start_idx) + np.arange(int(count), dtype=np.int64)) % self.n_seqs
        seq_ids = self.seq_order[pos]
        return np.asarray(self.seqs[seq_ids], dtype=np.int64)

    def get_batch_tensors(
        self, start_idx: int, count: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.fetch_sequences(start_idx, count)
        x = torch.from_numpy(chunk[:, :-1].copy()).to(device=device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, non_blocking=True)
        return x, y


def _bresenham_counts(total_items: int, num_steps: int) -> np.ndarray:
    """Distribute ``total_items`` across ``num_steps`` as evenly as possible (exact integer sum)."""
    if num_steps <= 0:
        if total_items != 0:
            raise ValueError(f"Cannot distribute {total_items} items over {num_steps} steps.")
        return np.zeros(0, dtype=np.int64)
    idx = np.arange(num_steps, dtype=np.int64)
    # floor((i+1)*T/N) - floor(i*T/N) sums telescoping to floor(N*T/N) - 0 == T exactly.
    counts = ((idx + 1) * total_items) // num_steps - (idx * total_items) // num_steps
    assert int(counts.sum()) == int(total_items)
    return counts


@dataclass(frozen=True)
class TwoDomainStepSchedule:
    """Exact per-step (prose_seqs, code_seqs) allocation with guaranteed total token parity.

    Arms:
      - ``"mixed_control"`` (Arm 1): 80% Prose / 20% Code uniformly over steps ``1..total_steps``.
      - ``"code_first"`` (Arm 2): 100% Code for steps ``1..crit_steps``, then
        ``84.21% Prose / 15.79% Code`` for steps ``crit_steps+1..total_steps``.
      - ``"code_excluded_first"`` (Arm 3): 100% Prose for steps ``1..crit_steps``, then
        ``78.95% Prose / 21.05% Code`` for steps ``crit_steps+1..total_steps``.

    Every arm sees the EXACT same total number of Prose sequences (and tokens) and Code sequences
    (and tokens) over ``total_steps``.
    """

    arm_name: str
    total_steps: int
    crit_steps: int
    batch_size: int
    seq_len: int
    prose_per_step: np.ndarray  # shape (total_steps,), int64
    code_per_step: np.ndarray  # shape (total_steps,), int64

    @property
    def total_prose_seqs(self) -> int:
        return int(self.prose_per_step.sum())

    @property
    def total_code_seqs(self) -> int:
        return int(self.code_per_step.sum())

    @property
    def total_prose_tokens(self) -> int:
        return self.total_prose_seqs * self.seq_len

    @property
    def total_code_tokens(self) -> int:
        return self.total_code_seqs * self.seq_len

    def summary(self) -> dict[str, Any]:
        c = self.crit_steps
        return {
            "arm_name": self.arm_name,
            "total_steps": self.total_steps,
            "crit_steps": self.crit_steps,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "total_prose_seqs": self.total_prose_seqs,
            "total_code_seqs": self.total_code_seqs,
            "total_prose_tokens": self.total_prose_tokens,
            "total_code_tokens": self.total_code_tokens,
            "crit_phase_prose_seqs": int(self.prose_per_step[:c].sum()),
            "crit_phase_code_seqs": int(self.code_per_step[:c].sum()),
            "post_phase_prose_seqs": int(self.prose_per_step[c:].sum()),
            "post_phase_code_seqs": int(self.code_per_step[c:].sum()),
            "crit_phase_code_frac": round(
                float(self.code_per_step[:c].sum()) / max(1, c * self.batch_size), 6
            ),
            "post_phase_code_frac": round(
                float(self.code_per_step[c:].sum())
                / max(1, (self.total_steps - c) * self.batch_size),
                6,
            ),
        }


def build_two_domain_schedule(
    arm_name: str,
    *,
    total_steps: int = 10000,
    crit_steps: int = 500,
    batch_size: int = 64,
    seq_len: int = 256,
    code_frac: float = 0.20,
) -> TwoDomainStepSchedule:
    """Build an exact per-step integer schedule for Arm 1, Arm 2, or Arm 3."""
    if not 0 < crit_steps < total_steps:
        raise ValueError(f"crit_steps ({crit_steps}) must be in (0, {total_steps})")
    total_seqs = total_steps * batch_size
    target_code = int(round(total_seqs * code_frac))
    target_prose = total_seqs - target_code
    crit_seqs = crit_steps * batch_size
    post_steps = total_steps - crit_steps

    if arm_name == "mixed_control":
        code_counts = _bresenham_counts(target_code, total_steps)
        prose_counts = batch_size - code_counts
    elif arm_name == "code_first":
        if target_code < crit_seqs:
            raise ValueError(
                f"Target total code seqs ({target_code}) < crit_phase seqs ({crit_seqs})."
            )
        code_crit = np.full(crit_steps, batch_size, dtype=np.int64)
        code_post = _bresenham_counts(target_code - crit_seqs, post_steps)
        code_counts = np.concatenate([code_crit, code_post])
        prose_counts = batch_size - code_counts
    elif arm_name == "code_excluded_first":
        if target_prose < crit_seqs:
            raise ValueError(
                f"Target total prose seqs ({target_prose}) < crit_phase seqs ({crit_seqs})."
            )
        code_crit = np.zeros(crit_steps, dtype=np.int64)
        code_post = _bresenham_counts(target_code, post_steps)
        code_counts = np.concatenate([code_crit, code_post])
        prose_counts = batch_size - code_counts
    else:
        raise ValueError(
            f"Unknown arm_name {arm_name!r}; expected 'mixed_control', 'code_first', or 'code_excluded_first'"
        )

    if np.any(code_counts < 0) or np.any(code_counts > batch_size):
        raise RuntimeError(f"Invalid per-step code count bounds in arm {arm_name!r}")
    if int(code_counts.sum()) != target_code or int(prose_counts.sum()) != target_prose:
        raise RuntimeError(f"Budget parity violation in arm {arm_name!r}")

    return TwoDomainStepSchedule(
        arm_name=arm_name,
        total_steps=total_steps,
        crit_steps=crit_steps,
        batch_size=batch_size,
        seq_len=seq_len,
        prose_per_step=prose_counts,
        code_per_step=code_counts,
    )


# ---------------------------------------------------------------------------
# LR Schedule, Cumulative LR Budget & Full Checkpoint Save/Restore
# ---------------------------------------------------------------------------


def cosine_warmup_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if step <= 0:
        return 0.0
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, float(step - warmup_steps) / float(total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_ratio + (1.0 - min_ratio) * cosine)


def compute_lr_budget_stats(
    fork_step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_ratio: float = 0.10,
) -> dict[str, float]:
    """Compute exact cumulative LR consumed pre-fork and post-fork."""
    lrs = [
        base_lr * cosine_warmup_scale(s, total_steps, warmup_steps, min_ratio)
        for s in range(1, total_steps + 1)
    ]
    total_budget = float(sum(lrs))
    pre = float(sum(lrs[:fork_step]))
    post = float(sum(lrs[fork_step:]))
    return {
        "total_lr_budget": round(total_budget, 8),
        "pre_fork_lr_consumed": round(pre, 8),
        "post_fork_lr_consumed": round(post, 8),
        "pre_fork_lr_frac": round(pre / max(total_budget, 1e-12), 6),
        "post_fork_lr_frac": round(post / max(total_budget, 1e-12), 6),
    }


def build_adamw_optimizer(
    model: TinyGPT,
    *,
    lr: float = 1e-3,
    wd: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    fused: bool | None = None,
) -> torch.optim.AdamW:
    """Build standard decoupled AdamW (WD on ndim>=2, 0 WD on 1D norms/biases)."""
    decay_p: list[nn.Parameter] = []
    nodecay_p: list[nn.Parameter] = []
    seen: set[int] = set()
    for _n, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    use_fused = (
        next(model.parameters()).is_cuda if fused is None else bool(fused)
    )
    return torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": wd},
            {"params": nodecay_p, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
        eps=eps,
        fused=use_fused,
    )


def build_muon_optimizer(
    model: TinyGPT,
    *,
    muon_lr: float = 2e-2,
    muon_aux_lr: float = 1e-3,
    muon_wd: float = 0.01,
) -> MuonWithAuxAdamW:
    muon_p, adamw_p = model.get_muon_and_adamw_param_groups()
    return MuonWithAuxAdamW(
        muon_params=muon_p,
        adamw_params=adamw_p,
        lr=muon_lr,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        weight_decay=muon_wd,
        adamw_lr=muon_aux_lr,
        adamw_betas=(0.9, 0.95),
        adamw_weight_decay=muon_wd,
        adamw_eps=1e-8,
    )


def _move_state_dict_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _move_state_dict_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_state_dict_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_state_dict_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(0).clone()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["torch_cuda"].cpu(), 0)


def save_full_checkpoint(
    path: Path,
    *,
    model: TinyGPT,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    total_steps: int,
    tokens_seen: int,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save full training checkpoint (model weights + optimizer state + RNG state)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": int(step),
        "total_steps": int(total_steps),
        "tokens_seen": int(tokens_seen),
        "config": model.config.to_dict(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": (
            _move_state_dict_to_cpu(optimizer.state_dict()) if optimizer is not None else None
        ),
        "rng_state": capture_rng_state(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_full_checkpoint(
    path: Path,
    *,
    model: TinyGPT,
    optimizer: torch.optim.Optimizer | None = None,
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Load model weights (and optionally optimizer state & RNG state) from a full checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    if optimizer is not None:
        opt_sd = ckpt.get("optimizer_state_dict")
        if opt_sd is None:
            raise ValueError(f"Checkpoint {path} does not contain optimizer_state_dict.")
        optimizer.load_state_dict(opt_sd)
    if restore_rng and ckpt.get("rng_state") is not None:
        restore_rng_state(ckpt["rng_state"])
    return ckpt


# ---------------------------------------------------------------------------
# Single-Bar Mapping, Slot Overlap, Permutation Nulls & Code Evaluator
# ---------------------------------------------------------------------------


def spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def all_solo_scan_single_bar(
    ev: MaskEvaluator,
    cal: CalibrationStats,
    intact: MaskScore,
    *,
    single_bar_drop: float = 0.08,
) -> tuple[list[MaskScore], dict[str, Any]]:
    """Run all N single-head knockouts under the Stage A single-bar rule."""
    n = ev.num_units
    topo = ev.topology
    raw_unit = raw_unit_for_task(ev.task_name)
    masks = []
    for u in range(n):
        m = ev.all_on_mask()
        m[u] = 0
        masks.append(m)
    scores = ev.evaluate_batch(np.stack(masks, axis=0))

    norm_noise = cal.normalized_noise_sd if np.isfinite(cal.normalized_noise_sd) else 0.0
    eff_bar = max(single_bar_drop, 3.0 * norm_noise)

    rows: list[dict[str, Any]] = []
    essential: list[dict[str, Any]] = []
    for u, ms in enumerate(scores):
        ret = cal.normalize(ms.score)
        drop_ret = 1.0 - ret
        raw_drop = float(intact.score - ms.score)
        is_ess = bool(drop_ret >= eff_bar and raw_drop >= 3.0 * cal.noise_sd)
        row = {
            "unit": u,
            "label": topo.label(u),
            "layer": int(topo.to_layer_unit(u)[0]),
            "head": int(topo.to_layer_unit(u)[1]),
            "retention_b": round(ret, 5),
            "drop_retention_b": round(drop_ret, 5),
            "raw_drop_b": round(raw_drop, 5),
            "raw_unit": raw_unit,
            "logit_margin_drop_b": (
                round(float(intact.metrics["logit_margin"] - ms.metrics["logit_margin"]), 5)
                if "logit_margin" in intact.metrics and "logit_margin" in ms.metrics
                else None
            ),
            "accuracy_b": (
                round(float(ms.metrics["accuracy"]), 5) if "accuracy" in ms.metrics else None
            ),
            "top1_agreement_b": (
                round(float(ms.metrics["top1_agreement"]), 5)
                if "top1_agreement" in ms.metrics
                else None
            ),
            "ppl_b": round(float(ms.metrics["ppl"]), 4) if "ppl" in ms.metrics else None,
            "is_essential_single_bar": is_ess,
        }
        rows.append(row)
        if is_ess:
            essential.append(row)

    rows_sorted = sorted(rows, key=lambda r: (-r["raw_drop_b"], r["unit"]))
    essential.sort(key=lambda r: (-r["raw_drop_b"], r["unit"]))

    layer_hist = [0] * topo.num_layers
    for r in essential:
        layer_hist[r["layer"]] += 1
    mean_ess_layer = (
        float(np.mean([r["layer"] for r in essential])) if essential else float("nan")
    )
    top5_mean_layer = float(np.mean([r["layer"] for r in rows_sorted[:5]]))

    summary = {
        "raw_unit": raw_unit,
        "intact_score_b": float(intact.score),
        "intact_metrics_b": dict(intact.metrics),
        "floor_score_b": float(cal.floor_score),
        "dynamic_range_b": float(cal.dynamic_range),
        "noise_sd": float(cal.noise_sd),
        "single_bar_drop_threshold": round(eff_bar, 5),
        "essential_count": len(essential),
        "essential_labels": [r["label"] for r in essential],
        "essential_units": [r["unit"] for r in essential],
        "essential_layer_hist": layer_hist,
        "essential_mean_layer": None if math.isnan(mean_ess_layer) else round(mean_ess_layer, 3),
        "top5_mean_layer": round(top5_mean_layer, 3),
        "essential_details": essential,
        "top20_by_raw_drop": rows_sorted[:20],
        "all_heads": rows,
    }
    return scores, summary


def measure_noise_sd(
    ev_factory,
    noise_batches: Sequence[Any],
) -> float:
    """Measure intact-model score SD across ``noise_batches`` (matches Phase 2 Step 0 gate)."""
    vals: list[float] = []
    for nb in noise_batches:
        ev = ev_factory(nb)
        vals.append(float(ev.evaluate(ev.all_on_mask()).score))
        del ev
    if len(vals) < 2:
        return 0.0
    return float(np.std(vals, ddof=1))


def compute_slot_overlap_with_nulls(
    map_a: dict[str, Any],
    map_b: dict[str, Any],
    *,
    n_layers: int = 8,
    n_heads: int = 8,
    n_perms: int = 10000,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Compare two models' single-bar head maps with unconstrained & layer-preserving permutation nulls."""
    n_units = n_layers * n_heads
    set_a = set(int(u) for u in map_a["essential_units"])
    set_b = set(int(u) for u in map_b["essential_units"])
    inter = sorted(set_a & set_b)
    union = sorted(set_a | set_b)
    jacc = float(len(inter) / len(union)) if union else 1.0
    recall_a = float(len(inter) / len(set_a)) if set_a else 1.0

    top5_a = {r["unit"] for r in map_a["top20_by_raw_drop"][:5]}
    top5_b = {r["unit"] for r in map_b["top20_by_raw_drop"][:5]}
    top10_a = {r["unit"] for r in map_a["top20_by_raw_drop"][:10]}
    top10_b = {r["unit"] for r in map_b["top20_by_raw_drop"][:10]}

    drops_a = np.asarray([r["raw_drop_b"] for r in map_a["all_heads"]], dtype=np.float64)
    drops_b = np.asarray([r["raw_drop_b"] for r in map_b["all_heads"]], dtype=np.float64)
    pearson = (
        float(np.corrcoef(drops_a, drops_b)[0, 1])
        if np.std(drops_a) > 1e-12 and np.std(drops_b) > 1e-12
        else 0.0
    )
    spearman = spearman_rank_corr(drops_a, drops_b)

    rank1_a = map_a["top20_by_raw_drop"][0]["label"]
    rank1_b = map_b["top20_by_raw_drop"][0]["label"]

    # Monte Carlo permutation nulls (unconstrained across 64 heads & layer-preserving)
    rng = np.random.default_rng(seed)
    na, nb = len(set_a), len(set_b)
    a_arr = np.zeros(n_units, dtype=np.int8)
    for u in set_a:
        a_arr[u] = 1

    # Unconstrained Jaccard null
    if na == 0 and nb == 0:
        null_unconst_jacc_mean = 1.0
        null_unconst_p = 1.0
    else:
        jacc_draws = np.empty(n_perms, dtype=np.float64)
        for i in range(n_perms):
            if nb == 0:
                jacc_draws[i] = 0.0
            else:
                draw = rng.choice(n_units, size=nb, replace=False)
                ov = int(a_arr[draw].sum())
                jacc_draws[i] = ov / float(na + nb - ov)
        null_unconst_jacc_mean = float(np.mean(jacc_draws))
        null_unconst_p = float((np.sum(jacc_draws >= jacc - 1e-12) + 1) / (n_perms + 1))

    # Layer-preserving Jaccard null (permutes head indices within each layer independently)
    b_per_layer = [0] * n_layers
    for u in set_b:
        b_per_layer[u // n_heads] += 1
    if na == 0 and nb == 0:
        null_layer_jacc_mean = 1.0
        null_layer_p = 1.0
    else:
        layer_draws = np.empty(n_perms, dtype=np.float64)
        for i in range(n_perms):
            ov = 0
            for l_idx, cnt in enumerate(b_per_layer):
                if cnt == 0:
                    continue
                chosen = rng.choice(n_heads, size=cnt, replace=False)
                ov += int(a_arr[l_idx * n_heads + chosen].sum())
            layer_draws[i] = ov / float(na + nb - ov) if (na + nb - ov) > 0 else 1.0
        null_layer_jacc_mean = float(np.mean(layer_draws))
        null_layer_p = float((np.sum(layer_draws >= jacc - 1e-12) + 1) / (n_perms + 1))

    # Layer-preserving Spearman null (permutes solo drops within each layer)
    n_sp_perms = min(2000, n_perms)
    drops_b_2d = drops_b.reshape(n_layers, n_heads)
    sp_draws = np.empty(n_sp_perms, dtype=np.float64)
    for i in range(n_sp_perms):
        perm_b = np.empty_like(drops_b_2d)
        for l_idx in range(n_layers):
            perm_b[l_idx] = drops_b_2d[l_idx, rng.permutation(n_heads)]
        sp_draws[i] = spearman_rank_corr(drops_a, perm_b.reshape(-1))
    null_layer_sp_mean = float(np.mean(sp_draws))
    null_layer_sp_p = float((np.sum(sp_draws >= spearman - 1e-12) + 1) / (n_sp_perms + 1))

    return {
        "parent_essential": list(map_a["essential_labels"]),
        "twin_essential": list(map_b["essential_labels"]),
        "shared_essential": [
            f"L{u // n_heads}H{u % n_heads}" for u in inter
        ],
        "essential_jaccard": round(jacc, 4),
        "essential_parent_recall": round(recall_a, 4),
        "top5_overlap": len(top5_a & top5_b),
        "top5_jaccard": round(len(top5_a & top5_b) / max(1, len(top5_a | top5_b)), 4),
        "top10_overlap": len(top10_a & top10_b),
        "rank1_parent": rank1_a,
        "rank1_twin": rank1_b,
        "rank1_exact_match": bool(rank1_a == rank1_b),
        "solo_drop_pearson_r": round(pearson, 4),
        "solo_drop_spearman_r": round(spearman, 4),
        "perm_null_unconstrained_jaccard_mean": round(null_unconst_jacc_mean, 4),
        "perm_null_unconstrained_jaccard_p": round(null_unconst_p, 5),
        "perm_null_layer_preserving_jaccard_mean": round(null_layer_jacc_mean, 4),
        "perm_null_layer_preserving_jaccard_p": round(null_layer_p, 5),
        "perm_null_layer_preserving_spearman_mean": round(null_layer_sp_mean, 4),
        "perm_null_layer_preserving_spearman_p": round(null_layer_sp_p, 5),
    }


def evaluate_swap_suite_pair(
    parent_model: TinyGPT,
    twin_model: TinyGPT,
    *,
    task_name: str,
    evaluator_parent: MaskEvaluator,
    cal_parent: CalibrationStats,
    essential_units_parent: Sequence[int],
    include_full_l0_battery: bool = False,
) -> dict[str, Any]:
    """Evaluate single-head, simultaneous essential/all-64, and L0/L0+wte/L6 swaps with raw metrics."""
    cfg = parent_model.config
    n_layer, n_head = cfg.n_layer, cfg.n_head
    topo = evaluator_parent.topology
    all_on = evaluator_parent.all_on_mask()
    intact_sc = evaluator_parent.evaluate(all_on)

    def _pack(sc: MaskScore) -> dict[str, Any]:
        ret = float(cal_parent.normalize(sc.score))
        return {
            "swap_retention_b": round(ret, 5),
            "raw_score_b": round(float(sc.score), 5),
            "delta_raw_b": round(float(intact_sc.score - sc.score), 5),
            "ce_loss_b": round(float(sc.metrics["ce_loss"]), 5),
            "delta_nats_b": round(
                float(sc.metrics["ce_loss"] - intact_sc.metrics["ce_loss"]), 5
            ),
            "ppl_b": round(float(sc.metrics["ppl"]), 4),
            "accuracy_b": round(float(sc.metrics["accuracy"]), 5),
            "top1_agreement_b": round(float(sc.metrics["top1_agreement"]), 5),
            "logit_margin_b": round(float(sc.metrics["logit_margin"]), 5),
        }

    # 1. Mean single-head swap (all 64 + essential)
    all_1h_rets: list[float] = []
    ess_set = set(int(u) for u in essential_units_parent)
    ess_1h_rets: list[float] = []
    for l_idx in range(n_layer):
        for h_idx in range(n_head):
            u = topo.to_flat_index(l_idx, h_idx)
            bk = swap_single_head_(parent_model, twin_model, l_idx, h_idx)
            try:
                sc = evaluator_parent.evaluate(all_on)
            finally:
                restore_single_head_(parent_model, l_idx, h_idx, bk)
            r = float(cal_parent.normalize(sc.score))
            all_1h_rets.append(r)
            if u in ess_set:
                ess_1h_rets.append(r)

    # 2. Simultaneous essential-head swap & simultaneous all-64 swap
    if essential_units_parent:
        lh_pairs = [topo.to_layer_unit(int(u)) for u in essential_units_parent]
        bks = swap_head_subset_(parent_model, twin_model, lh_pairs)
        try:
            sc_ess = evaluator_parent.evaluate(all_on)
        finally:
            restore_head_subset_(parent_model, bks)
        m_off = all_on.copy()
        m_off[list(essential_units_parent)] = 0
        sc_ess_abl = evaluator_parent.evaluate(m_off)
        sim_ess = {
            "count": len(essential_units_parent),
            "labels": [topo.label(int(u)) for u in essential_units_parent],
            **_pack(sc_ess),
            "ablate_retention_b": round(float(cal_parent.normalize(sc_ess_abl.score)), 5),
        }
    else:
        sim_ess = {"count": 0, "labels": [], "swap_retention_b": None}

    bk_all = swap_all_attention_(parent_model, twin_model)
    try:
        sc_all = evaluator_parent.evaluate(all_on)
    finally:
        restore_all_attention_(parent_model, bk_all)
    sim_all64 = _pack(sc_all)

    # 3. Component swaps (L0, L0+wte, L6, etc.)
    if include_full_l0_battery:
        specs = [
            ("l0_attn", ["l0_attn"]),
            ("l0_attn_plus_ln1", ["l0_attn", "l0_ln1"]),
            ("l0_attn_plus_wte_tied", ["l0_attn", "wte_tied"]),
            ("l0_attn_plus_wte_input_only", ["l0_attn", "wte_input_only"]),
            ("l0_attn_plus_wte_tied_plus_ln_f", ["l0_attn", "wte_tied", "ln_f"]),
            ("l0_full_block", ["l0_full_block"]),
            ("l0_full_block_plus_wte_input_only", ["l0_full_block", "wte_input_only"]),
            ("l0_full_block_plus_wte_tied", ["l0_full_block", "wte_tied"]),
            ("l0_full_block_plus_wte_tied_plus_ln_f", ["l0_full_block", "wte_tied", "ln_f"]),
            ("wte_tied_only", ["wte_tied"]),
            ("wte_input_only", ["wte_input_only"]),
            ("lm_head_only", ["lm_head_only"]),
            ("l6_attn", ["l6_attn"]),
            ("l6_full_block", ["l6_full_block"]),
        ]
    else:
        specs = [
            ("l0_attn", ["l0_attn"]),
            ("l0_attn_plus_wte_tied", ["l0_attn", "wte_tied"]),
            ("l0_attn_plus_wte_input_only", ["l0_attn", "wte_input_only"]),
            ("l0_full_block", ["l0_full_block"]),
            ("l0_full_block_plus_wte_input_only", ["l0_full_block", "wte_input_only"]),
            ("l6_attn", ["l6_attn"]),
        ]

    comp_results: dict[str, Any] = {}
    for label, comps in specs:
        bk = swap_components_(parent_model, twin_model, comps)
        try:
            sc = evaluator_parent.evaluate(all_on)
        finally:
            restore_components_(parent_model, bk)
        comp_results[label] = _pack(sc)

    return {
        "task_name": task_name,
        "intact_metrics_b": dict(intact_sc.metrics),
        "mean_single_head_all64_ret": round(float(np.mean(all_1h_rets)), 5),
        "mean_single_head_essential_ret": (
            round(float(np.mean(ess_1h_rets)), 5) if ess_1h_rets else None
        ),
        "simultaneous_essential_swap": sim_ess,
        "simultaneous_all64_swap": sim_all64,
        "component_swaps": comp_results,
    }


def map_tiny_model_tasks(
    model: TinyGPT,
    cal_batches: list[torch.Tensor],
    *,
    induction_batch_b,
    prose_batch_b,
    noise_sd_by_task: dict[str, float],
    code_batch_b: ProseBatch | None = None,
    run_all_pairs: bool = True,
) -> dict[str, Any]:
    """Run Stage A single-bar solo scan (+ optional top-20 all-pairs) on Induction, Prose, and optional Code."""
    masker = TinyGPTHeadMasker(model, ablation_mode="zero")
    masker.calibrate_means(cal_batches)
    masker.set_ablation_mode("mean")
    out: dict[str, Any] = {}
    try:
        tasks: list[tuple[str, MaskEvaluator]] = [
            ("induction", TinyGPTInductionEvaluator(masker, induction_batch_b, mask_chunk_size=16)),
            ("prose", TinyGPTProseEvaluator(masker, prose_batch_b, mask_chunk_size=8)),
        ]
        if code_batch_b is not None:
            ev_code = TinyGPTProseEvaluator(masker, code_batch_b, mask_chunk_size=8)
            ev_code.task_name = "code"
            tasks.append(("code", ev_code))

        for tname, ev in tasks:
            intact = ev.evaluate(ev.all_on_mask())
            floor = ev.evaluate(ev.all_off_mask())
            cal = CalibrationStats(
                intact_score=intact.score,
                floor_score=floor.score,
                noise_sd=noise_sd_by_task[tname],
            )
            all_solo, solo_summary = all_solo_scan_single_bar(
                ev, cal, intact, single_bar_drop=0.08
            )
            entry: dict[str, Any] = {"solo_single_bar": solo_summary}
            if run_all_pairs:
                ap = compute_all_pairs_top_k(
                    ev,
                    cal,
                    intact,
                    all_solo,
                    top_k=20,
                    max_group_size=6,
                    min_pair_synergy_nats=0.15 if tname == "induction" else 0.08,
                    min_pair_synergy_logits=0.25 if tname == "induction" else 0.15,
                )
                entry["top5_pairs_nats"] = ap.top_pairs("nats", n=5)
                entry["top5_pairs_logits"] = ap.top_pairs("logits", n=5)
                entry["clusters_nats"] = [c.to_dict() for c in ap.clusters_nats]
                entry["clusters_logits"] = [c.to_dict() for c in ap.clusters_logits]
            out[tname] = entry
            del ev
    finally:
        masker.remove_hooks()
        del masker
        torch.cuda.empty_cache()
    return out
