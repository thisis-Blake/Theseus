"""Phase 2b Part 2: Module Swappability (Head-Level Mode Connectivity) for 45M AdamW & Muon.

Forks twin branches from Phase 2's seed=20261209 checkpoints at k = 500, 1000, 2500, 5000 with an
independent shuffled batch order and trains each twin to step 10,000 (peak VRAM <= 5.0 GB).

Then evaluates head-level and per-layer weight swappability between Parent (step 10,000) and Twin
(fork_k -> step 10,000) strictly on unseen Batch B (Induction & Prose), alongside:
  - Per-head mean-ablation reference (separating interchangeability from unused heads)
  - Breakdown by Phase 2 Batch B role (essential, backup group, supporting, unused)
  - Per-layer full attention swap (all 8 heads in layer l simultaneously)
  - Random-head swap controls (20 non-matching same-layer head swaps & 20 cross-layer head swaps).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_phase2b_multiseed import SeededMicroBatchStream, _build_optimizer  # noqa: E402
from train_phase2_45m import cosine_warmup_scale, evaluate_val_loss  # noqa: E402

from head_census.core.interfaces import CalibrationStats  # noqa: E402
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.swap import (  # noqa: E402
    restore_all_attention_,
    restore_head_subset_,
    restore_layer_attention_,
    restore_single_head_,
    swap_all_attention_,
    swap_head_subset_,
    swap_layer_attention_,
    swap_single_head_,
)
from head_census.models.tiny_gpt import (  # noqa: E402
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import build_wikitext2_splits  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2b: Twin-branch head swappability.")
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2-45m"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2b-45m/swappability"),
    )
    parser.add_argument("--fork-steps", type=str, default="500,1000,2500,5000")
    parser.add_argument("--total-steps", type=int, default=10000)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--adamw-lr", type=float, default=1e-3)
    parser.add_argument("--adamw-wd", type=float, default=0.1)
    parser.add_argument("--muon-lr", type=float, default=2e-2)
    parser.add_argument("--muon-aux-lr", type=float, default=1e-3)
    parser.add_argument("--muon-wd", type=float, default=0.01)
    parser.add_argument("--num-random-swaps", type=int, default=20)
    return parser.parse_args()


def train_twin_from_fork(
    optimizer_name: str,
    fork_step: int,
    parent_fork_ckpt: Path,
    out_ckpt: Path,
    train_tokens: np.ndarray,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Fork from ``parent_fork_ckpt`` at ``fork_step`` and train with fresh batch order to 10k."""
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_ckpt.with_suffix(".json")
    if out_ckpt.exists() and meta_path.exists():
        print(f"[Resume] Reusing twin {optimizer_name} fork={fork_step} -> {out_ckpt}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    ckpt = torch.load(parent_fork_ckpt, map_location="cpu", weights_only=False)
    cfg = TinyGPTConfig(**ckpt["config"])

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(ckpt["state_dict"])
    model.train()

    opt, base_lr = _build_optimizer(
        optimizer_name,
        model,
        adamw_lr=args.adamw_lr,
        adamw_wd=args.adamw_wd,
        muon_lr=args.muon_lr,
        muon_aux_lr=args.muon_aux_lr,
        muon_wd=args.muon_wd,
        sgd_lr=0.3,
        sgd_wd=1e-4,
        sgd_momentum=0.9,
    )

    # Independent batch order for the twin branch (distinct from parent's sequential stream)
    twin_seed = 900000 + fork_step + (100000 if optimizer_name == "muon" else 0)
    stream = SeededMicroBatchStream(
        train_tokens, args.micro_batch_size, args.seq_len, order_seed=twin_seed
    )
    warmup_steps = max(1, int(round(args.total_steps * 0.05)))
    tokens_per_step = args.micro_batch_size * args.grad_accum * args.seq_len
    t_start = time.perf_counter()
    micro_cursor = 0

    for step in range(fork_step + 1, args.total_steps + 1):
        lr_scale = cosine_warmup_scale(step, args.total_steps, warmup_steps, 0.10)
        if optimizer_name == "muon":
            opt.set_lr_scale(lr_scale)
        else:
            for pg in opt.param_groups:
                pg["lr"] = base_lr * lr_scale

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = stream.get_micro_batch(micro_cursor, device)
            micro_cursor += 1
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(xb, targets=yb)
                assert loss is not None
                (loss / float(args.grad_accum)).backward()
            step_loss += float(loss.item()) / float(args.grad_accum)

        if not math.isfinite(step_loss):
            raise RuntimeError(f"Twin {optimizer_name} fork={fork_step} diverged at step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == args.total_steps or step % 2500 == 0:
            val_loss, val_ppl = evaluate_val_loss(model, val_input_ids, val_targets, device)
            peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
            if peak_gb > 5.0:
                raise RuntimeError(f"Twin peak VRAM {peak_gb:.2f} GB > 5.0 GB!")
            print(
                f"  [twin {optimizer_name:5s} k={fork_step:4d}] "
                f"step {step:5d}/{args.total_steps} | "
                f"val={val_loss:.4f} (ppl={val_ppl:5.1f}) | peakVRAM={peak_gb:.2f}GB | "
                f"{time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

    val_final, ppl_final = evaluate_val_loss(model, val_input_ids, val_targets, device)
    elapsed = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated(0) / 1e9

    torch.save(
        {
            "optimizer": optimizer_name,
            "fork_step": fork_step,
            "twin_seed": twin_seed,
            "step": args.total_steps,
            "tokens_seen": args.total_steps * tokens_per_step,
            "val_loss": val_final,
            "val_ppl": ppl_final,
            "config": cfg.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        out_ckpt,
    )
    meta = {
        "optimizer": optimizer_name,
        "fork_step": fork_step,
        "twin_seed": twin_seed,
        "final_val_loss": val_final,
        "final_val_ppl": ppl_final,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "checkpoint": str(out_ckpt),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del model, opt
    torch.cuda.empty_cache()
    return meta


def _eval_swappability_pair(
    parent_model: TinyGPT,
    twin_model: TinyGPT,
    *,
    task_name: str,
    evaluator_parent,
    cal_parent: CalibrationStats,
    role_by_unit: dict[int, str],
    rng: np.random.Generator,
    num_random_swaps: int,
) -> dict[str, Any]:
    """Measure single-head, per-layer, and random-head swap retention on unseen Batch B."""
    cfg = parent_model.config
    n_layer, n_head = cfg.n_layer, cfg.n_head
    topo = evaluator_parent.topology
    all_on = evaluator_parent.all_on_mask()

    # 0. Precompute solo mean-ablation retention for every head on parent (Batch B)
    solo_masks = []
    for u in range(topo.num_units):
        m = all_on.copy()
        m[u] = 0
        solo_masks.append(m)
    solo_scores = evaluator_parent.evaluate_batch(np.stack(solo_masks, axis=0))
    ablate_ret_b = {u: float(cal_parent.normalize(ms.score)) for u, ms in enumerate(solo_scores)}

    # 1. Single-head swaps: copy Twin head (l, h) into Parent and score on Batch B
    per_head: list[dict[str, Any]] = []
    for layer_idx in range(n_layer):
        for head_idx in range(n_head):
            u = topo.to_flat_index(layer_idx, head_idx)
            backup = swap_single_head_(parent_model, twin_model, layer_idx, head_idx)
            try:
                sc = evaluator_parent.evaluate(all_on)
            finally:
                restore_single_head_(parent_model, layer_idx, head_idx, backup)
            swap_ret = float(cal_parent.normalize(sc.score))
            abl_ret = ablate_ret_b[u]
            role_raw = role_by_unit.get(u, "supporting")
            role_plain = (
                "essential"
                if role_raw == "keystone"
                else ("backup_group" if role_raw == "backup_guild" else role_raw)
            )
            per_head.append(
                {
                    "unit": u,
                    "label": topo.label(u),
                    "layer": layer_idx,
                    "head": head_idx,
                    "role": role_plain,
                    "swap_retention_b": swap_ret,
                    "ablate_retention_b": abl_ret,
                    "recovery_over_ablation": swap_ret - abl_ret,
                }
            )

    # 2. Per-layer full attention swap (all 8 heads in layer l simultaneously)
    per_layer: list[dict[str, Any]] = []
    for layer_idx in range(n_layer):
        backup = swap_layer_attention_(parent_model, twin_model, layer_idx)
        try:
            sc = evaluator_parent.evaluate(all_on)
        finally:
            restore_layer_attention_(parent_model, layer_idx, backup)
        swap_ret = float(cal_parent.normalize(sc.score))
        # Also compute layer mean-ablation retention for direct comparison
        m_layer_off = all_on.copy()
        for h in range(n_head):
            m_layer_off[topo.to_flat_index(layer_idx, h)] = 0
        abl_ret = float(cal_parent.normalize(evaluator_parent.evaluate(m_layer_off).score))
        per_layer.append(
            {
                "layer": layer_idx,
                "swap_retention_b": swap_ret,
                "ablate_retention_b": abl_ret,
                "recovery_over_ablation": swap_ret - abl_ret,
            }
        )

    # 2b. Simultaneous Multi-Head & Full-Model Attention Swaps (Stage A4 fix: strictly distinct
    #     from the mean of 64 one-at-a-time single-head swaps!)
    full_attn_backup = swap_all_attention_(parent_model, twin_model)
    try:
        full_attn_sc = evaluator_parent.evaluate(all_on)
    finally:
        restore_all_attention_(parent_model, full_attn_backup)
    sim_all_64_ret = float(cal_parent.normalize(full_attn_sc.score))

    def _sim_subset_swap(units: list[int]) -> dict[str, Any]:
        if not units:
            return {
                "count": 0,
                "swap_retention_b": float("nan"),
                "ablate_retention_b": float("nan"),
                "recovery_over_ablation": float("nan"),
                "metrics_b": {},
            }
        lh_pairs = [topo.to_layer_unit(u) for u in units]
        bks = swap_head_subset_(parent_model, twin_model, lh_pairs)
        try:
            sc_sw = evaluator_parent.evaluate(all_on)
        finally:
            restore_head_subset_(parent_model, bks)
        m_off = all_on.copy()
        m_off[units] = 0
        sc_abl = evaluator_parent.evaluate(m_off)
        r_sw = float(cal_parent.normalize(sc_sw.score))
        r_abl = float(cal_parent.normalize(sc_abl.score))
        return {
            "count": len(units),
            "labels": [topo.label(u) for u in units],
            "swap_retention_b": r_sw,
            "ablate_retention_b": r_abl,
            "recovery_over_ablation": r_sw - r_abl,
            "metrics_b": sc_sw.metrics,
        }

    ess_units = [x["unit"] for x in per_head if x["role"] == "essential"]
    bg_units = [x["unit"] for x in per_head if x["role"] == "backup_group"]
    sim_essential = _sim_subset_swap(ess_units)
    sim_backup = _sim_subset_swap(bg_units)

    worst_layer = min(per_layer, key=lambda x: x["swap_retention_b"])
    l0_entry = next((x for x in per_layer if x["layer"] == 0), None)
    l6_entry = next((x for x in per_layer if x["layer"] == 6), None)

    # 3. Random-head swap controls:
    #    (a) Same-layer mismatched head (l, h) <- twin (l, h' != h) on load-bearing heads
    #    (b) Arbitrary cross-layer mismatched head (l, h) <- twin (l', h')
    active_units = [h["unit"] for h in per_head if h["role"] != "unused"]
    target_pool = active_units if active_units else list(range(topo.num_units))

    rand_same_layer_rets: list[float] = []
    rand_any_rets: list[float] = []
    for _ in range(num_random_swaps):
        u_dst = int(rng.choice(target_pool))
        l_dst, h_dst = topo.to_layer_unit(u_dst)
        other_h = int(rng.choice([h for h in range(n_head) if h != h_dst]))
        b1 = swap_single_head_(
            parent_model, twin_model, l_dst, h_dst, source_layer_idx=l_dst, source_head_idx=other_h
        )
        try:
            r1 = float(cal_parent.normalize(evaluator_parent.evaluate(all_on).score))
        finally:
            restore_single_head_(parent_model, l_dst, h_dst, b1)
        rand_same_layer_rets.append(r1)

        u_src = int(rng.integers(0, topo.num_units))
        while u_src == u_dst:
            u_src = int(rng.integers(0, topo.num_units))
        l_src, h_src = topo.to_layer_unit(u_src)
        b2 = swap_single_head_(
            parent_model, twin_model, l_dst, h_dst, source_layer_idx=l_src, source_head_idx=h_src
        )
        try:
            r2 = float(cal_parent.normalize(evaluator_parent.evaluate(all_on).score))
        finally:
            restore_single_head_(parent_model, l_dst, h_dst, b2)
        rand_any_rets.append(r2)

    def _agg(subset: list[dict[str, Any]]) -> dict[str, float]:
        if not subset:
            return {
                "count": 0,
                "mean_swap_ret": float("nan"),
                "min_swap_ret": float("nan"),
                "mean_ablate_ret": float("nan"),
                "mean_recovery": float("nan"),
            }
        sw = [x["swap_retention_b"] for x in subset]
        ab = [x["ablate_retention_b"] for x in subset]
        rc = [x["recovery_over_ablation"] for x in subset]
        return {
            "count": len(subset),
            "mean_swap_ret": float(np.mean(sw)),
            "sd_swap_ret": float(np.std(sw, ddof=1)) if len(sw) > 1 else 0.0,
            "min_swap_ret": float(np.min(sw)),
            "mean_ablate_ret": float(np.mean(ab)),
            "mean_recovery": float(np.mean(rc)),
        }

    return {
        "task_name": task_name,
        "mean_single_head_swap": {
            "all_64_heads": _agg(per_head),
            "active_heads": _agg([x for x in per_head if x["role"] != "unused"]),
            "essential_heads": _agg([x for x in per_head if x["role"] == "essential"]),
            "backup_group_heads": _agg([x for x in per_head if x["role"] == "backup_group"]),
            "unused_heads": _agg([x for x in per_head if x["role"] == "unused"]),
        },
        "simultaneous_multi_head_swap": {
            "full_model_all_64_heads": {
                "count": topo.num_units,
                "swap_retention_b": sim_all_64_ret,
                "metrics_b": full_attn_sc.metrics,
            },
            "essential_heads": sim_essential,
            "backup_group_heads": sim_backup,
        },
        # Legacy aliases kept for backwards compatibility with older plot scripts
        "all_heads": _agg(per_head),
        "active_heads": _agg([x for x in per_head if x["role"] != "unused"]),
        "essential_heads": _agg([x for x in per_head if x["role"] == "essential"]),
        "backup_group_heads": _agg([x for x in per_head if x["role"] == "backup_group"]),
        "unused_heads": _agg([x for x in per_head if x["role"] == "unused"]),
        "per_layer_mean_swap_ret": float(np.mean([x["swap_retention_b"] for x in per_layer])),
        "per_layer_min_swap_ret": float(worst_layer["swap_retention_b"]),
        "per_layer_min_layer": int(worst_layer["layer"]),
        "layer0_swap_ret": None if l0_entry is None else float(l0_entry["swap_retention_b"]),
        "layer6_swap_ret": None if l6_entry is None else float(l6_entry["swap_retention_b"]),
        "per_layer_mean_ablate_ret": float(np.mean([x["ablate_retention_b"] for x in per_layer])),
        "random_same_layer_control": {
            "mean_ret": float(np.mean(rand_same_layer_rets)),
            "sd_ret": float(np.std(rand_same_layer_rets, ddof=1))
            if len(rand_same_layer_rets) > 1
            else 0.0,
            "min_ret": float(np.min(rand_same_layer_rets)),
        },
        "random_any_head_control": {
            "mean_ret": float(np.mean(rand_any_rets)),
            "sd_ret": float(np.std(rand_any_rets, ddof=1)) if len(rand_any_rets) > 1 else 0.0,
            "min_ret": float(np.min(rand_any_rets)),
        },
        "per_layer": per_layer,
        "per_head": per_head,
    }


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})")

    data_dir = args.phase2_dir / "data"
    train_tokens = np.memmap(data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    val_probe = torch.load(data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    val_input_ids = val_probe["input_ids"]
    val_targets = val_probe["targets"]

    fork_steps = [int(x.strip()) for x in args.fork_steps.split(",") if x.strip()]

    # Exact Phase 2 Batch B splits & calibration batches
    tokenizer = AutoTokenizer.from_pretrained(
        "gpt2", use_fast=True, cache_dir=str(hf_root / "hub")
    )
    eval_rng = np.random.default_rng(20261209)
    split_rng, _ = eval_rng.spawn(2)
    pr_rng, ind_rng = split_rng.spawn(2)
    prose_corpus = build_wikitext2_splits(
        tokenizer, pr_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    cal_ids = prose_corpus.calibration_batch.input_ids
    cal_batches = [cal_ids[i : i + 32] for i in range(0, cal_ids.shape[0], 32)]
    induction_splits = build_induction_splits(
        vocab_size=50257,
        bos_token_id=int(tokenizer.eos_token_id),
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )

    phase2_census = json.loads(
        (args.phase2_dir / "phase2_census_summary.json").read_text(encoding="utf-8")
    )

    out_path = args.out_dir / "phase2b_swappability_summary.json"
    results: dict[str, Any] = {
        "experiment": "phase2b_45m_module_swappability",
        "parent_seed": 20261209,
        "fork_steps": fork_steps,
        "total_steps": args.total_steps,
        "fresh_optimizer_state_on_fork": True,
        "optimizers": {},
    }

    for opt_name in ("adamw", "muon"):
        print(
            f"\n================ [Swappability | {opt_name.upper()}] ================",
            flush=True,
        )
        # 1. Train (or resume) all 4 twins for this optimizer
        twin_metas: dict[int, dict[str, Any]] = {}
        for k in fork_steps:
            src_ckpt = args.phase2_dir / "checkpoints" / opt_name / f"step_{k:06d}.pt"
            twin_ckpt = (
                args.out_dir / "twins" / opt_name / f"fork_{k:06d}_step_{args.total_steps:06d}.pt"
            )
            twin_metas[k] = train_twin_from_fork(
                opt_name,
                k,
                src_ckpt,
                twin_ckpt,
                train_tokens,
                val_input_ids,
                val_targets,
                device,
                args,
            )

        # 2. Load parent final checkpoint (step 10,000) & calibrate mean ablation on parent
        parent_ckpt_path = (
            args.phase2_dir / "checkpoints" / opt_name / f"step_{args.total_steps:06d}.pt"
        )
        parent_ckpt = torch.load(parent_ckpt_path, map_location="cpu", weights_only=False)
        cfg = TinyGPTConfig(**parent_ckpt["config"])
        parent_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
        parent_model.load_state_dict(parent_ckpt["state_dict"])
        parent_model.eval()

        masker = TinyGPTHeadMasker(parent_model, ablation_mode="zero")
        masker.calibrate_means(cal_batches)
        masker.set_ablation_mode("mean")

        ev_ind = TinyGPTInductionEvaluator(masker, induction_splits.batch_b, mask_chunk_size=16)
        ev_pro = TinyGPTProseEvaluator(masker, prose_corpus.eval_splits.batch_b, mask_chunk_size=8)

        cal_ind = CalibrationStats(
            intact_score=ev_ind.evaluate(ev_ind.all_on_mask()).score,
            floor_score=ev_ind.evaluate(ev_ind.all_off_mask()).score,
            noise_sd=1e-6,
        )
        cal_pro = CalibrationStats(
            intact_score=ev_pro.evaluate(ev_pro.all_on_mask()).score,
            floor_score=ev_pro.evaluate(ev_pro.all_off_mask()).score,
            noise_sd=1e-6,
        )

        # Role maps from Phase 2 step 10,000 Batch B verification
        p2_final = next(
            r for r in phase2_census["optimizers"][opt_name] if int(r["step"]) == args.total_steps
        )
        roles_ind = {
            int(u): r
            for u, r in p2_final["tasks"]["induction"]["stage2_batch_b"]["role_by_unit"].items()
        }
        roles_pro = {
            int(u): r
            for u, r in p2_final["tasks"]["prose"]["stage2_batch_b"]["role_by_unit"].items()
        }

        forks_out: dict[str, Any] = {}
        swap_rng = np.random.default_rng(777001 if opt_name == "adamw" else 777002)

        for k in fork_steps:
            twin_ckpt = torch.load(
                twin_metas[k]["checkpoint"], map_location="cpu", weights_only=False
            )
            twin_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
            twin_model.load_state_dict(twin_ckpt["state_dict"])
            twin_model.eval()

            ind_res = _eval_swappability_pair(
                parent_model,
                twin_model,
                task_name="induction",
                evaluator_parent=ev_ind,
                cal_parent=cal_ind,
                role_by_unit=roles_ind,
                rng=swap_rng,
                num_random_swaps=args.num_random_swaps,
            )
            pro_res = _eval_swappability_pair(
                parent_model,
                twin_model,
                task_name="prose",
                evaluator_parent=ev_pro,
                cal_parent=cal_pro,
                role_by_unit=roles_pro,
                rng=swap_rng,
                num_random_swaps=args.num_random_swaps,
            )

            print(
                f"  [Swap | {opt_name:5s} fork={k:4d}] "
                f"IND: 1-head-mean={100*ind_res['mean_single_head_swap']['all_64_heads']['mean_swap_ret']:5.1f}% "
                f"| sim-all64={100*ind_res['simultaneous_multi_head_swap']['full_model_all_64_heads']['swap_retention_b']:5.1f}% "
                f"| sim-ess={100*ind_res['simultaneous_multi_head_swap']['essential_heads']['swap_retention_b']:5.1f}% "
                f"| layer-mean={100*ind_res['per_layer_mean_swap_ret']:5.1f}% "
                f"min=L{ind_res['per_layer_min_layer']}({100*ind_res['per_layer_min_swap_ret']:5.1f}%) "
                f"[L0={100*(ind_res['layer0_swap_ret'] or 0.0):5.1f}% vs L6={100*(ind_res['layer6_swap_ret'] or 0.0):5.1f}%] | "
                f"PRO: 1-head-mean={100*pro_res['mean_single_head_swap']['all_64_heads']['mean_swap_ret']:5.1f}% "
                f"| sim-all64={100*pro_res['simultaneous_multi_head_swap']['full_model_all_64_heads']['swap_retention_b']:5.1f}% "
                f"| layer-mean={100*pro_res['per_layer_mean_swap_ret']:5.1f}% "
                f"min=L{pro_res['per_layer_min_layer']}({100*pro_res['per_layer_min_swap_ret']:5.1f}%)",
                flush=True,
            )

            forks_out[str(k)] = {
                "fork_step": k,
                "twin_meta": twin_metas[k],
                "tasks": {
                    "induction": ind_res,
                    "prose": pro_res,
                },
            }
            del twin_model, twin_ckpt
            torch.cuda.empty_cache()

        masker.remove_hooks()
        del masker, parent_model, ev_ind, ev_pro
        torch.cuda.empty_cache()

        results["optimizers"][opt_name] = {
            "parent_val_loss": float(parent_ckpt["val_loss"]),
            "forks": forks_out,
        }
        results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(
        f"\n[Done] Phase 2b swappability complete in "
        f"{results['elapsed_seconds']/60:.1f} min -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
