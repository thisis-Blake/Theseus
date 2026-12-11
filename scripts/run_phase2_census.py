"""Phase 2: Run Head Ecology Census across AdamW & Muon checkpoints (Induction & Prose).

For each checkpoint in ``/mnt/backup/models/census-runs/phase2-45m/checkpoints/{adamw,muon}/``:
  1. Calibrate per-head mean activations on disjoint WikiText-2 train chunks.
  2. Run Step 0 Noise-Floor Gate (SNR >= 10) on Induction and Prose.
     - Explicitly skip Stage 1/2 at early checkpoints that have not cleared SNR >= 10 yet.
  3. At every passing checkpoint:
     - Stage 1 MAP-Elites + equal-budget Stratified Random baseline on Batch A.
     - Stage 1 Clamped Knockout Explorer -> minimal skeleton m* + Keystone/Guild/Unused candidates.
     - Greedy Single-Head LOO baseline ranked on Batch A, evaluated vs MAP-Elites m* & Random on Batch B.
     - Stage 2 Direct Guild Verifier strictly on held-out Batch B (with 20x random-k + 20x conditional controls).
     - Cross-task overlap between Induction and Prose.

Saves durable JSON incrementally to ``/mnt/backup/models/census-runs/phase2-45m/phase2_census_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from head_census.core.interfaces import CalibrationStats  # noqa: E402
from head_census.core.search import (  # noqa: E402
    ClampedKnockoutExplorer,
    run_map_elites_search,
    run_random_mask_baseline,
    static_one_shot_loo,
)
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.tiny_gpt import (  # noqa: E402
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.gate import run_step0_noise_gate  # noqa: E402
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import build_wikitext2_splits  # noqa: E402
from head_census.verifier.guild_verifier import DirectGuildVerifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 Head Ecology Census on 45M checkpoints."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2-45m"),
        help="Root Phase 2 run directory on /mnt/backup.",
    )
    parser.add_argument("--seed", type=int, default=20261209, help="Master RNG seed.")
    parser.add_argument(
        "--search-budget",
        type=int,
        default=1600,
        help="Batch A evaluation budget per task for MAP-Elites and Random control.",
    )
    parser.add_argument(
        "--knockout-budget",
        type=int,
        default=48,
        help="Clamped knockout recovery budget per clamped set on Batch A.",
    )
    parser.add_argument(
        "--min-snr",
        type=float,
        default=10.0,
        help="Step 0 Noise-Floor Gate minimum SNR threshold.",
    )
    parser.add_argument(
        "--optimizers",
        type=str,
        default="adamw,muon",
        help="Comma-separated optimizers to census.",
    )
    return parser.parse_args()


def _best_archive_mask_at_or_below_k(
    archive, k: int
) -> tuple[np.ndarray | None, int | None, float | None]:
    entries = archive.entries()
    exact = [e for e in entries if e.active_units == k]
    pool = exact if exact else [e for e in entries if e.active_units <= k]
    if not pool:
        return None, None, None
    best = max(pool, key=lambda e: e.score)
    return best.mask.copy(), int(best.active_units), float(best.score)


def _compute_cross_task_overlap(
    topo,
    ind_role: dict[int, str],
    pro_role: dict[int, str],
) -> dict[str, Any]:
    both_active: list[str] = []
    ind_only: list[str] = []
    pro_only: list[str] = []
    both_unused: list[str] = []
    both_special: list[str] = []

    for u in range(topo.num_units):
        r_i = ind_role[u]
        r_p = pro_role[u]
        lbl = topo.label(u)
        i_act = r_i != "unused"
        p_act = r_p != "unused"
        if i_act and p_act:
            both_active.append(lbl)
        elif i_act:
            ind_only.append(lbl)
        elif p_act:
            pro_only.append(lbl)
        else:
            both_unused.append(lbl)
        if r_i in ("keystone", "backup_guild") and r_p in ("keystone", "backup_guild"):
            both_special.append(lbl)

    union_n = len(both_active) + len(ind_only) + len(pro_only)
    jaccard = float(len(both_active) / union_n) if union_n > 0 else 0.0
    return {
        "both_active_count": len(both_active),
        "ind_only_count": len(ind_only),
        "pro_only_count": len(pro_only),
        "both_unused_count": len(both_unused),
        "active_jaccard": round(jaccard, 4),
        "both_keystone_or_guild_count": len(both_special),
        "both_active_labels": both_active,
        "ind_only_labels": ind_only,
        "pro_only_labels": pro_only,
        "both_keystone_or_guild_labels": both_special,
    }


def census_one_checkpoint(
    ckpt_path: Path,
    *,
    device: torch.device,
    prose_corpus,
    induction_splits,
    cal_batches: list[torch.Tensor],
    seed: int,
    search_budget: int,
    knockout_budget: int,
    min_snr: float,
    save_archives_dir: Path | None = None,
) -> dict[str, Any]:
    t_ckpt = time.perf_counter()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = TinyGPTConfig(**ckpt["config"])
    model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    masker = TinyGPTHeadMasker(model, ablation_mode="zero")
    masker.calibrate_means(cal_batches)
    masker.set_ablation_mode("mean")
    topo = masker.topology

    opt_name = str(ckpt["optimizer"])
    step = int(ckpt["step"])
    tokens_seen = int(ckpt["tokens_seen"])
    val_loss = float(ckpt["val_loss"])
    val_ppl = float(ckpt["val_ppl"])
    frac = float(ckpt.get("frac", 0.0))

    print(
        f"\n================ [{opt_name.upper()} | step={step} ({tokens_seen / 1e6:.2f}M tok, "
        f"val_loss={val_loss:.4f})] ================",
        flush=True,
    )

    task_specs = [
        (
            "induction",
            induction_splits,
            lambda b: TinyGPTInductionEvaluator(masker, b, mask_chunk_size=16),
        ),
        (
            "prose",
            prose_corpus.eval_splits,
            lambda b: TinyGPTProseEvaluator(masker, b, mask_chunk_size=8),
        ),
    ]

    # Deterministic per-(step) RNG streams identical between AdamW and Muon!
    ckpt_rng = np.random.default_rng(seed + 10007 + step)
    task_rngs = ckpt_rng.spawn(len(task_specs))

    tasks_out: dict[str, Any] = {}
    role_maps: dict[str, dict[int, str]] = {}

    for t_idx, (task_name, splits, ev_factory) in enumerate(task_specs):
        t_task = time.perf_counter()
        me_rng, rnd_rng, ko_rng, ver_rng = task_rngs[t_idx].spawn(4)

        gate = run_step0_noise_gate(splits, ev_factory, min_snr=min_snr)
        nc = gate.noise_calibration
        print(
            f"  [Step 0 | {task_name:9s}] passed={gate.passed} | SNR={nc.snr:6.1f}x | "
            f"intact={nc.intact_score:.4f} ± {nc.noise_sd:.4f} | floor={nc.floor_score:.4f} | "
            f"metrics_A={gate.batch_a_intact.metrics}",
            flush=True,
        )

        task_rec: dict[str, Any] = {
            "step0_gate": gate.to_dict(),
            "passed_snr_gate": bool(gate.passed),
            "skipped_stage1_stage2": not bool(gate.passed),
        }

        if not gate.passed:
            tasks_out[task_name] = task_rec
            torch.cuda.empty_cache()
            continue

        cal_a = gate.batch_a_calibration
        ev_a = ev_factory(splits.batch_a)

        # Stage 1: MAP-Elites + Equal-Budget Stratified Random Control
        me_res = run_map_elites_search(
            ev_a,
            cal_a,
            budget=search_budget,
            rng=me_rng,
            working_retention=0.95,
            num_depth_bins=6,
            batch_size=32,
        )
        rnd_res = run_random_mask_baseline(
            ev_a,
            cal_a,
            budget=search_budget,
            rng=rnd_rng,
            working_retention=0.95,
            num_depth_bins=6,
            batch_size=32,
        )
        sw_me = me_res.archive.sparsest_working(cal_a.raw_for_retention(0.95))
        sw_rnd = rnd_res.archive.sparsest_working(cal_a.raw_for_retention(0.95))

        # Stage 1: Clamped Knockout Explorer -> m* + Keystone / Guild / Unused candidates
        explorer = ClampedKnockoutExplorer(
            ev_a,
            cal_a,
            working_retention=0.95,
            knockout_search_budget=knockout_budget,
        )
        cand = explorer.explore(me_res.archive, ko_rng)
        k_star = int(np.sum(cand.minimal_working_mask))

        # Build Batch B evaluator & calibration once for Stage 2 + Baselines
        ev_b = ev_factory(splits.batch_b)
        intact_b = ev_b.evaluate(ev_b.all_on_mask())
        floor_b = ev_b.evaluate(ev_b.all_off_mask())
        cal_b = CalibrationStats(
            intact_score=intact_b.score,
            floor_score=floor_b.score,
            noise_sd=gate.noise_calibration.noise_sd,
            floor_sd=gate.noise_calibration.floor_sd,
        )

        # Evaluate MAP-Elites m*, Greedy LOO, and Random Search on Batch B at matched k*
        m_star_b = ev_b.evaluate(cand.minimal_working_mask)
        m_star_ret_b = cal_b.normalize(m_star_b.score)

        greedy = static_one_shot_loo(
            ev_a,
            cal_a,
            working_retention=0.95,
            solo_drops_a=1.0 - cand.solo_full_retentions,
            evaluator_b=ev_b,
            calibration_b=cal_b,
            eval_k_on_b=[k_star],
            evaluate_full_curve_a=True,
        )
        greedy_at_k = greedy.matched_k_points[k_star]

        rnd_k_mask, rnd_k_actual, rnd_k_score_a = _best_archive_mask_at_or_below_k(
            rnd_res.archive, k_star
        )
        rnd_k_ret_a = None if rnd_k_score_a is None else cal_a.normalize(rnd_k_score_a)
        rnd_k_ret_b = (
            None if rnd_k_mask is None else cal_b.normalize(ev_b.evaluate(rnd_k_mask).score)
        )
        rnd_sw_ret_b = None if sw_rnd is None else cal_b.normalize(ev_b.evaluate(sw_rnd.mask).score)

        # Stage 2: Direct Guild Verifier strictly on unseen Batch B (incl. conditional controls)
        verifier = DirectGuildVerifier(
            ev_b,
            step0_noise_sd=gate.noise_calibration.noise_sd,
            step0_floor_sd=gate.noise_calibration.floor_sd,
            num_random_controls=20,
            run_conditional_controls=True,
        )
        rep_b = verifier.verify(cand, ver_rng)
        role_maps[task_name] = dict(rep_b.role_by_unit)

        if save_archives_dir is not None:
            save_archives_dir.mkdir(parents=True, exist_ok=True)
            (save_archives_dir / f"{opt_name}_step{step:06d}_{task_name}_me.json").write_text(
                json.dumps(me_res.archive.to_records()), encoding="utf-8"
            )
            (save_archives_dir / f"{opt_name}_step{step:06d}_{task_name}_rnd.json").write_text(
                json.dumps(rnd_res.archive.to_records()), encoding="utf-8"
            )

        task_rec.update(
            {
                "stage1": {
                    "map_elites_occupied_bins": len(me_res.archive),
                    "map_elites_sparsest_95": None if sw_me is None else int(sw_me.active_units),
                    "random_sparsest_95": None if sw_rnd is None else int(sw_rnd.active_units),
                    "random_sparsest_95_ret_b": rnd_sw_ret_b,
                    "minimal_skeleton_k": k_star,
                    "minimal_skeleton_ret_a": cand.minimal_working_retention,
                    "minimal_skeleton_ret_b": m_star_ret_b,
                    "minimal_skeleton_metrics_b": m_star_b.metrics,
                    "greedy_loo_sparsest_95_a": greedy.sparsest_working_k_a,
                    "greedy_loo_at_k_star": greedy_at_k.to_dict(),
                    "greedy_loo_curve_a": [
                        {"k": pt.k, "retention_a": pt.retention_a} for pt in greedy.curve
                    ],
                    "random_best_at_k_star": {
                        "k_actual": rnd_k_actual,
                        "retention_a": rnd_k_ret_a,
                        "retention_b": rnd_k_ret_b,
                    },
                    "candidates": cand.to_dict(),
                },
                "stage2_batch_b": rep_b.to_dict(),
                "elapsed_sec": round(time.perf_counter() - t_task, 2),
            }
        )

        g_sizes = rep_b.guild_size_distribution
        print(
            f"  [Census | {task_name:9s}] k*={k_star:2d} (R_B={100 * m_star_ret_b:5.1f}%) vs "
            f"Greedy top-{k_star} (R_B={100 * (greedy_at_k.retention_b or 0.0):5.1f}%, "
            f">=95% k={greedy.sparsest_working_k_a}) vs "
            f"Rand (R_B={100 * (rnd_k_ret_b or 0.0):5.1f}%, >=95% k={sw_rnd.active_units if sw_rnd else None}) | "
            f"KS={len(rep_b.verified_keystones)} | Guilds={len(rep_b.verified_guilds)} "
            f"(members={sum(g.size for g in rep_b.verified_guilds)}, sizes={g_sizes}) | "
            f"Unused={rep_b.unused.num_unused} (ver={rep_b.unused.verified}, R_B={100 * rep_b.unused.retention_b:5.1f}%) | "
            f"{task_rec['elapsed_sec']:.1f}s",
            flush=True,
        )

        tasks_out[task_name] = task_rec
        del ev_a, ev_b
        torch.cuda.empty_cache()

    cross_task = None
    if "induction" in role_maps and "prose" in role_maps:
        cross_task = _compute_cross_task_overlap(topo, role_maps["induction"], role_maps["prose"])
        print(
            f"  [Overlap] BothActive={cross_task['both_active_count']} | "
            f"IndOnly={cross_task['ind_only_count']} | ProOnly={cross_task['pro_only_count']} | "
            f"BothUnused={cross_task['both_unused_count']} | Jaccard={cross_task['active_jaccard']:.3f}",
            flush=True,
        )

    masker.remove_hooks()
    del masker, model, ckpt
    torch.cuda.empty_cache()

    return {
        "optimizer": opt_name,
        "step": step,
        "tokens_seen": tokens_seen,
        "frac": frac,
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "checkpoint_path": str(ckpt_path),
        "elapsed_sec": round(time.perf_counter() - t_ckpt, 2),
        "tasks": tasks_out,
        "cross_task_overlap": cross_task,
    }


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    print(f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})")

    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))

    # Fixed, strictly disjoint splits shared across EVERY checkpoint & optimizer
    master_rng = np.random.default_rng(args.seed)
    split_rng, _ = master_rng.spawn(2)
    pr_rng, ind_rng = split_rng.spawn(2)

    prose_corpus = build_wikitext2_splits(
        tokenizer,
        pr_rng,
        seq_len=128,
        batch_size=32,
        calibration_chunks=128,
        num_noise_batches=10,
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

    out_path = args.run_dir / "phase2_census_summary.json"
    archives_dir = args.run_dir / "final_archives"
    train_summary_path = args.run_dir / "training_summary.json"
    train_meta = (
        json.loads(train_summary_path.read_text(encoding="utf-8"))
        if train_summary_path.exists()
        else {}
    )

    opts = [o.strip() for o in args.optimizers.split(",") if o.strip()]
    payload: dict[str, Any] = {
        "experiment": "phase2_45m_adamw_vs_muon_head_census",
        "seed": args.seed,
        "search_budget_per_task": args.search_budget,
        "knockout_budget_per_clamp": args.knockout_budget,
        "min_snr": args.min_snr,
        "training_meta": {k: v for k, v in train_meta.items() if k != "runs"},
        "optimizers": {},
    }

    for opt_name in opts:
        ckpt_dir = args.run_dir / "checkpoints" / opt_name
        ckpt_paths = sorted(ckpt_dir.glob("step_*.pt"))
        if not ckpt_paths:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
        opt_records: list[dict[str, Any]] = []
        for idx, cp in enumerate(ckpt_paths):
            is_final = idx == len(ckpt_paths) - 1
            rec = census_one_checkpoint(
                cp,
                device=device,
                prose_corpus=prose_corpus,
                induction_splits=induction_splits,
                cal_batches=cal_batches,
                seed=args.seed,
                search_budget=args.search_budget,
                knockout_budget=args.knockout_budget,
                min_snr=args.min_snr,
                save_archives_dir=(archives_dir if is_final else None),
            )
            opt_records.append(rec)
            payload["optimizers"][opt_name] = opt_records
            payload["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Record first passing SNR >= 10 threshold step/tokens for each (optimizer, task)
    thresholds: dict[str, dict[str, Any]] = {}
    for opt_name, recs in payload["optimizers"].items():
        thresholds[opt_name] = {}
        for t in ("induction", "prose"):
            first_pass = next(
                (
                    {
                        "step": r["step"],
                        "tokens_seen": r["tokens_seen"],
                        "frac": r["frac"],
                        "val_loss": r["val_loss"],
                        "snr": r["tasks"][t]["step0_gate"]["snr"],
                    }
                    for r in recs
                    if r["tasks"][t]["passed_snr_gate"]
                ),
                None,
            )
            thresholds[opt_name][t] = first_pass
    payload["snr_gate_thresholds"] = thresholds
    payload["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"\n[Done] Phase 2 census across {sum(len(v) for v in payload['optimizers'].values())} "
        f"checkpoints completed in {payload['elapsed_seconds'] / 60:.1f} min -> {out_path}"
    )


if __name__ == "__main__":
    main()
