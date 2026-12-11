"""End-to-end Phase 1 Attention Head Ecology Census on GPT-2 small (12 layers x 12 heads).

Executes all 4 pre-registered steps deterministically on GPU 1 (RTX 4090) with all HF caches
and run logs stored on ``/mnt/backup``:
  - Step 0: Tasks (Induction, IOI, WikiText-2 Prose), mean vs. zero ablation, & 10-batch noise gate.
  - Step 1: Stage 1 Mask Search on Batch A (MAP-Elites + Clamped Knockouts + Random control).
  - Step 2: Stage 2 Direct Guild Verifier strictly on unseen held-out Batch B.
  - Step 3: Publication-grade PNG figures + JSON summary artifact for report generation.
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

from head_census.analytics.calibration import evaluate_gpt2_calibration
from head_census.analytics.figures import (
    plot_batch_b_guild_verification,
    plot_cross_task_overlap_map,
    plot_per_task_ecology_maps,
    plot_sparsity_curves,
)
from head_census.core.interfaces import CalibrationStats
from head_census.core.search import (
    ClampedKnockoutExplorer,
    SearchRunResult,
    Stage1Candidates,
    run_map_elites_search,
    run_random_mask_baseline,
)
from head_census.hygiene import enforce_hf_home, resolve_4090_device
from head_census.models.gpt2 import GPT2HeadMasker, load_gpt2_small
from head_census.tasks.gate import Step0GateReport, run_step0_noise_gate
from head_census.tasks.induction import GPT2InductionEvaluator, build_induction_splits
from head_census.tasks.ioi import GPT2IOIEvaluator, build_ioi_splits
from head_census.tasks.prose import GPT2ProseEvaluator, build_wikitext2_splits
from head_census.verifier.guild_verifier import DirectGuildVerifier, Stage2VerificationReport


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1 GPT-2 small head ecology census.")
    parser.add_argument("--seed", type=int, default=20261209, help="Master integer RNG seed.")
    parser.add_argument(
        "--search-budget",
        type=int,
        default=2400,
        help="Mask evaluation budget per task on Batch A (for both MAP-Elites and Random control).",
    )
    parser.add_argument(
        "--knockout-budget",
        type=int,
        default=56,
        help="Clamped knockout recovery search budget per clamped set on Batch A.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase1-gpt2-small"),
        help="Directory on /mnt/backup for JSON results and archive records.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Output directory for PNG figures embedded in the Phase 1 report.",
    )
    return parser.parse_args()


def _compare_mean_vs_zero_single_layer_shock(
    masker: GPT2HeadMasker,
    evaluator_factory,
    batch_a,
    layer_to_ablate: int = 0,
) -> dict[str, Any]:
    """Compare LayerNorm shock when ablating one full early layer under mean vs. zero ablation."""
    ev = evaluator_factory(batch_a)
    m = ev.all_on_mask()
    n_heads = masker.num_heads
    m[layer_to_ablate * n_heads : (layer_to_ablate + 1) * n_heads] = 0

    masker.set_ablation_mode("mean")
    mean_res = ev.evaluate(m)
    masker.set_ablation_mode("zero")
    zero_res = ev.evaluate(m)
    masker.set_ablation_mode("mean")
    return {
        "layer_ablated": layer_to_ablate,
        "mean_ablation": {"score": mean_res.score, "metrics": mean_res.metrics},
        "zero_ablation": {"score": zero_res.score, "metrics": zero_res.metrics},
    }


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    master_rng = np.random.default_rng(args.seed)
    split_rng, search_rng, verify_rng = master_rng.spawn(3)

    print(f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})")
    model, tokenizer = load_gpt2_small(device=device, dtype=torch.float32)
    masker = GPT2HeadMasker(model, ablation_mode="zero")

    # Build strictly disjoint Batch A / Batch B / 10 Noise batches for all 3 tasks
    print("[Step 0] Building disjoint splits for WikiText-2 Prose, Induction, and IOI...")
    pr_rng, ind_rng, ioi_rng = split_rng.spawn(3)
    prose_corpus = build_wikitext2_splits(
        tokenizer,
        pr_rng,
        seq_len=128,
        batch_size=32,
        calibration_chunks=128,
        num_noise_batches=10,
    )
    # Calibrate mean activations strictly on WikiText-2 train chunks (4 mini-batches of 32)
    cal_ids = prose_corpus.calibration_batch.input_ids
    cal_batches = [cal_ids[i : i + 32] for i in range(0, cal_ids.shape[0], 32)]
    means = masker.calibrate_means(cal_batches)
    masker.set_ablation_mode("mean")
    print(
        f"[Step 0] Calibrated mean head activations shape={tuple(means.shape)}, "
        f"mean_abs={means.abs().mean().item():.5f}"
    )

    bos_id = int(tokenizer.eos_token_id)
    induction_splits = build_induction_splits(
        vocab_size=int(model.config.vocab_size),
        bos_token_id=bos_id,
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )
    ioi_splits = build_ioi_splits(
        tokenizer,
        ioi_rng,
        batch_size=160,
        num_noise_batches=10,
    )

    task_specs = [
        (
            "induction",
            induction_splits,
            lambda b: GPT2InductionEvaluator(masker, b, mask_chunk_size=8),
        ),
        (
            "ioi",
            ioi_splits,
            lambda b: GPT2IOIEvaluator(masker, b, mask_chunk_size=16),
        ),
        (
            "prose",
            prose_corpus.eval_splits,
            lambda b: GPT2ProseEvaluator(masker, b, mask_chunk_size=8),
        ),
    ]

    # Step 0: Noise-Floor Gate across 10 fresh batches
    step0_reports: dict[str, Step0GateReport] = {}
    layer0_ablation_comparison: dict[str, Any] = {}
    for task_name, splits, ev_factory in task_specs:

        def zero_floor_fn(b, factory=ev_factory):
            masker.set_ablation_mode("zero")
            try:
                ev_tmp = factory(b)
                return ev_tmp.evaluate(ev_tmp.all_off_mask())
            finally:
                masker.set_ablation_mode("mean")

        gate = run_step0_noise_gate(
            splits,
            ev_factory,
            min_snr=10.0,
            zero_mode_floor_fn=zero_floor_fn,
        )
        step0_reports[task_name] = gate
        layer0_ablation_comparison[task_name] = _compare_mean_vs_zero_single_layer_shock(
            masker, ev_factory, splits.batch_a, layer_to_ablate=0
        )
        z_floor = gate.batch_a_floor_zero.score if gate.batch_a_floor_zero else float("nan")
        nc = gate.noise_calibration
        print(
            f"[Step 0 Gate | {task_name:9s}] passed={gate.passed} | "
            f"intact={nc.intact_score:.4f} ± {nc.noise_sd:.4f} | "
            f"floor(mean)={nc.floor_score:.4f} | floor(zero)={z_floor:.4f} | "
            f"SNR={nc.snr:.1f}x"
        )
        if not gate.passed:
            raise RuntimeError(f"Step 0 Noise-Floor Gate FAILED on task {task_name!r}!")
        torch.cuda.empty_cache()

    # Step 1 & Step 2 per task
    map_elites_results: dict[str, SearchRunResult] = {}
    random_results: dict[str, SearchRunResult] = {}
    calibrations_a: dict[str, CalibrationStats] = {}
    stage1_candidates: dict[str, Stage1Candidates] = {}
    stage2_reports: dict[str, Stage2VerificationReport] = {}

    task_search_rngs = search_rng.spawn(len(task_specs))
    task_verify_rngs = verify_rng.spawn(len(task_specs))

    for idx, (task_name, splits, ev_factory) in enumerate(task_specs):
        t_task = time.perf_counter()
        me_rng, rnd_rng, ko_rng = task_search_rngs[idx].spawn(3)
        ver_rng = task_verify_rngs[idx]

        cal_a = step0_reports[task_name].batch_a_calibration
        calibrations_a[task_name] = cal_a
        ev_a = ev_factory(splits.batch_a)

        print(f"\n[Stage 1 | {task_name}] Running MAP-Elites (budget={args.search_budget})...")
        me_res = run_map_elites_search(
            ev_a,
            cal_a,
            budget=args.search_budget,
            rng=me_rng,
            working_retention=0.95,
            num_depth_bins=6,
            batch_size=32,
        )
        map_elites_results[task_name] = me_res
        sw_me = me_res.archive.sparsest_working(cal_a.raw_for_retention(0.95))

        print(
            f"[Stage 1 | {task_name}] Equal-budget Random baseline (budget={args.search_budget})..."
        )
        rnd_res = run_random_mask_baseline(
            ev_a,
            cal_a,
            budget=args.search_budget,
            rng=rnd_rng,
            working_retention=0.95,
            num_depth_bins=6,
            batch_size=32,
        )
        random_results[task_name] = rnd_res
        sw_rnd = rnd_res.archive.sparsest_working(cal_a.raw_for_retention(0.95))

        print(
            f"[Stage 1 | {task_name}] Sparsest >=95% archive mask: "
            f"MAP-Elites={sw_me.active_units if sw_me else 'None'} heads "
            f"({len(me_res.archive)} bins filled) vs "
            f"Random={sw_rnd.active_units if sw_rnd else 'None'} heads "
            f"({len(rnd_res.archive)} bins filled)"
        )

        print(f"[Stage 1 | {task_name}] Running Clamped Knockout Explorer on Batch A...")
        explorer = ClampedKnockoutExplorer(
            ev_a,
            cal_a,
            working_retention=0.95,
            knockout_search_budget=args.knockout_budget,
        )
        cand = explorer.explore(me_res.archive, ko_rng)
        stage1_candidates[task_name] = cand
        m_cnt = int(np.sum(cand.minimal_working_mask))
        u_ret = cand.unused_simultaneous_retention_a
        print(
            f"[Stage 1 | {task_name}] Minimal m*={m_cnt} heads "
            f"(R_A={cand.minimal_working_retention:.3f}) | "
            f"Keystones={len(cand.candidate_keystones)} | "
            f"Guilds={len(cand.candidate_guilds)} | "
            f"Unused={len(cand.candidate_unused)} (R_A={u_ret:.3f}) | "
            f"Knockout evals={cand.knockout_evaluations_used}"
        )

        # Free Batch A prose intact tensor before constructing Batch B evaluator
        del ev_a
        torch.cuda.empty_cache()

        print(f"[Stage 2 | {task_name}] Running Direct Guild Verifier on held-out Batch B...")
        ev_b = ev_factory(splits.batch_b)
        verifier = DirectGuildVerifier(
            ev_b,
            step0_noise_sd=step0_reports[task_name].noise_calibration.noise_sd,
            step0_floor_sd=step0_reports[task_name].noise_calibration.floor_sd,
            num_random_controls=20,
        )
        rep_b = verifier.verify(cand, ver_rng)
        stage2_reports[task_name] = rep_b
        print(
            f"[Stage 2 | {task_name}] Verified on Batch B in {time.perf_counter() - t_task:.1f}s: "
            f"Keystones={len(rep_b.verified_keystones)}/{len(rep_b.keystones)} | "
            f"Backup Guilds={len(rep_b.verified_guilds)}/{len(rep_b.guilds)} "
            f"(sizes={rep_b.guild_size_distribution}) | "
            f"Unused={rep_b.unused.num_unused} (verified={rep_b.unused.verified}, "
            f"R_B={rep_b.unused.retention_b:.3f})"
        )
        del ev_b
        torch.cuda.empty_cache()

    # Calibration check against published GPT-2 small Induction & IOI circuits
    calibration_check = evaluate_gpt2_calibration(
        masker.topology,
        stage1_candidates["induction"],
        stage2_reports["induction"],
        stage1_candidates["ioi"],
        stage2_reports["ioi"],
    )

    # Step 3: Generate visual maps & diagnostic figures
    print("\n[Step 3] Generating PNG figures...")
    map_paths = plot_per_task_ecology_maps(masker.topology, stage2_reports, args.figures_dir)
    overlap_path = plot_cross_task_overlap_map(
        masker.topology, stage2_reports, args.figures_dir / "fig2_cross_task_overlap.png"
    )
    sparsity_path = plot_sparsity_curves(
        map_elites_results,
        random_results,
        calibrations_a,
        stage1_candidates,
        args.figures_dir / "fig3_sparsity_frontiers.png",
    )
    guild_bar_path = plot_batch_b_guild_verification(
        stage2_reports,
        args.figures_dir / "fig4_batch_b_guild_verification.png",
    )

    # Compute cross-task summary table
    cross_task_roles: list[dict[str, Any]] = []
    for u in range(masker.topology.num_units):
        layer, head = masker.topology.to_layer_unit(u)
        roles = {t: stage2_reports[t].role_by_unit[u] for t in ("induction", "ioi", "prose")}
        active_on = [t for t, r in roles.items() if r != "unused"]
        cross_task_roles.append(
            {
                "unit": u,
                "label": masker.topology.label(u),
                "layer": layer,
                "head": head,
                "roles": roles,
                "active_tasks": active_on,
                "num_active_tasks": len(active_on),
            }
        )

    elapsed = time.perf_counter() - t_start
    summary = {
        "experiment": "phase1_gpt2_small_head_ecology_census",
        "model": "gpt2 (12 layers x 12 heads = 144 heads)",
        "device": torch.cuda.get_device_name(0),
        "hf_home": str(hf_root),
        "seed": args.seed,
        "search_budget_per_task": args.search_budget,
        "knockout_budget_per_clamp": args.knockout_budget,
        "elapsed_seconds": elapsed,
        "step0_gate": {t: r.to_dict() for t, r in step0_reports.items()},
        "mean_vs_zero_layer0_shock": layer0_ablation_comparison,
        "stage1_search_summary": {
            t: {
                "map_elites_occupied_bins": len(map_elites_results[t].archive),
                "map_elites_capacity": map_elites_results[t].archive.capacity,
                "map_elites_sparsest_95": (
                    None
                    if map_elites_results[t].archive.sparsest_working(
                        calibrations_a[t].raw_for_retention(0.95)
                    )
                    is None
                    else map_elites_results[t]
                    .archive.sparsest_working(calibrations_a[t].raw_for_retention(0.95))
                    .active_units
                ),
                "random_occupied_bins": len(random_results[t].archive),
                "random_sparsest_95": (
                    None
                    if random_results[t].archive.sparsest_working(
                        calibrations_a[t].raw_for_retention(0.95)
                    )
                    is None
                    else random_results[t]
                    .archive.sparsest_working(calibrations_a[t].raw_for_retention(0.95))
                    .active_units
                ),
                "candidates": stage1_candidates[t].to_dict(),
            }
            for t in ("induction", "ioi", "prose")
        },
        "stage2_batch_b_verification": {t: r.to_dict() for t, r in stage2_reports.items()},
        "published_circuit_calibration": calibration_check,
        "cross_task_head_table": cross_task_roles,
        "figures": {
            "per_task_maps": {k: str(v) for k, v in map_paths.items()},
            "cross_task_overlap": str(overlap_path),
            "sparsity_frontiers": str(sparsity_path),
            "batch_b_guild_verification": str(guild_bar_path),
        },
    }

    summary_path = args.run_dir / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for t in ("induction", "ioi", "prose"):
        (args.run_dir / f"archive_map_elites_{t}.json").write_text(
            json.dumps(map_elites_results[t].archive.to_records(), indent=2),
            encoding="utf-8",
        )
        (args.run_dir / f"archive_random_{t}.json").write_text(
            json.dumps(random_results[t].archive.to_records(), indent=2),
            encoding="utf-8",
        )

    print(f"\n[Done] Phase 1 census completed in {elapsed:.1f}s -> {summary_path}")


if __name__ == "__main__":
    main()
