"""Stage A1, A2, A3 re-evaluation of existing GPT-2 and 45M checkpoints (ZERO new training).

Outputs durable JSON to ``/mnt/backup/models/census-runs/stage-a-microscope/stage_a_gpt2_45m.json``.
"""

from __future__ import annotations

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

from head_census.analytics.pairwise import (  # noqa: E402
    compute_all_pairs_top_k,
    diagnose_candidate_backup_group,
)
from head_census.core.archive import MAPElitesArchive  # noqa: E402
from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore  # noqa: E402
from head_census.core.search import (  # noqa: E402
    ClampedKnockoutExplorer,
    run_sequential_backward_greedy,
    static_one_shot_loo,
)
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.gpt2 import GPT2HeadMasker, load_gpt2_small  # noqa: E402
from head_census.models.tiny_gpt import (  # noqa: E402
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.induction import GPT2InductionEvaluator, build_induction_splits  # noqa: E402
from head_census.tasks.ioi import GPT2IOIEvaluator, build_ioi_splits  # noqa: E402
from head_census.tasks.prose import GPT2ProseEvaluator, build_wikitext2_splits  # noqa: E402
from head_census.verifier.guild_verifier import (  # noqa: E402
    DirectGuildVerifier,
    raw_unit_for_task,
)


def _all_solo_scan(
    ev: MaskEvaluator,
    cal: CalibrationStats,
    intact: MaskScore,
    *,
    single_bar_drop: float = 0.08,
) -> tuple[list[MaskScore], dict[str, Any]]:
    """Run all N single-head knockouts and apply ONE uniform single-bar essentiality rule."""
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
    summary = {
        "raw_unit": raw_unit,
        "intact_score_b": float(intact.score),
        "intact_metrics_b": dict(intact.metrics),
        "dynamic_range_b": float(cal.dynamic_range),
        "noise_sd": float(cal.noise_sd),
        "single_bar_drop_threshold": round(eff_bar, 5),
        "essential_count": len(essential),
        "essential_labels": [r["label"] for r in essential],
        "essential_details": essential,
        "top20_by_raw_drop": rows_sorted[:20],
        "all_heads": rows,
    }
    return scores, summary


def _eval_unused_raw(
    ev: MaskEvaluator,
    cal: CalibrationStats,
    intact: MaskScore,
    unused_units: list[int],
) -> dict[str, Any]:
    m = ev.all_on_mask()
    if unused_units:
        m[unused_units] = 0
    ms = ev.evaluate(m)
    ret = cal.normalize(ms.score)
    return {
        "num_unused": len(unused_units),
        "raw_unit": raw_unit_for_task(ev.task_name),
        "retention_b": round(ret, 5),
        "raw_drop_b": round(float(intact.score - ms.score), 5),
        "intact_metrics_b": dict(intact.metrics),
        "unused_metrics_b": dict(ms.metrics),
    }


def _reconstruct_archive(records: list[dict[str, Any]], topo) -> MAPElitesArchive:
    arc = MAPElitesArchive(topo, num_depth_bins=6)
    for rec in records:
        m = np.zeros(topo.num_units, dtype=np.int8)
        m[rec["active_indices"]] = 1
        arc.offer(m, MaskScore(score=float(rec["score"]), metrics=rec.get("metrics", {})), eval_step=int(rec.get("eval_step", 1)))
    return arc


def _run_gpt2_stage_a(device: torch.device, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n================ [Stage A | GPT-2 small] ================", flush=True)
    model, tokenizer = load_gpt2_small(device=device, dtype=torch.float32)
    masker = GPT2HeadMasker(model, ablation_mode="zero")

    # Exact Phase 1 seed=20261209 splits
    p1_dir = Path("/mnt/backup/models/census-runs/phase1-gpt2-small")
    p1_summary = json.loads((p1_dir / "phase1_summary.json").read_text(encoding="utf-8"))

    master_rng = np.random.default_rng(20261209)
    split_rng, _, _ = master_rng.spawn(3)
    pr_rng, ind_rng, ioi_rng = split_rng.spawn(3)

    prose_corpus = build_wikitext2_splits(
        tokenizer, pr_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    cal_ids = prose_corpus.calibration_batch.input_ids
    cal_batches = [cal_ids[i : i + 32] for i in range(0, cal_ids.shape[0], 32)]
    masker.calibrate_means(cal_batches)
    masker.set_ablation_mode("mean")

    induction_splits = build_induction_splits(
        vocab_size=int(model.config.vocab_size),
        bos_token_id=int(tokenizer.eos_token_id),
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )
    ioi_splits = build_ioi_splits(tokenizer, ioi_rng, batch_size=160, num_noise_batches=10)

    task_specs = [
        ("induction", induction_splits, lambda b: GPT2InductionEvaluator(masker, b, mask_chunk_size=16)),
        ("ioi", ioi_splits, lambda b: GPT2IOIEvaluator(masker, b, mask_chunk_size=16)),
        ("prose", prose_corpus.eval_splits, lambda b: GPT2ProseEvaluator(masker, b, mask_chunk_size=8)),
    ]

    rng = np.random.default_rng(20261210)
    tasks_out: dict[str, Any] = {}

    for task_name, splits, ev_factory in task_specs:
        t_task = time.perf_counter()
        print(f"\n--- [GPT-2 | {task_name.upper()}] ---", flush=True)
        noise_sd = float(p1_summary["step0_gate"][task_name]["noise_intact_sd"])

        ev_a = ev_factory(splits.batch_a)
        intact_a = ev_a.evaluate(ev_a.all_on_mask())
        floor_a = ev_a.evaluate(ev_a.all_off_mask())
        cal_a = CalibrationStats(intact_score=intact_a.score, floor_score=floor_a.score, noise_sd=noise_sd)

        ev_b = ev_factory(splits.batch_b)
        intact_b = ev_b.evaluate(ev_b.all_on_mask())
        floor_b = ev_b.evaluate(ev_b.all_off_mask())
        cal_b = CalibrationStats(intact_score=intact_b.score, floor_score=floor_b.score, noise_sd=noise_sd)

        # A1: Unified raw-unit solo scan & single-bar essentiality + unused raw cost
        all_solo_b, a1_solo = _all_solo_scan(ev_b, cal_b, intact_b, single_bar_drop=0.08)
        old_s1 = p1_summary["stage1_search_summary"][task_name]["candidates"]
        old_s2 = p1_summary["stage2_batch_b_verification"][task_name]
        unused_raw = _eval_unused_raw(ev_b, cal_b, intact_b, old_s1["candidate_unused"])

        print(
            f"  [A1] Essential (single bar >=8pp): {a1_solo['essential_count']} -> {a1_solo['essential_labels']}",
            flush=True,
        )
        print(
            f"  [A1] Unused ({unused_raw['num_unused']} heads): R_B={100*unused_raw['retention_b']:.1f}% | "
            f"raw_drop={unused_raw['raw_drop_b']:.4f} {unused_raw['raw_unit']} | "
            f"acc={unused_raw['unused_metrics_b'].get('accuracy', float('nan')):.4f} "
            f"(intact={unused_raw['intact_metrics_b'].get('accuracy', float('nan')):.4f}) | "
            f"top1_agree={unused_raw['unused_metrics_b'].get('top1_agreement', float('nan')):.4f} | "
            f"ppl={unused_raw['unused_metrics_b'].get('ppl', float('nan')):.2f} "
            f"(intact={unused_raw['intact_metrics_b'].get('ppl', float('nan')):.2f})",
            flush=True,
        )

        # A2: Exact all-pairs top-20 (190 passes) on Batch B in nats AND logits
        min_syn_nats = 0.05 if task_name != "induction" else 0.15
        min_syn_logits = 0.20 if task_name != "prose" else 0.10
        all_pairs_top20 = compute_all_pairs_top_k(
            ev_b,
            cal_b,
            intact_b,
            all_solo_b,
            top_k=20,
            max_group_size=6,
            min_pair_synergy_nats=min_syn_nats,
            min_pair_synergy_logits=min_syn_logits,
        )
        print(
            f"  [A2] All-pairs top-20 ({all_pairs_top20.num_pair_evals} passes) | "
            f"top nats pair={all_pairs_top20.top_pairs('nats', 1)[0]['pair']} "
            f"(syn={all_pairs_top20.top_pairs('nats', 1)[0]['synergy']:.3f} nats) | "
            f"top logit pair={all_pairs_top20.top_pairs('logits', 1)[0]['pair']} "
            f"(syn={all_pairs_top20.top_pairs('logits', 1)[0]['synergy']:.3f} logits)",
            flush=True,
        )

        # Diagnose all saved Phase 1 candidate backup groups with matched-solo-drop controls
        group_diags = []
        for g_units in old_s1["candidate_guilds"]:
            diag = diagnose_candidate_backup_group(
                ev_b, cal_b, intact_b, all_solo_b, g_units, num_controls=20, rng=rng
            )
            group_diags.append(diag)
            mc = diag["matched_solo_drop_control"]
            print(
                f"  [A2 Group] {diag['labels']} (k={diag['size']}, span=L{min(diag['layers'])}-L{max(diag['layers'])}) -> "
                f"class={diag['classification']} | syn_nats={diag['synergy_nats']:.3f} "
                f"(ratio={diag['synergy_ratio_nats']}x, wins={mc['wins_synergy_raw']}/20) | "
                f"syn_logits={diag['synergy_logits']:.3f} "
                f"(ratio={diag['synergy_ratio_logits']}x, wins={mc['wins_synergy_logit']}/20) | "
                f"keep1_sym={diag['keep1_recovery_symmetry']:.2f}",
                flush=True,
            )

        # Also diagnose bounded clusters from the all-pairs top-20 matrix (nats & logits)
        cluster_diags = []
        seen_cl = {tuple(sorted(g)) for g in old_s1["candidate_guilds"]}
        for cl in (all_pairs_top20.clusters_nats[:3] + all_pairs_top20.clusters_logits[:3]):
            key = tuple(sorted(cl.units))
            if key not in seen_cl:
                seen_cl.add(key)
                cluster_diags.append(
                    diagnose_candidate_backup_group(
                        ev_b, cal_b, intact_b, all_solo_b, cl.units, num_controls=20, rng=rng
                    )
                )

        # A3: Static One-Shot LOO vs Sequential Backward Greedy vs saved MAP-Elites m*
        m_star_idx = old_s1["minimal_working_indices"]
        k_star = len(m_star_idx)
        m_star_mask = np.zeros(ev_b.num_units, dtype=np.int8)
        m_star_mask[m_star_idx] = 1
        m_star_a = ev_a.evaluate(m_star_mask)
        m_star_b = ev_b.evaluate(m_star_mask)

        static_loo = static_one_shot_loo(
            ev_a,
            cal_a,
            working_retention=0.95,
            evaluator_b=ev_b,
            calibration_b=cal_b,
            eval_k_on_b=[k_star],
            evaluate_full_curve_a=True,
            evaluate_full_curve_b=True,
        )
        t_sbg = time.perf_counter()
        sbg = run_sequential_backward_greedy(
            ev_a,
            cal_a,
            working_retention=0.95,
            evaluator_b=ev_b,
            calibration_b=cal_b,
            eval_k_on_b=[k_star],
            evaluate_full_curve_b=True,
        )
        sbg_sec = time.perf_counter() - t_sbg

        st_at_k = static_loo.matched_k_points[k_star]
        sbg_at_k = sbg.matched_k_points[k_star]
        st_k95 = static_loo.sparsest_working_k_a
        sbg_k95 = sbg.sparsest_working_k_a
        st_at_k95 = static_loo.matched_k_points[st_k95] if st_k95 is not None else None
        sbg_at_k95 = sbg.matched_k_points[sbg_k95] if sbg_k95 is not None else None

        print(
            f"  [A3] At k*={k_star}: MAP-Elites R_B={100*cal_b.normalize(m_star_b.score):.1f}% | "
            f"SeqBackGreedy R_B={100*(sbg_at_k.retention_b or 0.0):.1f}% | "
            f"StaticLOO R_B={100*(st_at_k.retention_b or 0.0):.1f}% || "
            f"k95(A): ME={k_star}, SBG={sbg_k95} (R_B={100*(sbg_at_k95.retention_b if sbg_at_k95 else 0.0):.1f}%), "
            f"Static={st_k95} (R_B={100*(st_at_k95.retention_b if st_at_k95 else 0.0):.1f}%) [{sbg_sec:.1f}s]",
            flush=True,
        )

        # Compact key sparsity points on Batch B for clean reporting
        sample_ks = sorted({k_star, 5, 10, 15, 20, 25, 30, 40, 60, 80, 100, st_k95 or k_star, sbg_k95 or k_star})
        sbg_curve_summary = [
            {
                "k": pt.k,
                "retention_a": round(pt.retention_a, 5),
                "retention_b": None if pt.retention_b is None else round(pt.retention_b, 5),
                "score_b": pt.score_b,
                "metrics_b": pt.metrics_b,
            }
            for pt in sbg.curve
            if pt.k in sample_ks
        ]
        static_curve_summary = [
            {
                "k": pt.k,
                "retention_a": round(pt.retention_a, 5),
                "retention_b": None if pt.retention_b is None else round(pt.retention_b, 5),
                "score_b": pt.score_b,
                "metrics_b": pt.metrics_b,
            }
            for pt in static_loo.curve
            if pt.k in sample_ks
        ]

        tasks_out[task_name] = {
            "a1_solo_single_bar": a1_solo,
            "a1_old_essential_labels": [k["label"] for k in old_s2["keystones"] if k["verified"]],
            "a1_unused_raw_cost": unused_raw,
            "a2_all_pairs_top20": all_pairs_top20.to_dict(),
            "a2_saved_group_diagnostics": group_diags,
            "a2_top20_cluster_diagnostics": cluster_diags,
            "a3_search_benchmark": {
                "k_star_map_elites": k_star,
                "map_elites_at_k_star": {
                    "retention_a": round(cal_a.normalize(m_star_a.score), 5),
                    "retention_b": round(cal_b.normalize(m_star_b.score), 5),
                    "score_b": float(m_star_b.score),
                    "metrics_b": m_star_b.metrics,
                },
                "static_one_shot_loo": {
                    "sparsest_k95_a": st_k95,
                    "at_k_star": st_at_k.to_dict(),
                    "at_k95_a": None if st_at_k95 is None else st_at_k95.to_dict(),
                    "sample_curve": static_curve_summary,
                },
                "sequential_backward_greedy": {
                    "sparsest_k95_a": sbg_k95,
                    "evaluations_used_a": sbg.evaluations_used_a,
                    "at_k_star": sbg_at_k.to_dict(),
                    "at_k95_a": None if sbg_at_k95 is None else sbg_at_k95.to_dict(),
                    "sample_curve": sbg_curve_summary,
                },
            },
            "elapsed_sec": round(time.perf_counter() - t_task, 2),
        }
        del ev_a, ev_b
        torch.cuda.empty_cache()

    # A2 verification: re-run bounded clustering (k <= 6) on Phase 1 seed=101 IOI!
    print("\n--- [GPT-2 | IOI seed=101 Bounded Clustering Verification] ---", flush=True)
    p1_101_dir = Path("/mnt/backup/models/census-runs/phase1-gpt2-small-seed101")
    p1_101 = json.loads((p1_101_dir / "phase1_summary.json").read_text(encoding="utf-8"))
    arc_101_rec = json.loads((p1_101_dir / "archive_map_elites_ioi.json").read_text(encoding="utf-8"))

    rng101 = np.random.default_rng(101)
    sp101, sr101, vr101 = rng101.spawn(3)
    pr101, ind101, ioi101 = sp101.spawn(3)
    prose101 = build_wikitext2_splits(
        tokenizer, pr101, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    cal101 = [prose101.calibration_batch.input_ids[i : i + 32] for i in range(0, 128, 32)]
    masker.calibrate_means(cal101)
    masker.set_ablation_mode("mean")
    ioi_splits_101 = build_ioi_splits(tokenizer, ioi101, batch_size=160, num_noise_batches=10)
    ev101_a = GPT2IOIEvaluator(masker, ioi_splits_101.batch_a, mask_chunk_size=16)
    ev101_b = GPT2IOIEvaluator(masker, ioi_splits_101.batch_b, mask_chunk_size=16)
    noise101 = float(p1_101["step0_gate"]["ioi"]["noise_intact_sd"])
    cal101_a = CalibrationStats(
        intact_score=ev101_a.evaluate(ev101_a.all_on_mask()).score,
        floor_score=ev101_a.evaluate(ev101_a.all_off_mask()).score,
        noise_sd=noise101,
    )
    arc101 = _reconstruct_archive(arc_101_rec, masker.topology)
    explorer101 = ClampedKnockoutExplorer(
        ev101_a, cal101_a, working_retention=0.95, knockout_search_budget=56, max_guild_size=6
    )
    _, _, ko101_rng = sr101.spawn(3)[1].spawn(3)
    cand101 = explorer101.explore(arc101, ko101_rng)
    ver101 = DirectGuildVerifier(ev101_b, step0_noise_sd=noise101, num_random_controls=20)
    rep101 = ver101.verify(cand101, vr101.spawn(3)[1])
    ioi_101_fix = {
        "old_candidate_guilds": p1_101["stage1_search_summary"]["ioi"]["candidates"]["candidate_guilds"],
        "old_verified_guilds": [g["labels"] for g in p1_101["stage2_batch_b_verification"]["ioi"]["guilds"] if g["verified"]],
        "new_candidate_guilds": [[masker.topology.label(u) for u in g] for g in cand101.candidate_guilds],
        "new_max_candidate_size": max((len(g) for g in cand101.candidate_guilds), default=0),
        "new_verified_essential": [k.label for k in rep101.verified_keystones],
        "new_verified_guilds": [
            {
                "labels": list(g.labels),
                "size": g.size,
                "joint_raw_drop_logits": round(g.joint_raw_drop_b, 4),
                "synergy_raw_logits": round(g.synergy_raw_b, 4),
                "wins_vs_random_k": g.wins_vs_random_k,
            }
            for g in rep101.verified_guilds
        ],
    }
    print(
        f"  [IOI seed=101] Old cand sizes={[len(g) for g in ioi_101_fix['old_candidate_guilds']]} "
        f"(verified={len(ioi_101_fix['old_verified_guilds'])}) -> "
        f"New cand groups={ioi_101_fix['new_candidate_guilds']} "
        f"(max_k={ioi_101_fix['new_max_candidate_size']}, verified={len(ioi_101_fix['new_verified_guilds'])})",
        flush=True,
    )

    masker.remove_hooks()
    del masker, model, ev101_a, ev101_b
    torch.cuda.empty_cache()
    return {
        "tasks": tasks_out,
        "ioi_seed101_bounded_clustering_fix": ioi_101_fix,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _run_45m_stage_a(device: torch.device) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n================ [Stage A | 45M AdamW & Muon] ================", flush=True)
    hf_root = enforce_hf_home()
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))

    # Exact Phase 2 seed=20261209 splits
    p2_dir = Path("/mnt/backup/models/census-runs/phase2-45m")
    p2_summary = json.loads((p2_dir / "phase2_census_summary.json").read_text(encoding="utf-8"))

    master_rng = np.random.default_rng(20261209)
    split_rng, _ = master_rng.spawn(2)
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

    rng = np.random.default_rng(20261211)
    optimizers_out: dict[str, Any] = {}

    for opt_name in ("adamw", "muon"):
        ckpt_path = p2_dir / "checkpoints" / opt_name / "step_010000.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = TinyGPTConfig(**ckpt["config"])
        model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        masker = TinyGPTHeadMasker(model, ablation_mode="zero")
        masker.calibrate_means(cal_batches)
        masker.set_ablation_mode("mean")

        p2_final = [r for r in p2_summary["optimizers"][opt_name] if int(r["step"]) == 10000][0]
        opt_tasks: dict[str, Any] = {}

        for task_name, splits, ev_factory in [
            ("induction", induction_splits, lambda b: TinyGPTInductionEvaluator(masker, b, mask_chunk_size=16)),
            ("prose", prose_corpus.eval_splits, lambda b: TinyGPTProseEvaluator(masker, b, mask_chunk_size=8)),
        ]:
            print(f"\n--- [45M {opt_name.upper()} step=10000 | {task_name.upper()}] ---", flush=True)
            old_t = p2_final["tasks"][task_name]
            noise_sd = float(old_t["step0_gate"]["noise_intact_sd"])

            ev_a = ev_factory(splits.batch_a)
            intact_a = ev_a.evaluate(ev_a.all_on_mask())
            floor_a = ev_a.evaluate(ev_a.all_off_mask())
            cal_a = CalibrationStats(intact_score=intact_a.score, floor_score=floor_a.score, noise_sd=noise_sd)

            ev_b = ev_factory(splits.batch_b)
            intact_b = ev_b.evaluate(ev_b.all_on_mask())
            floor_b = ev_b.evaluate(ev_b.all_off_mask())
            cal_b = CalibrationStats(intact_score=intact_b.score, floor_score=floor_b.score, noise_sd=noise_sd)

            # A1
            all_solo_b, a1_solo = _all_solo_scan(ev_b, cal_b, intact_b, single_bar_drop=0.08)
            old_s1 = old_t["stage1"]["candidates"]
            old_s2 = old_t["stage2_batch_b"]
            unused_raw = _eval_unused_raw(ev_b, cal_b, intact_b, old_s1["candidate_unused"])

            print(
                f"  [A1] Essential (single bar): {a1_solo['essential_count']} -> {a1_solo['essential_labels']} "
                f"(old: {[k['label'] for k in old_s2['keystones'] if k['verified']]})",
                flush=True,
            )
            print(
                f"  [A1] Unused ({unused_raw['num_unused']} heads): R_B={100*unused_raw['retention_b']:.1f}% | "
                f"raw_drop={unused_raw['raw_drop_b']:.4f} nats | "
                f"acc={unused_raw['unused_metrics_b'].get('accuracy', float('nan')):.4f} "
                f"(intact={unused_raw['intact_metrics_b'].get('accuracy', float('nan')):.4f}) | "
                f"top1={unused_raw['unused_metrics_b'].get('top1_agreement', float('nan')):.4f} | "
                f"ppl={unused_raw['unused_metrics_b'].get('ppl', float('nan')):.2f} "
                f"(intact={unused_raw['intact_metrics_b'].get('ppl', float('nan')):.2f})",
                flush=True,
            )

            # A2: Exact all-pairs top-20 (190 passes) on Batch B in nats AND logits
            ap = compute_all_pairs_top_k(
                ev_b,
                cal_b,
                intact_b,
                all_solo_b,
                top_k=20,
                max_group_size=6,
                min_pair_synergy_nats=0.15 if task_name == "induction" else 0.08,
                min_pair_synergy_logits=0.25 if task_name == "induction" else 0.15,
            )

            group_diags = []
            for g_units in old_s1["candidate_guilds"]:
                diag = diagnose_candidate_backup_group(
                    ev_b, cal_b, intact_b, all_solo_b, g_units, num_controls=20, rng=rng
                )
                group_diags.append(diag)
                mc = diag["matched_solo_drop_control"]
                print(
                    f"  [A2 Group] {diag['labels']} (k={diag['size']}) -> class={diag['classification']} | "
                    f"j_drop={100*diag['joint_drop_ret']:.1f}% ({diag['joint_drop_nats']:.2f} nats) | "
                    f"syn_nats={diag['synergy_nats']:.2f} (wins={mc['wins_synergy_raw']}/20) | "
                    f"syn_logits={diag['synergy_logits']:.2f} (wins={mc['wins_synergy_logit']}/20)",
                    flush=True,
                )

            # A3: Static One-Shot LOO vs Sequential Backward Greedy vs MAP-Elites m*
            m_star_idx = old_s1["minimal_working_indices"]
            k_star = len(m_star_idx)
            m_star_mask = np.zeros(ev_b.num_units, dtype=np.int8)
            m_star_mask[m_star_idx] = 1
            m_star_a = ev_a.evaluate(m_star_mask)
            m_star_b = ev_b.evaluate(m_star_mask)

            static_loo = static_one_shot_loo(
                ev_a,
                cal_a,
                working_retention=0.95,
                evaluator_b=ev_b,
                calibration_b=cal_b,
                eval_k_on_b=[k_star],
                evaluate_full_curve_a=True,
                evaluate_full_curve_b=True,
            )
            sbg = run_sequential_backward_greedy(
                ev_a,
                cal_a,
                working_retention=0.95,
                evaluator_b=ev_b,
                calibration_b=cal_b,
                eval_k_on_b=[k_star],
                evaluate_full_curve_b=True,
            )
            st_at_k = static_loo.matched_k_points[k_star]
            sbg_at_k = sbg.matched_k_points[k_star]
            st_k95 = static_loo.sparsest_working_k_a
            sbg_k95 = sbg.sparsest_working_k_a
            st_at_k95 = static_loo.matched_k_points[st_k95] if st_k95 is not None else None
            sbg_at_k95 = sbg.matched_k_points[sbg_k95] if sbg_k95 is not None else None

            print(
                f"  [A3] At k*={k_star}: MAP-Elites R_B={100*cal_b.normalize(m_star_b.score):.1f}% | "
                f"SeqBackGreedy R_B={100*(sbg_at_k.retention_b or 0.0):.1f}% | "
                f"StaticLOO R_B={100*(st_at_k.retention_b or 0.0):.1f}% || "
                f"k95(A): ME={k_star}, SBG={sbg_k95} (R_B={100*(sbg_at_k95.retention_b if sbg_at_k95 else 0.0):.1f}%), "
                f"Static={st_k95} (R_B={100*(st_at_k95.retention_b if st_at_k95 else 0.0):.1f}%)",
                flush=True,
            )

            opt_tasks[task_name] = {
                "a1_solo_single_bar": a1_solo,
                "a1_old_essential_labels": [k["label"] for k in old_s2["keystones"] if k["verified"]],
                "a1_unused_raw_cost": unused_raw,
                "a2_all_pairs_top20": ap.to_dict(),
                "a2_saved_group_diagnostics": group_diags,
                "a3_search_benchmark": {
                    "k_star_map_elites": k_star,
                    "map_elites_at_k_star": {
                        "retention_a": round(cal_a.normalize(m_star_a.score), 5),
                        "retention_b": round(cal_b.normalize(m_star_b.score), 5),
                        "score_b": float(m_star_b.score),
                        "metrics_b": m_star_b.metrics,
                    },
                    "static_one_shot_loo": {
                        "sparsest_k95_a": st_k95,
                        "at_k_star": st_at_k.to_dict(),
                        "at_k95_a": None if st_at_k95 is None else st_at_k95.to_dict(),
                    },
                    "sequential_backward_greedy": {
                        "sparsest_k95_a": sbg_k95,
                        "evaluations_used_a": sbg.evaluations_used_a,
                        "at_k_star": sbg_at_k.to_dict(),
                        "at_k95_a": None if sbg_at_k95 is None else sbg_at_k95.to_dict(),
                    },
                },
            }
            del ev_a, ev_b
            torch.cuda.empty_cache()

        optimizers_out[opt_name] = opt_tasks
        masker.remove_hooks()
        del masker, model, ckpt
        torch.cuda.empty_cache()

    # Also check A1 single-bar across AdamW seed=20261209 Prose trajectory (steps 2500, 5000, 7500, 10000)
    # AND across multiseed final checkpoints (seed_102, seed_103) on Prose!
    print("\n--- [45M A1 Trajectory & Multiseed Single-Bar Audit] ---", flush=True)
    l0h5_traj: list[dict[str, Any]] = []
    for step in (2500, 5000, 7500, 10000):
        cp = p2_dir / "checkpoints" / "adamw" / f"step_{step:06d}.pt"
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        m = TinyGPT(TinyGPTConfig(**ck["config"])).to(device=device, dtype=torch.float32)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        mk = TinyGPTHeadMasker(m, ablation_mode="zero")
        mk.calibrate_means(cal_batches)
        mk.set_ablation_mode("mean")
        ev_p = TinyGPTProseEvaluator(mk, prose_corpus.eval_splits.batch_b, mask_chunk_size=8)
        intact_p = ev_p.evaluate(ev_p.all_on_mask())
        floor_p = ev_p.evaluate(ev_p.all_off_mask())
        p2_rec = [r for r in p2_summary["optimizers"]["adamw"] if int(r["step"]) == step][0]
        nsd = float(p2_rec["tasks"]["prose"]["step0_gate"]["noise_intact_sd"])
        cal_p = CalibrationStats(intact_score=intact_p.score, floor_score=floor_p.score, noise_sd=nsd)
        _, solo_p = _all_solo_scan(ev_p, cal_p, intact_p, single_bar_drop=0.08)
        h5 = solo_p["all_heads"][5]  # L0H5
        old_role = p2_rec["tasks"]["prose"]["stage2_batch_b"]["role_by_unit"]["5"]
        l0h5_traj.append(
            {
                "step": step,
                "l0h5_drop_ret_b": h5["drop_retention_b"],
                "l0h5_raw_drop_nats": h5["raw_drop_b"],
                "l0h5_ppl_ratio": round(h5["ppl_b"] / intact_p.metrics["ppl"], 3),
                "l0h5_old_role": old_role,
                "l0h5_new_single_bar_essential": h5["is_essential_single_bar"],
                "total_single_bar_essential_prose": solo_p["essential_count"],
                "essential_labels_prose": solo_p["essential_labels"],
            }
        )
        print(
            f"  [AdamW Prose step={step:5d}] L0H5 drop={100*h5['drop_retention_b']:5.1f}pp "
            f"({h5['raw_drop_b']:.3f} nats, {h5['ppl_b']/intact_p.metrics['ppl']:.2f}x PPL) | "
            f"old_role={old_role:12s} -> new_essential={h5['is_essential_single_bar']} | "
            f"all_ess={solo_p['essential_labels']}",
            flush=True,
        )
        mk.remove_hooks()
        del mk, m, ev_p
        torch.cuda.empty_cache()

    # Check multiseed final checkpoints (seed_102, seed_103) Prose & Induction single-bar essentiality
    multiseed_final: dict[str, Any] = {}
    p2b_root = Path("/mnt/backup/models/census-runs/phase2b-45m")
    for s_name in ("seed_102", "seed_103"):
        multiseed_final[s_name] = {}
        for opt_name in ("adamw", "muon"):
            cp = p2b_root / s_name / "checkpoints" / opt_name / "step_010000.pt"
            if not cp.exists():
                continue
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            m = TinyGPT(TinyGPTConfig(**ck["config"])).to(device=device, dtype=torch.float32)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            mk = TinyGPTHeadMasker(m, ablation_mode="zero")
            mk.calibrate_means(cal_batches)
            mk.set_ablation_mode("mean")
            rec_opt: dict[str, Any] = {}
            for tname, ev_fn in [
                ("induction", lambda: TinyGPTInductionEvaluator(mk, induction_splits.batch_b, mask_chunk_size=16)),
                ("prose", lambda: TinyGPTProseEvaluator(mk, prose_corpus.eval_splits.batch_b, mask_chunk_size=8)),
            ]:
                ev_t = ev_fn()
                int_t = ev_t.evaluate(ev_t.all_on_mask())
                fl_t = ev_t.evaluate(ev_t.all_off_mask())
                # Use step0 noise from phase2 seed 20261209 as conservative floor (tiny on batch B)
                cal_t = CalibrationStats(intact_score=int_t.score, floor_score=fl_t.score, noise_sd=0.01)
                _, solo_t = _all_solo_scan(ev_t, cal_t, int_t, single_bar_drop=0.08)
                rec_opt[tname] = {
                    "essential_count": solo_t["essential_count"],
                    "essential_labels": solo_t["essential_labels"],
                    "top3": solo_t["top20_by_raw_drop"][:3],
                }
                del ev_t
            multiseed_final[s_name][opt_name] = rec_opt
            print(
                f"  [Multiseed {s_name} {opt_name:5s}] IND ess={rec_opt['induction']['essential_labels']} | "
                f"PRO ess={rec_opt['prose']['essential_labels']}",
                flush=True,
            )
            mk.remove_hooks()
            del mk, m
            torch.cuda.empty_cache()

    return {
        "final_checkpoints_seed20261209": optimizers_out,
        "adamw_prose_l0h5_trajectory": l0h5_traj,
        "multiseed_final_single_bar": multiseed_final,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    out_dir = Path("/mnt/backup/models/census-runs/stage-a-microscope")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})", flush=True)

    payload: dict[str, Any] = {
        "experiment": "stage_a_microscope_fixes_gpt2_and_45m",
        "device": torch.cuda.get_device_name(0),
        "gpt2_small": _run_gpt2_stage_a(device, out_dir),
        "tiny_45m": _run_45m_stage_a(device),
    }
    payload["elapsed_seconds"] = round(time.perf_counter() - t_all, 2)
    out_path = out_dir / "stage_a_gpt2_45m.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Done] Stage A1/A2/A3 completed in {payload['elapsed_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
