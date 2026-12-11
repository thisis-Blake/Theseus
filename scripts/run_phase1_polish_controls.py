"""Part A Polish Controls on GPT-2 small (Phase 1 reviewer catches).

Runs strictly on RTX 4090 (CUDA_VISIBLE_DEVICES=1) using the exact Phase 1 Batch A / Batch B
splits (seed 20261209) plus a fresh second IOI seed (seed 20261210):
  1. Tighter Prose Guild conditional control: drop(L0H1 + L1H10 + L1H11) vs.
     20 draws of drop(L0H1 + 2 random non-guild non-universal heads) on Batch B
     (plus conditional controls for all 4 verified Phase 1 guilds).
  2. IOI 130.6% unused-bulk decomposition on Phase 1 Batch B AND a second fresh IOI seed:
     - drop ONLY L10H7 + L11H10 (Negative Name Movers)
     - drop the other 111 unused heads while keeping L10H7 + L11H10 ON
     - drop all 113 unused heads (re-verifying Phase 1)
  3. Greedy single-head LOO importance baseline on all 3 tasks (Induction, IOI, Prose):
     - Rank heads by single-head LOO drop on Batch A
     - Keep top-k matching MAP-Elites minimal skeleton size (k = 29, 24, 85)
     - Compare Batch B retention across MAP-Elites m*, Greedy LOO top-k, and Random Search.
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

from head_census.core.interfaces import CalibrationStats  # noqa: E402
from head_census.core.search import static_one_shot_loo  # noqa: E402
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.gpt2 import GPT2HeadMasker, load_gpt2_small  # noqa: E402
from head_census.tasks.induction import (  # noqa: E402
    GPT2InductionEvaluator,
    build_induction_splits,
)
from head_census.tasks.ioi import GPT2IOIEvaluator, build_ioi_splits  # noqa: E402
from head_census.tasks.prose import GPT2ProseEvaluator, build_wikitext2_splits  # noqa: E402
from head_census.verifier.guild_verifier import run_conditional_guild_control  # noqa: E402

UNIVERSAL_HEAD_LABELS = (
    "L0H1",
    "L0H3",
    "L0H9",
    "L0H10",
    "L1H5",
    "L2H11",
    "L4H11",
    "L6H3",
    "L6H7",
    "L6H9",
)


def _best_archive_mask_at_or_below_k(
    archive_path: Path,
    k: int,
    num_units: int,
) -> tuple[np.ndarray | None, int | None, float | None]:
    """Load the highest-Batch-A-score mask in an archive with active_units <= k (preferring == k)."""
    records = json.loads(archive_path.read_text(encoding="utf-8"))
    exact = [r for r in records if int(r["active_units"]) == k]
    pool = exact if exact else [r for r in records if int(r["active_units"]) <= k]
    if not pool:
        return None, None, None
    best = max(pool, key=lambda r: float(r["score"]))
    m = np.zeros(num_units, dtype=np.int8)
    m[best["active_indices"]] = 1
    return m, int(best["active_units"]), float(best["score"])


def _sparsest_working_archive_mask(
    archive_path: Path,
    min_score_a: float,
    num_units: int,
) -> tuple[np.ndarray | None, int | None, float | None]:
    records = json.loads(archive_path.read_text(encoding="utf-8"))
    working = [r for r in records if float(r["score"]) >= min_score_a]
    if not working:
        return None, None, None
    best = min(working, key=lambda r: (int(r["active_units"]), -float(r["score"])))
    m = np.zeros(num_units, dtype=np.int8)
    m[best["active_indices"]] = 1
    return m, int(best["active_units"]), float(best["score"])


def main() -> None:
    t0 = time.perf_counter()
    run_dir = Path("/mnt/backup/models/census-runs/phase1-gpt2-small")
    summary_path = run_dir / "phase1_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    seed = int(summary["seed"])

    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    print(f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})")

    model, tokenizer = load_gpt2_small(device=device, dtype=torch.float32)
    masker = GPT2HeadMasker(model, ablation_mode="zero")
    topo = masker.topology
    label_to_unit = {topo.label(u): u for u in range(topo.num_units)}

    # Recreate the exact Phase 1 splits (identical seed & spawn order to run_phase1_gpt2.py)
    master_rng = np.random.default_rng(seed)
    split_rng, _search_rng, _verify_rng = master_rng.spawn(3)
    pr_rng, ind_rng, ioi_rng = split_rng.spawn(3)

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
    masker.calibrate_means(cal_batches)
    masker.set_ablation_mode("mean")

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

    # Fresh second IOI seed (completely independent prompt pool)
    ioi_fresh_rng = np.random.default_rng(seed + 1)
    ioi_fresh_splits = build_ioi_splits(
        tokenizer,
        ioi_fresh_rng,
        batch_size=160,
        num_noise_batches=2,
    )

    task_specs = {
        "induction": (
            induction_splits,
            lambda b: GPT2InductionEvaluator(masker, b, mask_chunk_size=8),
        ),
        "ioi": (
            ioi_splits,
            lambda b: GPT2IOIEvaluator(masker, b, mask_chunk_size=16),
        ),
        "prose": (
            prose_corpus.eval_splits,
            lambda b: GPT2ProseEvaluator(masker, b, mask_chunk_size=8),
        ),
    }

    ctrl_rng = np.random.default_rng(seed + 1001)
    universal_units = {label_to_unit[lbl] for lbl in UNIVERSAL_HEAD_LABELS}

    # ------------------------------------------------------------------
    # 1. Conditional Guild Controls (especially Prose G1: L0H1, L1H10, L1H11)
    # ------------------------------------------------------------------
    print("\n=== [Control 1] Conditional Backup Guild Controls on Batch B ===")
    conditional_results: dict[str, Any] = {}
    for task_name in ("prose", "induction", "ioi"):
        splits, ev_factory = task_specs[task_name]
        ev_b = ev_factory(splits.batch_b)
        intact_b = ev_b.evaluate(ev_b.all_on_mask())
        floor_b = ev_b.evaluate(ev_b.all_off_mask())
        cal_b = CalibrationStats(
            intact_score=intact_b.score,
            floor_score=floor_b.score,
            noise_sd=float(summary["step0_gate"][task_name]["noise_intact_sd"]),
        )
        s2_guilds = [
            g for g in summary["stage2_batch_b_verification"][task_name]["guilds"] if g["verified"]
        ]
        all_guild_u = {int(u) for g in s2_guilds for u in g["units"]}
        verified_ks = {
            int(k["unit"])
            for k in summary["stage2_batch_b_verification"][task_name]["keystones"]
            if k["verified"]
        }

        task_cond_list: list[dict[str, Any]] = []
        for g in s2_guilds:
            g_units = tuple(int(u) for u in g["units"])
            # For Prose G1, explicitly condition on L0H1 and exclude the 10 universal heads
            # (as well as the guild members) from the random pool.
            anchor_override = label_to_unit["L0H1"] if task_name == "prose" else None
            excl = (
                (universal_units | all_guild_u | verified_ks)
                if task_name == "prose"
                else (all_guild_u | verified_ks)
            )
            cond = run_conditional_guild_control(
                ev_b,
                cal_b,
                g_units,
                anchor_unit=anchor_override,
                excluded_units=excl,
                num_random_controls=20,
                rng=ctrl_rng,
            )
            rec = cond.to_dict()
            rec["guild_id"] = int(g["guild_id"])
            rec["excluded_universal_heads"] = task_name == "prose"
            task_cond_list.append(rec)
            print(
                f"  [{task_name} G{g['guild_id']} {g['labels']}] anchor={cond.anchor_label} "
                f"(solo drop={100 * cond.anchor_solo_drop_b:.2f} pp) | "
                f"joint drop={100 * cond.joint_drop_b:.2f} pp | "
                f"pure backup extra={100 * cond.pure_backup_marginal_drop_b:.2f} pp | "
                f"20x cond-rand={100 * cond.random_cond_mean_drop_b:.2f} ± "
                f"{100 * cond.random_cond_sd_drop_b:.2f} pp "
                f"(extra {100 * cond.random_cond_marginal_mean_b:+.2f} pp) | "
                f"cond synergy={100 * cond.conditional_synergy_b:+.2f} pp | "
                f"wins={cond.wins_vs_conditional}/20 | z={cond.z_vs_conditional:.2f}"
            )
        conditional_results[task_name] = task_cond_list
        del ev_b
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. IOI 130.6% Unused-Bulk Decomposition (Phase 1 Batch B + Fresh Seed 2)
    # ------------------------------------------------------------------
    print("\n=== [Control 2] IOI Negative Name Mover Interference Verification ===")
    ioi_unused_units = [
        int(u)
        for u, role in summary["stage2_batch_b_verification"]["ioi"]["role_by_unit"].items()
        if role == "unused"
    ]
    nnm_units = [label_to_unit["L10H7"], label_to_unit["L11H10"]]
    assert all(u in ioi_unused_units for u in nnm_units), "Expected L10H7 & L11H10 in IOI unused!"
    other_111_unused = [u for u in ioi_unused_units if u not in set(nnm_units)]
    assert len(ioi_unused_units) == 113 and len(other_111_unused) == 111

    ioi_decomp_results: dict[str, Any] = {}
    for split_label, batch in (
        ("phase1_batch_b_seed20261209", ioi_splits.batch_b),
        ("fresh_ioi_batch_b_seed20261210", ioi_fresh_splits.batch_b),
    ):
        ev = GPT2IOIEvaluator(masker, batch, mask_chunk_size=16)
        m_all_on = ev.all_on_mask()
        m_all_off = ev.all_off_mask()
        m_drop_113 = ev.all_on_mask()
        m_drop_113[ioi_unused_units] = 0
        m_drop_nnm2 = ev.all_on_mask()
        m_drop_nnm2[nnm_units] = 0
        m_drop_l10h7 = ev.all_on_mask()
        m_drop_l10h7[nnm_units[0]] = 0
        m_drop_l11h10 = ev.all_on_mask()
        m_drop_l11h10[nnm_units[1]] = 0
        m_drop_other111 = ev.all_on_mask()
        m_drop_other111[other_111_unused] = 0

        names = [
            "intact_144_on",
            "all_off_floor",
            "drop_all_113_unused",
            "drop_only_L10H7_L11H10",
            "drop_only_L10H7",
            "drop_only_L11H10",
            "drop_other_111_keep_L10H7_L11H10_on",
        ]
        masks = np.stack(
            [
                m_all_on,
                m_all_off,
                m_drop_113,
                m_drop_nnm2,
                m_drop_l10h7,
                m_drop_l11h10,
                m_drop_other111,
            ],
            axis=0,
        )
        scores = ev.evaluate_batch(masks)
        cal = CalibrationStats(
            intact_score=scores[0].score,
            floor_score=scores[1].score,
            noise_sd=float(summary["step0_gate"]["ioi"]["noise_intact_sd"]),
        )
        split_out: dict[str, Any] = {}
        print(f"  -- {split_label} (n={batch.batch_size} prompts, 50/50 ABBA/BABA) --")
        for nm, ms in zip(names, scores, strict=True):
            ret = cal.normalize(ms.score)
            split_out[nm] = {
                "logit_diff": ms.score,
                "retention": ret,
                "accuracy": ms.metrics["accuracy"],
                "io_log_prob": ms.metrics["io_log_prob"],
            }
            print(
                f"    {nm:36s}: logit_diff={ms.score:+.3f} | "
                f"R={100 * ret:6.2f}% | acc={100 * ms.metrics['accuracy']:5.1f}%"
            )
        ioi_decomp_results[split_label] = split_out
        del ev
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Greedy Single-Head LOO Importance Baseline vs MAP-Elites vs Random
    # ------------------------------------------------------------------
    print("\n=== [Control 3] Greedy Single-Head LOO Baseline vs MAP-Elites vs Random ===")
    greedy_results: dict[str, Any] = {}
    for task_name in ("induction", "ioi", "prose"):
        splits, ev_factory = task_specs[task_name]
        ev_a = ev_factory(splits.batch_a)
        intact_a = ev_a.evaluate(ev_a.all_on_mask())
        floor_a = ev_a.evaluate(ev_a.all_off_mask())
        cal_a = CalibrationStats(
            intact_score=intact_a.score,
            floor_score=floor_a.score,
            noise_sd=float(summary["step0_gate"][task_name]["noise_intact_sd"]),
        )

        ev_b = ev_factory(splits.batch_b)
        intact_b = ev_b.evaluate(ev_b.all_on_mask())
        floor_b = ev_b.evaluate(ev_b.all_off_mask())
        cal_b = CalibrationStats(
            intact_score=intact_b.score,
            floor_score=floor_b.score,
            noise_sd=float(summary["step0_gate"][task_name]["noise_intact_sd"]),
        )

        # MAP-Elites minimal skeleton m* from Phase 1
        m_star_indices = summary["stage1_search_summary"][task_name]["candidates"][
            "minimal_working_indices"
        ]
        k_star = len(m_star_indices)
        m_star_mask = np.zeros(topo.num_units, dtype=np.int8)
        m_star_mask[m_star_indices] = 1
        m_star_score_a = ev_a.evaluate(m_star_mask)
        m_star_score_b = ev_b.evaluate(m_star_mask)

        # Static one-shot LOO baseline ranked on Batch A, evaluated across k=0..144 on Batch A and at k_star on Batch B
        greedy = static_one_shot_loo(
            ev_a,
            cal_a,
            working_retention=0.95,
            evaluator_b=ev_b,
            calibration_b=cal_b,
            eval_k_on_b=[k_star],
            evaluate_full_curve_a=True,
        )

        # Random archive best elite at <= k_star AND Random's sparsest >= 95% elite
        rnd_path = run_dir / f"archive_random_{task_name}.json"
        rnd_k_mask, rnd_k_actual, rnd_k_score_a = _best_archive_mask_at_or_below_k(
            rnd_path, k_star, topo.num_units
        )
        rnd_k_ret_a = None if rnd_k_score_a is None else cal_a.normalize(rnd_k_score_a)
        rnd_k_ret_b = None
        rnd_k_score_b_val = None
        if rnd_k_mask is not None:
            ms_b = ev_b.evaluate(rnd_k_mask)
            rnd_k_score_b_val = ms_b.score
            rnd_k_ret_b = cal_b.normalize(ms_b.score)

        rnd_sw_mask, rnd_sw_k, rnd_sw_score_a = _sparsest_working_archive_mask(
            rnd_path, cal_a.raw_for_retention(0.95), topo.num_units
        )
        rnd_sw_ret_b = None
        if rnd_sw_mask is not None:
            rnd_sw_ret_b = cal_b.normalize(ev_b.evaluate(rnd_sw_mask).score)

        pt_k = greedy.matched_k_points[k_star]
        pt_sw = (
            greedy.matched_k_points[greedy.sparsest_working_k_a]
            if greedy.sparsest_working_k_a is not None
            else None
        )

        greedy_results[task_name] = {
            "k_star": k_star,
            "map_elites_m_star": {
                "k": k_star,
                "score_a": m_star_score_a.score,
                "retention_a": cal_a.normalize(m_star_score_a.score),
                "score_b": m_star_score_b.score,
                "retention_b": cal_b.normalize(m_star_score_b.score),
                "metrics_b": m_star_score_b.metrics,
            },
            "greedy_loo_at_k_star": pt_k.to_dict(),
            "greedy_loo_sparsest_95_a": (None if pt_sw is None else pt_sw.to_dict()),
            "random_best_at_k_star": {
                "k_actual": rnd_k_actual,
                "score_a": rnd_k_score_a,
                "retention_a": rnd_k_ret_a,
                "score_b": rnd_k_score_b_val,
                "retention_b": rnd_k_ret_b,
            },
            "random_sparsest_95_a": {
                "k": rnd_sw_k,
                "score_a": rnd_sw_score_a,
                "retention_a": None if rnd_sw_score_a is None else cal_a.normalize(rnd_sw_score_a),
                "retention_b": rnd_sw_ret_b,
            },
            "greedy_full": greedy.to_dict(),
        }

        print(
            f"  [{task_name:9s} | k*={k_star:2d}] "
            f"MAP-Elites m*: R_A={100 * cal_a.normalize(m_star_score_a.score):6.2f}%, "
            f"R_B={100 * cal_b.normalize(m_star_score_b.score):6.2f}% | "
            f"Greedy LOO top-{k_star}: R_A={100 * pt_k.retention_a:6.2f}%, "
            f"R_B={100 * (pt_k.retention_b or 0.0):6.2f}% "
            f"(Greedy >=95% needs k={greedy.sparsest_working_k_a}) | "
            f"Random (k={rnd_k_actual}): R_A={100 * (rnd_k_ret_a or 0.0):6.2f}%, "
            f"R_B={100 * (rnd_k_ret_b or 0.0):6.2f}% "
            f"(Random >=95% needs k={rnd_sw_k})"
        )

        del ev_a, ev_b
        torch.cuda.empty_cache()

    out_payload = {
        "experiment": "phase1_gpt2_small_polish_controls",
        "seed": seed,
        "fresh_ioi_seed": seed + 1,
        "elapsed_seconds": time.perf_counter() - t0,
        "conditional_guild_controls": conditional_results,
        "ioi_negative_name_mover_decomposition": ioi_decomp_results,
        "greedy_loo_vs_map_elites_vs_random": greedy_results,
    }
    out_path = run_dir / "phase1_polish_controls.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"\n[Done] Saved Part A polish controls in {out_payload['elapsed_seconds']:.1f}s -> {out_path}"
    )


if __name__ == "__main__":
    main()
