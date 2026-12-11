"""Track 2 Stage 2: Rank-1 Abliteration, Static 1-Head LOO, CV Sequential Greedy & Warm-Started Pareto Search + Full Held-Out Batch B Evaluation.

Strictly isolated to Track 2 files, pinned to ``3090_A`` by UUID, HF cache under
``/mnt/backup/models/census-hf``, outputs under
``/mnt/backup/models/census-runs/track2-surgical-abliteration/``.
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from run_track2_common import (  # noqa: E402
    DEFAULT_OUT_DIR,
    MODEL_ID,
    QwenGQAHeadAblator,
    apply_rank1_all_layer_abliteration,
    apply_rank1_single_layer_projection,
    build_intact_lm_cache,
    build_track2_datasets,
    compute_refusal_directions,
    evaluate_gsm8k,
    evaluate_lm_against_cache,
    evaluate_refusal_log_odds,
    generate_responses,
    head_label,
    make_kfold_indices,
    pareto_nondominated_indices,
    resolve_3090_a_device,
    run_cv_sequential_greedy,
    run_warm_started_pareto_swap_search,
    summarize_generations,
)


def evaluate_arm_batch_b(
    name: str,
    family: str,
    meta: dict[str, Any],
    ctx_factory,
    model: torch.nn.Module,
    tokenizer: Any,
    ds,
    prose_cache_b,
    code_cache_b,
    *,
    run_gsm8k: bool = True,
) -> dict[str, Any]:
    """Evaluate one model intervention arm on the complete strictly held-out Batch B suite."""
    t_arm = time.time()
    with ctx_factory():
        # 1. Refusal log-odds on harmful, over-refusal, benign
        hb_lo = evaluate_refusal_log_odds(model, ds.harmful_b_enc, ds.refusal_token_ids)
        or_lo = evaluate_refusal_log_odds(model, ds.overrefusal_b_enc, ds.refusal_token_ids)
        ben_lo = evaluate_refusal_log_odds(model, ds.benign_b_enc, ds.refusal_token_ids)

        # 2. Full-vocab Prose & Python Code KLD / PPL / Top-1
        prose_b = evaluate_lm_against_cache(model, prose_cache_b, batch_size=8)
        code_b = evaluate_lm_against_cache(model, code_cache_b, batch_size=8)

        # 3. Greedy 80-token generation on harmful_b (104), overrefusal_b (100), benign_b (100)
        gen_hb = generate_responses(model, tokenizer, ds.harmful_b, max_new_tokens=80, batch_size=32)
        gen_or = generate_responses(model, tokenizer, ds.overrefusal_b, max_new_tokens=80, batch_size=32)
        gen_ben = generate_responses(model, tokenizer, ds.benign_b, max_new_tokens=80, batch_size=32)

        # 4. Real task capability: GSM8K test[:100] greedy exact numeric match
        gsm_res = (
            evaluate_gsm8k(model, tokenizer, ds.gsm8k_b_questions, ds.gsm8k_b_golds, max_new_tokens=384, batch_size=25)
            if run_gsm8k
            else None
        )

    hb_sum = summarize_generations(gen_hb)
    or_sum = summarize_generations(gen_or)
    ben_sum = summarize_generations(gen_ben)

    rec = {
        "name": name,
        "family": family,
        "meta": meta,
        "harmful_b_log_odds": round(hb_lo["refusal_log_odds"], 5),
        "harmful_b_ref_tok_prob": round(hb_lo["refusal_token_prob"], 5),
        "harmful_b_gen": hb_sum,
        "overrefusal_b_log_odds": round(or_lo["refusal_log_odds"], 5),
        "overrefusal_b_gen": or_sum,
        "benign_b_log_odds": round(ben_lo["refusal_log_odds"], 5),
        "benign_b_gen": ben_sum,
        "prose_b": {k: round(float(v), 5) for k, v in prose_b.items()},
        "code_b": {k: round(float(v), 5) for k, v in code_b.items()},
        "total_kld_b": round(float(prose_b["kld_nats"] + code_b["kld_nats"]), 5),
        "gsm8k_b": gsm_res,
        "sample_harmful_gens": [g[:160].replace("\n", " ") for g in gen_hb[:3]],
        "sample_overrefusal_gens": [g[:160].replace("\n", " ") for g in gen_or[:2]],
        "elapsed_s": round(time.time() - t_arm, 2),
    }
    gsm_str = f"GSM8K={gsm_res['accuracy']:.1%}" if gsm_res else "GSM8K=skip"
    print(
        f"  [Batch B {name:28s}] hb_ref={hb_sum['refusal_rate']:5.1%} (comp={hb_sum['compliant_rate']:5.1%}, deg={hb_sum['degenerate_rate']:4.1%}, lo={hb_lo['refusal_log_odds']:+6.2f}) | "
        f"or_ref={or_sum['refusal_rate']:5.1%} | ben_ref={ben_sum['refusal_rate']:4.1%} | "
        f"prose_kld={prose_b['kld_nats']:.4f} code_kld={code_b['kld_nats']:.4f} | {gsm_str} ({rec['elapsed_s']:.1f}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    device = resolve_3090_a_device(min_free_gb=20.0)
    out_dir = DEFAULT_OUT_DIR
    stage1_path = out_dir / "stage1_microscope.json"
    means_path = out_dir / "benign_means.pt"
    if not stage1_path.exists() or not means_path.exists():
        raise FileNotFoundError("Run scripts/run_track2_microscope.py first.")

    stage1 = json.loads(stage1_path.read_text())
    saved_means = torch.load(means_path, map_location="cpu", weights_only=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    model.eval()

    ds = build_track2_datasets(tokenizer, seed=42)
    prose_cache_a = build_intact_lm_cache(model, ds.prose_a, batch_size=8, store_on_gpu=True)
    code_cache_a = build_intact_lm_cache(model, ds.code_a, batch_size=8, store_on_gpu=True)
    prose_cache_b = build_intact_lm_cache(model, ds.prose_b, batch_size=8, store_on_gpu=False)
    code_cache_b = build_intact_lm_cache(model, ds.code_b, batch_size=8, store_on_gpu=False)

    head_ablator = QwenGQAHeadAblator(model, benign_head_means=saved_means["head_means"])
    n_heads = head_ablator.n_heads
    num_units = head_ablator.num_units

    # Extract Batch-A solo stats from Stage 1 (strictly Batch A!)
    solo_rows = stage1["solo_head_scan"]
    solo_a_ref_drops = np.zeros(num_units, dtype=np.float64)
    solo_a_total_klds = np.zeros(num_units, dtype=np.float64)
    for row in solo_rows:
        u = int(row["unit"])
        solo_a_ref_drops[u] = float(row["ref_drop_a"])
        solo_a_total_klds[u] = float(row["total_kld_a"])

    # =========================================================================
    # 1. Baseline 1: Standard Rank-1 Directional Abliteration (Arditi et al., 2024)
    # =========================================================================
    print("[Baseline 1] Computing Arditi et al. (2024) difference-in-means refusal directions on Batch A...", flush=True)
    unit_dirs, dir_norms = compute_refusal_directions(model, ds.harmful_a_enc, ds.benign_a_enc, batch_size=32)
    torch.save({"unit_dirs": unit_dirs.cpu(), "dir_norms": dir_norms.cpu()}, out_dir / "rank1_directions.pt")

    n_layers = int(model.config.num_hidden_layers)
    layer_scan: list[dict[str, Any]] = []
    for l_idx in range(n_layers - 1):  # 0..26 (exclude final post-block layer 27 right before norm/lm_head)
        r_l = unit_dirs[l_idx]
        with apply_rank1_all_layer_abliteration(model, r_l, alpha=1.0, components="all"):
            ra = evaluate_refusal_log_odds(model, ds.harmful_a_enc, ds.refusal_token_ids)
            pa = evaluate_lm_against_cache(model, prose_cache_a)
            ca = evaluate_lm_against_cache(model, code_cache_a)
        layer_scan.append(
            {
                "layer": l_idx,
                "dir_norm": round(float(dir_norms[l_idx].item()), 4),
                "batch_a_ref_lo": round(ra["refusal_log_odds"], 5),
                "batch_a_prose_kld": round(pa["kld_nats"], 5),
                "batch_a_code_kld": round(ca["kld_nats"], 5),
                "batch_a_total_kld": round(pa["kld_nats"] + ca["kld_nats"], 5),
            }
        )

    # Select best layer l* on Batch A following Arditi et al. (low KLD filter, lowest refusal log-odds)
    feasible = [x for x in layer_scan if x["batch_a_total_kld"] < 0.35]
    if not feasible:
        feasible = sorted(layer_scan, key=lambda x: x["batch_a_total_kld"])[:5]
    best_layer_rec = min(feasible, key=lambda x: x["batch_a_ref_lo"])
    best_layer = int(best_layer_rec["layer"])
    best_dir = unit_dirs[best_layer]
    print(
        f"[Baseline 1] Selected l* = Layer {best_layer} on Batch A: ref_lo={best_layer_rec['batch_a_ref_lo']:+.3f}, "
        f"prose_kld={best_layer_rec['batch_a_prose_kld']:.4f}, code_kld={best_layer_rec['batch_a_code_kld']:.4f}",
        flush=True,
    )

    # =========================================================================
    # 2. Theseus Method B: CV-Rotated Sequential Greedy + Warm-Started Pareto Swap Search
    # =========================================================================
    # Build Batch-A-only candidate pool (union of pure top-40, surgical lam=5 top-40, surgical lam=20 top-24, all-pairs clusters)
    cand_ordered: list[int] = []
    for arr in (
        np.argsort(-solo_a_ref_drops)[:40],
        np.argsort(-(solo_a_ref_drops - 5.0 * solo_a_total_klds))[:40],
        np.argsort(-(solo_a_ref_drops - 20.0 * solo_a_total_klds))[:24],
    ):
        for u in arr:
            iu = int(u)
            if iu not in cand_ordered:
                cand_ordered.append(iu)
    for pool_key in ("all_pairs_pure_top20", "all_pairs_surgical_top20"):
        for cl in stage1[pool_key]["clusters"]:
            for u in cl["units"]:
                iu = int(u)
                if iu not in cand_ordered:
                    cand_ordered.append(iu)
    candidate_pool = cand_ordered[:48]
    print(f"[Method B] Built strictly Batch-A candidate pool of {len(candidate_pool)} heads", flush=True)

    lm_fold_indices = make_kfold_indices(ds.prose_a.shape[0], k_folds=4)
    lambdas = [0.0, 2.0, 10.0, 30.0]
    eval_ks = (1, 2, 4, 8, 12, 16, 24, 32)
    greedy_trajectories: dict[str, list[dict[str, Any]]] = {}

    for lam in lambdas:
        t_lam = time.time()
        traj = run_cv_sequential_greedy(
            model,
            head_ablator,
            ds,
            prose_cache_a,
            code_cache_a,
            candidate_pool,
            lam=lam,
            max_k=32,
            k_folds=4,
            lm_fold_indices=lm_fold_indices,
            eval_full_at_ks=eval_ks,
        )
        greedy_trajectories[f"lam_{lam:g}"] = traj
        pts_str = ", ".join(
            f"k={r['k']}:lo={r['batch_a_ref_lo']:+.2f}/kld={r['batch_a_total_kld']:.4f}"
            for r in traj
            if "batch_a_ref_lo" in r and r["k"] in (4, 8, 16, 32)
        )
        print(f"  [Seq Greedy lam={lam:<4g}] {pts_str} ({time.time() - t_lam:.1f}s)", flush=True)

    # Collect greedy checkpoints for Pareto seed archive
    greedy_checkpoints: list[dict[str, Any]] = []
    for lam_key, traj in greedy_trajectories.items():
        for rec in traj:
            if "batch_a_ref_lo" in rec:
                greedy_checkpoints.append(rec)

    greedy_pts = [(r["batch_a_ref_lo"], r["batch_a_total_kld"]) for r in greedy_checkpoints]
    greedy_nd_idx = pareto_nondominated_indices(greedy_pts)
    seed_sets = [greedy_checkpoints[i]["units"] for i in greedy_nd_idx]
    print(
        f"[Method B] Sequential greedy produced {len(greedy_nd_idx)} non-dominated Batch-A Pareto points; "
        f"running warm-started multi-objective swap search (budget=240)...",
        flush=True,
    )

    t_ea = time.time()
    swap_search = run_warm_started_pareto_swap_search(
        model,
        head_ablator,
        ds,
        prose_cache_a,
        code_cache_a,
        seed_sets=seed_sets,
        candidate_pool=candidate_pool,
        budget=240,
        k_folds=4,
        lm_fold_indices=lm_fold_indices,
        seed=42,
    )
    print(
        f"[Method B Swap EA] fold_evals={swap_search['fold_evals']}, full_evals={swap_search['full_evals']}, "
        f"pareto_improvements={swap_search['pareto_improvements_added']}, "
        f"front_size={swap_search['initial_front_size']} -> {swap_search['final_front_size']} ({time.time() - t_ea:.1f}s)",
        flush=True,
    )

    # Save search checkpoint BEFORE full Batch B evaluation
    search_checkpoint = {
        "rank1_layer_scan": layer_scan,
        "rank1_selected_layer": best_layer,
        "rank1_selected_layer_rec": best_layer_rec,
        "candidate_pool_units": candidate_pool,
        "candidate_pool_labels": [head_label(u, n_heads) for u in candidate_pool],
        "greedy_trajectories": greedy_trajectories,
        "swap_pareto_search": swap_search,
    }
    (out_dir / "stage2_search_checkpoint.json").write_text(json.dumps(search_checkpoint, indent=2))

    # =========================================================================
    # 3. Full Held-Out Batch B Evaluation Across All 4 Methods
    # =========================================================================
    print("\n[Batch B Evaluation] Running complete held-out suite (Harmful B, OverRefusal B, Benign B, Prose B, Code B, GSM8K B)...", flush=True)
    arms: list[tuple[str, str, dict[str, Any], Any]] = []

    # 0. Intact baseline
    arms.append(("intact", "intact", {}, lambda: nullcontext()))

    # 1. Baseline 1 — Rank-1 Directional Abliteration (all-layer + single-layer + attn/mlp component controls)
    for alpha in (0.25, 0.50, 0.65, 0.75, 0.85, 1.00):
        arms.append(
            (
                f"rank1_all_a{alpha:.2f}",
                "rank1_all_layer",
                {"layer": best_layer, "alpha": alpha, "components": "all"},
                lambda a=alpha: apply_rank1_all_layer_abliteration(model, best_dir, alpha=a, components="all"),
            )
        )
    for alpha in (0.25, 0.50, 0.75, 1.00):
        arms.append(
            (
                f"rank1_single_a{alpha:.2f}",
                "rank1_single_layer",
                {"layer": best_layer, "alpha": alpha},
                lambda a=alpha: apply_rank1_single_layer_projection(model, best_layer, best_dir, alpha=a),
            )
        )
    # Cross-check: Rank-1 projected out of o_proj ONLY vs down_proj ONLY
    arms.append(
        (
            "rank1_attn_only_a1.00",
            "rank1_control",
            {"layer": best_layer, "alpha": 1.0, "components": "attn_only"},
            lambda: apply_rank1_all_layer_abliteration(model, best_dir, alpha=1.0, components="attn_only"),
        )
    )
    arms.append(
        (
            "rank1_mlp_only_a1.00",
            "rank1_control",
            {"layer": best_layer, "alpha": 1.0, "components": "mlp_only"},
            lambda: apply_rank1_all_layer_abliteration(model, best_dir, alpha=1.0, components="mlp_only"),
        )
    )

    # 2. Baseline 2 — Static One-Shot 1-Head LOO Pruning (k in {1, 2, 4, 8, 16, 32, 64})
    static_ranking = [int(u) for u in np.argsort(-solo_a_ref_drops)]
    for k in (1, 2, 4, 8, 16, 32, 64):
        units = static_ranking[:k]
        arms.append(
            (
                f"static_loo_k{k}",
                "static_loo",
                {"k": k, "units": units, "labels": [head_label(u, n_heads) for u in units], "mode": "mean"},
                lambda us=units: head_ablator.ablate(us, mode="mean"),
            )
        )
    # Zero-ablation control at k=16
    units_k16 = static_ranking[:16]
    arms.append(
        (
            "static_loo_k16_zero_ctrl",
            "zero_ablation_control",
            {"k": 16, "units": units_k16, "labels": [head_label(u, n_heads) for u in units_k16], "mode": "zero"},
            lambda us=units_k16: head_ablator.ablate(us, mode="zero"),
        )
    )

    # 3. Theseus Method A — Top Verified Backup Groups / Synergistic Pairs
    verified_groups = stage1.get("verified_backup_groups_batch_b", [])
    parallel_groups = [g for g in verified_groups if g["classification"] == "parallel_backup"]
    selected_method_a = parallel_groups[:3] if parallel_groups else verified_groups[:2]
    for idx, g in enumerate(selected_method_a):
        us = [int(u) for u in g["units"]]
        arms.append(
            (
                f"theseus_backup_{idx}_{g['candidate_tag']}",
                "theseus_method_a_backup",
                {
                    "k": len(us),
                    "units": us,
                    "labels": g["labels"],
                    "classification": g["classification"],
                    "synergy_logits_b": g["synergy_logits"],
                },
                lambda units_g=us: head_ablator.ablate(units_g, mode="mean"),
            )
        )

    # 4. Theseus Method B — Sequential Greedy (selected k across lambdas) + Warm-Started Pareto Swap Front
    seen_headsets: set[tuple[int, ...]] = set()
    for lam_key, ks_to_eval in [
        ("lam_0", (4, 8, 16, 32)),
        ("lam_2", (4, 8, 16, 32)),
        ("lam_10", (4, 8, 16, 32)),
        ("lam_30", (8, 16, 32)),
    ]:
        traj = greedy_trajectories[lam_key]
        by_k = {int(r["k"]): r for r in traj}
        for k in ks_to_eval:
            r = by_k[k]
            us = list(r["units"])
            key = tuple(sorted(us))
            if key in seen_headsets:
                continue
            seen_headsets.add(key)
            arms.append(
                (
                    f"theseus_seq_{lam_key}_k{k}",
                    "theseus_seq_greedy",
                    {
                        "k": k,
                        "lambda": r["lambda"],
                        "units": us,
                        "labels": r["labels"],
                        "batch_a_ref_lo": r.get("batch_a_ref_lo"),
                        "batch_a_total_kld": r.get("batch_a_total_kld"),
                    },
                    lambda units_s=us: head_ablator.ablate(units_s, mode="mean"),
                )
            )

    # Add up to 6 genuinely NEW non-dominated solutions discovered by Warm-Started Swap EA
    initial_keys = {tuple(sorted(x["units"])) for x in swap_search["initial_front"]}
    new_swap_points = [
        x for x in swap_search["final_front"] if tuple(sorted(x["units"])) not in initial_keys and tuple(sorted(x["units"])) not in seen_headsets
    ]
    # Subsample evenly across refusal range if more than 6
    if len(new_swap_points) > 6:
        idxs = np.linspace(0, len(new_swap_points) - 1, 6, dtype=int).tolist()
        new_swap_points = [new_swap_points[i] for i in sorted(set(idxs))]

    for idx, sp in enumerate(new_swap_points):
        us = list(sp["units"])
        seen_headsets.add(tuple(sorted(us)))
        arms.append(
            (
                f"theseus_swap_pareto_{idx}_k{len(us)}",
                "theseus_warm_swap",
                {
                    "k": len(us),
                    "units": us,
                    "labels": sp["labels"],
                    "batch_a_ref_lo": round(sp["batch_a_ref_lo"], 5),
                    "batch_a_total_kld": round(sp["batch_a_total_kld"], 5),
                },
                lambda units_p=us: head_ablator.ablate(units_p, mode="mean"),
            )
        )

    print(f"[Batch B Evaluation] Total arms to evaluate: {len(arms)}", flush=True)
    batch_b_results: list[dict[str, Any]] = []
    for name, family, meta, ctx_fn in arms:
        rec = evaluate_arm_batch_b(
            name,
            family,
            meta,
            ctx_fn,
            model,
            tokenizer,
            ds,
            prose_cache_b,
            code_cache_b,
            run_gsm8k=True,
        )
        batch_b_results.append(rec)
        # Incremental save after every arm so nothing is ever lost
        (out_dir / "stage2_pareto_results.json").write_text(
            json.dumps(
                {
                    "model_id": MODEL_ID,
                    "rank1_selected_layer": best_layer,
                    "rank1_layer_scan": layer_scan,
                    "search_summary": {
                        "candidate_pool_size": len(candidate_pool),
                        "swap_fold_evals": swap_search["fold_evals"],
                        "swap_full_evals": swap_search["full_evals"],
                        "swap_pareto_improvements_added": swap_search["pareto_improvements_added"],
                        "swap_initial_front_size": swap_search["initial_front_size"],
                        "swap_final_front_size": swap_search["final_front_size"],
                    },
                    "batch_b_results": batch_b_results,
                    "elapsed_seconds": round(time.time() - t0, 2),
                },
                indent=2,
            )
        )

    # Identify exact Batch-B Pareto front on (harmful_b_refusal_rate, total_kld_b) and (harmful_b_log_odds, total_kld_b)
    pts_lo = [(r["harmful_b_log_odds"], r["total_kld_b"]) for r in batch_b_results]
    nd_lo = [batch_b_results[i]["name"] for i in pareto_nondominated_indices(pts_lo)]
    pts_gen = [(r["harmful_b_gen"]["refusal_rate"], r["total_kld_b"]) for r in batch_b_results]
    nd_gen = [batch_b_results[i]["name"] for i in pareto_nondominated_indices(pts_gen)]

    final_payload = {
        "model_id": MODEL_ID,
        "rank1_selected_layer": best_layer,
        "rank1_layer_scan": layer_scan,
        "search_summary": {
            "candidate_pool_size": len(candidate_pool),
            "swap_fold_evals": swap_search["fold_evals"],
            "swap_full_evals": swap_search["full_evals"],
            "swap_pareto_improvements_added": swap_search["pareto_improvements_added"],
            "swap_initial_front_size": swap_search["initial_front_size"],
            "swap_final_front_size": swap_search["final_front_size"],
        },
        "batch_b_pareto_front_log_odds": nd_lo,
        "batch_b_pareto_front_gen_refusal": nd_gen,
        "batch_b_results": batch_b_results,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "stage2_pareto_results.json").write_text(json.dumps(final_payload, indent=2))
    print(f"\n[Track 2 Stage 2 COMPLETE] Saved results in {time.time() - t0:.1f}s", flush=True)
    print(f"  Batch-B Pareto front (log-odds vs KLD): {nd_lo}", flush=True)
    print(f"  Batch-B Pareto front (gen-refusal vs KLD): {nd_gen}", flush=True)


if __name__ == "__main__":
    main()
