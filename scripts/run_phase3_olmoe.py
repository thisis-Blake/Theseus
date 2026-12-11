"""Phase 3: OLMoE-1B-7B-0924-Instruct MoE Expert Mapping (16 layers x 64 experts = 1,024 genes).

Runs the full Theseus protocol on GPU 1 (RTX 4090, BF16, peak VRAM < 22 GB) across 3 tasks:
  - ``python_code`` (Python code instructions/solutions)
  - ``math`` (GSM8K worked math solutions)
  - ``prose`` (WikiText-2 held-out encyclopedic prose)

Strict pre-top-k ``-inf`` router-logit masking before ``softmax``/``top-k`` selection (NEVER
post-top-k zeroing). Measures forced-reroute backup capacity across:
  - Stage 0: Noise-floor gate (SNR >= 10 across 10 disjoint batches)
  - Stage 1: MAP-Elites + clamped knockouts vs. static routing-frequency pruning, greedy
    single-expert LOO importance pruning, and equal-budget stratified random baseline
  - Stage 2: Held-out Batch B verification of essential single-point experts, verified backup
    groups (raw pp drops, 20/20 random-k wins, conditional anchor-held-OFF controls, keep-1
    recovery), simultaneously safe unused experts, and 3-way cross-task overlap map.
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
from transformers import AutoTokenizer, OlmoeForCausalLM  # noqa: E402

from head_census.core.interfaces import CalibrationStats  # noqa: E402
from head_census.core.search import (  # noqa: E402
    ClampedKnockoutExplorer,
    run_map_elites_search,
    run_random_mask_baseline,
)
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.olmoe import (  # noqa: E402
    OLMoEExpertMasker,
    OLMoELMEvaluator,
    run_ranked_pruning_baseline,
)
from head_census.tasks.gate import run_step0_noise_gate  # noqa: E402
from head_census.tasks.olmoe_tasks import (  # noqa: E402
    build_olmoe_math_splits,
    build_olmoe_prose_splits,
    build_olmoe_python_code_splits,
)
from head_census.verifier.guild_verifier import DirectGuildVerifier  # noqa: E402

MODEL_REPO = "allenai/OLMoE-1B-7B-0924-Instruct"
MODEL_REVISION = "7f1c97f440f06ce36705e4f2b843edb5925f4498"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 3 OLMoE-1B-7B Expert Mapping.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase3-olmoe"),
    )
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--search-budget", type=int, default=1600)
    parser.add_argument("--knockout-budget", type=int, default=48)
    parser.add_argument("--min-snr", type=float, default=10.0)
    parser.add_argument("--max-vram-gb", type=float, default=22.0)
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


def _compute_three_task_overlap(
    topo,
    role_maps: dict[str, dict[int, str]],
) -> dict[str, Any]:
    task_names = ["python_code", "math", "prose"]
    active_sets = {
        t: {u for u, r in role_maps[t].items() if r != "unused"}
        for t in task_names
        if t in role_maps
    }
    unused_sets = {
        t: {u for u, r in role_maps[t].items() if r == "unused"}
        for t in task_names
        if t in role_maps
    }
    special_sets = {
        t: {u for u, r in role_maps[t].items() if r in ("keystone", "backup_guild")}
        for t in task_names
        if t in role_maps
    }

    pairwise: dict[str, dict[str, Any]] = {}
    present = [t for t in task_names if t in active_sets]
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            t1, t2 = present[i], present[j]
            inter = active_sets[t1] & active_sets[t2]
            union = active_sets[t1] | active_sets[t2]
            jacc = float(len(inter) / len(union)) if union else 0.0
            pairwise[f"{t1}__vs__{t2}"] = {
                "both_active": len(inter),
                "union_active": len(union),
                "jaccard": round(jacc, 4),
                "both_special": len(special_sets[t1] & special_sets[t2]),
            }

    all_three_active: list[int] = []
    all_three_unused: list[int] = []
    exclusive: dict[str, list[int]] = {}
    if len(present) == 3:
        all_three_active = sorted(
            active_sets[present[0]] & active_sets[present[1]] & active_sets[present[2]]
        )
        all_three_unused = sorted(
            unused_sets[present[0]] & unused_sets[present[1]] & unused_sets[present[2]]
        )
        for t in present:
            others = set().union(*(active_sets[o] for o in present if o != t))
            exclusive[t] = sorted(active_sets[t] - others)

    return {
        "tasks_included": present,
        "active_counts": {t: len(active_sets[t]) for t in present},
        "unused_counts": {t: len(unused_sets[t]) for t in present},
        "special_counts": {t: len(special_sets[t]) for t in present},
        "pairwise": pairwise,
        "all_three_active_count": len(all_three_active),
        "all_three_unused_count": len(all_three_unused),
        "exclusive_active_counts": {t: len(v) for t, v in exclusive.items()},
        "all_three_active_labels": [topo.label(u) for u in all_three_active[:100]],
    }


def main() -> None:
    t_total = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    archives_dir = args.run_dir / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    print(
        f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        cache_dir=str(hf_root / "hub"),
        local_files_only=True,
    )
    model = OlmoeForCausalLM.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        cache_dir=str(hf_root / "hub"),
        local_files_only=True,
    ).to(device)
    model.eval()
    masker = OLMoEExpertMasker(model)
    topo = masker.topology
    load_vram_gb = torch.cuda.max_memory_allocated(0) / 1e9
    print(
        f"[Model] {MODEL_REPO}@{MODEL_REVISION[:12]} | "
        f"{topo.num_layers}L x {masker.num_experts}E = {topo.num_units} genes "
        f"(top-{masker.top_k}) | BF16 loaded VRAM={load_vram_gb:.2f} GB",
        flush=True,
    )
    if load_vram_gb > args.max_vram_gb:
        raise RuntimeError(f"Loaded VRAM {load_vram_gb:.2f} GB > {args.max_vram_gb} GB cap!")

    master_rng = np.random.default_rng(args.seed)
    split_rngs = master_rng.spawn(3)
    task_rngs = master_rng.spawn(3)

    splits_by_task = {
        "python_code": build_olmoe_python_code_splits(
            tokenizer,
            split_rngs[0],
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            num_noise_batches=10,
        ),
        "math": build_olmoe_math_splits(
            tokenizer,
            split_rngs[1],
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            num_noise_batches=10,
        ),
        "prose": build_olmoe_prose_splits(
            tokenizer,
            split_rngs[2],
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            num_noise_batches=10,
        ),
    }

    out_path = args.run_dir / "phase3_olmoe_summary.json"
    payload: dict[str, Any] = {
        "experiment": "phase3_olmoe_1b_7b_expert_mapping",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "model_lineage": "OLMoE-1B-7B-0924-Instruct (fine-tuned from allenai/OLMoE-1B-7B-0924)",
        "architecture": {
            "num_layers": topo.num_layers,
            "num_experts_per_layer": masker.num_experts,
            "num_genes": topo.num_units,
            "top_k": masker.top_k,
            "norm_topk_prob": masker.norm_topk_prob,
            "dtype": "bfloat16",
            "masking_mechanism": "pre_topk_neg_inf_router_logits",
        },
        "seed": args.seed,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "micro_batch_size": args.micro_batch_size,
        "search_budget": args.search_budget,
        "knockout_budget": args.knockout_budget,
        "min_snr": args.min_snr,
        "tasks": {},
    }

    role_maps: dict[str, dict[int, str]] = {}

    for t_idx, task_name in enumerate(["python_code", "math", "prose"]):
        t_task = time.perf_counter()
        splits = splits_by_task[task_name]
        me_rng, rnd_rng, ko_rng, ver_rng = task_rngs[t_idx].spawn(4)

        def ev_factory(batch, _tname=task_name, _masker=masker):
            return OLMoELMEvaluator(
                _masker,
                batch,
                task_name=_tname,
                micro_batch_size=args.micro_batch_size,
            )

        print(f"\n================ [OLMoE | {task_name.upper()}] ================", flush=True)
        gate = run_step0_noise_gate(splits, ev_factory, min_snr=args.min_snr)
        nc = gate.noise_calibration
        print(
            f"  [Step 0 | {task_name}] passed={gate.passed} | SNR={nc.snr:.1f}x | "
            f"intact={nc.intact_score:.4f} ± {nc.noise_sd:.4f} | floor={nc.floor_score:.4f} | "
            f"metrics_A={gate.batch_a_intact.metrics}",
            flush=True,
        )
        task_rec: dict[str, Any] = {
            "step0_gate": gate.to_dict(),
            "passed_snr_gate": bool(gate.passed),
        }
        if not gate.passed:
            payload["tasks"][task_name] = task_rec
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            continue

        # Collect intact Batch A routing frequencies for static routing-frequency baseline
        r_stats_a = masker.collect_routing_stats(
            [splits.batch_a.input_ids], micro_batch_size=args.micro_batch_size
        )
        routing_rates_flat = r_stats_a.selection_rates.reshape(-1)

        cal_a = gate.batch_a_calibration
        ev_a = ev_factory(splits.batch_a)

        # Stage 1: MAP-Elites + Equal-Budget Stratified Random Control
        me_res = run_map_elites_search(
            ev_a,
            cal_a,
            budget=args.search_budget,
            rng=me_rng,
            working_retention=0.95,
            num_depth_bins=6,
            batch_size=16,
        )
        rnd_res = run_random_mask_baseline(
            ev_a,
            cal_a,
            budget=args.search_budget,
            rng=rnd_rng,
            working_retention=0.95,
            num_depth_bins=6,
            batch_size=16,
        )
        sw_me = me_res.archive.sparsest_working(cal_a.raw_for_retention(0.95))
        sw_rnd = rnd_res.archive.sparsest_working(cal_a.raw_for_retention(0.95))
        print(
            f"  [Stage 1 Search | {task_name}] MAP-Elites sparsest>=95%="
            f"{None if sw_me is None else sw_me.active_units} (bins={len(me_res.archive)}) | "
            f"Random sparsest>=95%={None if sw_rnd is None else sw_rnd.active_units} | "
            f"elapsed={time.perf_counter() - t_task:.1f}s",
            flush=True,
        )

        # Stage 1: Clamped Knockout Explorer (cap=96 covers all 63 same-layer + 33 cross-layer)
        explorer = ClampedKnockoutExplorer(
            ev_a,
            cal_a,
            working_retention=0.95,
            knockout_search_budget=args.knockout_budget,
            synergy_candidate_cap=96,
        )
        cand = explorer.explore(me_res.archive, ko_rng)
        k_star = int(np.sum(cand.minimal_working_mask))
        solo_drops_a = 1.0 - cand.solo_full_retentions

        # Batch B evaluator & calibration
        ev_b = ev_factory(splits.batch_b)
        intact_b = ev_b.evaluate(ev_b.all_on_mask())
        floor_b = ev_b.evaluate(ev_b.all_off_mask())
        cal_b = CalibrationStats(
            intact_score=intact_b.score,
            floor_score=floor_b.score,
            noise_sd=gate.noise_calibration.noise_sd,
            floor_sd=gate.noise_calibration.floor_sd,
        )

        m_star_b = ev_b.evaluate(cand.minimal_working_mask)
        m_star_ret_b = cal_b.normalize(m_star_b.score)

        # Baselines at matched sparsity k* + full Batch A pruning curves
        routing_base = run_ranked_pruning_baseline(
            "static_routing_frequency",
            ev_a,
            cal_a,
            routing_rates_flat,
            working_retention=0.95,
            evaluator_b=ev_b,
            calibration_b=cal_b,
            eval_k_on_b=[k_star],
            grid_step=32,
        )
        greedy_base = run_ranked_pruning_baseline(
            "greedy_loo",
            ev_a,
            cal_a,
            solo_drops_a,
            working_retention=0.95,
            evaluator_b=ev_b,
            calibration_b=cal_b,
            eval_k_on_b=[k_star],
            grid_step=32,
        )

        rnd_k_mask, rnd_k_actual, rnd_k_score_a = _best_archive_mask_at_or_below_k(
            rnd_res.archive, k_star
        )
        rnd_k_ret_a = None if rnd_k_score_a is None else cal_a.normalize(rnd_k_score_a)
        rnd_k_ret_b = (
            None if rnd_k_mask is None else cal_b.normalize(ev_b.evaluate(rnd_k_mask).score)
        )
        rnd_sw_ret_b = None if sw_rnd is None else cal_b.normalize(ev_b.evaluate(sw_rnd.mask).score)

        # Stage 2: Held-out Batch B verification (20x random-k + 20x conditional anchor-held-OFF)
        verifier = DirectGuildVerifier(
            ev_b,
            step0_noise_sd=gate.noise_calibration.noise_sd,
            step0_floor_sd=gate.noise_calibration.floor_sd,
            num_random_controls=20,
            run_conditional_controls=True,
        )
        rep_b = verifier.verify(cand, ver_rng)
        role_maps[task_name] = dict(rep_b.role_by_unit)

        # Save archives
        (archives_dir / f"{task_name}_me.json").write_text(
            json.dumps(me_res.archive.to_records()), encoding="utf-8"
        )
        (archives_dir / f"{task_name}_rnd.json").write_text(
            json.dumps(rnd_res.archive.to_records()), encoding="utf-8"
        )

        peak_vram_gb = torch.cuda.max_memory_allocated(0) / 1e9
        if peak_vram_gb > args.max_vram_gb:
            raise RuntimeError(f"Peak VRAM {peak_vram_gb:.2f} GB > {args.max_vram_gb} GB cap!")

        # Per-layer role counts & routing-rate summary
        layer_summary = []
        for layer_idx in range(topo.num_layers):
            units_l = [topo.to_flat_index(layer_idx, e) for e in range(masker.num_experts)]
            roles_l = [rep_b.role_by_unit[u] for u in units_l]
            layer_summary.append(
                {
                    "layer": layer_idx,
                    "essential": sum(1 for r in roles_l if r == "keystone"),
                    "backup_group": sum(1 for r in roles_l if r == "backup_guild"),
                    "supporting": sum(1 for r in roles_l if r == "supporting"),
                    "unused": sum(1 for r in roles_l if r == "unused"),
                    "m_star_active": int(sum(cand.minimal_working_mask[u] for u in units_l)),
                }
            )

        # Correlation between routing frequency and Batch A solo drop
        corr_freq_loo = float(np.corrcoef(routing_rates_flat, solo_drops_a)[0, 1])

        task_rec.update(
            {
                "routing_stats_a": {
                    "total_tokens": r_stats_a.total_tokens,
                    "mean_rate": float(np.mean(routing_rates_flat)),
                    "min_rate": float(np.min(routing_rates_flat)),
                    "max_rate": float(np.max(routing_rates_flat)),
                    "zero_routed_experts": int(np.sum(r_stats_a.selection_counts == 0)),
                    "corr_freq_vs_solo_loo": round(corr_freq_loo, 4),
                    "selection_rates_by_unit": [round(float(x), 6) for x in routing_rates_flat],
                },
                "stage1": {
                    "map_elites_occupied_bins": len(me_res.archive),
                    "map_elites_sparsest_95": None if sw_me is None else int(sw_me.active_units),
                    "random_sparsest_95": None if sw_rnd is None else int(sw_rnd.active_units),
                    "random_sparsest_95_ret_b": rnd_sw_ret_b,
                    "minimal_skeleton_k": k_star,
                    "minimal_skeleton_ret_a": cand.minimal_working_retention,
                    "minimal_skeleton_ret_b": m_star_ret_b,
                    "minimal_skeleton_metrics_b": m_star_b.metrics,
                    "static_routing_sparsest_95_a": routing_base.sparsest_working_k_a,
                    "static_routing_at_k_star": routing_base.matched_k_points[k_star].to_dict(),
                    "static_routing_curve_a": [
                        {"k": pt.k, "retention_a": pt.retention_a} for pt in routing_base.curve
                    ],
                    "greedy_loo_sparsest_95_a": greedy_base.sparsest_working_k_a,
                    "greedy_loo_at_k_star": greedy_base.matched_k_points[k_star].to_dict(),
                    "greedy_loo_curve_a": [
                        {"k": pt.k, "retention_a": pt.retention_a} for pt in greedy_base.curve
                    ],
                    "random_best_at_k_star": {
                        "k_actual": rnd_k_actual,
                        "retention_a": rnd_k_ret_a,
                        "retention_b": rnd_k_ret_b,
                    },
                    "candidates": cand.to_dict(),
                },
                "stage2_batch_b": rep_b.to_dict(),
                "layer_summary": layer_summary,
                "peak_vram_gb": round(peak_vram_gb, 3),
                "elapsed_sec": round(time.perf_counter() - t_task, 2),
            }
        )

        rt_b = routing_base.matched_k_points[k_star].retention_b or 0.0
        gl_b = greedy_base.matched_k_points[k_star].retention_b or 0.0
        print(
            f"  [Census | {task_name:11s}] k*={k_star:4d}/1024 (R_B={100*m_star_ret_b:5.1f}%) | "
            f"StaticRouting={100*rt_b:5.1f}% (k95={routing_base.sparsest_working_k_a}) | "
            f"GreedyLOO={100*gl_b:5.1f}% (k95={greedy_base.sparsest_working_k_a}) | "
            f"Rand={100*(rnd_k_ret_b or 0.0):5.1f}% | "
            f"Essential={len(rep_b.verified_keystones)} | "
            f"BackupGroups={len(rep_b.verified_guilds)} "
            f"(members={sum(g.size for g in rep_b.verified_guilds)}) | "
            f"Unused={rep_b.unused.num_unused} (ver={rep_b.unused.verified}, "
            f"R_B={100*rep_b.unused.retention_b:5.1f}%) | "
            f"peakVRAM={peak_vram_gb:.2f}GB | {task_rec['elapsed_sec']:.1f}s",
            flush=True,
        )

        payload["tasks"][task_name] = task_rec
        payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / 1e9, 3)
        payload["elapsed_seconds"] = round(time.perf_counter() - t_total, 2)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        del ev_a, ev_b
        torch.cuda.empty_cache()

    if len(role_maps) >= 2:
        payload["cross_task_overlap"] = _compute_three_task_overlap(topo, role_maps)
        print("\n[Cross-Task Overlap]", json.dumps(payload["cross_task_overlap"], indent=2))

    payload["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / 1e9, 3)
    payload["elapsed_seconds"] = round(time.perf_counter() - t_total, 2)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    masker.remove_hooks()
    del masker, model
    torch.cuda.empty_cache()
    print(
        f"\n[Done] Phase 3 OLMoE mapping completed in {payload['elapsed_seconds']/60:.1f} min | "
        f"peakVRAM={payload['peak_vram_gb']:.2f} GB -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
