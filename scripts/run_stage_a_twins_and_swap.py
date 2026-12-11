"""Stage A4: Fixed Swappability reporting (Single-Head vs Simultaneous Multi-Head/Full-Model,
Layer mean vs min, L0 vs L6) + cleaned A1/A2 head maps on all 8 existing twins (ZERO new training).

Outputs durable JSON to ``/mnt/backup/models/census-runs/stage-a-microscope/stage_a_twins_and_swap.json``.
"""

from __future__ import annotations

import json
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

from run_phase2b_swappability import _eval_swappability_pair  # noqa: E402
from run_stage_a_gpt2_and_45m import _all_solo_scan  # noqa: E402

from head_census.analytics.pairwise import compute_all_pairs_top_k  # noqa: E402
from head_census.core.interfaces import CalibrationStats  # noqa: E402
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.tiny_gpt import (  # noqa: E402
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import build_wikitext2_splits  # noqa: E402


def _spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _slot_overlap_metrics(parent_map: dict[str, Any], twin_map: dict[str, Any]) -> dict[str, Any]:
    p_ess = set(parent_map["essential_labels"])
    t_ess = set(twin_map["essential_labels"])
    inter_ess = sorted(p_ess & t_ess)
    union_ess = sorted(p_ess | t_ess)
    jacc_ess = float(len(inter_ess) / len(union_ess)) if union_ess else 1.0
    recall_ess = float(len(inter_ess) / len(p_ess)) if p_ess else 1.0

    p_top5 = set(r["label"] for r in parent_map["top20_by_raw_drop"][:5])
    t_top5 = set(r["label"] for r in twin_map["top20_by_raw_drop"][:5])
    p_top10 = set(r["label"] for r in parent_map["top20_by_raw_drop"][:10])
    t_top10 = set(r["label"] for r in twin_map["top20_by_raw_drop"][:10])

    p_drops = np.asarray([r["raw_drop_b"] for r in parent_map["all_heads"]], dtype=np.float64)
    t_drops = np.asarray([r["raw_drop_b"] for r in twin_map["all_heads"]], dtype=np.float64)
    pearson = float(np.corrcoef(p_drops, t_drops)[0, 1]) if np.std(p_drops) > 1e-12 and np.std(t_drops) > 1e-12 else 0.0
    spearman = _spearman_rank_corr(p_drops, t_drops)

    # Exact rank-1 head match
    p_rank1 = parent_map["top20_by_raw_drop"][0]["label"]
    t_rank1 = twin_map["top20_by_raw_drop"][0]["label"]

    return {
        "parent_essential": sorted(p_ess),
        "twin_essential": sorted(t_ess),
        "shared_essential": inter_ess,
        "essential_jaccard": round(jacc_ess, 4),
        "essential_parent_recall": round(recall_ess, 4),
        "top5_overlap": len(p_top5 & t_top5),
        "top5_jaccard": round(len(p_top5 & t_top5) / max(1, len(p_top5 | t_top5)), 4),
        "top10_overlap": len(p_top10 & t_top10),
        "rank1_parent": p_rank1,
        "rank1_twin": t_rank1,
        "rank1_exact_match": bool(p_rank1 == t_rank1),
        "solo_drop_pearson_r": round(pearson, 4),
        "solo_drop_spearman_r": round(spearman, 4),
    }


def _map_one_tiny_model(
    model: TinyGPT,
    cal_batches: list[torch.Tensor],
    induction_batch_b,
    prose_batch_b,
    noise_sd_by_task: dict[str, float],
) -> dict[str, Any]:
    masker = TinyGPTHeadMasker(model, ablation_mode="zero")
    masker.calibrate_means(cal_batches)
    masker.set_ablation_mode("mean")
    out: dict[str, Any] = {}
    try:
        for tname, ev in [
            ("induction", TinyGPTInductionEvaluator(masker, induction_batch_b, mask_chunk_size=16)),
            ("prose", TinyGPTProseEvaluator(masker, prose_batch_b, mask_chunk_size=8)),
        ]:
            intact = ev.evaluate(ev.all_on_mask())
            floor = ev.evaluate(ev.all_off_mask())
            cal = CalibrationStats(
                intact_score=intact.score,
                floor_score=floor.score,
                noise_sd=noise_sd_by_task[tname],
            )
            all_solo, solo_summary = _all_solo_scan(ev, cal, intact, single_bar_drop=0.08)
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
            out[tname] = {
                "solo_single_bar": solo_summary,
                "top5_pairs_nats": ap.top_pairs("nats", n=5),
                "top5_pairs_logits": ap.top_pairs("logits", n=5),
                "clusters_nats": [c.to_dict() for c in ap.clusters_nats],
                "clusters_logits": [c.to_dict() for c in ap.clusters_logits],
            }
            del ev
    finally:
        masker.remove_hooks()
        del masker
        torch.cuda.empty_cache()
    return out


def main() -> None:
    t0 = time.perf_counter()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    out_dir = Path("/mnt/backup/models/census-runs/stage-a-microscope")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})", flush=True)

    p2_dir = Path("/mnt/backup/models/census-runs/phase2-45m")
    twins_root = Path("/mnt/backup/models/census-runs/phase2b-45m/swappability/twins")
    p2_summary = json.loads((p2_dir / "phase2_census_summary.json").read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))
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

    fork_steps = [500, 1000, 2500, 5000]
    results: dict[str, Any] = {
        "experiment": "stage_a4_swappability_fixed_and_twin_head_maps",
        "fork_steps": fork_steps,
        "optimizers": {},
    }

    for opt_name in ("adamw", "muon"):
        print(f"\n================ [Stage A4 | {opt_name.upper()}] ================", flush=True)
        parent_ckpt = torch.load(
            p2_dir / "checkpoints" / opt_name / "step_010000.pt",
            map_location="cpu",
            weights_only=False,
        )
        cfg = TinyGPTConfig(**parent_ckpt["config"])
        parent_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
        parent_model.load_state_dict(parent_ckpt["state_dict"])
        parent_model.eval()

        p2_final = [r for r in p2_summary["optimizers"][opt_name] if int(r["step"]) == 10000][0]
        noise_sd_map = {
            t: float(p2_final["tasks"][t]["step0_gate"]["noise_intact_sd"])
            for t in ("induction", "prose")
        }

        # Map parent with cleaned A1/A2
        parent_maps = _map_one_tiny_model(
            parent_model, cal_batches, induction_splits.batch_b, prose_corpus.eval_splits.batch_b, noise_sd_map
        )
        print(
            f"  [Parent {opt_name}] IND essential={parent_maps['induction']['solo_single_bar']['essential_labels']} | "
            f"PRO essential={parent_maps['prose']['solo_single_bar']['essential_labels']}",
            flush=True,
        )

        # Build single-bar role maps for parent swappability breakdown
        roles_ind: dict[int, str] = {}
        roles_pro: dict[int, str] = {}
        for tname, target_roles in [("induction", roles_ind), ("prose", roles_pro)]:
            old_roles = {
                int(u): r
                for u, r in p2_final["tasks"][tname]["stage2_batch_b"]["role_by_unit"].items()
            }
            ess_set = {r["unit"] for r in parent_maps[tname]["solo_single_bar"]["essential_details"]}
            for u in range(64):
                if u in ess_set:
                    target_roles[u] = "keystone"
                else:
                    target_roles[u] = old_roles.get(u, "supporting")

        # Parent masker & evaluators for swappability
        parent_masker = TinyGPTHeadMasker(parent_model, ablation_mode="zero")
        parent_masker.calibrate_means(cal_batches)
        parent_masker.set_ablation_mode("mean")
        ev_ind = TinyGPTInductionEvaluator(parent_masker, induction_splits.batch_b, mask_chunk_size=16)
        ev_pro = TinyGPTProseEvaluator(parent_masker, prose_corpus.eval_splits.batch_b, mask_chunk_size=8)
        cal_ind = CalibrationStats(
            intact_score=ev_ind.evaluate(ev_ind.all_on_mask()).score,
            floor_score=ev_ind.evaluate(ev_ind.all_off_mask()).score,
            noise_sd=noise_sd_map["induction"],
        )
        cal_pro = CalibrationStats(
            intact_score=ev_pro.evaluate(ev_pro.all_on_mask()).score,
            floor_score=ev_pro.evaluate(ev_pro.all_off_mask()).score,
            noise_sd=noise_sd_map["prose"],
        )

        swap_rng = np.random.default_rng(777001 if opt_name == "adamw" else 777002)
        forks_out: dict[str, Any] = {}

        for k in fork_steps:
            twin_path = twins_root / opt_name / f"fork_{k:06d}_step_010000.pt"
            twin_ckpt = torch.load(twin_path, map_location="cpu", weights_only=False)
            twin_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
            twin_model.load_state_dict(twin_ckpt["state_dict"])
            twin_model.eval()

            # 1. Fixed Swappability table (Single-Head Mean vs Simultaneous Full-Model/Essential/Layer)
            ind_swap = _eval_swappability_pair(
                parent_model,
                twin_model,
                task_name="induction",
                evaluator_parent=ev_ind,
                cal_parent=cal_ind,
                role_by_unit=roles_ind,
                rng=swap_rng,
                num_random_swaps=20,
            )
            pro_swap = _eval_swappability_pair(
                parent_model,
                twin_model,
                task_name="prose",
                evaluator_parent=ev_pro,
                cal_parent=cal_pro,
                role_by_unit=roles_pro,
                rng=swap_rng,
                num_random_swaps=20,
            )

            # 2. Cleaned A1/A2 map on the Twin checkpoint itself + exact slot overlap vs Parent!
            twin_maps = _map_one_tiny_model(
                twin_model, cal_batches, induction_splits.batch_b, prose_corpus.eval_splits.batch_b, noise_sd_map
            )
            overlap_ind = _slot_overlap_metrics(
                parent_maps["induction"]["solo_single_bar"], twin_maps["induction"]["solo_single_bar"]
            )
            overlap_pro = _slot_overlap_metrics(
                parent_maps["prose"]["solo_single_bar"], twin_maps["prose"]["solo_single_bar"]
            )

            print(
                f"  [Twin {opt_name:5s} k={k:4d}] SWAP IND: 1h-mean={100*ind_swap['mean_single_head_swap']['all_64_heads']['mean_swap_ret']:5.1f}% "
                f"| sim-all64={100*ind_swap['simultaneous_multi_head_swap']['full_model_all_64_heads']['swap_retention_b']:5.1f}% "
                f"| sim-ess={100*ind_swap['simultaneous_multi_head_swap']['essential_heads']['swap_retention_b']:5.1f}% "
                f"| L-mean={100*ind_swap['per_layer_mean_swap_ret']:5.1f}% "
                f"L-min=L{ind_swap['per_layer_min_layer']}({100*ind_swap['per_layer_min_swap_ret']:5.1f}%) "
                f"[L0={100*ind_swap['layer0_swap_ret']:5.1f}% vs L6={100*ind_swap['layer6_swap_ret']:5.1f}%]",
                flush=True,
            )
            print(
                f"  [Twin {opt_name:5s} k={k:4d}] SWAP PRO: 1h-mean={100*pro_swap['mean_single_head_swap']['all_64_heads']['mean_swap_ret']:5.1f}% "
                f"| sim-all64={100*pro_swap['simultaneous_multi_head_swap']['full_model_all_64_heads']['swap_retention_b']:5.1f}% "
                f"| sim-ess={100*pro_swap['simultaneous_multi_head_swap']['essential_heads']['swap_retention_b']:5.1f}% "
                f"| L-mean={100*pro_swap['per_layer_mean_swap_ret']:5.1f}% "
                f"L-min=L{pro_swap['per_layer_min_layer']}({100*pro_swap['per_layer_min_swap_ret']:5.1f}%) "
                f"[L0={100*pro_swap['layer0_swap_ret']:5.1f}% vs L6={100*pro_swap['layer6_swap_ret']:5.1f}%]",
                flush=True,
            )
            print(
                f"  [Twin {opt_name:5s} k={k:4d}] SLOT OVERLAP: "
                f"IND ess={overlap_ind['twin_essential']} (Jacc={overlap_ind['essential_jaccard']:.2f}, "
                f"Spearman={overlap_ind['solo_drop_spearman_r']:.3f}, top5={overlap_ind['top5_overlap']}/5) | "
                f"PRO ess={overlap_pro['twin_essential']} (Jacc={overlap_pro['essential_jaccard']:.2f}, "
                f"Spearman={overlap_pro['solo_drop_spearman_r']:.3f}, top5={overlap_pro['top5_overlap']}/5)",
                flush=True,
            )

            forks_out[str(k)] = {
                "fork_step": k,
                "swappability_fixed": {
                    "induction": {
                        "mean_single_head_swap": ind_swap["mean_single_head_swap"],
                        "simultaneous_multi_head_swap": ind_swap["simultaneous_multi_head_swap"],
                        "per_layer_mean_swap_ret": ind_swap["per_layer_mean_swap_ret"],
                        "per_layer_min_swap_ret": ind_swap["per_layer_min_swap_ret"],
                        "per_layer_min_layer": ind_swap["per_layer_min_layer"],
                        "layer0_swap_ret": ind_swap["layer0_swap_ret"],
                        "layer6_swap_ret": ind_swap["layer6_swap_ret"],
                        "per_layer": ind_swap["per_layer"],
                        "random_same_layer_control": ind_swap["random_same_layer_control"],
                    },
                    "prose": {
                        "mean_single_head_swap": pro_swap["mean_single_head_swap"],
                        "simultaneous_multi_head_swap": pro_swap["simultaneous_multi_head_swap"],
                        "per_layer_mean_swap_ret": pro_swap["per_layer_mean_swap_ret"],
                        "per_layer_min_swap_ret": pro_swap["per_layer_min_swap_ret"],
                        "per_layer_min_layer": pro_swap["per_layer_min_layer"],
                        "layer0_swap_ret": pro_swap["layer0_swap_ret"],
                        "layer6_swap_ret": pro_swap["layer6_swap_ret"],
                        "per_layer": pro_swap["per_layer"],
                        "random_same_layer_control": pro_swap["random_same_layer_control"],
                    },
                },
                "twin_head_maps": twin_maps,
                "slot_overlap_vs_parent": {
                    "induction": overlap_ind,
                    "prose": overlap_pro,
                },
            }
            del twin_model, twin_ckpt
            torch.cuda.empty_cache()

        parent_masker.remove_hooks()
        del parent_masker, parent_model, ev_ind, ev_pro
        torch.cuda.empty_cache()

        results["optimizers"][opt_name] = {
            "parent_maps": parent_maps,
            "forks": forks_out,
        }

    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_path = out_dir / "stage_a_twins_and_swap.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Done] Stage A4 completed in {results['elapsed_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
