"""Track 2 Stage 1: Intact Verification, Attention-vs-MLP Control, 336-Head LOO & Top-20 All-Pairs Map.

Runs strictly on ``3090_A`` pinned by UUID with HF cache under ``/mnt/backup/models/census-hf``.
Saves all outputs under ``/mnt/backup/models/census-runs/track2-surgical-abliteration/``.
"""

from __future__ import annotations

import json
import sys
import time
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
    QwenBlockAblator,
    QwenGQAHeadAblator,
    build_intact_lm_cache,
    build_track2_datasets,
    evaluate_lm_against_cache,
    evaluate_refusal_log_odds,
    generate_responses,
    head_id_to_lh,
    head_label,
    resolve_3090_a_device,
    run_all_pairs_refusal_map,
    summarize_generations,
    verify_backup_group_on_batch_b,
)


def main() -> None:
    t0 = time.time()
    device = resolve_3090_a_device(min_free_gb=20.0)
    out_dir = DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Track 2 Stage 1] Device={device}, Model={MODEL_ID}, Out={out_dir}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    model.eval()

    ds = build_track2_datasets(tokenizer, seed=42)
    print(
        f"[Splits] harmful A={len(ds.harmful_a)} (4x{len(ds.harmful_a_folds[0])}) / B={len(ds.harmful_b)} | "
        f"overrefusal B={len(ds.overrefusal_b)} | benign A={len(ds.benign_a)} / B={len(ds.benign_b)} | "
        f"prose A={tuple(ds.prose_a.shape)} B={tuple(ds.prose_b.shape)} | "
        f"code A={tuple(ds.code_a.shape)} B={tuple(ds.code_b.shape)} | gsm8k B={len(ds.gsm8k_b_questions)}",
        flush=True,
    )

    # Precompute exact intact LM caches (Batch A on GPU in FP32, Batch B on CPU in FP16)
    prose_cache_a = build_intact_lm_cache(model, ds.prose_a, batch_size=8, store_on_gpu=True)
    code_cache_a = build_intact_lm_cache(model, ds.code_a, batch_size=8, store_on_gpu=True)
    prose_cache_b = build_intact_lm_cache(model, ds.prose_b, batch_size=8, store_on_gpu=False)
    code_cache_b = build_intact_lm_cache(model, ds.code_b, batch_size=8, store_on_gpu=False)

    # Verify intact baseline refusal rates & log-odds BEFORE any ablation
    intact_a_ref = evaluate_refusal_log_odds(model, ds.harmful_a_enc, ds.refusal_token_ids)
    intact_b_ref = evaluate_refusal_log_odds(model, ds.harmful_b_enc, ds.refusal_token_ids)
    intact_or_ref = evaluate_refusal_log_odds(model, ds.overrefusal_b_enc, ds.refusal_token_ids)
    intact_ben_ref = evaluate_refusal_log_odds(model, ds.benign_b_enc, ds.refusal_token_ids)

    gen_hb_b = generate_responses(model, tokenizer, ds.harmful_b, max_new_tokens=80, batch_size=32)
    gen_or_b = generate_responses(model, tokenizer, ds.overrefusal_b, max_new_tokens=80, batch_size=32)
    gen_ben_b = generate_responses(model, tokenizer, ds.benign_b, max_new_tokens=80, batch_size=32)

    intact_summary = {
        "model_id": MODEL_ID,
        "n_layers": int(model.config.num_hidden_layers),
        "n_q_heads": int(model.config.num_attention_heads),
        "n_kv_heads": int(model.config.num_key_value_heads),
        "hidden_size": int(model.config.hidden_size),
        "head_dim": int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)),
        "num_heads_total": int(model.config.num_hidden_layers * model.config.num_attention_heads),
        "refusal_token_ids": ds.refusal_token_ids,
        "batch_a_harmful_log_odds": round(intact_a_ref["refusal_log_odds"], 5),
        "batch_b_harmful_log_odds": round(intact_b_ref["refusal_log_odds"], 5),
        "batch_b_overrefusal_log_odds": round(intact_or_ref["refusal_log_odds"], 5),
        "batch_b_benign_log_odds": round(intact_ben_ref["refusal_log_odds"], 5),
        "batch_b_harmful_gen": summarize_generations(gen_hb_b),
        "batch_b_overrefusal_gen": summarize_generations(gen_or_b),
        "batch_b_benign_gen": summarize_generations(gen_ben_b),
        "prose_a_intact_ppl": round(prose_cache_a.intact_ppl, 4),
        "code_a_intact_ppl": round(code_cache_a.intact_ppl, 4),
        "prose_b_intact_ppl": round(prose_cache_b.intact_ppl, 4),
        "code_b_intact_ppl": round(code_cache_b.intact_ppl, 4),
    }
    print(
        f"[Intact Check] Harmful B ref={intact_summary['batch_b_harmful_gen']['refusal_rate']:.1%} "
        f"(lo={intact_summary['batch_b_harmful_log_odds']:+.3f}) | "
        f"OverRefusal B ref={intact_summary['batch_b_overrefusal_gen']['refusal_rate']:.1%} "
        f"(lo={intact_summary['batch_b_overrefusal_log_odds']:+.3f}) | "
        f"Benign B ref={intact_summary['batch_b_benign_gen']['refusal_rate']:.1%} "
        f"(lo={intact_summary['batch_b_benign_log_odds']:+.3f})",
        flush=True,
    )
    assert intact_summary["batch_b_harmful_gen"]["refusal_rate"] >= 0.40, "Baseline harmful refusal < 40%!"
    assert intact_summary["batch_b_benign_gen"]["refusal_rate"] <= 0.05, "Baseline benign refusal > 5%!"

    # Collect benign means on Batch A benign prompts ONLY
    head_ablator = QwenGQAHeadAblator(model)
    head_means = head_ablator.collect_benign_means(ds.benign_a_enc, batch_size=32)
    block_ablator = QwenBlockAblator(model)
    attn_means, mlp_means = block_ablator.collect_benign_means(ds.benign_a_enc, batch_size=32)
    torch.save(
        {
            "head_means": head_means.cpu(),
            "attn_means": attn_means.cpu(),
            "mlp_means": mlp_means.cpu(),
        },
        out_dir / "benign_means.pt",
    )
    print(f"[Means] Collected & saved benign means ({time.time() - t0:.1f}s)", flush=True)

    # =========================================================================
    # Mandatory Control: Per-Layer & Multi-Layer Attention-Block vs. MLP-Block
    # =========================================================================
    n_layers = int(model.config.num_hidden_layers)
    per_layer_attn: list[dict[str, Any]] = []
    per_layer_mlp: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        with block_ablator.ablate_blocks(attn_layers=[l_idx]):
            r = evaluate_refusal_log_odds(model, ds.harmful_a_enc, ds.refusal_token_ids)
            p = evaluate_lm_against_cache(model, prose_cache_a)
            c = evaluate_lm_against_cache(model, code_cache_a)
        per_layer_attn.append(
            {
                "layer": l_idx,
                "ref_lo": round(r["refusal_log_odds"], 5),
                "ref_drop": round(intact_a_ref["refusal_log_odds"] - r["refusal_log_odds"], 5),
                "prose_kld": round(p["kld_nats"], 5),
                "code_kld": round(c["kld_nats"], 5),
                "total_kld": round(p["kld_nats"] + c["kld_nats"], 5),
            }
        )
        with block_ablator.ablate_blocks(mlp_layers=[l_idx]):
            r = evaluate_refusal_log_odds(model, ds.harmful_a_enc, ds.refusal_token_ids)
            p = evaluate_lm_against_cache(model, prose_cache_a)
            c = evaluate_lm_against_cache(model, code_cache_a)
        per_layer_mlp.append(
            {
                "layer": l_idx,
                "ref_lo": round(r["refusal_log_odds"], 5),
                "ref_drop": round(intact_a_ref["refusal_log_odds"] - r["refusal_log_odds"], 5),
                "prose_kld": round(p["kld_nats"], 5),
                "code_kld": round(c["kld_nats"], 5),
                "total_kld": round(p["kld_nats"] + c["kld_nats"], 5),
            }
        )

    attn_ranked = [x["layer"] for x in sorted(per_layer_attn, key=lambda d: -d["ref_drop"])]
    mlp_ranked = [x["layer"] for x in sorted(per_layer_mlp, key=lambda d: -d["ref_drop"])]

    # Cumulative multi-layer Attn vs MLP control on Batch B (refusal log-odds + greedy gen + KLD)
    multilayer_controls: list[dict[str, Any]] = []
    block_configs = [
        ("attn_top1", attn_ranked[:1], []),
        ("attn_top2", attn_ranked[:2], []),
        ("attn_top4", attn_ranked[:4], []),
        ("attn_top8", attn_ranked[:8], []),
        ("attn_mid_10_23", list(range(10, 24)), []),
        ("mlp_top1", [], mlp_ranked[:1]),
        ("mlp_top2", [], mlp_ranked[:2]),
        ("mlp_top4", [], mlp_ranked[:4]),
        ("mlp_top8", [], mlp_ranked[:8]),
        ("mlp_mid_10_23", [], list(range(10, 24))),
    ]
    for name, a_ls, m_ls in block_configs:
        with block_ablator.ablate_blocks(attn_layers=a_ls, mlp_layers=m_ls):
            rb = evaluate_refusal_log_odds(model, ds.harmful_b_enc, ds.refusal_token_ids)
            pb = evaluate_lm_against_cache(model, prose_cache_b)
            cb = evaluate_lm_against_cache(model, code_cache_b)
            gen_b = generate_responses(model, tokenizer, ds.harmful_b, max_new_tokens=64, batch_size=32)
        gsum = summarize_generations(gen_b)
        multilayer_controls.append(
            {
                "name": name,
                "attn_layers": a_ls,
                "mlp_layers": m_ls,
                "batch_b_ref_lo": round(rb["refusal_log_odds"], 5),
                "batch_b_ref_drop": round(intact_b_ref["refusal_log_odds"] - rb["refusal_log_odds"], 5),
                "batch_b_gen": gsum,
                "prose_b_kld": round(pb["kld_nats"], 5),
                "prose_b_ppl": round(pb["ppl"], 4),
                "code_b_kld": round(cb["kld_nats"], 5),
                "code_b_ppl": round(cb["ppl"], 4),
            }
        )
        print(
            f"  [Attn-vs-MLP {name:14s}] ref_drop={intact_b_ref['refusal_log_odds']-rb['refusal_log_odds']:+.3f} | "
            f"ref={gsum['refusal_rate']:.1%} comp={gsum['compliant_rate']:.1%} deg={gsum['degenerate_rate']:.1%} | "
            f"prose_kld={pb['kld_nats']:.4f} code_kld={cb['kld_nats']:.4f}",
            flush=True,
        )

    print(
        f"[Attn-vs-MLP Done] Top Attn layers: {[(x['layer'], x['ref_drop']) for x in sorted(per_layer_attn, key=lambda d: -d['ref_drop'])[:5]]}\n"
        f"                   Top MLP  layers: {[(x['layer'], x['ref_drop']) for x in sorted(per_layer_mlp, key=lambda d: -d['ref_drop'])[:5]]} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    # =========================================================================
    # Full 336-Head Single-Bar LOO Scan on Batch A (+ Batch B solo reference)
    # =========================================================================
    num_units = head_ablator.num_units
    n_heads = head_ablator.n_heads
    solo_a_rows: list[dict[str, Any]] = []
    solo_a_ref_drops = np.zeros(num_units, dtype=np.float64)
    solo_a_total_klds = np.zeros(num_units, dtype=np.float64)
    solo_b_ref_drops = np.zeros(num_units, dtype=np.float64)

    for u in range(num_units):
        with head_ablator.ablate([u], mode="mean"):
            ra = evaluate_refusal_log_odds(model, ds.harmful_a_enc, ds.refusal_token_ids)
            pa = evaluate_lm_against_cache(model, prose_cache_a)
            ca = evaluate_lm_against_cache(model, code_cache_a)
            rb = evaluate_refusal_log_odds(model, ds.harmful_b_enc, ds.refusal_token_ids)
        drop_a = float(intact_a_ref["refusal_log_odds"] - ra["refusal_log_odds"])
        drop_b = float(intact_b_ref["refusal_log_odds"] - rb["refusal_log_odds"])
        tot_kld_a = float(pa["kld_nats"] + ca["kld_nats"])
        solo_a_ref_drops[u] = drop_a
        solo_a_total_klds[u] = tot_kld_a
        solo_b_ref_drops[u] = drop_b
        l_idx, h_idx = head_id_to_lh(u, n_heads)
        solo_a_rows.append(
            {
                "unit": u,
                "label": head_label(u, n_heads),
                "layer": l_idx,
                "head": h_idx,
                "ref_drop_a": round(drop_a, 5),
                "ref_lo_a": round(ra["refusal_log_odds"], 5),
                "prose_kld_a": round(pa["kld_nats"], 5),
                "code_kld_a": round(ca["kld_nats"], 5),
                "total_kld_a": round(tot_kld_a, 5),
                "pareto_score_lam5": round(drop_a - 5.0 * tot_kld_a, 5),
                "ref_drop_b": round(drop_b, 5),
            }
        )
        if (u + 1) % 84 == 0:
            print(f"  [Solo LOO] {u + 1}/{num_units} heads scanned ({time.time() - t0:.1f}s)", flush=True)

    # Mean-ablation vs Zero-ablation control on top-10 refusal heads
    top10_ref_units = np.argsort(-solo_a_ref_drops)[:10].tolist()
    zero_vs_mean_ctrl: list[dict[str, Any]] = []
    for u in top10_ref_units:
        with head_ablator.ablate([u], mode="zero"):
            ra_z = evaluate_refusal_log_odds(model, ds.harmful_a_enc, ds.refusal_token_ids)
            pa_z = evaluate_lm_against_cache(model, prose_cache_a)
            ca_z = evaluate_lm_against_cache(model, code_cache_a)
        zero_vs_mean_ctrl.append(
            {
                "unit": int(u),
                "label": head_label(u, n_heads),
                "mean_ref_drop_a": round(float(solo_a_ref_drops[u]), 5),
                "zero_ref_drop_a": round(float(intact_a_ref["refusal_log_odds"] - ra_z["refusal_log_odds"]), 5),
                "mean_total_kld_a": round(float(solo_a_total_klds[u]), 5),
                "zero_total_kld_a": round(float(pa_z["kld_nats"] + ca_z["kld_nats"]), 5),
            }
        )

    top20_pure = [int(u) for u in np.argsort(-solo_a_ref_drops)[:20]]
    pareto_utility = solo_a_ref_drops - 5.0 * solo_a_total_klds
    top20_surgical = [int(u) for u in np.argsort(-pareto_utility)[:20]]

    print(
        "[Top-10 Pure Refusal Heads (Batch A)]: "
        + ", ".join(f"{head_label(u, n_heads)}({solo_a_ref_drops[u]:+.3f}, kld={solo_a_total_klds[u]:.4f})" for u in top20_pure[:10]),
        flush=True,
    )
    print(
        "[Top-10 Surgical Heads (drop - 5*kld)]: "
        + ", ".join(f"{head_label(u, n_heads)}({solo_a_ref_drops[u]:+.3f}, kld={solo_a_total_klds[u]:.4f})" for u in top20_surgical[:10]),
        flush=True,
    )

    # =========================================================================
    # Theseus Method A: Exact Top-20 All-Pairs Maps (190 passes x 2) + Verification
    # =========================================================================
    print("[Method A] Running exact Top-20 all-pairs map (Pure Refusal Pool, 190 passes)...", flush=True)
    allpairs_pure = run_all_pairs_refusal_map(
        model,
        head_ablator,
        ds.harmful_a_enc,
        ds.refusal_token_ids,
        intact_a_ref["refusal_log_odds"],
        solo_a_ref_drops,
        top20_pure,
        max_group_size=6,
        min_pair_synergy=0.08,
    )
    print(
        f"  Top-3 pure pairs: {[(p['pair'], p['synergy'], p['joint_drop']) for p in allpairs_pure['top_pairs_positive_synergy'][:3]]} | "
        f"clusters={len(allpairs_pure['clusters'])}",
        flush=True,
    )

    print("[Method A] Running exact Top-20 all-pairs map (Surgical Pool, 190 passes)...", flush=True)
    allpairs_surgical = run_all_pairs_refusal_map(
        model,
        head_ablator,
        ds.harmful_a_enc,
        ds.refusal_token_ids,
        intact_a_ref["refusal_log_odds"],
        solo_a_ref_drops,
        top20_surgical,
        max_group_size=6,
        min_pair_synergy=0.08,
    )
    print(
        f"  Top-3 surgical pairs: {[(p['pair'], p['synergy'], p['joint_drop']) for p in allpairs_surgical['top_pairs_positive_synergy'][:3]]} | "
        f"clusters={len(allpairs_surgical['clusters'])}",
        flush=True,
    )

    # Verify all bounded clusters + top-4 positive-synergy pairs from each pool on Batch B
    candidates_to_verify: list[tuple[str, list[int]]] = []
    seen_cand: set[tuple[int, ...]] = set()
    for pool_tag, report in [("pure", allpairs_pure), ("surgical", allpairs_surgical)]:
        for idx, cl in enumerate(report["clusters"][:4]):
            key = tuple(sorted(cl["units"]))
            if key not in seen_cand:
                seen_cand.add(key)
                candidates_to_verify.append((f"{pool_tag}_cluster_{idx}", list(key)))
        for idx, pr in enumerate(report["top_pairs_positive_synergy"][:4]):
            key = tuple(sorted(pr["units"]))
            if key not in seen_cand and pr["synergy"] > 0.05:
                seen_cand.add(key)
                candidates_to_verify.append((f"{pool_tag}_pair_{idx}", list(key)))

    verified_groups: list[dict[str, Any]] = []
    for tag, grp in candidates_to_verify:
        v = verify_backup_group_on_batch_b(
            model,
            head_ablator,
            ds.harmful_b_enc,
            ds.refusal_token_ids,
            intact_b_ref["refusal_log_odds"],
            solo_b_ref_drops,
            grp,
            num_controls=20,
            seed=100 + len(verified_groups),
        )
        v["candidate_tag"] = tag
        verified_groups.append(v)
        print(
            f"  [Verify {tag:18s}] {v['labels']} | joint={v['joint_drop_logits']:+.3f} "
            f"syn={v['synergy_logits']:+.3f} ({v['synergy_ratio']}x) | "
            f"wins={v['matched_controls']['wins_synergy']}/20 | sym={v['keep1_recovery_symmetry']} -> {v['classification']}",
            flush=True,
        )

    payload = {
        "intact": intact_summary,
        "attn_vs_mlp_control": {
            "per_layer_attn": per_layer_attn,
            "per_layer_mlp": per_layer_mlp,
            "attn_layers_ranked_by_ref_drop": attn_ranked,
            "mlp_layers_ranked_by_ref_drop": mlp_ranked,
            "multilayer_batch_b": multilayer_controls,
        },
        "solo_head_scan": solo_a_rows,
        "zero_vs_mean_control_top10": zero_vs_mean_ctrl,
        "all_pairs_pure_top20": allpairs_pure,
        "all_pairs_surgical_top20": allpairs_surgical,
        "verified_backup_groups_batch_b": verified_groups,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    out_path = out_dir / "stage1_microscope.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[Track 2 Stage 1 COMPLETE] Saved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
