"""Track 1 Part 1B: Layer-0 + Embedding Joint Swap Physics Test on all 8 existing twins.

Directly tests Fable's physics hypothesis: is Layer 0's catastrophic swap drop
(47.9% AdamW / 54.7% Muon at k=2500; worst in 16/16 twin x task cells) caused by
rare-token embedding drift rather than Layer-0 non-modularity?

Evaluates on all 8 existing AdamW & Muon twins (k = 500, 1000, 2500, 5000) on unseen Batch B
(Induction & Prose), handling tied wte/lm_head cleanly by testing BOTH tied and untied swaps:
  - L0_attn alone (reproduces Stage A4)
  - L0_attn + ln1
  - L0_attn + wte (tied: wte + lm_head)
  - L0_attn + wte_input_only (untied: input wte only, parent lm_head)
  - L0_attn + wte (tied) + ln_f
  - L0_full_block (ln1 + attn + ln2 + mlp)
  - L0_full_block + wte_input_only (untied)
  - L0_full_block + wte (tied)
  - L0_full_block + wte (tied) + ln_f
  - Controls: wte_tied_only, wte_input_only, lm_head_only
  - Reference: L6_attn, L6_full_block
Plus token-frequency-stratified embedding drift diagnostics between Parent and Twin.

Outputs: /mnt/backup/models/census-runs/track1-lockin/part1b_l0_physics.json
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

from run_track1_common import (  # noqa: E402
    compute_embedding_drift_stats,
    is_weight_tied,
    restore_components_,
    swap_components_,
)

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


SWAP_SPECS: list[tuple[str, list[str]]] = [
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


def _eval_l0_battery(
    parent_model: TinyGPT,
    twin_model: TinyGPT,
    ev,
    cal: CalibrationStats,
) -> dict[str, Any]:
    all_on = ev.all_on_mask()
    intact_sc = ev.evaluate(all_on)
    tied_before = is_weight_tied(parent_model)

    conds: dict[str, Any] = {}
    for name, comps in SWAP_SPECS:
        bk = swap_components_(parent_model, twin_model, comps)
        try:
            sc = ev.evaluate(all_on)
        finally:
            restore_components_(parent_model, bk)
        ret = float(cal.normalize(sc.score))
        conds[name] = {
            "components": comps,
            "swap_retention_b": round(ret, 5),
            "raw_score_b": round(float(sc.score), 5),
            "ce_loss_b": round(float(sc.metrics["ce_loss"]), 5),
            "delta_nats_b": round(float(sc.metrics["ce_loss"] - intact_sc.metrics["ce_loss"]), 5),
            "ppl_b": round(float(sc.metrics["ppl"]), 4),
            "accuracy_b": round(float(sc.metrics["accuracy"]), 5),
            "top1_agreement_b": round(float(sc.metrics["top1_agreement"]), 5),
            "logit_margin_b": round(float(sc.metrics["logit_margin"]), 5),
        }

    # Verify restoration left model bit-for-bit identical and weight-tying intact
    assert is_weight_tied(parent_model) == tied_before, "Weight tying was altered after restore!"
    post_sc = ev.evaluate(all_on)
    assert abs(post_sc.score - intact_sc.score) < 1e-6, (
        f"Parent model score drifted after swap/restore: {intact_sc.score} vs {post_sc.score}"
    )

    return {
        "intact_score_b": round(float(intact_sc.score), 5),
        "floor_score_b": round(float(cal.floor_score), 5),
        "intact_metrics_b": {k: round(float(v), 5) for k, v in intact_sc.metrics.items()},
        "conditions": conds,
    }


def main() -> None:
    t0 = time.perf_counter()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    out_dir = Path("/mnt/backup/models/census-runs/track1-lockin")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Part 1B] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})", flush=True)

    p2_dir = Path("/mnt/backup/models/census-runs/phase2-45m")
    twins_root = Path("/mnt/backup/models/census-runs/phase2b-45m/swappability/twins")

    # Compute FineWeb-Edu token frequency table once for rare-vs-common embedding drift analysis
    train_tokens = np.memmap(p2_dir / "data" / "train_tokens.bin", dtype=np.uint16, mode="r")
    token_counts = np.bincount(np.asarray(train_tokens[:163_840_000], dtype=np.int64), minlength=50257)
    del train_tokens

    # Exact Stage A / Phase 2 Batch B splits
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
        "experiment": "track1_part1b_layer0_embedding_joint_swap",
        "fork_steps": fork_steps,
        "swap_conditions": [name for name, _ in SWAP_SPECS],
        "optimizers": {},
    }

    for opt_name in ("adamw", "muon"):
        print(f"\n================ [Part 1B | {opt_name.upper()}] ================", flush=True)
        parent_ckpt = torch.load(
            p2_dir / "checkpoints" / opt_name / "step_010000.pt",
            map_location="cpu",
            weights_only=False,
        )
        cfg = TinyGPTConfig(**parent_ckpt["config"])
        parent_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
        parent_model.load_state_dict(parent_ckpt["state_dict"])
        parent_model.eval()
        tied_flag = is_weight_tied(parent_model)
        print(f"  [Parent {opt_name}] tie_weights={cfg.tie_weights} | is_weight_tied={tied_flag}", flush=True)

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

        forks_out: dict[str, Any] = {}
        for k in fork_steps:
            twin_path = twins_root / opt_name / f"fork_{k:06d}_step_010000.pt"
            twin_ckpt = torch.load(twin_path, map_location="cpu", weights_only=False)
            twin_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
            twin_model.load_state_dict(twin_ckpt["state_dict"])
            twin_model.eval()

            ind_res = _eval_l0_battery(parent_model, twin_model, ev_ind, cal_ind)
            pro_res = _eval_l0_battery(parent_model, twin_model, ev_pro, cal_pro)
            emb_drift = compute_embedding_drift_stats(
                parent_model,
                twin_model,
                token_counts=token_counts,
                induction_ids=induction_splits.batch_b.input_ids,
                prose_ids=prose_corpus.eval_splits.batch_b.input_ids,
            )

            ci = ind_res["conditions"]
            cp = pro_res["conditions"]
            print(
                f"  [{opt_name:5s} k={k:4d}] IND: "
                f"L0={100*ci['l0_attn']['swap_retention_b']:5.1f}% | "
                f"L0+wte(in)={100*ci['l0_attn_plus_wte_input_only']['swap_retention_b']:5.1f}% | "
                f"L0+wte(tied)={100*ci['l0_attn_plus_wte_tied']['swap_retention_b']:5.1f}% | "
                f"L0+wte+lnf={100*ci['l0_attn_plus_wte_tied_plus_ln_f']['swap_retention_b']:5.1f}% | "
                f"Blk0={100*ci['l0_full_block']['swap_retention_b']:5.1f}% | "
                f"Blk0+wte(in)={100*ci['l0_full_block_plus_wte_input_only']['swap_retention_b']:5.1f}% | "
                f"wte(in)={100*ci['wte_input_only']['swap_retention_b']:5.1f}% | "
                f"L6={100*ci['l6_attn']['swap_retention_b']:5.1f}%",
                flush=True,
            )
            print(
                f"  [{opt_name:5s} k={k:4d}] PRO: "
                f"L0={100*cp['l0_attn']['swap_retention_b']:5.1f}% | "
                f"L0+wte(in)={100*cp['l0_attn_plus_wte_input_only']['swap_retention_b']:5.1f}% | "
                f"L0+wte(tied)={100*cp['l0_attn_plus_wte_tied']['swap_retention_b']:5.1f}% | "
                f"L0+wte+lnf={100*cp['l0_attn_plus_wte_tied_plus_ln_f']['swap_retention_b']:5.1f}% | "
                f"Blk0={100*cp['l0_full_block']['swap_retention_b']:5.1f}% | "
                f"Blk0+wte(in)={100*cp['l0_full_block_plus_wte_input_only']['swap_retention_b']:5.1f}% | "
                f"wte(in)={100*cp['wte_input_only']['swap_retention_b']:5.1f}% | "
                f"L6={100*cp['l6_attn']['swap_retention_b']:5.1f}%",
                flush=True,
            )
            print(
                f"  [{opt_name:5s} k={k:4d}] WTE cos: "
                f"rare(1-50)={emb_drift['freq_rare_1_to_50']['mean_cosine']:.4f} | "
                f"mid={emb_drift['freq_mid_51_to_1000']['mean_cosine']:.4f} | "
                f"common={emb_drift['freq_common_gt_1000']['mean_cosine']:.4f} | "
                f"ind_B={emb_drift['induction_batch_b_tokens']['mean_cosine']:.4f} | "
                f"pro_B={emb_drift['prose_batch_b_tokens']['mean_cosine']:.4f}",
                flush=True,
            )

            forks_out[str(k)] = {
                "fork_step": k,
                "induction": ind_res,
                "prose": pro_res,
                "embedding_drift": emb_drift,
            }
            del twin_model, twin_ckpt
            torch.cuda.empty_cache()

        masker.remove_hooks()
        del masker, parent_model, ev_ind, ev_pro
        torch.cuda.empty_cache()

        results["optimizers"][opt_name] = {
            "tie_weights": bool(cfg.tie_weights),
            "is_weight_tied": tied_flag,
            "forks": forks_out,
        }

    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_path = out_dir / "part1b_l0_physics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Done] Part 1B completed in {results['elapsed_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
