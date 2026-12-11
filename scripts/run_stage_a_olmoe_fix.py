"""Stage A5: Re-evaluate saved Phase 3 OLMoE routing-frequency and MAP-Elites masks on Batch B
BEFORE (pre-softmax -inf masking) vs. AFTER (post-softmax pre-topk masking).

Automatically checks free VRAM on RTX 4090 (pinned by UUID):
  - If >= 17 GB free: keeps full BF16 model resident on RTX 4090.
  - Otherwise: streams one decoder layer at a time through RTX 4090 (peak VRAM <= 2.5 GB,
    zero impact on any resident GPU processes, identical BF16 math).

Outputs durable JSON to ``/mnt/backup/models/census-runs/stage-a-microscope/stage_a_olmoe_fix.json``.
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
from transformers import AutoTokenizer, OlmoeForCausalLM  # noqa: E402

from head_census.core.interfaces import CalibrationStats  # noqa: E402
from head_census.core.search import top_k_mask_from_ranking  # noqa: E402
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.olmoe import OLMoEExpertMasker, OLMoELMEvaluator  # noqa: E402
from head_census.tasks.olmoe_tasks import (  # noqa: E402
    build_olmoe_math_splits,
    build_olmoe_prose_splits,
    build_olmoe_python_code_splits,
)

MODEL_REPO = "allenai/OLMoE-1B-7B-0924-Instruct"
MODEL_REVISION = "7f1c97f440f06ce36705e4f2b843edb5925f4498"


def _install_layer_streaming_hooks(model: OlmoeForCausalLM, gpu_device: torch.device) -> list[Any]:
    """Keep embed_tokens/norm/lm_head on GPU and stream each MoE layer onto GPU during forward.

    Peak GPU VRAM stays <= 2.5 GB while running every MoE matmul on RTX 4090 in BF16.
    """
    cpu = torch.device("cpu")
    model.model.embed_tokens.to(gpu_device)
    model.model.norm.to(gpu_device)
    model.lm_head.to(gpu_device)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(gpu_device)

    handles: list[Any] = []
    for layer in model.model.layers:
        layer.to(cpu)

        def make_pre(mod):
            def pre_hook(_m, args, kwargs):
                mod.to(gpu_device, non_blocking=False)
                return args, kwargs

            return pre_hook

        def make_post(mod):
            def post_hook(_m, _args, _kwargs, output):
                mod.to(cpu, non_blocking=False)
                return output

            return post_hook

        handles.append(layer.register_forward_pre_hook(make_pre(layer), with_kwargs=True))
        handles.append(layer.register_forward_hook(make_post(layer), with_kwargs=True))
    return handles


def main() -> None:
    t0 = time.perf_counter()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    out_dir = Path("/mnt/backup/models/census-runs/stage-a-microscope")
    out_dir.mkdir(parents=True, exist_ok=True)

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / 1e9
    total_gb = total_bytes / 1e9
    use_streaming = free_gb < 17.5
    print(
        f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)}) | "
        f"VRAM free={free_gb:.2f}/{total_gb:.2f} GB | layer_streaming={use_streaming}",
        flush=True,
    )

    p3_path = Path("/mnt/backup/models/census-runs/phase3-olmoe/phase3_olmoe_summary.json")
    p3 = json.loads(p3_path.read_text(encoding="utf-8"))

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
    )
    model.eval()

    stream_handles: list[Any] = []
    if use_streaming:
        stream_handles = _install_layer_streaming_hooks(model, device)
    else:
        model.to(device)

    # Exact Phase 3 seed=20261210 Batch B splits
    master_rng = np.random.default_rng(int(p3["seed"]))
    split_rngs = master_rng.spawn(3)
    splits_by_task = {
        "python_code": build_olmoe_python_code_splits(
            tokenizer,
            split_rngs[0],
            seq_len=int(p3["seq_len"]),
            batch_size=int(p3["batch_size"]),
            num_noise_batches=10,
        ),
        "math": build_olmoe_math_splits(
            tokenizer,
            split_rngs[1],
            seq_len=int(p3["seq_len"]),
            batch_size=int(p3["batch_size"]),
            num_noise_batches=10,
        ),
        "prose": build_olmoe_prose_splits(
            tokenizer,
            split_rngs[2],
            seq_len=int(p3["seq_len"]),
            batch_size=int(p3["batch_size"]),
            num_noise_batches=10,
        ),
    }

    results: dict[str, Any] = {
        "experiment": "stage_a5_olmoe_post_softmax_masking_fix",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "norm_topk_prob": bool(model.config.norm_topk_prob),
        "layer_streaming": use_streaming,
        "tasks": {},
    }

    # Fixed random 50% mask (512 experts) for pure denominator-shift control
    rand50_rng = np.random.default_rng(20261215)
    rand50_mask = np.zeros(1024, dtype=np.int8)
    rand50_mask[rand50_rng.choice(1024, size=512, replace=False)] = 1

    for task_name in ("python_code", "math", "prose"):
        t_task = time.perf_counter()
        print(f"\n================ [OLMoE Stage A5 | {task_name.upper()}] ================", flush=True)
        p3_t = p3["tasks"][task_name]
        batch_b = splits_by_task[task_name].batch_b

        m_star_indices = p3_t["stage1"]["candidates"]["minimal_working_indices"]
        k_star = len(m_star_indices)
        m_star_mask = np.zeros(1024, dtype=np.int8)
        m_star_mask[m_star_indices] = 1

        routing_rates = np.asarray(p3_t["routing_stats_a"]["selection_rates_by_unit"], dtype=np.float64)
        order = np.lexsort((np.arange(1024, dtype=np.int64), -routing_rates))
        ranked_routing = tuple(int(u) for u in order)

        masks_to_eval = {
            f"map_elites_m_star_k{k_star}": (k_star, m_star_mask),
            f"routing_freq_k{k_star}": (k_star, top_k_mask_from_ranking(ranked_routing, k_star, 1024)),
            "routing_freq_75pct_k768": (768, top_k_mask_from_ranking(ranked_routing, 768, 1024)),
            "routing_freq_50pct_k512": (512, top_k_mask_from_ranking(ranked_routing, 512, 1024)),
            "random_50pct_k512": (512, rand50_mask),
        }

        mode_results: dict[str, dict[str, Any]] = {}
        intact_ref = None
        floor_ref = None

        for mode in ("pre_softmax_legacy", "post_softmax"):
            masker = OLMoEExpertMasker(model, masking_mode=mode)
            try:
                ev_b = OLMoELMEvaluator(masker, batch_b, task_name=task_name, micro_batch_size=8)
                intact_ms = ev_b.evaluate(ev_b.all_on_mask())
                floor_ms = ev_b.evaluate(ev_b.all_off_mask())
                cal_b = CalibrationStats(
                    intact_score=intact_ms.score,
                    floor_score=floor_ms.score,
                    noise_sd=float(p3_t["step0_gate"]["noise_intact_sd"]),
                )
                if intact_ref is None:
                    intact_ref = {"score": intact_ms.score, "metrics": intact_ms.metrics}
                    floor_ref = {"score": floor_ms.score, "metrics": floor_ms.metrics}

                per_mask: dict[str, Any] = {}
                for m_name, (k_val, mask_arr) in masks_to_eval.items():
                    ms = ev_b.evaluate(mask_arr)
                    ret_b = cal_b.normalize(ms.score)
                    per_mask[m_name] = {
                        "k": k_val,
                        "score_b": float(ms.score),
                        "retention_b": round(ret_b, 5),
                        "nats_drop_b": round(float(intact_ms.score - ms.score), 5),
                        "ce_loss": round(float(ms.metrics["ce_loss"]), 5),
                        "ppl": round(float(ms.metrics["ppl"]), 4),
                        "ppl_ratio": round(float(ms.metrics["ppl"] / intact_ms.metrics["ppl"]), 4),
                        "kld": round(float(ms.metrics["kld"]), 5),
                        "accuracy": round(float(ms.metrics["accuracy"]), 5),
                        "top1_agreement": round(float(ms.metrics["top1_agreement"]), 5),
                    }
                mode_results[mode] = per_mask
                del ev_b
            finally:
                masker.remove_hooks()
                del masker
                torch.cuda.empty_cache()

        # Print crisp Before vs After diff table
        comparison: dict[str, Any] = {}
        print(
            f"  Intact Batch B: ce={intact_ref['metrics']['ce_loss']:.4f} nats | "
            f"PPL={intact_ref['metrics']['ppl']:.2f} | acc={100*intact_ref['metrics']['accuracy']:.1f}%",
            flush=True,
        )
        for m_name in masks_to_eval:
            b = mode_results["pre_softmax_legacy"][m_name]
            a = mode_results["post_softmax"][m_name]
            delta_nats = a["nats_drop_b"] - b["nats_drop_b"]
            delta_ppl = a["ppl"] - b["ppl"]
            delta_top1 = a["top1_agreement"] - b["top1_agreement"]
            comparison[m_name] = {
                "before_pre_softmax_legacy": b,
                "after_post_softmax_fixed": a,
                "delta_after_minus_before": {
                    "nats_drop_b": round(delta_nats, 5),
                    "ppl": round(delta_ppl, 4),
                    "top1_agreement": round(delta_top1, 5),
                    "retention_b": round(a["retention_b"] - b["retention_b"], 5),
                },
            }
            print(
                f"  [{m_name:24s}] BEFORE: PPL={b['ppl']:6.2f} ({b['ppl_ratio']:.2f}x) "
                f"+{b['nats_drop_b']:.3f} nats, top1={100*b['top1_agreement']:5.1f}%, R_B={100*b['retention_b']:5.1f}%  -->  "
                f"AFTER: PPL={a['ppl']:6.2f} ({a['ppl_ratio']:.2f}x) "
                f"+{a['nats_drop_b']:.3f} nats, top1={100*a['top1_agreement']:5.1f}%, R_B={100*a['retention_b']:5.1f}%",
                flush=True,
            )

        results["tasks"][task_name] = {
            "intact_b": intact_ref,
            "floor_b": floor_ref,
            "k_star": k_star,
            "comparisons": comparison,
            "elapsed_sec": round(time.perf_counter() - t_task, 2),
        }

    for h in stream_handles:
        h.remove()
    del model
    torch.cuda.empty_cache()

    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_path = out_dir / "stage_a_olmoe_fix.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Done] Stage A5 OLMoE before-vs-after completed in {results['elapsed_seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
