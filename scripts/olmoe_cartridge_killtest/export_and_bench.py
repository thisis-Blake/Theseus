"""Step 5: Real Unmodified llama.cpp End-to-End GGUF Export, Parity, IQ3_S Eval, and Speed Bench.

Exports:
  - Cartridge-A (66E): BF16 GGUF (parity-verified vs PyTorch!) + mixed-imatrix IQ3_S GGUF
  - Cartridge-B (66E): BF16 GGUF + mixed-imatrix IQ3_S GGUF
  - Composed Cartridge-AB (68E): Zero-Shot, Cal-0%En, and Cal-10%En (BF16 parity-verified + IQ3_S GGUFs)
  - LoRA-A (r=16), LoRA-B (r=16): real PEFT -> llama.cpp LoRA GGUFs (`convert_lora_to_gguf.py`)
  - Merged LoRA-AB (W + ΔW_A + ΔW_B): BF16 GGUF + mixed-imatrix IQ3_S GGUF
  - Merged LoRA-A HiCap (r=64 + gate): BF16 GGUF + mixed-imatrix IQ3_S GGUF

Evaluates on RTX 4090 in unmodified `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`:
  - `llama-perplexity --kl-divergence` (16,320 scored tokens = 64 chunks x 512 ctx) on WikiText-2,
    held-out SQL, and held-out Spanish across BF16 and IQ3_S arms + 1x/2x runtime `--lora` + unplugged!
  - `llama-bench` (5 reps, pp512 & tg128) on Base / Cartridge-A 66E / Composed 68E / Merged LoRA IQ3_S.
  - `llama-completion --perf` (5 reps, exact 512-tok prompt + 128 gen tokens) on ALL IQ3_S arms including
    Base + 1x --lora and Base + 2x --lora (verifying real runtime --lora dispatch penalty vs cartridge!).
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

REPO_ROOT = Path(".")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoTokenizer, OlmoeForCausalLM

from scripts.olmoe_cartridge_killtest.cartridge_moe import (
    capture_base_modules,
    load_cartridges_into_model,
    restore_base_modules,
)
from scripts.olmoe_cartridge_killtest.common import (
    BASE_BF16_GGUF,
    BASE_IQ3S_GGUF,
    BASE_WIKI_KLD,
    OLMOE_SNAPSHOT,
    RUN_DIR,
    WIKITEXT2_EVAL_TXT,
    init_hf_env,
    log,
    resolve_device,
    run_llama_bench,
    run_llama_completion_bench,
    run_llama_eval_kld,
    run_llama_imatrix,
    run_llama_quantize,
    safe_bf16_ngl_4090,
)
from scripts.olmoe_cartridge_killtest.gguf_export import (
    convert_peft_dir_to_lora_gguf,
    export_expanded_olmoe_bf16_gguf,
    export_merged_lora_bf16_gguf,
    verify_pytorch_vs_llamacpp_parity,
)


def _eval_three_corpora(
    gguf_path: Path,
    run_tag: str,
    eval_dir: Path,
    logs_dir: Path,
    kld_map: dict[str, tuple[Path, Path]],
    *,
    lora_paths: list[Path] | None = None,
    ngl: int = 99,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cname, (txt_path, kld_ref) in kld_map.items():
        jpath = eval_dir / f"llama_{run_tag}_{cname}.json"
        if jpath.exists():
            log(f"[skip] llama eval {run_tag}/{cname}")
            rec = json.loads(jpath.read_text(encoding="utf-8"))
        else:
            rec = run_llama_eval_kld(
                gguf_path,
                txt_path,
                kld_ref,
                lora_paths=lora_paths,
                ngl=ngl,
                log_path=logs_dir / f"llama_eval_{run_tag}_{cname}.log",
                tag=f"{run_tag}_{cname}",
            )
            jpath.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        out[cname] = {
            "ppl": rec.get("ppl"),
            "mean_kld": rec.get("mean_kld"),
            "p99_kld": rec.get("p99_kld"),
            "same_top1_pct": rec.get("same_top1_pct"),
            "file_bytes": rec.get("file_bytes"),
            "lora_bytes": rec.get("lora_bytes", 0),
        }
        log(
            f"  [llama {run_tag:22s} | {cname:4s}] PPL={out[cname]['ppl']:.4f} | "
            f"KLD={out[cname]['mean_kld']:.6f} | p99={out[cname]['p99_kld']:.4f} | Top1={out[cname]['same_top1_pct']:.2f}%"
        )
    return out


def _quantize_pipeline(
    bf16_gguf: Path,
    tag: str,
    gguf_dir: Path,
    logs_dir: Path,
    imat_txt: Path,
) -> Path:
    imat_gguf = gguf_dir / f"{tag}.imatrix.gguf"
    iq3s_gguf = gguf_dir / f"{tag}_iq3s.gguf"
    if not imat_gguf.exists():
        ngl_bf16 = safe_bf16_ngl_4090(5)
        run_llama_imatrix(bf16_gguf, imat_txt, imat_gguf, chunks=40, ctx=512, ngl=ngl_bf16, log_path=logs_dir / f"imat_{tag}.log")
    run_llama_quantize(bf16_gguf, imat_gguf, iq3s_gguf, qtype="IQ3_S", log_path=logs_dir / f"quant_{tag}.log")
    return iq3s_gguf


def main() -> None:
    init_hf_env()
    # We use 3090_A strictly for the fast PyTorch-vs-llama.cpp BF16 parity forward passes,
    # and RTX 4090 strictly inside Docker llama.cpp!
    device = resolve_device("3090_a")

    data_dir = RUN_DIR / "data"
    ckpt_dir = RUN_DIR / "checkpoints"
    gguf_dir = RUN_DIR / "gguf"
    eval_dir = RUN_DIR / "eval"
    kld_dir = RUN_DIR / "kld"
    logs_dir = RUN_DIR / "logs"
    parity_dir = RUN_DIR / "parity"
    for d in (gguf_dir, eval_dir, logs_dir, parity_dir):
        d.mkdir(parents=True, exist_ok=True)

    imat_txt = data_dir / "imatrix_calib_mixed.txt"
    bench_prompt = data_dir / "bench_prompt_512.txt"
    kld_map = {
        "wiki": (WIKITEXT2_EVAL_TXT, BASE_WIKI_KLD),
        "sql": (data_dir / "eval_sql_test.txt", kld_dir / "olmoe_sql_bf16.kld"),
        "es": (data_dir / "eval_es_test.txt", kld_dir / "olmoe_es_bf16.kld"),
    }

    cart_a = torch.load(ckpt_dir / "cart_a_sql.pt", map_location="cpu", weights_only=False)
    cart_b = torch.load(ckpt_dir / "cart_b_es.pt", map_location="cpu", weights_only=False)
    cal0 = torch.load(ckpt_dir / "cart_ab_cal_0en_routers.pt", map_location="cpu", weights_only=False)
    cal10 = torch.load(ckpt_dir / "cart_ab_cal_10en_routers.pt", map_location="cpu", weights_only=False)
    cal10q_path = ckpt_dir / "cart_ab_cal_10en_quiet_routers.pt"
    cal10q = torch.load(cal10q_path, map_location="cpu", weights_only=False) if cal10q_path.exists() else None
    cal10q12_path = ckpt_dir / "cart_ab_cal_10en_q12_routers.pt"
    cal10q12 = torch.load(cal10q12_path, map_location="cpu", weights_only=False) if cal10q12_path.exists() else None
    lora_a = torch.load(ckpt_dir / "lora_a_r16.pt", map_location="cpu", weights_only=False)
    lora_b = torch.load(ckpt_dir / "lora_b_r16.pt", map_location="cpu", weights_only=False)
    lora_a_hicap = torch.load(ckpt_dir / "lora_a_r64_gate.pt", map_location="cpu", weights_only=False)

    results: dict[str, Any] = {"exports": {}, "parity": {}, "llama_eval": {}, "llama_bench": {}, "completion_bench": {}}

    # ------------------------------------------------------------------
    # 1. Export BF16 GGUFs & LoRA GGUFs
    # ------------------------------------------------------------------
    log("=== 1. Exporting Expanded Cartridge & LoRA GGUFs ===")

    gguf_cart_a_bf16 = gguf_dir / "olmoe_cart_a_66e_bf16.gguf"
    if not gguf_cart_a_bf16.exists():
        results["exports"]["cart_a_66e_bf16"] = export_expanded_olmoe_bf16_gguf(
            [cart_a], gguf_cart_a_bf16, name_label="olmoe-cart-a-sql"
        )

    gguf_cart_b_bf16 = gguf_dir / "olmoe_cart_b_66e_bf16.gguf"
    if not gguf_cart_b_bf16.exists():
        results["exports"]["cart_b_66e_bf16"] = export_expanded_olmoe_bf16_gguf(
            [cart_b], gguf_cart_b_bf16, name_label="olmoe-cart-b-es"
        )

    gguf_cart_ab_zs_bf16 = gguf_dir / "olmoe_cart_ab_zs_68e_bf16.gguf"
    if not gguf_cart_ab_zs_bf16.exists():
        results["exports"]["cart_ab_zs_68e_bf16"] = export_expanded_olmoe_bf16_gguf(
            [cart_a, cart_b], gguf_cart_ab_zs_bf16, name_label="olmoe-cart-ab-zeroshot"
        )

    gguf_cart_ab_cal0_bf16 = gguf_dir / "olmoe_cart_ab_cal0_68e_bf16.gguf"
    if not gguf_cart_ab_cal0_bf16.exists():
        results["exports"]["cart_ab_cal0_68e_bf16"] = export_expanded_olmoe_bf16_gguf(
            [cart_a, cart_b],
            gguf_cart_ab_cal0_bf16,
            override_cart_routers=cal0["routers"],
            name_label="olmoe-cart-ab-cal0en",
        )

    gguf_cart_ab_cal10_bf16 = gguf_dir / "olmoe_cart_ab_cal10_68e_bf16.gguf"
    if not gguf_cart_ab_cal10_bf16.exists():
        results["exports"]["cart_ab_cal10_68e_bf16"] = export_expanded_olmoe_bf16_gguf(
            [cart_a, cart_b],
            gguf_cart_ab_cal10_bf16,
            override_cart_routers=cal10["routers"],
            name_label="olmoe-cart-ab-cal10en",
        )

    gguf_cart_ab_cal10q_bf16 = gguf_dir / "olmoe_cart_ab_cal10q_68e_bf16.gguf"
    if cal10q is not None and not gguf_cart_ab_cal10q_bf16.exists():
        results["exports"]["cart_ab_cal10q_68e_bf16"] = export_expanded_olmoe_bf16_gguf(
            [cart_a, cart_b],
            gguf_cart_ab_cal10q_bf16,
            override_cart_routers=cal10q["routers"],
            name_label="olmoe-cart-ab-cal10en-quiet",
        )

    gguf_cart_ab_cal10q12_bf16 = gguf_dir / "olmoe_cart_ab_cal10q12_68e_bf16.gguf"
    if cal10q12 is not None and not gguf_cart_ab_cal10q12_bf16.exists():
        results["exports"]["cart_ab_cal10q12_68e_bf16"] = export_expanded_olmoe_bf16_gguf(
            [cart_a, cart_b],
            gguf_cart_ab_cal10q12_bf16,
            override_cart_routers=cal10q12["routers"],
            name_label="olmoe-cart-ab-cal10en-q12",
        )

    gguf_merged_lora_ab_bf16 = gguf_dir / "olmoe_merged_lora_ab_64e_bf16.gguf"
    if not gguf_merged_lora_ab_bf16.exists():
        results["exports"]["merged_lora_ab_bf16"] = export_merged_lora_bf16_gguf(
            [lora_a, lora_b], gguf_merged_lora_ab_bf16, scales=[1.0, 1.0], name_label="olmoe-merged-lora-ab"
        )

    gguf_merged_lora_a_hicap_bf16 = gguf_dir / "olmoe_merged_lora_a_r64_64e_bf16.gguf"
    if not gguf_merged_lora_a_hicap_bf16.exists():
        results["exports"]["merged_lora_a_r64_bf16"] = export_merged_lora_bf16_gguf(
            [lora_a_hicap], gguf_merged_lora_a_hicap_bf16, scales=[1.0], name_label="olmoe-merged-lora-a-r64"
        )

    # Convert PEFT LoRAs to real llama.cpp LoRA GGUFs
    gguf_lora_a = gguf_dir / "lora_a_sql_r16.gguf"
    if not gguf_lora_a.exists():
        convert_peft_dir_to_lora_gguf(
            ckpt_dir / "peft_lora_a_r16", gguf_lora_a, outtype="bf16", log_path=logs_dir / "conv_lora_a.log"
        )
    gguf_lora_b = gguf_dir / "lora_b_es_r16.gguf"
    if not gguf_lora_b.exists():
        convert_peft_dir_to_lora_gguf(
            ckpt_dir / "peft_lora_b_r16", gguf_lora_b, outtype="bf16", log_path=logs_dir / "conv_lora_b.log"
        )

    # ------------------------------------------------------------------
    # 2. Verify Exact PyTorch BF16 vs llama.cpp BF16 Forward Parity on 64E, 66E, 68E!
    # ------------------------------------------------------------------
    parity_json = parity_dir / "forward_parity_summary.json"
    if parity_json.exists():
        log("[skip] Parity verification already recorded")
        results["parity"] = json.loads(parity_json.read_text(encoding="utf-8"))
    else:
        log("=== 2. Verifying PyTorch BF16 vs. Unmodified llama.cpp BF16 Forward Parity (64E, 66E, 68E) ===")
        model = OlmoeForCausalLM.from_pretrained(str(OLMOE_SNAPSHOT), torch_dtype=torch.bfloat16).to(device)
        model.eval()
        base_refs = capture_base_modules(model)

        # Base 64E reference parity (establishes llama.cpp vs PyTorch BF16 compute floor)
        results["parity"]["base_64e_bf16"] = verify_pytorch_vs_llamacpp_parity(
            model, BASE_BF16_GGUF, WIKITEXT2_EVAL_TXT, parity_dir, tag="parity_base_64e", ngl=safe_bf16_ngl_4090(5)
        )

        # Cartridge-A 66E parity on BOTH WikiText-2 AND SQL (where Cart-A fires heavily!)
        load_cartridges_into_model(model, [cart_a], trainable_experts=False, trainable_router=False)
        results["parity"]["cart_a_66e_wiki"] = verify_pytorch_vs_llamacpp_parity(
            model, gguf_cart_a_bf16, WIKITEXT2_EVAL_TXT, parity_dir, tag="parity_cart_a_66e_wiki", ngl=safe_bf16_ngl_4090(5)
        )
        results["parity"]["cart_a_66e_sql"] = verify_pytorch_vs_llamacpp_parity(
            model, gguf_cart_a_bf16, data_dir / "eval_sql_test.txt", parity_dir, tag="parity_cart_a_66e_sql", ngl=safe_bf16_ngl_4090(5)
        )

        # Composed Cartridge-AB 68E (winning cal10q12 if present, else cal10) parity on WikiText-2, SQL, and Spanish!
        restore_base_modules(model, base_refs)
        load_cartridges_into_model(model, [cart_a, cart_b], trainable_experts=False, trainable_router=False)
        win_cal = cal10q12 if cal10q12 is not None else cal10
        win_gguf = gguf_cart_ab_cal10q12_bf16 if cal10q12 is not None else gguf_cart_ab_cal10_bf16
        with torch.no_grad():
            for L in range(16):
                model.model.layers[L].mlp.gate.cart_weight.copy_(win_cal["routers"][L].to(device))
        results["parity"]["cart_ab_68e_cal10_wiki"] = verify_pytorch_vs_llamacpp_parity(
            model, win_gguf, WIKITEXT2_EVAL_TXT, parity_dir, tag="parity_cart_ab_68e_wiki", ngl=safe_bf16_ngl_4090(5)
        )
        results["parity"]["cart_ab_68e_cal10_sql"] = verify_pytorch_vs_llamacpp_parity(
            model, win_gguf, data_dir / "eval_sql_test.txt", parity_dir, tag="parity_cart_ab_68e_sql", ngl=safe_bf16_ngl_4090(5)
        )
        results["parity"]["cart_ab_68e_cal10_es"] = verify_pytorch_vs_llamacpp_parity(
            model, win_gguf, data_dir / "eval_es_test.txt", parity_dir, tag="parity_cart_ab_68e_es", ngl=safe_bf16_ngl_4090(5)
        )

        # Clean up temporary 1-chunk parity .kld files
        for p in parity_dir.glob("*.kld"):
            p.unlink(missing_ok=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()
        parity_json.write_text(json.dumps(results["parity"], indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. Quantize all GGUFs to IQ3_S + mixed imatrix
    # ------------------------------------------------------------------
    log("=== 3. Running Mixed-Imatrix + IQ3_S Quantization ===")
    gguf_cart_a_iq3s = _quantize_pipeline(gguf_cart_a_bf16, "olmoe_cart_a_66e", gguf_dir, logs_dir, imat_txt)
    gguf_cart_b_iq3s = _quantize_pipeline(gguf_cart_b_bf16, "olmoe_cart_b_66e", gguf_dir, logs_dir, imat_txt)
    gguf_cart_ab_zs_iq3s = _quantize_pipeline(gguf_cart_ab_zs_bf16, "olmoe_cart_ab_zs_68e", gguf_dir, logs_dir, imat_txt)
    gguf_cart_ab_cal0_iq3s = _quantize_pipeline(gguf_cart_ab_cal0_bf16, "olmoe_cart_ab_cal0_68e", gguf_dir, logs_dir, imat_txt)
    gguf_cart_ab_cal10_iq3s = _quantize_pipeline(gguf_cart_ab_cal10_bf16, "olmoe_cart_ab_cal10_68e", gguf_dir, logs_dir, imat_txt)
    gguf_cart_ab_cal10q_iq3s = (
        _quantize_pipeline(gguf_cart_ab_cal10q_bf16, "olmoe_cart_ab_cal10q_68e", gguf_dir, logs_dir, imat_txt)
        if cal10q is not None
        else None
    )
    gguf_cart_ab_cal10q12_iq3s = (
        _quantize_pipeline(gguf_cart_ab_cal10q12_bf16, "olmoe_cart_ab_cal10q12_68e", gguf_dir, logs_dir, imat_txt)
        if cal10q12 is not None
        else None
    )
    gguf_merged_lora_ab_iq3s = _quantize_pipeline(gguf_merged_lora_ab_bf16, "olmoe_merged_lora_ab_64e", gguf_dir, logs_dir, imat_txt)
    gguf_merged_lora_a_r64_iq3s = _quantize_pipeline(
        gguf_merged_lora_a_hicap_bf16, "olmoe_merged_lora_a_r64_64e", gguf_dir, logs_dir, imat_txt
    )

    # ------------------------------------------------------------------
    # 4. Unmodified llama.cpp Perplexity & KLD Evaluation (16,320 tokens x 3 corpora)
    # ------------------------------------------------------------------
    log("=== 4. Running llama-perplexity --kl-divergence (16,320 tokens x 3 corpora) on RTX 4090 ===")
    eval_plan: list[tuple[str, Path, list[Path] | None, int]] = [
        # BF16 reference arms (dynamic conservative ngl<=5 for RTX 4090)
        ("cart_a_66e_bf16", gguf_cart_a_bf16, None, 5),
        ("cart_b_66e_bf16", gguf_cart_b_bf16, None, 5),
        ("cart_ab_cal10q12_68e_bf16", gguf_cart_ab_cal10q12_bf16 if cal10q12 is not None else gguf_cart_ab_cal10_bf16, None, 5),
        ("lora_a_r16_bf16", BASE_BF16_GGUF, [gguf_lora_a], 5),
        ("lora_ab_2x_bf16", BASE_BF16_GGUF, [gguf_lora_a, gguf_lora_b], 5),
        # IQ3_S practical deployment arms (ngl=99, 100% GPU-resident ~3.0–3.2 GB!)
        ("base_64e_iq3s", BASE_IQ3S_GGUF, None, 99),
        ("cart_a_66e_iq3s", gguf_cart_a_iq3s, None, 99),
        ("cart_b_66e_iq3s", gguf_cart_b_iq3s, None, 99),
        ("cart_ab_zs_68e_iq3s", gguf_cart_ab_zs_iq3s, None, 99),
        ("cart_ab_cal0_68e_iq3s", gguf_cart_ab_cal0_iq3s, None, 99),
        ("cart_ab_cal10_68e_iq3s", gguf_cart_ab_cal10_iq3s, None, 99),
        ("lora_a_r16_iq3s", BASE_IQ3S_GGUF, [gguf_lora_a], 99),
        ("lora_b_r16_iq3s", BASE_IQ3S_GGUF, [gguf_lora_b], 99),
        ("lora_ab_2x_iq3s", BASE_IQ3S_GGUF, [gguf_lora_a, gguf_lora_b], 99),
        ("merged_lora_ab_iq3s", gguf_merged_lora_ab_iq3s, None, 99),
        ("merged_lora_a_r64_iq3s", gguf_merged_lora_a_r64_iq3s, None, 99),
    ]
    if gguf_cart_ab_cal10q_iq3s is not None:
        eval_plan.insert(11, ("cart_ab_cal10q_68e_iq3s", gguf_cart_ab_cal10q_iq3s, None, 99))
    if gguf_cart_ab_cal10q12_iq3s is not None:
        eval_plan.insert(12, ("cart_ab_cal10q12_68e_iq3s", gguf_cart_ab_cal10q12_iq3s, None, 99))
    for tag, gpath, lpaths, ngl in eval_plan:
        eff_ngl = safe_bf16_ngl_4090(5) if ngl < 99 else 99
        results["llama_eval"][tag] = _eval_three_corpora(
            gpath, tag, eval_dir, logs_dir, kld_map, lora_paths=lpaths, ngl=eff_ngl
        )

    # ------------------------------------------------------------------
    # 5. Speed Benchmarks (pp512 & tg128, 5 reps) on RTX 4090
    # ------------------------------------------------------------------
    log("=== 5. Running llama-bench & llama-completion --perf Speed Benchmarks (5 reps) on RTX 4090 ===")
    win_68e_iq3s = gguf_cart_ab_cal10q12_iq3s if gguf_cart_ab_cal10q12_iq3s is not None else gguf_cart_ab_cal10_iq3s
    bench_native = [
        ("base_64e_iq3s", BASE_IQ3S_GGUF),
        ("cart_a_66e_iq3s", gguf_cart_a_iq3s),
        ("cart_ab_68e_iq3s", win_68e_iq3s),
        ("merged_lora_ab_iq3s", gguf_merged_lora_ab_iq3s),
    ]
    for tag, gpath in bench_native:
        bjson = eval_dir / f"llamabench_{tag}.json"
        if bjson.exists():
            results["llama_bench"][tag] = json.loads(bjson.read_text(encoding="utf-8"))
        else:
            b = run_llama_bench(gpath, reps=5, log_path=logs_dir / f"llamabench_{tag}.log", tag=tag)
            bjson.write_text(json.dumps(b, indent=2), encoding="utf-8")
            results["llama_bench"][tag] = b

    comp_bench_plan: list[tuple[str, Path, list[Path] | None]] = [
        ("base_64e_iq3s", BASE_IQ3S_GGUF, None),
        ("cart_a_66e_iq3s", gguf_cart_a_iq3s, None),
        ("cart_ab_68e_iq3s", win_68e_iq3s, None),
        ("base_iq3s_1lora_r16", BASE_IQ3S_GGUF, [gguf_lora_a]),
        ("base_iq3s_2lora_r16", BASE_IQ3S_GGUF, [gguf_lora_a, gguf_lora_b]),
        ("merged_lora_ab_iq3s", gguf_merged_lora_ab_iq3s, None),
    ]
    for tag, gpath, lpaths in comp_bench_plan:
        cjson = eval_dir / f"compbench_{tag}.json"
        if cjson.exists():
            results["completion_bench"][tag] = json.loads(cjson.read_text(encoding="utf-8"))
        else:
            cb = run_llama_completion_bench(
                gpath,
                bench_prompt,
                lora_paths=lpaths,
                n_gen=128,
                reps=5,
                log_path=logs_dir / f"compbench_{tag}.log",
                tag=tag,
            )
            cjson.write_text(json.dumps(cb, indent=2), encoding="utf-8")
            results["completion_bench"][tag] = cb
            log(
                f"  [comp-bench {tag:22s}] pp512={cb['pp512']['avg_ts']}±{cb['pp512']['stddev_ts']} tok/s | "
                f"tg128={cb['tg128']['avg_ts']}±{cb['tg128']['stddev_ts']} tok/s"
            )

    summary_path = eval_dir / "step5_llamacpp_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"=== STEP 5 LLAMA.CPP EXPORT, PARITY, EVAL & BENCH COMPLETE -> {summary_path} ===")


if __name__ == "__main__":
    main()
