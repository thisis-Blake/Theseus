"""Step 1: End-to-end systems verification (66E GGUF parity, LoRA GGUF + --lora bench) & base probes."""

from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

REPO_ROOT = Path(".")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, OlmoeForCausalLM

from scripts.olmoe_cartridge_killtest.cartridge_moe import (
    attach_cartridge_slots,
    attach_lora_adapters,
    extract_cartridge_state,
    extract_lora_state,
    measure_routing_telemetry,
    save_peft_lora_dir,
    snapshot_frozen_parameters,
    verify_zero_base_drift,
)
from scripts.olmoe_cartridge_killtest.common import (
    BASE_IQ3S_GGUF,
    BASE_WIKI_KLD,
    OLMOE_SNAPSHOT,
    RUN_DIR,
    WIKITEXT2_EVAL_TXT,
    init_hf_env,
    log,
    resolve_device,
    run_llama_batched_bench,
    run_llama_eval_kld,
)
from scripts.olmoe_cartridge_killtest.gguf_export import (
    convert_peft_dir_to_lora_gguf,
    export_expanded_olmoe_bf16_gguf,
    verify_pytorch_vs_llamacpp_parity,
)


def normalize_sql(s: str) -> str:
    s = s.strip()
    if "\n" in s:
        s = s.split("\n", 1)[0].strip()
    s = s.rstrip(";").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([(),=<>!]+)\s*", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def main() -> None:
    init_hf_env()
    device = resolve_device("3090_a")
    smoke_dir = RUN_DIR / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    log(f"Loading OLMoE-1B-7B-0924-Instruct BF16 onto 3090_A ({torch.cuda.get_device_name(0)})...")
    tok = AutoTokenizer.from_pretrained(str(OLMOE_SNAPSHOT))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = OlmoeForCausalLM.from_pretrained(str(OLMOE_SNAPSHOT), torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    log(f"Loaded BF16 model: allocated={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ------------------------------------------------------------------
    # 1. Base model zero-shot probes on SQL, ES Wiki, ES Opus, GSM8K
    # ------------------------------------------------------------------
    log("=== 1. Base Zero-Shot Probes ===")

    # 1a. SQL (b-mc2/sql-create-context)
    ds_sql = load_dataset("b-mc2/sql-create-context", split="train").shuffle(seed=42)
    sql_nlls = []
    sql_exact = 0
    sql_norm = 0
    n_sql = 40
    with torch.no_grad():
        for i in range(n_sql):
            ex = ds_sql[i]
            prompt = f"### Schema:\n{ex['context']}\n### Question:\n{ex['question']}\n### SQL:\n"
            full = prompt + ex["answer"] + tok.eos_token
            p_ids = tok.encode(prompt, add_special_tokens=False)
            f_ids = tok.encode(full, add_special_tokens=False)
            x = torch.tensor([f_ids], device=device)
            logits = model(input_ids=x, use_cache=False).logits[0, :-1].float()
            targets = x[0, 1:]
            ans_start = max(0, len(p_ids) - 1)
            loss = F.cross_entropy(logits[ans_start:], targets[ans_start:], reduction="mean")
            sql_nlls.append(float(loss.item()))

            # Greedy decode
            px = torch.tensor([p_ids], device=device)
            gen = model.generate(
                px,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            pred = tok.decode(gen[0, len(p_ids) :], skip_special_tokens=True).strip()
            pred_line = pred.split("\n", 1)[0].strip()
            if pred_line == ex["answer"].strip():
                sql_exact += 1
            if normalize_sql(pred_line) == normalize_sql(ex["answer"]):
                sql_norm += 1
    results["base_sql_40"] = {
        "completion_nll": round(float(np.mean(sql_nlls)), 4),
        "completion_ppl": round(float(np.exp(np.mean(sql_nlls))), 4),
        "raw_exact_pct": round(100.0 * sql_exact / n_sql, 2),
        "norm_exact_pct": round(100.0 * sql_norm / n_sql, 2),
    }
    log(f"Base SQL (40): {results['base_sql_40']}")

    # 1b. Spanish Wikipedia (wikimedia/wikipedia 20231101.es)
    ds_es_wiki = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
    es_texts = []
    for ex in ds_es_wiki:
        t = ex["text"].strip()
        if len(t) >= 500:
            es_texts.append(t)
        if len(es_texts) >= 40:
            break
    es_ids = tok.encode("\n\n".join(es_texts), add_special_tokens=False)
    n_seq_es = min(32, len(es_ids) // 512)
    es_mat = torch.tensor(es_ids[: n_seq_es * 512], dtype=torch.long).view(n_seq_es, 512)
    es_nlls = []
    with torch.no_grad():
        for i in range(0, n_seq_es, 4):
            b = es_mat[i : i + 4].to(device)
            logits = model(input_ids=b, use_cache=False).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1))
            es_nlls.append(float(loss.item()))
    results["base_es_wiki"] = {
        "tokens": n_seq_es * 511,
        "nll": round(float(np.mean(es_nlls)), 4),
        "ppl": round(float(np.exp(np.mean(es_nlls))), 4),
    }
    log(f"Base Spanish Wikipedia: {results['base_es_wiki']}")

    # 1c. Opus-100 en-es translation
    ds_opus = load_dataset("Helsinki-NLP/opus-100", "en-es", split="test")
    opus_nlls = []
    opus_cnt = 0
    with torch.no_grad():
        for ex in ds_opus:
            en = ex["translation"]["en"].strip()
            es = ex["translation"]["es"].strip()
            if not (40 <= len(en) <= 220 and 40 <= len(es) <= 260):
                continue
            prompt = f"Translate English to Spanish.\nEnglish: {en}\nSpanish: "
            full = prompt + es + tok.eos_token
            p_ids = tok.encode(prompt, add_special_tokens=False)
            f_ids = tok.encode(full, add_special_tokens=False)
            x = torch.tensor([f_ids], device=device)
            logits = model(input_ids=x, use_cache=False).logits[0, :-1].float()
            targets = x[0, 1:]
            ans_start = max(0, len(p_ids) - 1)
            loss = F.cross_entropy(logits[ans_start:], targets[ans_start:], reduction="mean")
            opus_nlls.append(float(loss.item()))
            opus_cnt += 1
            if opus_cnt >= 60:
                break
    results["base_opus_enes_60"] = {
        "completion_nll": round(float(np.mean(opus_nlls)), 4),
        "completion_ppl": round(float(np.exp(np.mean(opus_nlls))), 4),
    }
    log(f"Base Opus EN->ES (60): {results['base_opus_enes_60']}")

    # 1d. GSM8K quick 20-q greedy check (using instruct chat template vs plain prompt)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_correct = 0
    n_gsm = 20
    with torch.no_grad():
        for i in range(n_gsm):
            ex = ds_gsm[i]
            gold = extract_gsm8k_num(ex["answer"])
            msgs = [
                {
                    "role": "user",
                    "content": (
                        f"Solve this math problem step by step and end your final line with '#### <number>'.\n\n"
                        f"Question: {ex['question']}"
                    ),
                }
            ]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            px = tok(prompt, return_tensors="pt").input_ids.to(device)
            gen = model.generate(
                px,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            pred_txt = tok.decode(gen[0, px.shape[1] :], skip_special_tokens=True)
            pred = extract_gsm8k_num(pred_txt)
            if pred is not None and gold is not None and pred == gold:
                gsm_correct += 1
    results["base_gsm8k_20"] = {
        "correct": gsm_correct,
        "total": n_gsm,
        "acc_pct": round(100.0 * gsm_correct / n_gsm, 2),
    }
    log(f"Base GSM8K (20): {results['base_gsm8k_20']}")

    # ------------------------------------------------------------------
    # 2. Systems Proof #1: Expanded 66E BF16 GGUF + PyTorch vs llama.cpp parity
    # ------------------------------------------------------------------
    log("=== 2. Systems Proof #1: Expanded 66E BF16 GGUF Parity ===")
    info_66 = attach_cartridge_slots(
        model,
        e_add=2,
        init_mode="small_rand_nonzero_down",
        seed=123,
        router_scale=1.15,  # make sure the 2 new experts actually fire on probe!
    )
    snap_66 = snapshot_frozen_parameters(model)

    # Check telemetry to confirm the 2 new experts actually activate!
    probe_ids = es_mat[:4]
    tele = measure_routing_telemetry(model, probe_ids, {"base": (0, 64), "cart": (64, 66)}, batch_size=2)
    log(f"Synthetic 66E cart routing telemetry: {tele['cart']['mean_slot_frac']:.4f} slots, {tele['cart']['mean_prob_mass']:.4f} mass")

    # Quick 1-step forward+backward VRAM + timing test on 3090_A
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    torch.cuda.reset_peak_memory_stats()
    t_step = time.perf_counter()
    b = es_mat[:2].to(device)
    out = model(input_ids=b, labels=b, use_cache=False)
    out.loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    step_sec = round(time.perf_counter() - t_step, 3)
    peak_gb_2e = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    drift_66 = verify_zero_base_drift(model, snap_66)
    log(f"66E 1-step train: {step_sec}s, peak_vram={peak_gb_2e} GB, drift={drift_66['max_frobenius_drift']}")
    del opt
    model.gradient_checkpointing_disable()
    model.eval()

    # Export synthetic 66E cartridge to BF16 GGUF and verify PyTorch vs llama.cpp parity!
    cart_66 = extract_cartridge_state(model, meta={"smoke": True})
    smoke_66_gguf = smoke_dir / "smoke_66e_bf16.gguf"
    exp_info = export_expanded_olmoe_bf16_gguf([cart_66], smoke_66_gguf, name_label="smoke-66e")

    # Note: In PyTorch, convert cart_gate_up_proj and cart_down_proj to exact BF16-rounded values
    # (same as exported BF16 GGUF) before checking parity!
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.experts.cart_gate_up_proj.copy_(layer.mlp.experts.cart_gate_up_proj.to(torch.bfloat16).float())
            layer.mlp.experts.cart_down_proj.copy_(layer.mlp.experts.cart_down_proj.to(torch.bfloat16).float())

    parity_66 = verify_pytorch_vs_llamacpp_parity(
        model,
        smoke_66_gguf,
        WIKITEXT2_EVAL_TXT,
        smoke_dir,
        tag="smoke_66e_bf16",
        ngl=12,
    )
    results["smoke_66e"] = {
        "attach": info_66,
        "telemetry": {"cart_slot_frac": tele["cart"]["mean_slot_frac"], "cart_prob_mass": tele["cart"]["mean_prob_mass"]},
        "train_step_sec": step_sec,
        "peak_vram_gb": peak_gb_2e,
        "drift": drift_66,
        "export": exp_info,
        "parity": parity_66,
    }
    # Clean up large 14GB smoke GGUF once verified!
    smoke_66_gguf.unlink(missing_ok=True)
    (smoke_dir / "smoke_66e_bf16_chunk1.kld").unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # 3. Systems Proof #2: PEFT LoRA -> GGUF + 1x/2x --lora eval & bench
    # ------------------------------------------------------------------
    log("=== 3. Systems Proof #2: LoRA GGUF + llama.cpp --lora Eval & Bench ===")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model = OlmoeForCausalLM.from_pretrained(str(OLMOE_SNAPSHOT), torch_dtype=torch.bfloat16)
    model.to(device)
    lora_info = attach_lora_adapters(model, r=16, alpha=32.0, seed=101)
    # Put small non-zero values into lora_B so adapter is genuinely active
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 1e-3)
    lora_a = extract_lora_state(model, meta={"smoke": "A"})
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 1e-3)
    lora_b = extract_lora_state(model, meta={"smoke": "B"})
    del model
    gc.collect()
    torch.cuda.empty_cache()

    peft_a = save_peft_lora_dir(lora_a, smoke_dir / "peft_a")
    peft_b = save_peft_lora_dir(lora_b, smoke_dir / "peft_b")
    gguf_lora_a = convert_peft_dir_to_lora_gguf(peft_a, smoke_dir / "smoke_lora_a.gguf", log_path=smoke_dir / "conv_lora_a.log")
    gguf_lora_b = convert_peft_dir_to_lora_gguf(peft_b, smoke_dir / "smoke_lora_b.gguf", log_path=smoke_dir / "conv_lora_b.log")

    eval_lora1 = run_llama_eval_kld(
        BASE_IQ3S_GGUF,
        WIKITEXT2_EVAL_TXT,
        BASE_WIKI_KLD,
        lora_paths=[gguf_lora_a],
        chunks=2,
        log_path=smoke_dir / "eval_lora1.log",
        tag="smoke_iq3s_1lora",
    )
    eval_lora2 = run_llama_eval_kld(
        BASE_IQ3S_GGUF,
        WIKITEXT2_EVAL_TXT,
        BASE_WIKI_KLD,
        lora_paths=[gguf_lora_a, gguf_lora_b],
        chunks=2,
        log_path=smoke_dir / "eval_lora2.log",
        tag="smoke_iq3s_2lora",
    )
    bench_base = run_llama_batched_bench(BASE_IQ3S_GGUF, reps=2, log_path=smoke_dir / "bench_base.log", tag="smoke_base")
    bench_l1 = run_llama_batched_bench(BASE_IQ3S_GGUF, lora_paths=[gguf_lora_a], reps=2, log_path=smoke_dir / "bench_l1.log", tag="smoke_1lora")
    bench_l2 = run_llama_batched_bench(BASE_IQ3S_GGUF, lora_paths=[gguf_lora_a, gguf_lora_b], reps=2, log_path=smoke_dir / "bench_l2.log", tag="smoke_2lora")

    results["smoke_lora"] = {
        "lora_info": lora_info,
        "eval_1lora_2ch": {"ppl": eval_lora1.get("ppl"), "mean_kld": eval_lora1.get("mean_kld")},
        "eval_2lora_2ch": {"ppl": eval_lora2.get("ppl"), "mean_kld": eval_lora2.get("mean_kld")},
        "bench_base": bench_base,
        "bench_1lora": bench_l1,
        "bench_2lora": bench_l2,
    }

    out_path = smoke_dir / "smoke_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"=== SMOKE & BASELINES COMPLETE -> {out_path} ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
