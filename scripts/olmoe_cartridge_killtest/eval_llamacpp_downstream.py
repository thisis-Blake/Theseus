"""Live unmodified llama.cpp IQ3_S downstream evaluation via in-container llama-server (--network none).

Runs real IQ3_S GGUF inference on RTX 4090 inside `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`
(supporting both expanded 66E/68E cartridges AND 1x / 2x runtime `--lora`) to measure exact:
  - Held-out SQL (200 queries): Raw EM, Normalized EM, Token F1
  - Held-out Spanish EN->ES (200 sentences): chrF, BLEU-4
  - Held-out English GSM8K (100 questions): Exact greedy accuracy
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(".")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoTokenizer

from scripts.olmoe_cartridge_killtest.common import (
    BASE_IQ3S_GGUF,
    LLAMA_IMAGE,
    OLMOE_SNAPSHOT,
    RUN_DIR,
    THREADS,
    init_hf_env,
    log,
    run_docker_4090,
)
from scripts.olmoe_cartridge_killtest.metrics import (
    compute_corpus_bleu4,
    compute_corpus_chrf,
    extract_gsm8k_num,
    normalize_sql,
    sql_token_f1,
)

# Self-contained Python client executed inside the --network none llama.cpp container
_IN_CONTAINER_CLIENT = r"""
import concurrent.futures, json, sys, time, urllib.request
from pathlib import Path

prompts_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
port = int(sys.argv[3])
base_url = f"http://127.0.0.1:{port}"

# Wait for server health (up to 180s in case HDD is busy)
for _ in range(360):
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
            if r.status == 200:
                break
    except Exception:
        time.sleep(0.5)
else:
    raise RuntimeError("llama-server failed to become healthy within 180s")

jobs = json.loads(prompts_path.read_text(encoding="utf-8"))

def run_one(item):
    payload = {
        "prompt": item["prompt"],
        "n_predict": item["max_tokens"],
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "cache_prompt": False,
    }
    if item.get("stop"):
        payload["stop"] = item["stop"]
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return {"id": item["id"], "task": item["task"], "text": res.get("content", "")}

t0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    results = list(ex.map(run_one, jobs))
elapsed = round(time.perf_counter() - t0, 2)
out_path.write_text(json.dumps({"elapsed_sec": elapsed, "results": results}), encoding="utf-8")
print(f"Completed {len(results)} prompts in {elapsed}s", flush=True)
"""


def build_eval_prompts_json(data_dir: Path, out_json: Path) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(OLMOE_SNAPSHOT))
    sql_sp = torch.load(data_dir / "sql_splits.pt", map_location="cpu", weights_only=False)
    es_sp = torch.load(data_dir / "es_splits.pt", map_location="cpu", weights_only=False)
    en_sp = torch.load(data_dir / "english_splits.pt", map_location="cpu", weights_only=False)

    sql_200 = sql_sp["test_examples"][:200]
    es_200 = es_sp["test_examples"][:200]
    gsm_100 = en_sp["gsm8k_100"][:100]

    jobs = []
    for i, ex in enumerate(sql_200):
        jobs.append({"id": i, "task": "sql", "prompt": ex["prompt"], "max_tokens": 96, "stop": ["\n", "<|endoftext|>"]})
    for i, ex in enumerate(es_200):
        jobs.append({"id": i, "task": "es", "prompt": ex["prompt"], "max_tokens": 128, "stop": ["\n", "<|endoftext|>"]})
    for i, ex in enumerate(gsm_100):
        msgs = [
            {
                "role": "user",
                "content": (
                    "Solve this math problem step by step and end your final line with '#### <number>'.\n\n"
                    f"Question: {ex['question']}"
                ),
            }
        ]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        jobs.append({"id": i, "task": "gsm8k", "prompt": p, "max_tokens": 256, "stop": ["<|endoftext|>"]})

    out_json.write_text(json.dumps(jobs), encoding="utf-8")
    return {"sql_200": sql_200, "es_200": es_200, "gsm_100": gsm_100}


def score_predictions(preds_json: Path, refs: dict[str, Any]) -> dict[str, Any]:
    raw = json.loads(preds_json.read_text(encoding="utf-8"))
    by_task: dict[str, dict[int, str]] = {"sql": {}, "es": {}, "gsm8k": {}}
    for r in raw["results"]:
        by_task[r["task"]][int(r["id"])] = r["text"].strip()

    # Score SQL
    sql_raw_em = 0
    sql_norm_em = 0
    sql_f1s = []
    for i, ex in enumerate(refs["sql_200"]):
        p = by_task["sql"].get(i, "").split("\n", 1)[0].strip()
        g = ex["target"].strip()
        if p == g:
            sql_raw_em += 1
        if normalize_sql(p) == normalize_sql(g):
            sql_norm_em += 1
        sql_f1s.append(sql_token_f1(p, g))

    # Score Spanish
    es_preds = [by_task["es"].get(i, "").split("\n", 1)[0].strip() for i in range(len(refs["es_200"]))]
    es_refs = [ex["target"].strip() for ex in refs["es_200"]]
    chrf = compute_corpus_chrf(es_preds, es_refs)
    bleu = compute_corpus_bleu4(es_preds, es_refs)

    # Score GSM8K
    gsm_ok = 0
    for i, ex in enumerate(refs["gsm_100"]):
        p = extract_gsm8k_num(by_task["gsm8k"].get(i, ""))
        g = extract_gsm8k_num(ex["answer"])
        if p is not None and g is not None and p == g:
            gsm_ok += 1

    return {
        "elapsed_sec": raw["elapsed_sec"],
        "sql_200": {
            "raw_exact_pct": round(100.0 * sql_raw_em / len(refs["sql_200"]), 2),
            "norm_exact_pct": round(100.0 * sql_norm_em / len(refs["sql_200"]), 2),
            "token_f1_pct": round(100.0 * sum(sql_f1s) / len(sql_f1s), 2),
        },
        "es_200": {
            "chrf": chrf,
            "bleu4": bleu,
        },
        "gsm8k_100": {
            "correct": gsm_ok,
            "total": len(refs["gsm_100"]),
            "acc_pct": round(100.0 * gsm_ok / len(refs["gsm_100"]), 2),
        },
    }


def eval_gguf_downstream(
    tag: str,
    gguf_path: Path,
    prompts_json: Path,
    client_py: Path,
    out_dir: Path,
    refs: dict[str, Any],
    *,
    lora_paths: list[Path] | None = None,
    logs_dir: Path,
) -> dict[str, Any]:
    score_path = out_dir / f"llamacpp_downstream_{tag}.json"
    if score_path.exists():
        log(f"[skip] llama.cpp downstream {tag}")
        return json.loads(score_path.read_text(encoding="utf-8"))

    preds_path = out_dir / f"llamacpp_preds_{tag}.json"
    mounts = [
        "-v", f"{gguf_path.parent.resolve()}:/models:ro",
        "-v", f"{prompts_json.parent.resolve()}:/prompts:ro",
        "-v", f"{out_dir.resolve()}:/out",
    ]
    container_loras = []
    if lora_paths:
        lmap: dict[Path, str] = {}
        for lp in lora_paths:
            par = lp.parent.resolve()
            if par not in lmap:
                lmap[par] = f"/lora{len(lmap)}"
                mounts += ["-v", f"{par}:{lmap[par]}:ro"]
            container_loras.append(f"{lmap[par]}/{lp.name}")
    lora_str = f"--lora {','.join(container_loras)}" if container_loras else ""

    shell_cmd = (
        f"/app/llama-server -m /models/{gguf_path.name} {lora_str} "
        f"-ngl 99 -fa on -c 4096 -np 4 -t {THREADS} --host 127.0.0.1 --port 8080 >/tmp/srv.log 2>&1 & "
        f"SRV_PID=$!; "
        f"python3 /prompts/{client_py.name} /prompts/{prompts_json.name} /out/{preds_path.name} 8080; "
        f"RC=$?; kill $SRV_PID 2>/dev/null || true; wait $SRV_PID 2>/dev/null || true; "
        f"tail -n 15 /tmp/srv.log; exit $RC"
    )
    args = [*mounts, "--entrypoint", "bash", LLAMA_IMAGE, "-c", shell_cmd]
    run_docker_4090(args, f"llama-server downstream {tag}", use_gpu=True, log_path=logs_dir / f"downstream_{tag}.log")

    scored = score_predictions(preds_path, refs)
    rec = {"tag": tag, "gguf": gguf_path.name, "loras": [p.name for p in (lora_paths or [])], **scored}
    score_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    log(
        f"[llama.cpp IQ3_S {tag:22s}] SQL NormEM={scored['sql_200']['norm_exact_pct']:5.1f}% (F1 {scored['sql_200']['token_f1_pct']:5.1f}%) | "
        f"ES chrF={scored['es_200']['chrf']:5.2f} BLEU={scored['es_200']['bleu4']:5.2f} | "
        f"GSM8K={scored['gsm8k_100']['acc_pct']:4.1f}% ({scored['elapsed_sec']}s)"
    )
    return rec


def main() -> None:
    init_hf_env()
    data_dir = RUN_DIR / "data"
    gguf_dir = RUN_DIR / "gguf"
    eval_dir = RUN_DIR / "eval"
    logs_dir = RUN_DIR / "logs"

    prompts_json = data_dir / "llamacpp_downstream_prompts.json"
    client_py = data_dir / "llamacpp_downstream_client.py"
    client_py.write_text(_IN_CONTAINER_CLIENT, encoding="utf-8")
    refs = build_eval_prompts_json(data_dir, prompts_json)

    la = gguf_dir / "lora_a_sql_r16.gguf"
    lb = gguf_dir / "lora_b_es_r16.gguf"

    # Evaluate all key IQ3_S arms in live unmodified llama.cpp!
    arms: list[tuple[str, Path, list[Path] | None]] = [
        ("base_64e_iq3s", BASE_IQ3S_GGUF, None),
        ("cart_a_66e_iq3s", gguf_dir / "olmoe_cart_a_66e_iq3s.gguf", None),
        ("cart_b_66e_iq3s", gguf_dir / "olmoe_cart_b_66e_iq3s.gguf", None),
        ("cart_ab_zs_68e_iq3s", gguf_dir / "olmoe_cart_ab_zs_68e_iq3s.gguf", None),
        ("cart_ab_cal10q_68e_iq3s", gguf_dir / "olmoe_cart_ab_cal10q_68e_iq3s.gguf", None),
        ("lora_a_r16_iq3s", BASE_IQ3S_GGUF, [la]),
        ("lora_b_r16_iq3s", BASE_IQ3S_GGUF, [lb]),
        ("lora_ab_2x_iq3s", BASE_IQ3S_GGUF, [la, lb]),
        ("merged_lora_ab_iq3s", gguf_dir / "olmoe_merged_lora_ab_64e_iq3s.gguf", None),
        ("merged_lora_a_r64_iq3s", gguf_dir / "olmoe_merged_lora_a_r64_64e_iq3s.gguf", None),
    ]
    q12_gguf = gguf_dir / "olmoe_cart_ab_cal10q12_68e_iq3s.gguf"
    if q12_gguf.exists():
        arms.insert(5, ("cart_ab_cal10q12_68e_iq3s", q12_gguf, None))

    summary = {}
    for tag, gp, lp in arms:
        if not gp.exists():
            log(f"[skip missing] {gp.name}")
            continue
        summary[tag] = eval_gguf_downstream(
            tag, gp, prompts_json, client_py, eval_dir, refs, lora_paths=lp, logs_dir=logs_dir
        )

    out = eval_dir / "step5_llamacpp_downstream_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"=== LIVE LLAMA.CPP IQ3_S DOWNSTREAM EVAL COMPLETE -> {out} ===")


if __name__ == "__main__":
    main()
