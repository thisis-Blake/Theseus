"""Shared hardware guards, paths, Docker llama.cpp helpers, and statistical utilities.

Strict hardware policy:
  - GPU 0 (3090_B, GPU-<redacted>): FORBIDDEN — NEVER TOUCH.
  - GPU 1 (RTX 4090, GPU-<redacted>): llama.cpp eval/bench + optional parallel runs (<17 GB).
  - GPU 2 (3090_A, GPU-<redacted>): PyTorch training (24.5 GB).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Allocator hygiene MUST precede torch import (never use expandable_segments on this host's NVML)
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(".")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from head_census.hygiene import (  # noqa: E402
    FORBIDDEN_3090_B_UUID,
    RTX_3090_A_UUID,
    RTX_4090_UUID,
    enforce_hf_home,
)

# Read-only external helpers/assets (NEVER write inside routh-audit or move1_olmoe)
ROUTH_DIR = Path(os.environ.get("ROUTH_DIR", "../weight-quant-audit"))
ROUTH_DATA_DIR = ROUTH_DIR / "data"
GGUF_PY_DIR = ROUTH_DIR / "tools" / "llama_cpp_convert" / "gguf-py"
WIKITEXT2_EVAL_TXT = ROUTH_DATA_DIR / "wikitext2_test.txt"

if str(ROUTH_DIR) not in sys.path:
    sys.path.insert(0, str(ROUTH_DIR))
if str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))

from part_c_eval import parse_perplexity_output  # type: ignore[import-not-found]  # noqa: E402
from part_c_g2_multimodel import parse_chunks, per_chunk_means  # type: ignore[import-not-found]  # noqa: E402

# Canonical paths
HF_CACHE_DIR = Path("./cache/hf")
OLMOE_SNAPSHOT = Path(
    "./cache/hf/hub/models--allenai--OLMoE-1B-7B-0924-Instruct/"
    "snapshots/7f1c97f440f06ce36705e4f2b843edb5925f4498"
)
MOVE1_DIR = Path("./runs/move1_olmoe")
BASE_BF16_GGUF = MOVE1_DIR / "olmoe_1b_7b_bf16.gguf"
BASE_IQ3S_GGUF = MOVE1_DIR / "olmoe_imat_iq3s.gguf"
BASE_WIKI_KLD = MOVE1_DIR / "kld" / "olmoe_wiki_bf16.kld"
BASE_IMATRIX_TXT = MOVE1_DIR / "imatrix_calib_prose_code.txt"

RUN_DIR = Path("./runs/olmoe-cartridge-killtest")
REPORT_PATH = Path("reports/olmoe-cartridge-vs-lora-killtest.md")
FIGURES_DIR = Path("reports/figures")

LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1"
THREADS = 16
EVAL_CHUNKS = 64
EVAL_CTX = 512

_CONTAINER_SEQ = itertools.count()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_bf16_ngl_4090(max_ngl: int = 5) -> int:
    """Query current free VRAM on RTX 4090 (by UUID) and pick a conservative BF16 n_gpu_layers.

    Capped at max_ngl=5 (~4.2 GiB VRAM) so transient host VRAM spikes on RTX 4090 never OOM BF16 calls.
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={RTX_4090_UUID}",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        free_mib = float(out.splitlines()[0])
        avail_mib = max(0.0, free_mib - 2000.0)
        ngl = int(avail_mib // 950.0)
        chosen = max(0, min(max_ngl, ngl))
        log(f"[vram] RTX 4090 free={free_mib:.0f} MiB -> safe BF16 ngl={chosen}")
        return chosen
    except Exception:
        return 3


def init_hf_env() -> Path:
    return enforce_hf_home(HF_CACHE_DIR)


def resolve_device(target: str = "3090_a", *, allow_cpu: bool = False) -> torch.device:
    """Strictly verify CUDA_VISIBLE_DEVICES matches the requested allowed GPU UUID.

    target: '3090_a' or '4090'. Explicitly rejects forbidden 3090_B.
    """
    expected_map = {
        "3090_a": (RTX_3090_A_UUID, "3090"),
        "4090": (RTX_4090_UUID, "4090"),
    }
    if target not in expected_map:
        raise ValueError(f"target must be '3090_a' or '4090', got {target!r}")
    expected_uuid, expected_substr = expected_map[target]

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if FORBIDDEN_3090_B_UUID in vis:
        raise RuntimeError(f"SAFETY VIOLATION: forbidden GPU 3090_B ({FORBIDDEN_3090_B_UUID}) detected!")

    if not torch.cuda.is_available():
        if allow_cpu:
            return torch.device("cpu")
        raise RuntimeError(f"CUDA unavailable; launch with CUDA_VISIBLE_DEVICES={expected_uuid}")

    if vis != expected_uuid:
        raise RuntimeError(
            f"Refusing to touch CUDA unless CUDA_VISIBLE_DEVICES={expected_uuid!r} "
            f"(target={target}); got {vis!r}."
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 visible GPU, saw {torch.cuda.device_count()}")
    name = torch.cuda.get_device_name(0)
    if expected_substr not in name:
        raise RuntimeError(f"Visible GPU 0 is {name!r}, expected substring {expected_substr!r}")
    return torch.device("cuda:0")


def run_docker_4090(
    docker_args: list[str],
    what: str,
    *,
    use_gpu: bool = True,
    log_path: Path | None = None,
) -> tuple[int, str, float]:
    """Run unmodified llama.cpp container strictly pinned to RTX 4090 UUID (or CPU)."""
    cname = f"olmoe-kt-{os.getpid()}-{next(_CONTAINER_SEQ)}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        cname,
        "--network",
        "none",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
    ]
    if use_gpu:
        assert RTX_4090_UUID.startswith("GPU-")
        assert RTX_4090_UUID not in (RTX_3090_A_UUID, FORBIDDEN_3090_B_UUID)
        cmd += ["--gpus", f"device={RTX_4090_UUID}"]
    cmd += docker_args

    log(f"[docker] {what} ({'RTX 4090' if use_gpu else 'CPU'})")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    combined = proc.stdout + "\n--- STDERR ---\n" + proc.stderr
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(combined.splitlines()[-40:])
        raise RuntimeError(f"Docker step {what!r} failed (rc={proc.returncode}):\n{tail}")
    return proc.returncode, combined, elapsed


def read_llama_kld_chunks(kld_path: Path, max_chunks: int = 1) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse tokens (n_read, n_ctx) and scored log-probs (n_read, n_scored, n_vocab) from a .kld file."""
    with kld_path.open("rb") as f:
        magic = f.read(8)
        if magic != b"_logits_":
            raise RuntimeError(f"Unexpected .kld magic: {magic!r}")
        n_ctx, n_vocab, n_chunks = struct.unpack("<3i", f.read(12))
        tokens = np.frombuffer(f.read(n_chunks * n_ctx * 4), dtype=np.int32).reshape(n_chunks, n_ctx)
        n_read = min(max_chunks, n_chunks)
        n_scored = n_ctx // 2 - 1
        log_probs = np.empty((n_read, n_scored, n_vocab), dtype=np.float32)
        rec_bytes = 8 + 2 * n_vocab
        for c in range(n_read):
            for i in range(n_scored):
                rec = f.read(rec_bytes)
                scale, offset = struct.unpack("<2f", rec[:8])
                u16 = np.frombuffer(rec[8:], dtype=np.uint16)
                log_probs[c, i] = offset + scale * u16.astype(np.float32)
    return tokens[:n_read].copy(), log_probs, n_ctx


def run_llama_kld_base(
    bf16_gguf: Path,
    corpus_file: Path,
    kld_out: Path,
    *,
    chunks: int = EVAL_CHUNKS,
    ctx: int = EVAL_CTX,
    ngl: int = 12,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Generate reference BF16 .kld logits file with unmodified llama-perplexity on RTX 4090."""
    kld_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = kld_out.with_suffix(".kld.tmp")
    args = [
        "-v", f"{bf16_gguf.parent}:/models:ro",
        "-v", f"{corpus_file.parent}:/data:ro",
        "-v", f"{kld_out.parent}:/kld",
        "--entrypoint", "/app/llama-perplexity", LLAMA_IMAGE,
        "-m", f"/models/{bf16_gguf.name}",
        "-f", f"/data/{corpus_file.name}",
        "--chunks", str(chunks), "-c", str(ctx),
        "--kl-divergence-base", f"/kld/{tmp.name}",
        "-ngl", str(ngl), "-fa", "on", "-t", str(THREADS),
    ]
    _, text, elapsed = run_docker_4090(args, f"kld-base {bf16_gguf.name} on {corpus_file.name}", use_gpu=True, log_path=log_path)
    tmp.replace(kld_out)
    parsed = parse_perplexity_output(text)
    return {
        "gguf": bf16_gguf.name,
        "corpus": corpus_file.name,
        "chunks": chunks,
        "ctx": ctx,
        "scored_tokens": chunks * (ctx // 2 - 1),
        "ppl": parsed.get("ppl"),
        "ppl_stderr": parsed.get("ppl_stderr"),
        "elapsed_sec": elapsed,
    }


def run_llama_eval_kld(
    gguf_path: Path,
    corpus_file: Path,
    kld_base: Path,
    *,
    lora_paths: list[Path] | None = None,
    chunks: int = EVAL_CHUNKS,
    ctx: int = EVAL_CTX,
    ngl: int = 99,
    log_path: Path | None = None,
    tag: str = "",
) -> dict[str, Any]:
    """Evaluate GGUF (with optional 1 or more runtime --lora GGUFs) via llama-perplexity --kl-divergence."""
    mounts = [
        "-v", f"{gguf_path.parent}:/models:ro",
        "-v", f"{corpus_file.parent}:/data:ro",
        "-v", f"{kld_base.parent}:/kld:ro",
    ]
    lora_args: list[str] = []
    if lora_paths:
        # Mount each unique parent dir
        lora_dir_map: dict[Path, str] = {}
        container_loras: list[str] = []
        for idx, lp in enumerate(lora_paths):
            parent = lp.parent.resolve()
            if parent not in lora_dir_map:
                mdir = f"/lora{len(lora_dir_map)}"
                lora_dir_map[parent] = mdir
                mounts += ["-v", f"{parent}:{mdir}:ro"]
            container_loras.append(f"{lora_dir_map[parent]}/{lp.name}")
        lora_args = ["--lora", ",".join(container_loras)]

    args = [
        *mounts,
        "--entrypoint", "/app/llama-perplexity", LLAMA_IMAGE,
        "-m", f"/models/{gguf_path.name}",
        *lora_args,
        "-f", f"/data/{corpus_file.name}",
        "--chunks", str(chunks), "-c", str(ctx),
        "--kl-divergence-base", f"/kld/{kld_base.name}", "--kl-divergence",
        "-ngl", str(ngl), "-fa", "on", "-t", str(THREADS),
    ]
    desc = tag or f"{gguf_path.name} ({corpus_file.name})"
    _, text, elapsed = run_docker_4090(args, f"eval {desc}", use_gpu=True, log_path=log_path)
    parsed = parse_perplexity_output(text)
    chunk_data = parse_chunks(text)
    return {
        **parsed,
        "tag": desc,
        "gguf": gguf_path.name,
        "loras": [p.name for p in (lora_paths or [])],
        "corpus": corpus_file.name,
        "file_bytes": gguf_path.stat().st_size,
        "lora_bytes": sum(p.stat().st_size for p in (lora_paths or [])),
        "elapsed_sec": elapsed,
        "chunks": chunk_data,
    }


def run_llama_imatrix(
    bf16_gguf: Path,
    imat_txt: Path,
    imat_out: Path,
    *,
    chunks: int = 40,
    ctx: int = 512,
    ngl: int = 12,
    log_path: Path | None = None,
) -> Path:
    if imat_out.exists():
        log(f"[skip] imatrix exists: {imat_out.name}")
        return imat_out
    imat_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = imat_out.with_suffix(".tmp.gguf")
    args = [
        "-v", f"{bf16_gguf.parent}:/models:ro",
        "-v", f"{imat_txt.parent}:/data:ro",
        "-v", f"{imat_out.parent}:/out",
        "--entrypoint", "/app/llama-imatrix", LLAMA_IMAGE,
        "-m", f"/models/{bf16_gguf.name}",
        "-f", f"/data/{imat_txt.name}",
        "-o", f"/out/{tmp.name}",
        "--output-format", "gguf",
        "--chunks", str(chunks), "-c", str(ctx),
        "-ngl", str(ngl), "-fa", "on", "-t", str(THREADS),
    ]
    run_docker_4090(args, f"imatrix {bf16_gguf.name}", use_gpu=True, log_path=log_path)
    tmp.replace(imat_out)
    return imat_out


def run_llama_quantize(
    bf16_gguf: Path,
    imat_gguf: Path,
    out_gguf: Path,
    qtype: str = "IQ3_S",
    *,
    log_path: Path | None = None,
) -> Path:
    if out_gguf.exists():
        log(f"[skip] quantized GGUF exists: {out_gguf.name}")
        return out_gguf
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_gguf.with_suffix(".tmp.gguf")
    args = [
        "-v", f"{bf16_gguf.parent}:/models:ro",
        "-v", f"{imat_gguf.parent}:/imat:ro",
        "-v", f"{out_gguf.parent}:/out",
        "--entrypoint", "/app/llama-quantize", LLAMA_IMAGE,
        "--imatrix", f"/imat/{imat_gguf.name}",
        f"/models/{bf16_gguf.name}",
        f"/out/{tmp.name}",
        qtype,
        str(THREADS),
    ]
    run_docker_4090(args, f"quantize {bf16_gguf.name} -> {qtype}", use_gpu=False, log_path=log_path)
    tmp.replace(out_gguf)
    return out_gguf


def run_llama_bench(
    gguf_path: Path,
    *,
    reps: int = 5,
    log_path: Path | None = None,
    tag: str = "",
) -> dict[str, Any]:
    """Run unmodified llama-bench (pp512 and tg128) on RTX 4090."""
    args = [
        "-v", f"{gguf_path.parent}:/models:ro",
        "--entrypoint", "/app/llama-bench", LLAMA_IMAGE,
        "-m", f"/models/{gguf_path.name}",
        "-p", "512", "-n", "128",
        "-ngl", "99", "-fa", "1", "-t", str(THREADS), "-r", str(reps),
        "-o", "json",
    ]
    _, text, elapsed = run_docker_4090(args, f"llama-bench {tag or gguf_path.name}", use_gpu=True, log_path=log_path)
    stdout_part = text.split("\n--- STDERR ---\n", 1)[0].strip()
    rows = json.loads(stdout_part)
    summary: dict[str, Any] = {
        "tool": "llama-bench",
        "tag": tag or gguf_path.name,
        "gguf": gguf_path.name,
        "file_bytes": gguf_path.stat().st_size,
        "reps": reps,
        "elapsed_sec": elapsed,
    }
    for row in rows:
        n_p = int(row.get("n_prompt", 0))
        n_g = int(row.get("n_gen", 0))
        key = f"pp{n_p}" if n_p > 0 else f"tg{n_g}"
        summary[key] = {
            "avg_ts": round(float(row["avg_ts"]), 2),
            "stddev_ts": round(float(row["stddev_ts"]), 2),
            "avg_ms": round(float(row["avg_ns"]) / 1e6, 3),
        }
    return summary


def run_llama_batched_bench(
    gguf_path: Path,
    *,
    lora_paths: list[Path] | None = None,
    reps: int = 5,
    log_path: Path | None = None,
    tag: str = "",
) -> dict[str, Any]:
    """Run unmodified llama-batched-bench (pp512, tg128, npl=1) with optional --lora adapters for apples-to-apples speed."""
    mounts = ["-v", f"{gguf_path.parent}:/models:ro"]
    lora_args: list[str] = []
    if lora_paths:
        lora_dir_map: dict[Path, str] = {}
        container_loras: list[str] = []
        for lp in lora_paths:
            parent = lp.parent.resolve()
            if parent not in lora_dir_map:
                mdir = f"/lora{len(lora_dir_map)}"
                lora_dir_map[parent] = mdir
                mounts += ["-v", f"{parent}:{mdir}:ro"]
            container_loras.append(f"{lora_dir_map[parent]}/{lp.name}")
        lora_args = ["--lora", ",".join(container_loras)]

    pp_vals: list[float] = []
    tg_vals: list[float] = []
    t0_all = time.perf_counter()
    # Run 1 warmup + `reps` measured invocations inside a single container for fast, clean statistics
    # Actually llama-batched-bench accepts multiple -npp/-ntg; repeating inside one container avoids container startup jitter!
    lora_str = f"--lora {','.join(container_loras)}" if lora_paths else ""
    shell_cmd = (
        f"/app/llama-batched-bench -m /models/{gguf_path.name} {lora_str} "
        f"-c 2048 -b 2048 -ub 512 -ngl 99 -fa on -t {THREADS} "
        f"-npp 512 -ntg 128 -npl 1 --output-format jsonl > /dev/null 2>&1; "  # warmup
        f"for i in $(seq 1 {reps}); do "
        f"/app/llama-batched-bench -m /models/{gguf_path.name} {lora_str} "
        f"-c 2048 -b 2048 -ub 512 -ngl 99 -fa on -t {THREADS} "
        f"-npp 512 -ntg 128 -npl 1 --output-format jsonl 2>/dev/null; "
        f"done"
    )
    args = [
        *mounts,
        "--entrypoint", "bash", LLAMA_IMAGE,
        "-c", shell_cmd,
    ]
    _, text, elapsed = run_docker_4090(
        args, f"llama-batched-bench {tag or gguf_path.name}", use_gpu=True, log_path=log_path
    )
    stdout_part = text.split("\n--- STDERR ---\n", 1)[0]
    raw_rows: list[dict[str, Any]] = []
    for line in stdout_part.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            row = json.loads(line)
            raw_rows.append(row)
            if "speed_pp" in row:
                pp_vals.append(float(row["speed_pp"]))
            elif "S_PP" in row:
                pp_vals.append(float(row["S_PP"]))
            if "speed_tg" in row:
                tg_vals.append(float(row["speed_tg"]))
            elif "S_TG" in row:
                tg_vals.append(float(row["S_TG"]))
    if len(pp_vals) != reps or len(tg_vals) != reps:
        raise RuntimeError(
            f"Expected {reps} jsonl rows from llama-batched-bench, got pp={len(pp_vals)}, tg={len(tg_vals)}. "
            f"Stdout head: {stdout_part[:400]}"
        )
    return {
        "tool": "llama-batched-bench",
        "tag": tag or gguf_path.name,
        "gguf": gguf_path.name,
        "loras": [p.name for p in (lora_paths or [])],
        "file_bytes": gguf_path.stat().st_size,
        "lora_bytes": sum(p.stat().st_size for p in (lora_paths or [])),
        "reps": reps,
        "pp512": {
            "avg_ts": round(float(np.mean(pp_vals)), 2),
            "stddev_ts": round(float(np.std(pp_vals, ddof=1)) if reps > 1 else 0.0, 2),
            "samples": [round(v, 2) for v in pp_vals],
        },
        "tg128": {
            "avg_ts": round(float(np.mean(tg_vals)), 2),
            "stddev_ts": round(float(np.std(tg_vals, ddof=1)) if reps > 1 else 0.0, 2),
            "samples": [round(v, 2) for v in tg_vals],
        },
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
    }


def run_llama_completion_bench(
    gguf_path: Path,
    prompt_file_512: Path,
    *,
    lora_paths: list[Path] | None = None,
    n_gen: int = 128,
    reps: int = 5,
    log_path: Path | None = None,
    tag: str = "",
) -> dict[str, Any]:
    """Apples-to-apples pp512 & tg128 benchmark via llama-completion --perf (ACTUALLY applies --lora!).

    Unlike llama-batched-bench (which ignores --lora in v1.1.1), llama-completion genuinely loads and
    executes 1x / 2x --lora adapters on RTX 4090 and prints exact prompt eval & decode timings.
    """
    mounts = [
        "-v", f"{gguf_path.parent.resolve()}:/models:ro",
        "-v", f"{prompt_file_512.parent.resolve()}:/prompts:ro",
    ]
    container_loras: list[str] = []
    if lora_paths:
        lora_dir_map: dict[Path, str] = {}
        for lp in lora_paths:
            parent = lp.parent.resolve()
            if parent not in lora_dir_map:
                mdir = f"/lora{len(lora_dir_map)}"
                lora_dir_map[parent] = mdir
                mounts += ["-v", f"{parent}:{mdir}:ro"]
            container_loras.append(f"{lora_dir_map[parent]}/{lp.name}")

    lora_str = f"--lora {','.join(container_loras)}" if container_loras else ""
    # 1 warmup + reps measured runs
    shell_cmd = (
        f"/app/llama-completion -m /models/{gguf_path.name} {lora_str} "
        f"-f /prompts/{prompt_file_512.name} -c 2048 -n {n_gen} --ignore-eos --temp 0 --perf "
        f"-ngl 99 -fa on -t {THREADS} --no-display-prompt >/dev/null 2>&1; "
        f"for i in $(seq 1 {reps}); do "
        f"echo \"=== REP $i ===\"; "
        f"/app/llama-completion -m /models/{gguf_path.name} {lora_str} "
        f"-f /prompts/{prompt_file_512.name} -c 2048 -n {n_gen} --ignore-eos --temp 0 --perf "
        f"-ngl 99 -fa on -t {THREADS} --no-display-prompt 2>&1 | "
        f"grep -E 'prompt eval time|eval time|apply_lora|lora'; "
        f"done"
    )
    args = [*mounts, "--entrypoint", "bash", LLAMA_IMAGE, "-c", shell_cmd]
    t0 = time.perf_counter()
    _, text, _ = run_docker_4090(
        args, f"completion-bench {tag or gguf_path.name}", use_gpu=True, log_path=log_path
    )
    pp_ts: list[float] = []
    pp_ms: list[float] = []
    pp_toks: list[int] = []
    tg_ts: list[float] = []
    tg_ms: list[float] = []
    tg_toks: list[int] = []
    re_pp = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second")
    re_tg = re.compile(r"(?<!prompt )\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s*tokens per second")
    for line in text.splitlines():
        mp = re_pp.search(line)
        if mp:
            pp_ms.append(float(mp.group(1)))
            pp_toks.append(int(mp.group(2)))
            pp_ts.append(float(mp.group(3)))
            continue
        mt = re_tg.search(line)
        if mt:
            tg_ms.append(float(mt.group(1)))
            tg_toks.append(int(mt.group(2)))
            tg_ts.append(float(mt.group(3)))
    if len(pp_ts) != reps or len(tg_ts) != reps:
        raise RuntimeError(
            f"Expected {reps} reps from completion-bench, got pp={len(pp_ts)}, tg={len(tg_ts)}"
        )
    return {
        "tool": "llama-completion --perf",
        "tag": tag or gguf_path.name,
        "gguf": gguf_path.name,
        "loras": [p.name for p in (lora_paths or [])],
        "file_bytes": gguf_path.stat().st_size,
        "lora_bytes": sum(p.stat().st_size for p in (lora_paths or [])),
        "reps": reps,
        "pp_tokens": pp_toks[0],
        "tg_tokens": tg_toks[0],
        "pp512": {
            "avg_ts": round(float(np.mean(pp_ts)), 2),
            "stddev_ts": round(float(np.std(pp_ts, ddof=1)) if reps > 1 else 0.0, 2),
            "avg_ms": round(float(np.mean(pp_ms)), 3),
            "samples": [round(v, 2) for v in pp_ts],
        },
        "tg128": {
            "avg_ts": round(float(np.mean(tg_ts)), 2),
            "stddev_ts": round(float(np.std(tg_ts, ddof=1)) if reps > 1 else 0.0, 2),
            "avg_ms": round(float(np.mean(tg_ms)), 3),
            "samples": [round(v, 2) for v in tg_ts],
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def paired_chunk_bootstrap(
    base_rec: dict[str, Any],
    cand_rec: dict[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Paired-chunk z-score and 10,000-resample bootstrap 95% CI on Delta Mean KLD."""
    ka = np.asarray(per_chunk_means(base_rec["chunks"]["cum_mean_kld"]), dtype=np.float64)
    kb = np.asarray(per_chunk_means(cand_rec["chunks"]["cum_mean_kld"]), dtype=np.float64)
    d = kb - ka
    n = len(d)
    md = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    z_pair = float(md / (sd / math.sqrt(n))) if (sd > 0 and math.isfinite(sd)) else None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_d = kb[idx].mean(axis=1) - ka[idx].mean(axis=1)
    ci_nats = [round(float(np.quantile(boot_d, 0.025)), 6), round(float(np.quantile(boot_d, 0.975)), 6)]
    return {
        "delta_mean_kld_nats": round(float(cand_rec["mean_kld"] - base_rec["mean_kld"]), 6),
        "delta_ppl": round(float(cand_rec["ppl"] - base_rec["ppl"]), 4),
        "n_chunks": n,
        "z_paired": round(z_pair, 3) if z_pair is not None else None,
        "ci95_nats": ci_nats,
    }


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
