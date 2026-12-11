"""Track 1 Part 1C: First-5% Subject-Gating ("Critical Period") Experiment (3 runs, 45M TinyGPT).

Tests whether the first 5% of training (steps 1..500) acts as an imprinting critical period
that shifts circuit addresses, layer depth, or final domain performance — even when total
Prose tokens and total Code tokens are EXACTLY MATCHED across all 3 arms!

Dataset (cached strictly under /mnt/backup/models/census-hf/datasets):
  - 80% FineWeb-Edu Prose (512,000 unique 256-tok sequences = 131,072,000 tokens)
  - 20% Python Code from Nan-Do/code-search-net-python (128,000 unique 256-tok seqs = 32,768,000 tokens)
  All 3 arms start from the EXACT same random init (seed=301) and consume the EXACT same
  multiset of 512,000 shuffled Prose sequences and 128,000 shuffled Code sequences:
    - Arm 1 (mixed_control):       80% Prose / 20% Code uniformly for steps 1..10,000
    - Arm 2 (code_first):          100% Code for steps 1..500, then 84.21% Prose / 15.79% Code
    - Arm 3 (code_excluded_first): 100% Prose for steps 1..500, then 78.95% Prose / 21.05% Code

Evaluates all 3 arms on held-out Prose (WikiText-2 Batch B), Python Code (held-out Batch B),
and Induction (Batch B): final raw loss/PPL/accuracy, single-bar essential heads, layer depth
distribution, top-20 all-pairs synergy, cross-arm (l, h) slot Jaccard & Spearman r (with
permutation nulls), and cross-arm swappability.

Outputs: /mnt/backup/models/census-runs/track1-lockin/part1c_critical_period_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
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
    FastShuffledTokenStream,
    all_solo_scan_single_bar,
    build_adamw_optimizer,
    build_two_domain_schedule,
    compute_slot_overlap_with_nulls,
    cosine_warmup_scale,
    evaluate_swap_suite_pair,
    measure_noise_sd,
    save_full_checkpoint,
)
from train_phase2_45m import evaluate_val_loss  # noqa: E402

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
from head_census.tasks.prose import ProseBatch, build_wikitext2_splits  # noqa: E402
from head_census.tasks.splits import assert_zero_sequence_overlap  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 1 Part 1C: First-5% Subject-Gating Critical Period.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin/part1c"),
    )
    p.add_argument(
        "--fineweb-data-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2-45m/data"),
    )
    p.add_argument(
        "--code-cache-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-hf/datasets/track1_code_tokens"),
    )
    p.add_argument("--code-train-tokens", type=int, default=42_000_000)
    p.add_argument("--code-val-tokens", type=int, default=2_000_000)
    p.add_argument("--init-seed", type=int, default=301)
    p.add_argument("--total-steps", type=int, default=10000)
    p.add_argument("--crit-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--adamw-lr", type=float, default=1e-3)
    p.add_argument("--adamw-wd", type=float, default=0.1)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--prepare-data-only", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def prepare_python_code_tokens(
    code_cache_dir: Path,
    *,
    train_tokens: int,
    val_tokens: int,
    seq_len: int = 256,
    val_probe_seqs: int = 128,
) -> dict[str, Any]:
    """Stream & GPT-2 tokenize Nan-Do/code-search-net-python into uint16 memmap under /mnt/backup."""
    cache_root = enforce_hf_home()
    code_cache_dir.mkdir(parents=True, exist_ok=True)
    train_bin = code_cache_dir / "code_train_tokens.bin"
    val_bin = code_cache_dir / "code_val_tokens.bin"
    probe_path = code_cache_dir / "code_val_probe.pt"
    meta_path = code_cache_dir / "code_meta.json"

    if train_bin.exists() and val_bin.exists() and probe_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("train_tokens", 0)) >= train_tokens and int(meta.get("val_tokens", 0)) >= val_tokens:
            print(
                f"[code-data] Reusing cached Python code dataset: {meta['source']} "
                f"({meta['train_tokens']:,} train + {meta['val_tokens']:,} val tokens)",
                flush=True,
            )
            return meta

    from datasets import load_dataset

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(cache_root / "hub"))
    eos_id = int(tokenizer.eos_token_id)
    total_needed = train_tokens + val_tokens

    ds = load_dataset(
        "Nan-Do/code-search-net-python",
        split="train",
        streaming=True,
        cache_dir=str(cache_root / "datasets"),
    )

    chunks: list[np.ndarray] = []
    collected = 0
    batch_texts: list[str] = []
    n_docs = 0
    print(
        f"[code-data] Streaming & GPT-2 tokenizing {total_needed:,} Python code tokens "
        f"({train_tokens:,} train + {val_tokens:,} val) into {code_cache_dir}...",
        flush=True,
    )

    for row in ds:
        text = row.get("code") or row.get("original_string") or ""
        if not text or len(text) < 80:
            continue
        batch_texts.append(text)
        n_docs += 1
        if len(batch_texts) >= 512:
            enc = tokenizer(
                batch_texts,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )["input_ids"]
            flat: list[int] = []
            for ids in enc:
                flat.extend(ids)
                flat.append(eos_id)
            arr = np.asarray(flat, dtype=np.uint16)
            chunks.append(arr)
            collected += arr.size
            batch_texts.clear()
            if collected % 10_000_000 < arr.size:
                print(
                    f"[code-data]   collected {collected:,} / {total_needed:,} tokens "
                    f"({n_docs:,} funcs, {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
            if collected >= total_needed:
                break

    if batch_texts and collected < total_needed:
        enc = tokenizer(
            batch_texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        flat = []
        for ids in enc:
            flat.extend(ids)
            flat.append(eos_id)
        chunks.append(np.asarray(flat, dtype=np.uint16))
        collected += len(flat)

    if collected < total_needed:
        raise RuntimeError(f"Only collected {collected:,} Python tokens, needed {total_needed:,}.")

    all_toks = np.concatenate(chunks)[:total_needed]
    val_arr = all_toks[:val_tokens]
    train_arr = all_toks[val_tokens : val_tokens + train_tokens]
    val_arr.tofile(val_bin)
    train_arr.tofile(train_bin)

    stride = seq_len + 1
    probe_slice = (
        val_arr[: val_probe_seqs * stride].astype(np.int64).reshape(val_probe_seqs, stride)
    )
    torch.save(
        {
            "input_ids": torch.from_numpy(probe_slice[:, :-1].copy()),
            "targets": torch.from_numpy(probe_slice[:, 1:].copy()),
        },
        probe_path,
    )

    meta = {
        "source": "Nan-Do/code-search-net-python",
        "tokenizer": "gpt2",
        "vocab_size": int(tokenizer.vocab_size),
        "train_tokens": int(train_arr.size),
        "val_tokens": int(val_arr.size),
        "num_functions": int(n_docs),
        "probe_shape": [int(val_probe_seqs), int(seq_len)],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[code-data] Cached {total_needed:,} Python tokens ({n_docs:,} funcs) in {meta['elapsed_sec']}s -> {code_cache_dir}",
        flush=True,
    )
    return meta


def build_code_eval_splits(
    code_val_tokens: np.ndarray,
    rng: np.random.Generator,
    *,
    seq_len: int = 128,
    batch_size: int = 32,
    calibration_chunks: int = 128,
    num_noise_batches: int = 10,
) -> tuple[list[torch.Tensor], ProseBatch, tuple[ProseBatch, ...]]:
    """Build strictly disjoint Code calibration, Batch B, and noise batches from held-out code val tokens."""
    n_raw = len(code_val_tokens) // seq_len
    unique_chunks: list[np.ndarray] = []
    seen: set[bytes] = set()
    for i in range(n_raw):
        arr = np.asarray(code_val_tokens[i * seq_len : (i + 1) * seq_len], dtype=np.int64)
        key = arr.tobytes()
        if key in seen:
            continue
        seen.add(key)
        unique_chunks.append(arr)

    needed = calibration_chunks + (1 + num_noise_batches) * batch_size
    if len(unique_chunks) < needed:
        raise RuntimeError(f"Only {len(unique_chunks)} unique code eval chunks, needed {needed}.")

    chosen = rng.choice(len(unique_chunks), size=needed, replace=False)
    cal_arr = np.stack([unique_chunks[int(i)] for i in chosen[:calibration_chunks]], axis=0)
    cal_tensor = torch.as_tensor(cal_arr, dtype=torch.long)

    offset = calibration_chunks
    b_arr = np.stack([unique_chunks[int(i)] for i in chosen[offset : offset + batch_size]], axis=0)
    batch_b = ProseBatch(input_ids=torch.as_tensor(b_arr, dtype=torch.long))
    offset += batch_size

    noise_batches: list[ProseBatch] = []
    for _ in range(num_noise_batches):
        n_arr = np.stack(
            [unique_chunks[int(i)] for i in chosen[offset : offset + batch_size]], axis=0
        )
        noise_batches.append(ProseBatch(input_ids=torch.as_tensor(n_arr, dtype=torch.long)))
        offset += batch_size

    named = {
        "code_cal": cal_tensor,
        "code_batch_b": batch_b.input_ids,
        **{f"code_noise_{i}": nb.input_ids for i, nb in enumerate(noise_batches)},
    }
    assert_zero_sequence_overlap(named)
    cal_batches = [cal_tensor[i : i + 32] for i in range(0, cal_tensor.shape[0], 32)]
    return cal_batches, batch_b, tuple(noise_batches)


def train_arm(
    arm_name: str,
    *,
    arm_dir: Path,
    cfg: TinyGPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    prose_tokens: np.ndarray,
    code_tokens: np.ndarray,
    prose_val_x: torch.Tensor,
    prose_val_y: torch.Tensor,
    code_val_x: torch.Tensor,
    code_val_y: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Train one Part 1C arm with exact token-budget & sequence-set parity."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = arm_dir / f"step_{args.total_steps:06d}.pt"
    meta_path = arm_dir / "arm_meta.json"
    if final_ckpt.exists() and meta_path.exists():
        print(f"[Resume] Reusing completed Part 1C arm {arm_name} -> {final_ckpt}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    schedule = build_two_domain_schedule(
        arm_name,
        total_steps=args.total_steps,
        crit_steps=args.crit_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        code_frac=0.20,
    )
    # Identical shuffled Prose and Code sequence streams across all 3 arms -> exact multiset parity!
    prose_stream = FastShuffledTokenStream(prose_tokens, args.seq_len, order_seed=701001)
    code_stream = FastShuffledTokenStream(code_tokens, args.seq_len, order_seed=702001)
    assert prose_stream.n_seqs >= schedule.total_prose_seqs, (
        f"Prose pool {prose_stream.n_seqs} < needed {schedule.total_prose_seqs}"
    )
    assert code_stream.n_seqs >= schedule.total_code_seqs, (
        f"Code pool {code_stream.n_seqs} < needed {schedule.total_code_seqs}"
    )

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    raw_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
    raw_model.load_state_dict({k: v.clone() for k, v in init_state_dict.items()})
    opt = build_adamw_optimizer(raw_model, lr=args.adamw_lr, wd=args.adamw_wd, fused=True)
    raw_model.train()
    train_model: Any = raw_model if args.no_compile else torch.compile(raw_model)

    warmup_steps = max(1, int(round(args.total_steps * args.warmup_frac)))
    tokens_per_step = args.batch_size * args.seq_len
    save_steps = {args.crit_steps, args.total_steps}
    log_steps = {args.crit_steps, 2000, 4000, 6000, 8000, args.total_steps}

    print(
        f"\n=== [Part 1C | {arm_name}] total_prose={schedule.total_prose_tokens/1e6:.2f}M tok "
        f"| total_code={schedule.total_code_tokens/1e6:.2f}M tok "
        f"| crit_code_frac={100*schedule.summary()['crit_phase_code_frac']:.1f}% "
        f"| post_code_frac={100*schedule.summary()['post_phase_code_frac']:.2f}% ===",
        flush=True,
    )

    p_cur = 0
    c_cur = 0
    history: list[dict[str, Any]] = []
    win_loss = 0.0
    win_n = 0
    t_start = time.perf_counter()

    for step in range(1, args.total_steps + 1):
        lr_scale = cosine_warmup_scale(step, args.total_steps, warmup_steps, args.min_lr_ratio)
        cur_lr = args.adamw_lr * lr_scale
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        n_p = int(schedule.prose_per_step[step - 1])
        n_c = int(schedule.code_per_step[step - 1])
        parts: list[np.ndarray] = []
        if n_p > 0:
            parts.append(prose_stream.fetch_sequences(p_cur, n_p))
            p_cur += n_p
        if n_c > 0:
            parts.append(code_stream.fetch_sequences(c_cur, n_c))
            c_cur += n_c
        chunk = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        xb = torch.from_numpy(chunk[:, :-1].copy()).to(device=device, non_blocking=True)
        yb = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = train_model(xb, targets=yb)
            assert loss is not None
        loss.backward()
        step_loss = float(loss.item())
        if not math.isfinite(step_loss):
            raise RuntimeError(f"Arm {arm_name} diverged at step {step}")
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        opt.step()

        win_loss += step_loss
        win_n += 1

        if step in log_steps:
            p_vl, p_ppl = evaluate_val_loss(raw_model, prose_val_x, prose_val_y, device)
            c_vl, c_ppl = evaluate_val_loss(raw_model, code_val_x, code_val_y, device)
            elapsed = time.perf_counter() - t_start
            avg_train = win_loss / max(1, win_n)
            peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            history.append(
                {
                    "step": step,
                    "prose_tokens_seen": p_cur * args.seq_len,
                    "code_tokens_seen": c_cur * args.seq_len,
                    "train_loss": round(avg_train, 5),
                    "prose_val_loss": round(p_vl, 5),
                    "prose_val_ppl": round(p_ppl, 3),
                    "code_val_loss": round(c_vl, 5),
                    "code_val_ppl": round(c_ppl, 3),
                    "lr": cur_lr,
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [{arm_name:19s}] step {step:5d}/{args.total_steps} | "
                f"prose_val={p_vl:.4f} (ppl={p_ppl:5.1f}) | code_val={c_vl:.4f} (ppl={c_ppl:5.1f}) | "
                f"{tok_s/1e3:.1f}k tok/s | VRAM={peak_gb:.2f}GB | {elapsed:.1f}s",
                flush=True,
            )
            if step in save_steps:
                ckpt_p = arm_dir / f"step_{step:06d}.pt"
                save_full_checkpoint(
                    ckpt_p,
                    model=raw_model,
                    optimizer=None,
                    step=step,
                    total_steps=args.total_steps,
                    tokens_seen=step * tokens_per_step,
                    extra={
                        "arm_name": arm_name,
                        "init_seed": args.init_seed,
                        "prose_tokens_seen": p_cur * args.seq_len,
                        "code_tokens_seen": c_cur * args.seq_len,
                        "prose_val_loss": p_vl,
                        "prose_val_ppl": p_ppl,
                        "code_val_loss": c_vl,
                        "code_val_ppl": c_ppl,
                    },
                )
            win_loss = 0.0
            win_n = 0

    assert p_cur == schedule.total_prose_seqs, f"Prose cursor mismatch: {p_cur} vs {schedule.total_prose_seqs}"
    assert c_cur == schedule.total_code_seqs, f"Code cursor mismatch: {c_cur} vs {schedule.total_code_seqs}"

    elapsed_total = time.perf_counter() - t_start
    meta = {
        "arm_name": arm_name,
        "init_seed": args.init_seed,
        "schedule": schedule.summary(),
        "final_prose_val_loss": history[-1]["prose_val_loss"],
        "final_prose_val_ppl": history[-1]["prose_val_ppl"],
        "final_code_val_loss": history[-1]["code_val_loss"],
        "final_code_val_ppl": history[-1]["code_val_ppl"],
        "elapsed_sec": round(elapsed_total, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
        "final_checkpoint": str(final_ckpt),
        "crit_checkpoint": str(arm_dir / f"step_{args.crit_steps:06d}.pt"),
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del train_model, raw_model, opt
    torch.cuda.empty_cache()
    return meta


def _map_arm_all_3_tasks(
    model: TinyGPT,
    *,
    prose_cal_batches: list[torch.Tensor],
    code_cal_batches: list[torch.Tensor],
    induction_splits,
    prose_corpus,
    code_batch_b: ProseBatch,
    code_noise_batches: tuple[ProseBatch, ...],
) -> tuple[dict[str, Any], dict[str, float]]:
    """Map one Part 1C arm on Induction, Prose, and Python Code with Stage A single-bar & top-20 all-pairs."""
    out: dict[str, Any] = {}
    noise_sds: dict[str, float] = {}

    # 1. Prose + Induction using WikiText-2 calibration means (matches Part 1A / Stage A)
    masker_p = TinyGPTHeadMasker(model, ablation_mode="zero")
    masker_p.calibrate_means(prose_cal_batches)
    masker_p.set_ablation_mode("mean")
    try:
        noise_sds["induction"] = measure_noise_sd(
            lambda b: TinyGPTInductionEvaluator(masker_p, b, mask_chunk_size=16),
            induction_splits.noise_batches,
        )
        noise_sds["prose"] = measure_noise_sd(
            lambda b: TinyGPTProseEvaluator(masker_p, b, mask_chunk_size=8),
            prose_corpus.eval_splits.noise_batches,
        )
        for tname, ev in [
            ("induction", TinyGPTInductionEvaluator(masker_p, induction_splits.batch_b, mask_chunk_size=16)),
            ("prose", TinyGPTProseEvaluator(masker_p, prose_corpus.eval_splits.batch_b, mask_chunk_size=8)),
        ]:
            intact = ev.evaluate(ev.all_on_mask())
            floor = ev.evaluate(ev.all_off_mask())
            cal = CalibrationStats(
                intact_score=intact.score, floor_score=floor.score, noise_sd=noise_sds[tname]
            )
            all_solo, solo_summary = all_solo_scan_single_bar(ev, cal, intact, single_bar_drop=0.08)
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
        masker_p.remove_hooks()
        del masker_p
        torch.cuda.empty_cache()

    # 2. Python Code using disjoint Code calibration means
    masker_c = TinyGPTHeadMasker(model, ablation_mode="zero")
    masker_c.calibrate_means(code_cal_batches)
    masker_c.set_ablation_mode("mean")
    try:
        def _code_ev(b: ProseBatch):
            ev = TinyGPTProseEvaluator(masker_c, b, mask_chunk_size=8)
            ev.task_name = "code"
            return ev

        noise_sds["code"] = measure_noise_sd(_code_ev, code_noise_batches)
        ev_c = _code_ev(code_batch_b)
        intact = ev_c.evaluate(ev_c.all_on_mask())
        floor = ev_c.evaluate(ev_c.all_off_mask())
        cal = CalibrationStats(
            intact_score=intact.score, floor_score=floor.score, noise_sd=noise_sds["code"]
        )
        all_solo, solo_summary = all_solo_scan_single_bar(ev_c, cal, intact, single_bar_drop=0.08)
        ap = compute_all_pairs_top_k(
            ev_c,
            cal,
            intact,
            all_solo,
            top_k=20,
            max_group_size=6,
            min_pair_synergy_nats=0.08,
            min_pair_synergy_logits=0.15,
        )
        out["code"] = {
            "solo_single_bar": solo_summary,
            "top5_pairs_nats": ap.top_pairs("nats", n=5),
            "top5_pairs_logits": ap.top_pairs("logits", n=5),
            "clusters_nats": [c.to_dict() for c in ap.clusters_nats],
            "clusters_logits": [c.to_dict() for c in ap.clusters_logits],
        }
        del ev_c
    finally:
        masker_c.remove_hooks()
        del masker_c
        torch.cuda.empty_cache()

    return out, noise_sds


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir.parent / "part1c_critical_period_summary.json"

    # 1. Prepare / verify Python Code token stream strictly under /mnt/backup/models/census-hf/datasets
    code_meta = prepare_python_code_tokens(
        args.code_cache_dir,
        train_tokens=args.code_train_tokens,
        val_tokens=args.code_val_tokens,
        seq_len=args.seq_len,
    )
    if args.prepare_data_only:
        print(f"[Done] Python code token cache ready at {args.code_cache_dir}", flush=True)
        return

    device = resolve_4090_device(allow_cpu=False)
    print(f"[Part 1C] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})", flush=True)

    prose_tokens = np.memmap(args.fineweb_data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    prose_val_probe = torch.load(args.fineweb_data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    code_tokens = np.memmap(args.code_cache_dir / "code_train_tokens.bin", dtype=np.uint16, mode="r")
    code_val_tokens = np.memmap(args.code_cache_dir / "code_val_tokens.bin", dtype=np.uint16, mode="r")
    code_val_probe = torch.load(args.code_cache_dir / "code_val_probe.pt", map_location="cpu", weights_only=True)

    cfg = TinyGPTConfig(
        vocab_size=50257,
        seq_len=args.seq_len,
        n_layer=8,
        n_head=8,
        d_model=512,
        mlp_ratio=3,
        use_rope=True,
        attn_bias=False,
        mlp_bias=False,
        dropout=0.0,
        tie_weights=True,
        init_std=0.02,
    )

    # Exact identical random init shared across ALL 3 arms!
    torch.manual_seed(args.init_seed)
    np.random.seed(args.init_seed)
    init_model = TinyGPT(cfg)
    init_sd = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    del init_model

    arm_names = ("mixed_control", "code_first", "code_excluded_first")
    arm_metas: dict[str, dict[str, Any]] = {}
    if not args.eval_only:
        for arm_name in arm_names:
            arm_metas[arm_name] = train_arm(
                arm_name,
                arm_dir=args.out_dir / arm_name,
                cfg=cfg,
                init_state_dict=init_sd,
                prose_tokens=prose_tokens,
                code_tokens=code_tokens,
                prose_val_x=prose_val_probe["input_ids"],
                prose_val_y=prose_val_probe["targets"],
                code_val_x=code_val_probe["input_ids"],
                code_val_y=code_val_probe["targets"],
                device=device,
                args=args,
            )
    else:
        for arm_name in arm_names:
            arm_metas[arm_name] = json.loads((args.out_dir / arm_name / "arm_meta.json").read_text(encoding="utf-8"))

    # ---- Evaluation on held-out Prose, Python Code, and Induction (Batch B) ----
    print("\n================ [Part 1C | Evaluation across 3 Arms] ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))
    eval_rng = np.random.default_rng(20261209)
    split_rng, _ = eval_rng.spawn(2)
    pr_rng, ind_rng = split_rng.spawn(2)
    prose_corpus = build_wikitext2_splits(
        tokenizer, pr_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    prose_cal_ids = prose_corpus.calibration_batch.input_ids
    prose_cal_batches = [prose_cal_ids[i : i + 32] for i in range(0, prose_cal_ids.shape[0], 32)]
    induction_splits = build_induction_splits(
        vocab_size=50257,
        bos_token_id=int(tokenizer.eos_token_id),
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )
    code_rng = np.random.default_rng(20261211)
    code_cal_batches, code_batch_b, code_noise_batches = build_code_eval_splits(
        code_val_tokens, code_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )

    def _load_arm(arm_name: str) -> TinyGPT:
        ck = torch.load(arm_metas[arm_name]["final_checkpoint"], map_location="cpu", weights_only=False)
        m = TinyGPT(TinyGPTConfig(**ck["config"])).to(device=device, dtype=torch.float32)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m

    arm_maps: dict[str, Any] = {}
    arm_noise_sds: dict[str, dict[str, float]] = {}

    for arm_name in arm_names:
        m = _load_arm(arm_name)
        maps, nsds = _map_arm_all_3_tasks(
            m,
            prose_cal_batches=prose_cal_batches,
            code_cal_batches=code_cal_batches,
            induction_splits=induction_splits,
            prose_corpus=prose_corpus,
            code_batch_b=code_batch_b,
            code_noise_batches=code_noise_batches,
        )
        arm_maps[arm_name] = maps
        arm_noise_sds[arm_name] = nsds
        for tname in ("prose", "code", "induction"):
            s = maps[tname]["solo_single_bar"]
            im = s["intact_metrics_b"]
            print(
                f"  [{arm_name:19s} | {tname:9s}] loss={im['ce_loss']:.4f} PPL={im['ppl']:6.2f} "
                f"acc={100*im['accuracy']:5.1f}% | ess={s['essential_labels']} "
                f"(mean_L={s['essential_mean_layer']}, top5_L={s['top5_mean_layer']})",
                flush=True,
            )
        del m
        torch.cuda.empty_cache()

    # Cross-arm pairwise slot overlaps (with permutation nulls) + cross-arm swappability!
    cross_arm_overlap: dict[str, Any] = {}
    cross_arm_swap: dict[str, Any] = {}
    arm_pairs = [
        ("mixed_control", "code_first"),
        ("mixed_control", "code_excluded_first"),
        ("code_first", "code_excluded_first"),
    ]
    for p_idx, (a_name, b_name) in enumerate(arm_pairs):
        pair_key = f"{a_name}__vs__{b_name}"
        cross_arm_overlap[pair_key] = {}
        for t_idx, tname in enumerate(("prose", "code", "induction")):
            ov = compute_slot_overlap_with_nulls(
                arm_maps[a_name][tname]["solo_single_bar"],
                arm_maps[b_name][tname]["solo_single_bar"],
                n_perms=10000,
                seed=91000 + p_idx * 10 + t_idx,
            )
            cross_arm_overlap[pair_key][tname] = ov
            print(
                f"  [Overlap {pair_key} | {tname:9s}] Jacc={ov['essential_jaccard']:.2f} "
                f"(p_lay={ov['perm_null_layer_preserving_jaccard_p']:.4f}) "
                f"top5={ov['top5_overlap']}/5 Sp={ov['solo_drop_spearman_r']:+.3f} "
                f"(p_sp={ov['perm_null_layer_preserving_spearman_p']:.4f})",
                flush=True,
            )

        # Cross-arm swappability (copy arm B heads/layers into arm A)
        m_a = _load_arm(a_name)
        m_b = _load_arm(b_name)
        swap_pair: dict[str, Any] = {}

        mk_p = TinyGPTHeadMasker(m_a, ablation_mode="zero")
        mk_p.calibrate_means(prose_cal_batches)
        mk_p.set_ablation_mode("mean")
        for tname, ev in [
            ("prose", TinyGPTProseEvaluator(mk_p, prose_corpus.eval_splits.batch_b, mask_chunk_size=8)),
            ("induction", TinyGPTInductionEvaluator(mk_p, induction_splits.batch_b, mask_chunk_size=16)),
        ]:
            cal = CalibrationStats(
                intact_score=ev.evaluate(ev.all_on_mask()).score,
                floor_score=ev.evaluate(ev.all_off_mask()).score,
                noise_sd=arm_noise_sds[a_name][tname],
            )
            swap_pair[tname] = evaluate_swap_suite_pair(
                m_a,
                m_b,
                task_name=tname,
                evaluator_parent=ev,
                cal_parent=cal,
                essential_units_parent=arm_maps[a_name][tname]["solo_single_bar"]["essential_units"],
                include_full_l0_battery=False,
            )
            del ev
        mk_p.remove_hooks()
        del mk_p

        mk_c = TinyGPTHeadMasker(m_a, ablation_mode="zero")
        mk_c.calibrate_means(code_cal_batches)
        mk_c.set_ablation_mode("mean")
        ev_c = TinyGPTProseEvaluator(mk_c, code_batch_b, mask_chunk_size=8)
        ev_c.task_name = "code"
        cal_c = CalibrationStats(
            intact_score=ev_c.evaluate(ev_c.all_on_mask()).score,
            floor_score=ev_c.evaluate(ev_c.all_off_mask()).score,
            noise_sd=arm_noise_sds[a_name]["code"],
        )
        swap_pair["code"] = evaluate_swap_suite_pair(
            m_a,
            m_b,
            task_name="code",
            evaluator_parent=ev_c,
            cal_parent=cal_c,
            essential_units_parent=arm_maps[a_name]["code"]["solo_single_bar"]["essential_units"],
            include_full_l0_battery=False,
        )
        mk_c.remove_hooks()
        del mk_c, ev_c, m_a, m_b
        torch.cuda.empty_cache()
        cross_arm_swap[pair_key] = swap_pair

    out_payload = {
        "experiment": "track1_part1c_first5pct_critical_period",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "init_seed": args.init_seed,
        "code_dataset_meta": code_meta,
        "arms": {
            arm_name: {
                "meta": arm_metas[arm_name],
                "noise_sd": arm_noise_sds[arm_name],
                "maps": arm_maps[arm_name],
            }
            for arm_name in arm_names
        },
        "cross_arm_overlap": cross_arm_overlap,
        "cross_arm_swappability": cross_arm_swap,
    }
    summary_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"\n[Done] Part 1C completed in {out_payload['elapsed_seconds']/60:.1f} min -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
