"""Disjoint Batch A / Batch B / Noise-batch task builders for OLMoE Phase 3.

Tasks:
  1. ``python_code``: Python code solutions from ``iamtarun/python_code_instructions_18k_alpaca``.
  2. ``math``: Multi-step math problems & worked solutions from ``openai/gsm8k`` (``main``).
  3. ``prose``: Held-out encyclopedic prose from ``Salesforce/wikitext`` (``wikitext-2-raw-v1``).

Every task strictly enforces zero token-sequence overlap across Batch A, Batch B, and all 10
Step 0 noise batches via ``assert_zero_sequence_overlap``.
"""

from __future__ import annotations

import numpy as np
import torch
from datasets import load_dataset

from head_census.hygiene import enforce_hf_home
from head_census.tasks.prose import ProseBatch
from head_census.tasks.splits import TaskBatchSplit, assert_zero_sequence_overlap


def _build_unique_chunks(
    texts: list[str],
    tokenizer,
    *,
    seq_len: int,
    max_chunks: int,
) -> list[np.ndarray]:
    """Tokenize documents into non-overlapping fixed-length unique token chunks."""
    chunks: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    sep = "\n\n"
    buf: list[int] = []
    eos_id = tokenizer.eos_token_id

    for text in texts:
        cleaned = text.strip()
        if not cleaned:
            continue
        ids = tokenizer.encode(cleaned + sep, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(int(eos_id))
        while len(buf) >= seq_len:
            chunk = buf[:seq_len]
            del buf[:seq_len]
            tup = tuple(int(x) for x in chunk)
            if tup in seen:
                continue
            seen.add(tup)
            chunks.append(np.asarray(chunk, dtype=np.int64))
            if len(chunks) >= max_chunks:
                return chunks
    return chunks


def _partition_chunks(
    task_name: str,
    pool: list[np.ndarray],
    rng: np.random.Generator,
    *,
    batch_size: int,
    num_noise_batches: int,
) -> TaskBatchSplit[ProseBatch]:
    total_batches = 2 + num_noise_batches
    needed = total_batches * batch_size
    if len(pool) < needed:
        raise RuntimeError(
            f"Task {task_name!r} yielded only {len(pool)} unique chunks, needed {needed}."
        )
    chosen = rng.choice(len(pool), size=needed, replace=False)

    def make_batch(b_idx: int) -> ProseBatch:
        idxs = chosen[b_idx * batch_size : (b_idx + 1) * batch_size]
        arr = np.stack([pool[int(i)] for i in idxs], axis=0)
        return ProseBatch(input_ids=torch.as_tensor(arr, dtype=torch.long))

    batch_a = make_batch(0)
    batch_b = make_batch(1)
    noise = tuple(make_batch(2 + i) for i in range(num_noise_batches))

    named = {
        "batch_a": batch_a.input_ids,
        "batch_b": batch_b.input_ids,
        **{f"noise_{i}": nb.input_ids for i, nb in enumerate(noise)},
    }
    assert_zero_sequence_overlap(named)
    return TaskBatchSplit(
        task_name=task_name,
        batch_a=batch_a,
        batch_b=batch_b,
        noise_batches=noise,
    )


def build_olmoe_python_code_splits(
    tokenizer,
    rng: np.random.Generator,
    *,
    seq_len: int = 128,
    batch_size: int = 16,
    num_noise_batches: int = 10,
) -> TaskBatchSplit[ProseBatch]:
    """Disjoint Python code splits from ``iamtarun/python_code_instructions_18k_alpaca``."""
    cache_root = enforce_hf_home()
    ds = load_dataset(
        "iamtarun/python_code_instructions_18k_alpaca",
        split="train",
        cache_dir=str(cache_root / "datasets"),
    )
    texts: list[str] = []
    for row in ds:
        code = str(row.get("output") or "").strip()
        instr = str(row.get("instruction") or "").strip()
        if len(code) >= 80 and ("def " in code or "class " in code or "import " in code):
            texts.append(f"# {instr}\n{code}")

    needed = (2 + num_noise_batches) * batch_size
    pool = _build_unique_chunks(texts, tokenizer, seq_len=seq_len, max_chunks=needed * 4)
    return _partition_chunks(
        "python_code",
        pool,
        rng,
        batch_size=batch_size,
        num_noise_batches=num_noise_batches,
    )


def build_olmoe_math_splits(
    tokenizer,
    rng: np.random.Generator,
    *,
    seq_len: int = 128,
    batch_size: int = 16,
    num_noise_batches: int = 10,
) -> TaskBatchSplit[ProseBatch]:
    """Strictly disjoint multi-step Math splits from ``openai/gsm8k`` (``main``)."""
    cache_root = enforce_hf_home()
    ds_test = load_dataset(
        "openai/gsm8k", "main", split="test", cache_dir=str(cache_root / "datasets")
    )
    ds_train = load_dataset(
        "openai/gsm8k", "main", split="train", cache_dir=str(cache_root / "datasets")
    )
    texts: list[str] = []
    for ds in (ds_test, ds_train):
        for row in ds:
            q = str(row.get("question") or "").strip()
            a = str(row.get("answer") or "").strip()
            if q and a:
                texts.append(f"Question: {q}\nSolution:\n{a}")

    needed = (2 + num_noise_batches) * batch_size
    pool = _build_unique_chunks(texts, tokenizer, seq_len=seq_len, max_chunks=needed * 4)
    return _partition_chunks(
        "math",
        pool,
        rng,
        batch_size=batch_size,
        num_noise_batches=num_noise_batches,
    )


def build_olmoe_prose_splits(
    tokenizer,
    rng: np.random.Generator,
    *,
    seq_len: int = 128,
    batch_size: int = 16,
    num_noise_batches: int = 10,
) -> TaskBatchSplit[ProseBatch]:
    """Strictly disjoint General Prose splits from held-out WikiText-2 test + validation."""
    cache_root = enforce_hf_home()
    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        cache_dir=str(cache_root / "datasets"),
    )
    texts = [
        str(t).strip()
        for t in (list(ds["test"]["text"]) + list(ds["validation"]["text"]))
        if t and len(str(t).strip()) > 40
    ]
    needed = (2 + num_noise_batches) * batch_size
    pool = _build_unique_chunks(texts, tokenizer, seq_len=seq_len, max_chunks=needed * 4)
    return _partition_chunks(
        "prose",
        pool,
        rng,
        batch_size=batch_size,
        num_noise_batches=num_noise_batches,
    )
