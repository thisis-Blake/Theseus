"""Build deterministic, zero-overlap train/val/test datasets for the OLMoE Cartridge Kill Test.

Datasets:
  - Skill A (Text-to-SQL): `b-mc2/sql-create-context` (deduplicated, deterministic seed 42)
  - Skill B (EN->ES Translation): `Helsinki-NLP/opus-100` (`en-es`, clean filtered, disjoint splits)
  - English Reference: `wikitext2_test.txt` (16,320 scored tokens), `openai/gsm8k` (100-q greedy),
    and strictly disjoint FineWeb-Edu English replay from `move1_olmoe/router_recal_corpus.pt`.
  - Mixed Disjoint Imatrix Calibration Corpus: English + SQL train + Spanish train (zero test overlap).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(".")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from scripts.olmoe_cartridge_killtest.common import (
    BASE_IMATRIX_TXT,
    MOVE1_DIR,
    OLMOE_SNAPSHOT,
    RUN_DIR,
    WIKITEXT2_EVAL_TXT,
    init_hf_env,
    log,
)


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _pack_sft_sequences(
    examples: list[dict[str, str]],
    tok: Any,
    *,
    seq_len: int = 512,
    max_seqs: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Pack prompt+target examples separated by EOS into fixed seq_len sequences with answer-only labels."""
    eos_id = int(tok.eos_token_id)
    cur_ids: list[int] = []
    cur_lbl: list[int] = []
    all_ids: list[list[int]] = []
    all_lbl: list[list[int]] = []
    used_examples = 0
    total_answer_tokens = 0

    for ex in examples:
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)
        a_ids = tok.encode(ex["target"], add_special_tokens=False) + [eos_id]
        ex_ids = p_ids + a_ids
        ex_lbl = [-100] * len(p_ids) + a_ids
        if len(ex_ids) > seq_len - 4:
            continue

        if len(cur_ids) + len(ex_ids) > seq_len:
            # Pad remainder to seq_len with EOS (masked to -100) and flush
            pad_n = seq_len - len(cur_ids)
            if sum(1 for x in cur_lbl if x != -100) >= 8:
                all_ids.append(cur_ids + [eos_id] * pad_n)
                all_lbl.append(cur_lbl + [-100] * pad_n)
                if len(all_ids) >= max_seqs:
                    break
            cur_ids = list(ex_ids)
            cur_lbl = list(ex_lbl)
        else:
            cur_ids.extend(ex_ids)
            cur_lbl.extend(ex_lbl)
        used_examples += 1
        total_answer_tokens += len(a_ids)

    input_ids = torch.tensor(all_ids, dtype=torch.long)
    labels = torch.tensor(all_lbl, dtype=torch.long)
    stats = {
        "n_seqs": int(input_ids.shape[0]),
        "seq_len": seq_len,
        "total_tokens": int(input_ids.numel()),
        "supervised_answer_tokens": int((labels != -100).sum().item()),
        "used_examples": used_examples,
    }
    return input_ids, labels, stats


def _build_sql_splits(tok: Any, data_dir: Path) -> dict[str, Any]:
    log("Building Skill A (Text-to-SQL: b-mc2/sql-create-context) splits...")
    ds = load_dataset("b-mc2/sql-create-context", split="train")
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for ex in ds:
        ctx = ex["context"].strip()
        q = ex["question"].strip()
        ans = ex["answer"].strip()
        if not ctx or not q or not ans:
            continue
        k = _norm_key(ctx + " || " + q)
        if k in seen:
            continue
        seen.add(k)
        prompt = f"### Schema:\n{ctx}\n### Question:\n{q}\n### SQL:\n"
        rows.append({"context": ctx, "question": q, "prompt": prompt, "target": ans})

    rng = random.Random(42)
    rng.shuffle(rows)

    # Disjoint test (1,500), val (500), imatrix-only (400), train (remainder)
    test_ex = rows[:1500]
    val_ex = rows[1500:2000]
    imat_ex = rows[2000:2400]
    cal_ex = rows[2400:3400]  # strictly disjoint router calibration split!
    train_ex = rows[3400:]

    # Verify zero normalized key overlap
    k_train = {_norm_key(r["prompt"]) for r in train_ex}
    k_val = {_norm_key(r["prompt"]) for r in val_ex}
    k_test = {_norm_key(r["prompt"]) for r in test_ex}
    k_cal = {_norm_key(r["prompt"]) for r in cal_ex}
    assert len(k_train & k_test) == 0 and len(k_val & k_test) == 0 and len(k_cal & k_test) == 0

    train_ids, train_lbl, train_stats = _pack_sft_sequences(train_ex, tok, seq_len=512, max_seqs=4096)
    cal_ids, cal_lbl, cal_stats = _pack_sft_sequences(cal_ex, tok, seq_len=512, max_seqs=128)

    # Write held-out llama-perplexity eval text file (>45K tokens for 64 chunks x 512 ctx)
    eval_txt_path = data_dir / "eval_sql_test.txt"
    eval_blocks = [ex["prompt"] + ex["target"] + "\n" for ex in test_ex]
    eval_txt_path.write_text("\n".join(eval_blocks), encoding="utf-8")
    eval_toks = len(tok.encode(eval_txt_path.read_text(encoding="utf-8"), add_special_tokens=False))
    assert eval_toks >= 35000, f"SQL eval file too short ({eval_toks} tokens < 35000)"

    torch.save(
        {
            "train_ids": train_ids,
            "train_labels": train_lbl,
            "cal_ids": cal_ids,
            "cal_labels": cal_lbl,
            "val_examples": val_ex,
            "test_examples": test_ex,
            "imat_examples": imat_ex,
        },
        data_dir / "sql_splits.pt",
    )
    meta = {
        "dataset": "b-mc2/sql-create-context",
        "dedup_total": len(rows),
        "train_examples_pool": len(train_ex),
        "train_packed": train_stats,
        "cal_packed": cal_stats,
        "val_examples": len(val_ex),
        "test_examples": len(test_ex),
        "eval_txt_tokens": eval_toks,
        "zero_overlap_verified": True,
    }
    log(f"SQL splits ready: {json.dumps(meta)}")
    return meta


def _is_clean_opus_pair(en: str, es: str) -> bool:
    if not (50 <= len(en) <= 220 and 50 <= len(es) <= 260):
        return False
    if "\n" in en or "\n" in es or "\r" in en or "\r" in es:
        return False
    bad_chars = ("♪", "♫", "#", "http://", "https://", "www.", "@")
    if any(b in en or b in es for b in bad_chars):
        return False
    # Reject identical copy pairs or extreme length mismatch
    if _norm_key(en) == _norm_key(es):
        return False
    ratio = len(es) / max(1, len(en))
    if not (0.65 <= ratio <= 1.65):
        return False
    return True


def _build_spanish_splits(tok: Any, data_dir: Path) -> dict[str, Any]:
    log("Building Skill B (EN->ES Translation: Helsinki-NLP/opus-100 en-es) splits...")
    ds_test = load_dataset("Helsinki-NLP/opus-100", "en-es", split="test")
    ds_val = load_dataset("Helsinki-NLP/opus-100", "en-es", split="validation")
    ds_train = load_dataset("Helsinki-NLP/opus-100", "en-es", split="train")

    def _filter_split(ds_split, limit: int, forbidden: set[str]) -> tuple[list[dict[str, str]], set[str]]:
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        for ex in ds_split:
            en = ex["translation"]["en"].strip()
            es = ex["translation"]["es"].strip()
            if not _is_clean_opus_pair(en, es):
                continue
            k = _norm_key(en)
            if k in forbidden or k in seen:
                continue
            seen.add(k)
            prompt = f"Translate English to Spanish.\nEnglish: {en}\nSpanish: "
            out.append({"en": en, "es": es, "prompt": prompt, "target": es})
            if len(out) >= limit:
                break
        return out, seen

    # Official test + validation splits first (strictly held out)
    test_ex, test_keys = _filter_split(ds_test, limit=1200, forbidden=set())
    # If test split has < 800 clean filtered examples, top up from validation split (disjoint from train!)
    val_all, val_keys = _filter_split(ds_val, limit=1200, forbidden=test_keys)
    if len(test_ex) < 800:
        need = 800 - len(test_ex)
        test_ex = test_ex + val_all[:need]
        val_ex = val_all[need : need + 500]
    else:
        test_ex = test_ex[:800]
        val_ex = val_all[:500]
    held_keys = {_norm_key(x["en"]) for x in test_ex + val_ex}

    # Deterministically sample clean pairs from the 1M train split
    ds_train_shuf = ds_train.shuffle(seed=42)
    train_pool, _ = _filter_split(ds_train_shuf, limit=42000, forbidden=held_keys)
    imat_ex = train_pool[:400]
    cal_ex = train_pool[400:1400]
    train_ex = train_pool[1400:]

    k_train = {_norm_key(r["en"]) for r in train_ex}
    k_test = {_norm_key(r["en"]) for r in test_ex}
    k_cal = {_norm_key(r["en"]) for r in cal_ex}
    assert len(k_train & k_test) == 0 and len(k_cal & k_test) == 0

    train_ids, train_lbl, train_stats = _pack_sft_sequences(train_ex, tok, seq_len=512, max_seqs=4096)
    cal_ids, cal_lbl, cal_stats = _pack_sft_sequences(cal_ex, tok, seq_len=512, max_seqs=128)

    eval_txt_path = data_dir / "eval_es_test.txt"
    eval_blocks = [ex["prompt"] + ex["target"] + "\n" for ex in test_ex]
    eval_txt_path.write_text("\n".join(eval_blocks), encoding="utf-8")
    eval_toks = len(tok.encode(eval_txt_path.read_text(encoding="utf-8"), add_special_tokens=False))
    assert eval_toks >= 35000, f"Spanish eval file too short ({eval_toks} tokens < 35000)"

    torch.save(
        {
            "train_ids": train_ids,
            "train_labels": train_lbl,
            "cal_ids": cal_ids,
            "cal_labels": cal_lbl,
            "val_examples": val_ex,
            "test_examples": test_ex,
            "imat_examples": imat_ex,
        },
        data_dir / "es_splits.pt",
    )
    meta = {
        "dataset": "Helsinki-NLP/opus-100:en-es",
        "train_examples_pool": len(train_ex),
        "train_packed": train_stats,
        "cal_packed": cal_stats,
        "val_examples": len(val_ex),
        "test_examples": len(test_ex),
        "eval_txt_tokens": eval_toks,
        "zero_overlap_verified": True,
    }
    log(f"Spanish splits ready: {json.dumps(meta)}")
    return meta


def _build_english_and_aux_files(tok: Any, data_dir: Path) -> dict[str, Any]:
    log("Building English reference, disjoint replay, GSM8K-100, mixed imatrix, and 512-tok bench prompt...")
    # 1. Disjoint English replay from move1_olmoe's zero-overlap audited router_recal_corpus.pt
    # Even rows (0, 2, 4, ...) are 100% pure FineWeb-Edu English sequences (512 tokens each)!
    m1_cal = torch.load(MOVE1_DIR / "router_recal_corpus.pt", map_location="cpu", weights_only=True)
    en_replay_ids = m1_cal["train_ids"][0::2][:512].clone().long()  # (512, 512) = 262,144 tokens
    en_replay_lbl = en_replay_ids.clone()

    # 2. WikiText-2 PyTorch fast-probe sequences (32 x 512 = 16,384 tokens)
    wt_text = WIKITEXT2_EVAL_TXT.read_text(encoding="utf-8")
    wt_toks = tok.encode(wt_text, add_special_tokens=False)
    n_wt_seqs = min(32, len(wt_toks) // 512)
    wiki_probe_ids = torch.tensor(wt_toks[: n_wt_seqs * 512], dtype=torch.long).view(n_wt_seqs, 512)

    # 3. GSM8K 100-question deterministic slice
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm100 = [{"question": ds_gsm[i]["question"], "answer": ds_gsm[i]["answer"]} for i in range(100)]

    torch.save(
        {
            "en_replay_ids": en_replay_ids,
            "en_replay_labels": en_replay_lbl,
            "wiki_probe_ids": wiki_probe_ids,
            "gsm8k_100": gsm100,
        },
        data_dir / "english_splits.pt",
    )

    # 4. Mixed disjoint imatrix calibration corpus (English FineWeb + SQL imat + Spanish imat)
    sql_sp = torch.load(data_dir / "sql_splits.pt", map_location="cpu", weights_only=False)
    es_sp = torch.load(data_dir / "es_splits.pt", map_location="cpu", weights_only=False)
    base_imat_lines = BASE_IMATRIX_TXT.read_text(encoding="utf-8").splitlines()
    en_imat = "\n".join(base_imat_lines[: len(base_imat_lines) // 2])
    sql_imat = "\n\n".join(ex["prompt"] + ex["target"] for ex in sql_sp["imat_examples"][:150])
    es_imat = "\n\n".join(ex["prompt"] + ex["target"] for ex in es_sp["imat_examples"][:150])
    mixed_imat_txt = data_dir / "imatrix_calib_mixed.txt"
    mixed_imat_txt.write_text(en_imat + "\n\n" + sql_imat + "\n\n" + es_imat + "\n", encoding="utf-8")
    imat_toks = len(tok.encode(mixed_imat_txt.read_text(encoding="utf-8"), add_special_tokens=False))

    # 5. Exact 512-token prompt file for llama-completion --perf pp512 + tg128 benchmarking
    # Decode exact 512 tokens from disjoint English replay sequence 0 (verify round-trip token count)
    prompt_ids = en_replay_ids[0].tolist()
    prompt_txt = tok.decode(prompt_ids, skip_special_tokens=True)
    # Trim/pad by words until exact length is 512 tokens under OLMoE tokenizer
    rt_ids = tok.encode(prompt_txt, add_special_tokens=False)
    if len(rt_ids) > 512:
        prompt_txt = tok.decode(rt_ids[:512], skip_special_tokens=True)
    elif len(rt_ids) < 512:
        extra = tok.decode(en_replay_ids[1].tolist()[: (512 - len(rt_ids) + 16)], skip_special_tokens=True)
        rt_ids = tok.encode(prompt_txt + " " + extra, add_special_tokens=False)[:512]
        prompt_txt = tok.decode(rt_ids, skip_special_tokens=True)
    bench_prompt_path = data_dir / "bench_prompt_512.txt"
    bench_prompt_path.write_text(prompt_txt, encoding="utf-8")
    bench_tok_len = len(tok.encode(bench_prompt_path.read_text(encoding="utf-8"), add_special_tokens=False))

    meta = {
        "en_replay_seqs": int(en_replay_ids.shape[0]),
        "wiki_probe_seqs": int(wiki_probe_ids.shape[0]),
        "gsm8k_questions": len(gsm100),
        "mixed_imatrix_tokens": imat_toks,
        "bench_prompt_tokens": bench_tok_len,
    }
    log(f"English & aux files ready: {json.dumps(meta)}")
    return meta


def main() -> None:
    init_hf_env()
    data_dir = RUN_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(OLMOE_SNAPSHOT))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    sql_meta = _build_sql_splits(tok, data_dir)
    es_meta = _build_spanish_splits(tok, data_dir)
    en_meta = _build_english_and_aux_files(tok, data_dir)

    summary = {"sql": sql_meta, "spanish": es_meta, "english_aux": en_meta}
    (data_dir / "datasets_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"All datasets saved under {data_dir}")


if __name__ == "__main__":
    main()
