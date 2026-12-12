"""Evaluation metrics for Text-to-SQL, EN->ES Translation (chrF/BLEU), GSM8K, and PyTorch KLD."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Skill A: Text-to-SQL Metrics
# ---------------------------------------------------------------------------


def normalize_sql(s: str) -> str:
    s = s.strip()
    if "\n" in s:
        s = s.split("\n", 1)[0].strip()
    # Strip trailing markdown fences or stray semicolons
    s = re.sub(r"^```(?:sql)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"```$", "", s).strip()
    s = s.rstrip(";").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([(),=<>!]+)\s*", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    # Normalize double quotes to single quotes for SQL string literals
    s = s.replace('"', "'")
    return s


def sql_token_f1(pred: str, gold: str) -> float:
    pt = normalize_sql(pred).split()
    gt = normalize_sql(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    prec = common / len(pt)
    rec = common / len(gt)
    return 2.0 * prec * rec / (prec + rec)


# ---------------------------------------------------------------------------
# Skill B: EN->ES Translation Metrics (Corpus chrF-6 and Corpus BLEU-4)
# ---------------------------------------------------------------------------


def _char_ngrams(text: str, n: int) -> Counter:
    s = re.sub(r"\s+", " ", text.strip())
    if len(s) < n:
        return Counter()
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def compute_corpus_chrf(preds: list[str], refs: list[str], *, max_n: int = 6, beta: float = 2.0) -> float:
    """Standard WMT corpus chrF (character 1..6-gram F-beta with beta=2, returned on 0..100 scale)."""
    beta2 = beta * beta
    f_scores = []
    for n in range(1, max_n + 1):
        match = 0
        pred_tot = 0
        ref_tot = 0
        for p, r in zip(preds, refs):
            pc = _char_ngrams(p, n)
            rc = _char_ngrams(r, n)
            match += sum((pc & rc).values())
            pred_tot += sum(pc.values())
            ref_tot += sum(rc.values())
        if pred_tot == 0 or ref_tot == 0 or match == 0:
            f_scores.append(0.0)
        else:
            prec = match / pred_tot
            rec = match / ref_tot
            f_scores.append((1.0 + beta2) * prec * rec / (beta2 * prec + rec))
    return round(100.0 * float(np.mean(f_scores)), 2)


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text.strip().lower(), flags=re.UNICODE)


def compute_corpus_bleu4(preds: list[str], refs: list[str]) -> float:
    """Standard corpus BLEU-4 with add-1 smoothing on higher n-grams, returned on 0..100 scale."""
    matches = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    c_len = 0
    r_len = 0
    for p, r in zip(preds, refs):
        pt = _word_tokens(p)
        rt = _word_tokens(r)
        c_len += len(pt)
        r_len += len(rt)
        for n in range(1, 5):
            pc = Counter(tuple(pt[i : i + n]) for i in range(max(0, len(pt) - n + 1)))
            rc = Counter(tuple(rt[i : i + n]) for i in range(max(0, len(rt) - n + 1)))
            matches[n - 1] += sum((pc & rc).values())
            totals[n - 1] += sum(pc.values())
    if c_len == 0:
        return 0.0
    bp = 1.0 if c_len > r_len else math.exp(1.0 - r_len / max(1, c_len))
    log_p = 0.0
    for i in range(4):
        num = matches[i] + (0.0 if i == 0 else 1.0)
        den = totals[i] + (0.0 if i == 0 else 1.0)
        if num <= 0 or den <= 0:
            return 0.0
        log_p += 0.25 * math.log(num / den)
    return round(100.0 * bp * math.exp(log_p), 2)


# ---------------------------------------------------------------------------
# GSM8K Answer Extractor
# ---------------------------------------------------------------------------


def extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        val = m.group(1).replace(",", "").strip()
        try:
            f = float(val)
            return str(int(f)) if f.is_integer() else f"{f:g}"
        except ValueError:
            return val
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if nums:
        val = nums[-1].replace(",", "").strip()
        try:
            f = float(val)
            return str(int(f)) if f.is_integer() else f"{f:g}"
        except ValueError:
            return val
    return None


# ---------------------------------------------------------------------------
# Fast Batched PyTorch Evaluators (Completion NLL/PPL, Greedy Gen, English KLD)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_completion_nll(
    model: torch.nn.Module,
    tok: Any,
    examples: list[dict[str, str]],
    *,
    batch_size: int = 8,
    max_len: int = 384,
) -> dict[str, Any]:
    """Compute exact token-weighted completion NLL & PPL strictly on target answer tokens."""
    device = next(model.parameters()).device
    model.eval()
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # Encode all examples once
    encoded = []
    for ex in examples:
        p_ids = tok.encode(ex["prompt"], add_special_tokens=False)
        a_ids = tok.encode(ex["target"] + tok.eos_token, add_special_tokens=False)
        ids = (p_ids + a_ids)[:max_len]
        ans_start = min(len(p_ids), len(ids))
        encoded.append((ids, ans_start))

    total_nll = 0.0
    total_toks = 0
    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i : i + batch_size]
        bmax = max(len(c[0]) for c in chunk)
        inp = torch.full((len(chunk), bmax), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), bmax), dtype=torch.long)
        labels = torch.full((len(chunk), bmax), -100, dtype=torch.long)
        for j, (ids, a_st) in enumerate(chunk):
            L = len(ids)
            inp[j, :L] = torch.tensor(ids, dtype=torch.long)
            attn[j, :L] = 1
            if a_st < L:
                labels[j, a_st:L] = inp[j, a_st:L]
        inp = inp.to(device)
        attn = attn.to(device)
        labels = labels.to(device)
        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits[:, :-1].float()
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        if valid.any():
            loss_sum = F.cross_entropy(logits[valid], shift_labels[valid], reduction="sum")
            total_nll += float(loss_sum.item())
            total_toks += int(valid.sum().item())

    mean_nll = total_nll / max(1, total_toks)
    return {
        "n_examples": len(examples),
        "answer_tokens": total_toks,
        "completion_nll": round(mean_nll, 5),
        "completion_ppl": round(float(math.exp(mean_nll)), 4),
    }


@torch.no_grad()
def eval_batched_greedy_generation(
    model: torch.nn.Module,
    tok: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 96,
    batch_size: int = 16,
) -> list[str]:
    """Deterministic greedy generation with left-padding for fast evaluation."""
    device = next(model.parameters()).device
    model.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    outputs: list[str] = []
    try:
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            enc = tok(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            inp = enc.input_ids.to(device)
            attn = enc.attention_mask.to(device)
            plen = inp.shape[1]
            gen = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for j in range(len(batch_prompts)):
                txt = tok.decode(gen[j, plen:], skip_special_tokens=True)
                outputs.append(txt.strip())
    finally:
        tok.padding_side = orig_side
    return outputs


def eval_sql_generation(
    model: torch.nn.Module,
    tok: Any,
    examples: list[dict[str, str]],
    *,
    max_new_tokens: int = 96,
    batch_size: int = 16,
) -> dict[str, Any]:
    prompts = [ex["prompt"] for ex in examples]
    preds = eval_batched_greedy_generation(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    raw_em = 0
    norm_em = 0
    f1s = []
    samples = []
    for idx, (pred, ex) in enumerate(zip(preds, examples)):
        pred_line = pred.split("\n", 1)[0].strip()
        gold = ex["target"].strip()
        if pred_line == gold:
            raw_em += 1
        if normalize_sql(pred_line) == normalize_sql(gold):
            norm_em += 1
        f1s.append(sql_token_f1(pred_line, gold))
        if idx < 5:
            samples.append({"gold": gold, "pred": pred_line})
    n = max(1, len(examples))
    return {
        "n_examples": len(examples),
        "raw_exact_pct": round(100.0 * raw_em / n, 2),
        "norm_exact_pct": round(100.0 * norm_em / n, 2),
        "token_f1_pct": round(100.0 * float(np.mean(f1s)), 2),
        "samples": samples,
    }


def eval_spanish_generation(
    model: torch.nn.Module,
    tok: Any,
    examples: list[dict[str, str]],
    *,
    max_new_tokens: int = 128,
    batch_size: int = 16,
) -> dict[str, Any]:
    prompts = [ex["prompt"] for ex in examples]
    preds_raw = eval_batched_greedy_generation(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    preds = [p.split("\n", 1)[0].strip() for p in preds_raw]
    refs = [ex["target"].strip() for ex in examples]
    chrf = compute_corpus_chrf(preds, refs)
    bleu = compute_corpus_bleu4(preds, refs)
    samples = [{"en": ex["en"], "ref": r, "pred": p} for ex, r, p in list(zip(examples, refs, preds))[:5]]
    return {
        "n_examples": len(examples),
        "chrf": chrf,
        "bleu4": bleu,
        "samples": samples,
    }


def eval_gsm8k_generation(
    model: torch.nn.Module,
    tok: Any,
    examples: list[dict[str, str]],
    *,
    max_new_tokens: int = 256,
    batch_size: int = 16,
) -> dict[str, Any]:
    prompts = []
    golds = []
    for ex in examples:
        msgs = [
            {
                "role": "user",
                "content": (
                    "Solve this math problem step by step and end your final line with '#### <number>'.\n\n"
                    f"Question: {ex['question']}"
                ),
            }
        ]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        golds.append(extract_gsm8k_num(ex["answer"]))
    preds_txt = eval_batched_greedy_generation(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    correct = 0
    for ptxt, g in zip(preds_txt, golds):
        p = extract_gsm8k_num(ptxt)
        if p is not None and g is not None and p == g:
            correct += 1
    n = max(1, len(examples))
    return {
        "correct": correct,
        "total": len(examples),
        "acc_pct": round(100.0 * correct / n, 2),
    }


@torch.no_grad()
def cache_base_logprobs_cpu(
    model: torch.nn.Module,
    token_seqs: torch.Tensor,
    *,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Cache base model top-64 log-probs + full NLL on a small eval probe for fast PyTorch KLD."""
    device = next(model.parameters()).device
    model.eval()
    top_idx_list = []
    top_lp_list = []
    tail_p_list = []
    nll_sum = 0.0
    n_tok = 0
    for i in range(0, token_seqs.shape[0], batch_size):
        b = token_seqs[i : i + batch_size].to(device)
        logits = model(input_ids=b, use_cache=False).logits[:, :-1].float()
        lp = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(lp.reshape(-1, lp.size(-1)), b[:, 1:].reshape(-1), reduction="sum")
        nll_sum += float(nll.item())
        n_tok += int(b[:, 1:].numel())
        vals, idxs = torch.topk(lp, k=64, dim=-1)
        p_top = torch.exp(vals)
        tail_p = (1.0 - p_top.sum(dim=-1)).clamp_min(1e-7)
        top_idx_list.append(idxs.to(torch.int32).cpu())
        top_lp_list.append(vals.to(torch.float16).cpu())
        tail_p_list.append(tail_p.to(torch.float16).cpu())
    return {
        "top_idx": torch.cat(top_idx_list, dim=0),
        "top_lp": torch.cat(top_lp_list, dim=0),
        "tail_p": torch.cat(tail_p_list, dim=0),
        "base_nll": round(nll_sum / max(1, n_tok), 5),
        "base_ppl": round(float(math.exp(nll_sum / max(1, n_tok))), 4),
    }


@torch.no_grad()
def eval_pytorch_ppl_and_kld(
    model: torch.nn.Module,
    token_seqs: torch.Tensor,
    base_cache: dict[str, Any],
    *,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Compute exact token PPL + coarse top-64+tail KL(base || model) + Top-1 agreement in PyTorch."""
    device = next(model.parameters()).device
    model.eval()
    top_idx = base_cache["top_idx"]
    top_lp = base_cache["top_lp"]
    tail_p = base_cache["tail_p"]

    kls = []
    top1_hits = 0
    nll_sum = 0.0
    n_tok = 0

    for i in range(0, token_seqs.shape[0], batch_size):
        b = token_seqs[i : i + batch_size].to(device)
        logits = model(input_ids=b, use_cache=False).logits[:, :-1].float()
        lp = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(lp.reshape(-1, lp.size(-1)), b[:, 1:].reshape(-1), reduction="sum")
        nll_sum += float(nll.item())
        n_tok += int(b[:, 1:].numel())

        b_idx = top_idx[i : i + batch_size].long().to(device)
        b_lp = top_lp[i : i + batch_size].float().to(device)
        b_p = torch.exp(b_lp)
        b_tail = tail_p[i : i + batch_size].float().to(device)

        q_lp = lp.gather(-1, b_idx)
        q_p_top = torch.exp(q_lp)
        q_tail = (1.0 - q_p_top.sum(dim=-1)).clamp_min(1e-7)

        kl_tok = (b_p * (b_lp - q_lp)).sum(dim=-1) + b_tail * (torch.log(b_tail) - torch.log(q_tail))
        kls.append(kl_tok.clamp_min(0.0).reshape(-1).cpu().numpy())

        pred_top1 = lp.argmax(dim=-1)
        base_top1 = b_idx[..., 0]
        top1_hits += int((pred_top1 == base_top1).sum().item())

    kl_all = np.concatenate(kls)
    mean_nll = nll_sum / max(1, n_tok)
    return {
        "tokens": n_tok,
        "ppl": round(float(math.exp(mean_nll)), 4),
        "mean_kld": round(float(np.mean(kl_all)), 6),
        "p99_kld": round(float(np.quantile(kl_all, 0.99)), 5),
        "top1_pct": round(100.0 * top1_hits / max(1, n_tok), 3),
    }
