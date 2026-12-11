"""Induction task: repeated random token sequences ``[BOS + A + A]``."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from head_census.core.interfaces import MaskEvaluator, MaskScore
from head_census.models.gpt2 import GPT2HeadMasker
from head_census.tasks.splits import TaskBatchSplit, assert_zero_sequence_overlap


@dataclass(frozen=True)
class InductionBatch:
    """Token batch ``(B, 1 + 2 * half_len)`` containing ``[BOS, A_0..A_{L-1}, A_0..A_{L-1}]``."""

    input_ids: torch.Tensor
    half_len: int

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])


def _candidate_token_pool(vocab_size: int, bos_token_id: int) -> np.ndarray:
    """Clean interior token pool avoiding special boundary IDs when ``vocab_size`` is large."""
    if vocab_size >= 20000:
        lo, hi = 1000, 16000
    elif vocab_size > 64:
        lo, hi = 10, vocab_size - 1
    else:
        lo, hi = 0, vocab_size
    pool = np.arange(lo, hi, dtype=np.int64)
    pool = pool[pool != int(bos_token_id)]
    if pool.size < 4:
        raise ValueError(f"Token pool too small ({pool.size}) for vocab_size={vocab_size}")
    return pool


def generate_induction_batch(
    pool: np.ndarray,
    bos_token_id: int,
    *,
    batch_size: int,
    half_len: int,
    rng: np.random.Generator,
    forbidden: set[tuple[int, ...]],
) -> InductionBatch:
    """Generate ``batch_size`` unique ``[BOS + A + A]`` sequences disjoint from ``forbidden``."""
    replace = pool.size < half_len
    rows: list[np.ndarray] = []
    attempts = 0
    max_attempts = batch_size * 50
    while len(rows) < batch_size:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                "Could not sample enough unique induction sequences from token pool."
            )
        half = rng.choice(pool, size=half_len, replace=replace)
        seq = np.empty(1 + 2 * half_len, dtype=np.int64)
        seq[0] = int(bos_token_id)
        seq[1 : 1 + half_len] = half
        seq[1 + half_len :] = half
        tup = tuple(int(x) for x in seq)
        if tup in forbidden:
            continue
        forbidden.add(tup)
        rows.append(seq)
    tensor = torch.as_tensor(np.stack(rows, axis=0), dtype=torch.long)
    return InductionBatch(input_ids=tensor, half_len=int(half_len))


def build_induction_splits(
    vocab_size: int,
    bos_token_id: int,
    rng: np.random.Generator,
    *,
    batch_size: int = 64,
    half_len: int = 25,
    num_noise_batches: int = 10,
) -> TaskBatchSplit[InductionBatch]:
    """Build strictly disjoint Batch A, Batch B, and ``num_noise_batches`` Induction batches."""
    pool = _candidate_token_pool(vocab_size, bos_token_id)
    forbidden: set[tuple[int, ...]] = set()
    batch_a = generate_induction_batch(
        pool, bos_token_id, batch_size=batch_size, half_len=half_len, rng=rng, forbidden=forbidden
    )
    batch_b = generate_induction_batch(
        pool, bos_token_id, batch_size=batch_size, half_len=half_len, rng=rng, forbidden=forbidden
    )
    noise = tuple(
        generate_induction_batch(
            pool,
            bos_token_id,
            batch_size=batch_size,
            half_len=half_len,
            rng=rng,
            forbidden=forbidden,
        )
        for _ in range(num_noise_batches)
    )
    named = {
        "batch_a": batch_a.input_ids,
        "batch_b": batch_b.input_ids,
        **{f"noise_{idx}": nb.input_ids for idx, nb in enumerate(noise)},
    }
    assert_zero_sequence_overlap(named)
    return TaskBatchSplit(
        task_name="induction",
        batch_a=batch_a,
        batch_b=batch_b,
        noise_batches=noise,
    )


class GPT2InductionEvaluator(MaskEvaluator):
    """Evaluate binary head masks on ``[BOS + A + A]`` repeated-half next-token prediction.

    Positions scored:
        Logits at indices ``L + 1 .. 2L - 1`` (after seeing ``A_0 .. A_{L-2}`` in copy 2)
        predict targets ``A_1 .. A_{L-1}`` at indices ``L + 2 .. 2L``.
    Primary scalar score:
        ``mean_log_prob`` (higher is better; ``0.0`` ceiling, ``~ -ln(V)`` uniform floor).
    """

    def __init__(
        self,
        masker: GPT2HeadMasker,
        batch: InductionBatch,
        *,
        mask_chunk_size: int = 8,
    ) -> None:
        self.masker = masker
        self.topology = masker.topology
        self.task_name = "induction"
        self.batch = batch
        self.mask_chunk_size = max(1, int(mask_chunk_size))
        self._input_ids = batch.input_ids.to(masker.device)
        half = batch.half_len
        if half < 2:
            raise ValueError(f"half_len must be >= 2 for induction scoring, got {half}")
        # Logit positions L+1 .. 2L-1 predict tokens at L+2 .. 2L
        self._logit_slice = slice(half + 1, 2 * half)
        self._targets = self._input_ids[:, half + 2 : 2 * half + 1]  # (B, half - 1)
        with torch.no_grad():
            self.masker.clear_mask()
            intact_h = self.masker.model.transformer(
                input_ids=self._input_ids, use_cache=False
            ).last_hidden_state[:, self._logit_slice, :]
            intact_logits = self.masker.model.lm_head(intact_h)
            self._intact_top1 = intact_logits.argmax(dim=-1)
            del intact_h, intact_logits

    @torch.no_grad()
    def evaluate(self, mask: np.ndarray) -> MaskScore:
        checked = self.validate_mask(mask)
        self.masker.set_mask(checked)
        try:
            hidden = self.masker.model.transformer(
                input_ids=self._input_ids, use_cache=False
            ).last_hidden_state
            pred_logits = self.masker.model.lm_head(hidden[:, self._logit_slice, :])
        finally:
            self.masker.clear_mask()
        return self._score_from_pred_logits(pred_logits)

    @torch.no_grad()
    def evaluate_batch(self, masks: np.ndarray) -> list[MaskScore]:
        arr = np.asarray(masks)
        if arr.ndim != 2 or arr.shape[1] != self.num_units:
            raise ValueError(f"Expected 2D masks (M, {self.num_units}), got {arr.shape}")
        checked = np.stack([self.validate_mask(arr[i]) for i in range(arr.shape[0])], axis=0)
        results: list[MaskScore] = []
        bsz, seq_len = self._input_ids.shape
        n_scored = self._targets.shape[1]
        for start in range(0, checked.shape[0], self.mask_chunk_size):
            sub = checked[start : start + self.mask_chunk_size]
            m_cnt = sub.shape[0]
            if m_cnt == 1:
                results.append(self.evaluate(sub[0]))
                continue
            tiled = (
                self._input_ids.unsqueeze(0)
                .expand(m_cnt, bsz, seq_len)
                .reshape(m_cnt * bsz, seq_len)
            )
            self.masker.set_mask_batch(sub)
            try:
                hidden_all = self.masker.model.transformer(
                    input_ids=tiled, use_cache=False
                ).last_hidden_state
            finally:
                self.masker.clear_mask()
            hidden_scored = hidden_all[:, self._logit_slice, :].view(m_cnt, bsz, n_scored, -1)
            for idx in range(m_cnt):
                pred_logits = self.masker.model.lm_head(hidden_scored[idx])
                results.append(self._score_from_pred_logits(pred_logits))
        return results

    def _score_from_pred_logits(self, pred_logits: torch.Tensor) -> MaskScore:
        logits_f = pred_logits.float()
        log_probs = F.log_softmax(logits_f, dim=-1)
        target_lp = log_probs.gather(-1, self._targets.unsqueeze(-1)).squeeze(-1)  # (B, L-1)
        preds = logits_f.argmax(dim=-1)
        mean_lp = float(target_lp.mean().item())
        ce_loss = -mean_lp
        ppl = float(math.exp(min(ce_loss, 30.0)))
        acc = float((preds == self._targets).to(torch.float32).mean().item())
        top1_agree = float((preds == self._intact_top1).to(torch.float32).mean().item())
        mean_prob = float(target_lp.exp().mean().item())

        # Exact target logit margin: z(target) - max_{v != target} z(v)
        top2_vals, top2_idx = logits_f.topk(2, dim=-1)
        target_logits = logits_f.gather(-1, self._targets.unsqueeze(-1)).squeeze(-1)
        max_other = torch.where(
            top2_idx[..., 0] == self._targets, top2_vals[..., 1], top2_vals[..., 0]
        )
        logit_margin = float((target_logits - max_other).mean().item())

        return MaskScore(
            score=mean_lp,
            metrics={
                "mean_log_prob": mean_lp,
                "ce_loss": ce_loss,
                "ppl": ppl,
                "accuracy": acc,
                "top1_agreement": top1_agree,
                "logit_margin": logit_margin,
                "mean_prob": mean_prob,
            },
        )
