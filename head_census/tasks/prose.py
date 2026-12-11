"""General Prose task: held-out WikiText-2 next-token cross-entropy and KLD to intact model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from head_census.core.interfaces import MaskEvaluator, MaskScore
from head_census.hygiene import enforce_hf_home
from head_census.models.gpt2 import GPT2HeadMasker
from head_census.tasks.splits import TaskBatchSplit, assert_zero_sequence_overlap


@dataclass(frozen=True)
class ProseBatch:
    """Fixed-length non-overlapping prose token chunks of shape ``(B, T)``."""

    input_ids: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])


@dataclass(frozen=True)
class ProseCorpusSplits:
    """Calibration chunks (from WikiText-2 train) + strictly disjoint held-out evaluation splits."""

    calibration_batch: ProseBatch
    eval_splits: TaskBatchSplit[ProseBatch]


def _tokenize_non_overlapping_chunks(
    texts: list[str],
    tokenizer,
    *,
    seq_len: int,
    forbidden: set[tuple[int, ...]],
) -> list[np.ndarray]:
    joined = "\n\n".join(line.strip() for line in texts if line and line.strip())
    all_ids = tokenizer.encode(joined, add_special_tokens=False)
    num_raw = len(all_ids) // seq_len
    chunks: list[np.ndarray] = []
    for idx in range(num_raw):
        arr = np.asarray(all_ids[idx * seq_len : (idx + 1) * seq_len], dtype=np.int64)
        tup = tuple(int(x) for x in arr)
        if tup in forbidden:
            continue
        forbidden.add(tup)
        chunks.append(arr)
    return chunks


def build_wikitext2_splits(
    tokenizer,
    rng: np.random.Generator,
    *,
    seq_len: int = 128,
    batch_size: int = 32,
    calibration_chunks: int = 128,
    num_noise_batches: int = 10,
) -> ProseCorpusSplits:
    """Load WikiText-2 under ``/mnt/backup`` and partition non-overlapping chunks with zero overlap.

    - ``calibration_batch`` is drawn strictly from the ``train`` split (for mean-ablation ``mu``).
    - ``batch_a``, ``batch_b``, and ``noise_batches`` are drawn strictly from held-out ``test``
      (plus ``validation`` only if ``test`` were smaller than requested).
    """
    cache_root = enforce_hf_home()
    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        cache_dir=str(cache_root / "datasets"),
    )

    forbidden: set[tuple[int, ...]] = set()
    train_pool = _tokenize_non_overlapping_chunks(
        list(ds["train"]["text"]),
        tokenizer,
        seq_len=seq_len,
        forbidden=forbidden,
    )
    if len(train_pool) < calibration_chunks:
        raise RuntimeError(
            f"WikiText-2 train yielded {len(train_pool)} chunks, needed {calibration_chunks}."
        )
    cal_idx = rng.choice(len(train_pool), size=calibration_chunks, replace=False)
    cal_tensor = torch.as_tensor(
        np.stack([train_pool[int(i)] for i in cal_idx], axis=0), dtype=torch.long
    )
    calibration_batch = ProseBatch(input_ids=cal_tensor)

    heldout_texts = list(ds["test"]["text"]) + list(ds["validation"]["text"])
    eval_pool = _tokenize_non_overlapping_chunks(
        heldout_texts,
        tokenizer,
        seq_len=seq_len,
        forbidden=forbidden,
    )
    total_eval_batches = 2 + num_noise_batches
    needed = total_eval_batches * batch_size
    if len(eval_pool) < needed:
        raise RuntimeError(
            f"Held-out WikiText-2 yielded {len(eval_pool)} unique chunks, needed {needed}."
        )

    chosen = rng.choice(len(eval_pool), size=needed, replace=False)

    def slice_batch(b_idx: int) -> ProseBatch:
        sub_indices = chosen[b_idx * batch_size : (b_idx + 1) * batch_size]
        arr = np.stack([eval_pool[int(i)] for i in sub_indices], axis=0)
        return ProseBatch(input_ids=torch.as_tensor(arr, dtype=torch.long))

    batch_a = slice_batch(0)
    batch_b = slice_batch(1)
    noise = tuple(slice_batch(2 + i) for i in range(num_noise_batches))

    named = {
        "calibration": calibration_batch.input_ids,
        "batch_a": batch_a.input_ids,
        "batch_b": batch_b.input_ids,
        **{f"noise_{i}": nb.input_ids for i, nb in enumerate(noise)},
    }
    assert_zero_sequence_overlap(named)
    return ProseCorpusSplits(
        calibration_batch=calibration_batch,
        eval_splits=TaskBatchSplit(
            task_name="prose",
            batch_a=batch_a,
            batch_b=batch_b,
            noise_batches=noise,
        ),
    )


class GPT2ProseEvaluator(MaskEvaluator):
    """Evaluate binary head masks on held-out prose via next-token CE loss and exact KLD to intact.

    Primary scalar score:
        ``-ce_loss`` (higher is better; negative next-token cross-entropy in nats).
    Secondary metrics:
        ``ce_loss``, ``ppl``, ``kld`` (exact ``KL(p_intact || p_mask)``), ``top1_agreement``.
    """

    def __init__(
        self,
        masker: GPT2HeadMasker,
        batch: ProseBatch,
        *,
        mask_chunk_size: int = 4,
    ) -> None:
        self.masker = masker
        self.topology = masker.topology
        self.task_name = "prose"
        self.batch = batch
        self.mask_chunk_size = max(1, int(mask_chunk_size))
        self._input_ids = batch.input_ids.to(masker.device)
        if self._input_ids.shape[1] < 2:
            raise ValueError("ProseBatch seq_len must be >= 2.")
        self._targets = self._input_ids[:, 1:].contiguous()  # (B, T-1)

        # Precompute intact model reference distribution once for exact KLD(p_intact || p_mask)
        with torch.no_grad():
            self.masker.clear_mask()
            intact_h = self.masker.model.transformer(
                input_ids=self._input_ids, use_cache=False
            ).last_hidden_state[:, :-1, :]
            intact_logits = self.masker.model.lm_head(intact_h)
            intact_lp = F.log_softmax(intact_logits, dim=-1)
            self._intact_probs = intact_lp.exp()
            self._intact_neg_entropy = (self._intact_probs * intact_lp).sum(dim=-1)  # (B, T-1)
            self._intact_top1 = intact_logits.argmax(dim=-1)  # (B, T-1)
            del intact_logits, intact_lp

    @torch.no_grad()
    def evaluate(self, mask: np.ndarray) -> MaskScore:
        checked = self.validate_mask(mask)
        self.masker.set_mask(checked)
        try:
            hidden = self.masker.model.transformer(
                input_ids=self._input_ids, use_cache=False
            ).last_hidden_state
        finally:
            self.masker.clear_mask()
        pred_logits = self.masker.model.lm_head(hidden[:, :-1, :])
        return self._score_from_pred_logits(pred_logits)

    @torch.no_grad()
    def evaluate_batch(self, masks: np.ndarray) -> list[MaskScore]:
        arr = np.asarray(masks)
        if arr.ndim != 2 or arr.shape[1] != self.num_units:
            raise ValueError(f"Expected 2D masks (M, {self.num_units}), got {arr.shape}")
        checked = np.stack([self.validate_mask(arr[i]) for i in range(arr.shape[0])], axis=0)
        results: list[MaskScore] = []
        bsz, seq_len = self._input_ids.shape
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
            hidden_grouped = hidden_all.view(m_cnt, bsz, seq_len, -1)[:, :, :-1, :]
            for idx in range(m_cnt):
                pred_logits = self.masker.model.lm_head(hidden_grouped[idx])
                results.append(self._score_from_pred_logits(pred_logits))
        return results

    def _score_from_pred_logits(self, pred_logits: torch.Tensor) -> MaskScore:
        bsz = pred_logits.shape[0]
        total_nll = 0.0
        total_ce_intact = 0.0
        total_agree = 0.0
        total_acc = 0.0
        total_margin = 0.0
        total_tokens = float(pred_logits.shape[0] * pred_logits.shape[1])

        # Slice along batch dimension in micro-chunks of 8 to avoid full-vocab temporary copies
        for b0 in range(0, bsz, 8):
            b1 = min(bsz, b0 + 8)
            chunk = pred_logits[b0:b1].float()
            tgt = self._targets[b0:b1]
            lp = F.log_softmax(chunk, dim=-1)
            nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            total_nll += float(nll.sum().item())
            ce_intact = -(self._intact_probs[b0:b1] * lp).sum(dim=-1)
            total_ce_intact += float(ce_intact.sum().item())
            preds = chunk.argmax(dim=-1)
            agree = (preds == self._intact_top1[b0:b1]).to(torch.float32)
            total_agree += float(agree.sum().item())
            acc = (preds == tgt).to(torch.float32)
            total_acc += float(acc.sum().item())

            top2_vals, top2_idx = chunk.topk(2, dim=-1)
            target_logits = chunk.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            max_other = torch.where(top2_idx[..., 0] == tgt, top2_vals[..., 1], top2_vals[..., 0])
            total_margin += float((target_logits - max_other).sum().item())

        ce_loss = total_nll / total_tokens
        ppl = float(math.exp(min(ce_loss, 30.0)))
        intact_neg_ent_sum = float(self._intact_neg_entropy.sum().item())
        kld = max(0.0, (intact_neg_ent_sum + total_ce_intact) / total_tokens)
        top1_agree = total_agree / total_tokens
        accuracy = total_acc / total_tokens
        logit_margin = total_margin / total_tokens
        return MaskScore(
            score=-ce_loss,
            metrics={
                "ce_loss": ce_loss,
                "ppl": ppl,
                "kld": kld,
                "accuracy": accuracy,
                "top1_agreement": top1_agree,
                "logit_margin": logit_margin,
            },
        )
