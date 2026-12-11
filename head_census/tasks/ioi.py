"""Indirect Object Identification (IOI) benchmark (Wang et al., 2022) for GPT-2 calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from head_census.core.interfaces import MaskEvaluator, MaskScore
from head_census.models.gpt2 import GPT2HeadMasker
from head_census.tasks.splits import TaskBatchSplit, assert_zero_sequence_overlap

# 8 balanced template families; each yields a BABA prompt (IO first, S second & third)
# and an ABBA prompt (S first, IO second, S third), preventing positional-copy shortcuts.
BABA_TEMPLATES: tuple[str, ...] = (
    "When {IO} and {S} went to the {PLACE}, {S} gave a {OBJECT} to",
    "Then, {IO} and {S} had a long talk at the {PLACE}. Afterwards {S} gave a {OBJECT} to",
    "While {IO} and {S} were working at the {PLACE}, {S} handed a {OBJECT} to",
    "Friends {IO} and {S} found a {OBJECT} at the {PLACE}. {S} gave it to",
    "After {IO} and {S} arrived at the {PLACE}, {S} passed a {OBJECT} to",
    "At the {PLACE}, {IO} and {S} bought a {OBJECT}, and {S} presented it to",
    "Yesterday {IO} and {S} met at the {PLACE}, where {S} offered a {OBJECT} to",
    "Because {IO} and {S} visited the {PLACE} together, {S} lent a {OBJECT} to",
)

ABBA_TEMPLATES: tuple[str, ...] = (
    "When {S} and {IO} went to the {PLACE}, {S} gave a {OBJECT} to",
    "Then, {S} and {IO} had a long talk at the {PLACE}. Afterwards {S} gave a {OBJECT} to",
    "While {S} and {IO} were working at the {PLACE}, {S} handed a {OBJECT} to",
    "Friends {S} and {IO} found a {OBJECT} at the {PLACE}. {S} gave it to",
    "After {S} and {IO} arrived at the {PLACE}, {S} passed a {OBJECT} to",
    "At the {PLACE}, {S} and {IO} bought a {OBJECT}, and {S} presented it to",
    "Yesterday {S} and {IO} met at the {PLACE}, where {S} offered a {OBJECT} to",
    "Because {S} and {IO} visited the {PLACE} together, {S} lent a {OBJECT} to",
)

CANDIDATE_NAMES: tuple[str, ...] = (
    "Mary",
    "John",
    "Tom",
    "James",
    "Dan",
    "Alice",
    "Bob",
    "Sarah",
    "David",
    "Emma",
    "Paul",
    "Anna",
    "Mark",
    "Laura",
    "Peter",
    "Grace",
    "Kevin",
    "Julia",
    "Brian",
    "Clara",
    "Eric",
    "Helen",
    " Jason",
    "Lisa",
    "Adam",
    " Ruth",
    "Scott",
    " Kate",
    "Ryan",
    "Rose",
    "Luke",
    "Jane",
    " Jack",
    " Lucy",
    "Carl",
    "Amy",
    " Alan",
    " Beth",
    "Dean",
    "Jean",
    "Ben",
    "Eva",
    "Roy",
    "May",
    " Sam",
    " Mia",
    "Max",
    "Zoe",
)

CANDIDATE_PLACES: tuple[str, ...] = (
    "store",
    "garden",
    "station",
    "hospital",
    "park",
    "office",
    "school",
    "house",
    "church",
    "market",
    "library",
    "beach",
)

CANDIDATE_OBJECTS: tuple[str, ...] = (
    "drink",
    "ring",
    "book",
    "ball",
    "letter",
    "flower",
    "computer",
    "bottle",
    "key",
    "box",
    "gift",
    "watch",
)


@dataclass(frozen=True)
class IOIBatch:
    """Right-padded IOI prompt batch with exact per-prompt final index and single-token IO/S IDs."""

    input_ids: torch.Tensor  # (B, T_max)
    lengths: torch.Tensor  # (B,)
    last_positions: torch.Tensor  # (B,) == lengths - 1
    io_token_ids: torch.Tensor  # (B,)
    s_token_ids: torch.Tensor  # (B,)
    prompts: tuple[str, ...]
    orders: tuple[str, ...]  # "BABA" or "ABBA"

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])


def _filter_single_token_words(tokenizer, words: tuple[str, ...]) -> list[tuple[str, int]]:
    """Keep words where ``' ' + word`` encodes to strictly 1 token."""
    valid: list[tuple[str, int]] = []
    seen_words: set[str] = set()
    for raw in words:
        clean = raw.strip()
        if not clean or clean in seen_words:
            continue
        ids = tokenizer.encode(" " + clean, add_special_tokens=False)
        if len(ids) == 1:
            valid.append((clean, int(ids[0])))
            seen_words.add(clean)
    return valid


def _generate_one_ioi_batch(
    tokenizer,
    names: list[tuple[str, int]],
    places: list[tuple[str, int]],
    objects: list[tuple[str, int]],
    *,
    batch_size: int,
    rng: np.random.Generator,
    forbidden_seqs: set[tuple[int, ...]],
) -> IOIBatch:
    if batch_size % 2 != 0:
        raise ValueError(
            f"IOI batch_size must be even for exact 50/50 BABA/ABBA balance, got {batch_size}"
        )
    pad_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    token_rows: list[list[int]] = []
    io_ids: list[int] = []
    s_ids: list[int] = []
    prompts: list[str] = []
    orders: list[str] = []

    half = batch_size // 2
    order_schedule = ["BABA"] * half + ["ABBA"] * half
    perm = rng.permutation(batch_size)
    order_schedule = [order_schedule[int(i)] for i in perm]

    for order in order_schedule:
        templates = BABA_TEMPLATES if order == "BABA" else ABBA_TEMPLATES
        for _attempt in range(200):
            tmpl = templates[int(rng.integers(0, len(templates)))]
            name_pair = rng.choice(len(names), size=2, replace=False)
            io_word, io_id = names[int(name_pair[0])]
            s_word, s_id = names[int(name_pair[1])]
            place_word, _ = places[int(rng.integers(0, len(places)))]
            obj_word, _ = objects[int(rng.integers(0, len(objects)))]
            prompt = tmpl.format(IO=io_word, S=s_word, PLACE=place_word, OBJECT=obj_word)
            seq = tokenizer.encode(prompt, add_special_tokens=False)
            seq_tup = tuple(int(t) for t in seq)
            if seq_tup in forbidden_seqs:
                continue
            forbidden_seqs.add(seq_tup)
            token_rows.append([int(t) for t in seq])
            io_ids.append(io_id)
            s_ids.append(s_id)
            prompts.append(prompt)
            orders.append(order)
            break
        else:
            raise RuntimeError("Exhausted attempts generating unique IOI prompt.")

    lengths = np.array([len(r) for r in token_rows], dtype=np.int64)
    max_len = int(lengths.max())
    padded = np.full((batch_size, max_len), pad_id, dtype=np.int64)
    for idx, row in enumerate(token_rows):
        padded[idx, : len(row)] = row

    return IOIBatch(
        input_ids=torch.as_tensor(padded, dtype=torch.long),
        lengths=torch.as_tensor(lengths, dtype=torch.long),
        last_positions=torch.as_tensor(lengths - 1, dtype=torch.long),
        io_token_ids=torch.as_tensor(io_ids, dtype=torch.long),
        s_token_ids=torch.as_tensor(s_ids, dtype=torch.long),
        prompts=tuple(prompts),
        orders=tuple(orders),
    )


def build_ioi_splits(
    tokenizer,
    rng: np.random.Generator,
    *,
    batch_size: int = 80,
    num_noise_batches: int = 10,
) -> TaskBatchSplit[IOIBatch]:
    """Build disjoint, 50/50 BABA/ABBA IOI batches for Batch A, Batch B, and noise floor."""
    names = _filter_single_token_words(tokenizer, CANDIDATE_NAMES)
    places = _filter_single_token_words(tokenizer, CANDIDATE_PLACES)
    objects = _filter_single_token_words(tokenizer, CANDIDATE_OBJECTS)
    if len(names) < 8 or len(places) < 4 or len(objects) < 4:
        raise RuntimeError(
            f"Too few single-token words: names={len(names)}, "
            f"places={len(places)}, objects={len(objects)}"
        )

    forbidden: set[tuple[int, ...]] = set()
    batch_a = _generate_one_ioi_batch(
        tokenizer, names, places, objects, batch_size=batch_size, rng=rng, forbidden_seqs=forbidden
    )
    batch_b = _generate_one_ioi_batch(
        tokenizer, names, places, objects, batch_size=batch_size, rng=rng, forbidden_seqs=forbidden
    )
    noise = tuple(
        _generate_one_ioi_batch(
            tokenizer,
            names,
            places,
            objects,
            batch_size=batch_size,
            rng=rng,
            forbidden_seqs=forbidden,
        )
        for _ in range(num_noise_batches)
    )

    named_tokens = {
        "batch_a": batch_a.input_ids,
        "batch_b": batch_b.input_ids,
        **{f"noise_{i}": nb.input_ids for i, nb in enumerate(noise)},
    }
    named_lengths = {
        "batch_a": batch_a.lengths,
        "batch_b": batch_b.lengths,
        **{f"noise_{i}": nb.lengths for i, nb in enumerate(noise)},
    }
    assert_zero_sequence_overlap(named_tokens, lengths_by_batch=named_lengths)
    return TaskBatchSplit(
        task_name="ioi",
        batch_a=batch_a,
        batch_b=batch_b,
        noise_batches=noise,
    )


class GPT2IOIEvaluator(MaskEvaluator):
    """Evaluate binary head masks on IOI via mean logit difference ``z(IO) - z(S)`` and accuracy."""

    def __init__(
        self,
        masker: GPT2HeadMasker,
        batch: IOIBatch,
        *,
        mask_chunk_size: int = 8,
    ) -> None:
        self.masker = masker
        self.topology = masker.topology
        self.task_name = "ioi"
        self.batch = batch
        self.mask_chunk_size = max(1, int(mask_chunk_size))
        dev = masker.device
        self._input_ids = batch.input_ids.to(dev)
        self._row_idx = torch.arange(batch.batch_size, device=dev, dtype=torch.long)
        self._last_pos = batch.last_positions.to(dev)
        self._io_ids = batch.io_token_ids.to(dev)
        self._s_ids = batch.s_token_ids.to(dev)
        with torch.no_grad():
            self.masker.clear_mask()
            intact_h = self.masker.model.transformer(
                input_ids=self._input_ids, use_cache=False
            ).last_hidden_state
            intact_logits = self.masker.model.lm_head(intact_h[self._row_idx, self._last_pos, :])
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
            final_logits = self.masker.model.lm_head(hidden[self._row_idx, self._last_pos, :])
        finally:
            self.masker.clear_mask()
        return self._score_from_final_logits(final_logits)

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
                hidden_grouped = hidden_all.view(m_cnt, bsz, seq_len, -1)
                final_hidden = hidden_grouped[:, self._row_idx, self._last_pos, :]
                final_logits_all = self.masker.model.lm_head(final_hidden)
            finally:
                self.masker.clear_mask()
            for idx in range(m_cnt):
                results.append(self._score_from_final_logits(final_logits_all[idx]))
        return results

    def _score_from_final_logits(self, final_logits: torch.Tensor) -> MaskScore:
        logits_f = final_logits.float()
        io_logits = logits_f.gather(-1, self._io_ids.unsqueeze(-1)).squeeze(-1)
        s_logits = logits_f.gather(-1, self._s_ids.unsqueeze(-1)).squeeze(-1)
        diffs = io_logits - s_logits
        mean_diff = float(diffs.mean().item())
        acc = float((io_logits > s_logits).to(torch.float32).mean().item())

        log_probs = F.log_softmax(logits_f, dim=-1)
        io_lp = float(log_probs.gather(-1, self._io_ids.unsqueeze(-1)).mean().item())
        ce_loss = -io_lp
        ppl = float(math.exp(min(ce_loss, 30.0)))
        preds = logits_f.argmax(dim=-1)
        top1_vocab = float((preds == self._io_ids).to(torch.float32).mean().item())
        top1_agree = float((preds == self._intact_top1).to(torch.float32).mean().item())
        return MaskScore(
            score=mean_diff,
            metrics={
                "logit_diff": mean_diff,
                "logit_margin": mean_diff,
                "accuracy": acc,
                "io_log_prob": io_lp,
                "ce_loss": ce_loss,
                "ppl": ppl,
                "io_top1_vocab_acc": top1_vocab,
                "top1_agreement": top1_agree,
            },
        )
