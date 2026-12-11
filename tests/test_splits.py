"""Unit tests for strict Batch A / Batch B / noise-batch zero sequence overlap."""

from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from head_census.tasks.induction import build_induction_splits
from head_census.tasks.ioi import build_ioi_splits
from head_census.tasks.splits import assert_zero_sequence_overlap


class _WordMockTokenizer:
    """Deterministic whitespace/punctuation tokenizer where ' Word' maps to 1 unique token ID."""

    eos_token_id = 0

    def __init__(self) -> None:
        self._table: dict[str, int] = {"<eos>": 0}

    def _id_for(self, piece: str) -> int:
        if piece not in self._table:
            self._table[piece] = len(self._table)
        return self._table[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        pieces = re.findall(r" ?[A-Za-z]+|[.,]", text)
        return [self._id_for(p) for p in pieces]


def test_assert_zero_sequence_overlap_catches_cross_and_within_duplicates() -> None:
    a = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int64)
    b = np.array([[9, 10, 11, 12], [1, 2, 3, 4]], dtype=np.int64)
    with pytest.raises(ValueError, match="Sequence overlap between splits 'batch_a' and 'batch_b'"):
        assert_zero_sequence_overlap({"batch_a": a, "batch_b": b})

    dup_within = np.array([[1, 2, 3], [1, 2, 3]], dtype=np.int64)
    with pytest.raises(ValueError, match="Duplicate sequence detected inside split"):
        assert_zero_sequence_overlap({"batch_a": dup_within})

    # Variable-length right-padded check: different padding suffix must NOT hide identical prefixes!
    padded_a = np.array([[10, 20, 30, 0, 0]], dtype=np.int64)
    padded_b = np.array([[10, 20, 30, 0, 99]], dtype=np.int64)
    with pytest.raises(ValueError, match="Sequence overlap between splits"):
        assert_zero_sequence_overlap(
            {"batch_a": padded_a, "batch_b": padded_b},
            lengths_by_batch={"batch_a": np.array([3]), "batch_b": np.array([3])},
        )


def test_induction_splits_are_disjoint_and_properly_repeated() -> None:
    rng = np.random.default_rng(2026)
    splits = build_induction_splits(
        vocab_size=5000,
        bos_token_id=99,
        rng=rng,
        batch_size=24,
        half_len=12,
        num_noise_batches=10,
    )
    all_batches = [splits.batch_a, splits.batch_b, *splits.noise_batches]
    seen: set[tuple[int, ...]] = set()
    for batch in all_batches:
        arr = batch.input_ids.numpy()
        assert arr.shape == (24, 25)
        assert np.all(arr[:, 0] == 99)
        np.testing.assert_array_equal(arr[:, 1:13], arr[:, 13:25])
        for row in arr:
            tup = tuple(int(x) for x in row)
            assert tup not in seen
            seen.add(tup)
    assert len(seen) == 12 * 24


def test_ioi_splits_are_disjoint_and_balanced_abba_baba() -> None:
    tok = _WordMockTokenizer()
    rng = np.random.default_rng(7)
    splits = build_ioi_splits(tok, rng, batch_size=32, num_noise_batches=10)

    seen_prompts: set[str] = set()
    for batch in (splits.batch_a, splits.batch_b, *splits.noise_batches):
        assert batch.batch_size == 32
        assert batch.orders.count("BABA") == 16
        assert batch.orders.count("ABBA") == 16
        assert not torch.any(batch.io_token_ids == batch.s_token_ids)
        for p in batch.prompts:
            assert p not in seen_prompts
            seen_prompts.add(p)
    assert len(seen_prompts) == 12 * 32
