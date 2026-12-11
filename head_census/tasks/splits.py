"""Strict Batch A (search) / Batch B (held-out verification) / Noise-batch split utilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class TaskBatchSplit[BatchT]:
    """Disjoint batches for one task: Batch A (search), Batch B (verify), and noise batches."""

    task_name: str
    batch_a: BatchT
    batch_b: BatchT
    noise_batches: tuple[BatchT, ...]


def _extract_sequence_tuples(
    tokens: np.ndarray | torch.Tensor,
    lengths: np.ndarray | torch.Tensor | None = None,
) -> list[tuple[int, ...]]:
    arr = tokens.detach().cpu().numpy() if isinstance(tokens, torch.Tensor) else np.asarray(tokens)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D sequence array (B, T), got shape {arr.shape}")
    len_arr = None
    if lengths is not None:
        len_arr = (
            lengths.detach().cpu().numpy()
            if isinstance(lengths, torch.Tensor)
            else np.asarray(lengths)
        )
        if len_arr.shape != (arr.shape[0],):
            raise ValueError(f"Expected lengths shape {(arr.shape[0],)}, got {len_arr.shape}")

    out: list[tuple[int, ...]] = []
    for row_idx in range(arr.shape[0]):
        end = int(len_arr[row_idx]) if len_arr is not None else arr.shape[1]
        out.append(tuple(int(tok) for tok in arr[row_idx, :end]))
    return out


def assert_zero_sequence_overlap(
    named_batches: Mapping[str, np.ndarray | torch.Tensor],
    *,
    lengths_by_batch: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    check_within_batch: bool = True,
) -> None:
    """Raise ``ValueError`` if any token sequence overlaps across splits or duplicates within."""
    owner_by_seq: dict[tuple[int, ...], str] = {}
    for split_name, batch_tokens in named_batches.items():
        lengths = None if lengths_by_batch is None else lengths_by_batch.get(split_name)
        seqs = _extract_sequence_tuples(batch_tokens, lengths)
        local_seen: set[tuple[int, ...]] = set()
        for seq in seqs:
            if check_within_batch and seq in local_seen:
                raise ValueError(f"Duplicate sequence detected inside split {split_name!r}.")
            if seq in owner_by_seq and owner_by_seq[seq] != split_name:
                raise ValueError(
                    f"Sequence overlap between splits {owner_by_seq[seq]!r} and {split_name!r}!"
                )
            local_seen.add(seq)
            owner_by_seq[seq] = split_name
