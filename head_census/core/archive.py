"""2D MAP-Elites quality-diversity archive over ``(active_count, depth_center)``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from head_census.core.interfaces import MaskScore, UnitTopology
from head_census.science import (
    active_count,
    count_bin_index,
    depth_bin_index,
    depth_center,
    layer_entropy,
    validate_binary_mask,
)


@dataclass(frozen=True)
class ArchiveEntry:
    """Elite mask occupying one ``(count_bin, depth_bin)`` cell of a MAP-Elites archive."""

    mask: np.ndarray
    score: float
    metrics: dict[str, float]
    active_units: int
    depth_center: float
    layer_entropy: float
    bin_key: tuple[int, int]
    eval_step: int


class MAPElitesArchive:
    """Quality-diversity archive storing the highest-scoring mask per ``(count_bin, depth_bin)``.

    By default, when ``topology.num_units <= 256``, ``num_count_bins = num_units + 1`` gives
    exact integer active-unit resolution ``0..N``, preventing denser masks from overwriting
    sparser working masks while preserving ``num_depth_bins`` distinct layer-depth circuits
    at every sparsity level.
    """

    def __init__(
        self,
        topology: UnitTopology,
        *,
        num_count_bins: int | None = None,
        num_depth_bins: int = 6,
    ) -> None:
        self.topology = topology
        self.num_units = topology.num_units
        self.unit_layers = topology.unit_layers
        self.num_count_bins = self.num_units + 1 if num_count_bins is None else int(num_count_bins)
        self.num_depth_bins = int(num_depth_bins)
        if self.num_count_bins < 2:
            raise ValueError(f"num_count_bins must be >= 2, got {self.num_count_bins}")
        if self.num_depth_bins < 1:
            raise ValueError(f"num_depth_bins must be >= 1, got {self.num_depth_bins}")
        self._cells: dict[tuple[int, int], ArchiveEntry] = {}

    def descriptor(self, mask: np.ndarray) -> tuple[int, float, tuple[int, int]]:
        """Return ``(active_units, depth_center_val, (count_bin, depth_bin))`` for ``mask``."""
        checked = validate_binary_mask(mask, self.num_units)
        k = active_count(checked)
        dc = depth_center(checked, self.unit_layers, self.topology.num_layers)
        c_bin = count_bin_index(k, self.num_units, self.num_count_bins)
        d_bin = depth_bin_index(dc, self.num_depth_bins)
        return k, dc, (c_bin, d_bin)

    def offer(self, mask: np.ndarray, mask_score: MaskScore, *, eval_step: int = 0) -> bool:
        """Offer ``mask`` to its descriptor cell; keep it if empty or strictly higher score.

        If coarse count bins are configured and scores tie within ``1e-12``, prefer sparser masks.
        """
        checked = validate_binary_mask(mask, self.num_units).copy()
        checked.setflags(write=False)
        k, dc, key = self.descriptor(checked)
        ent = layer_entropy(checked, self.unit_layers, self.topology.num_layers)
        incumbent = self._cells.get(key)
        score = float(mask_score.score)

        replace = False
        if incumbent is None or score > incumbent.score + 1e-12:
            replace = True
        elif abs(score - incumbent.score) <= 1e-12 and k < incumbent.active_units:
            replace = True

        if replace:
            self._cells[key] = ArchiveEntry(
                mask=checked,
                score=score,
                metrics=dict(mask_score.metrics),
                active_units=k,
                depth_center=dc,
                layer_entropy=ent,
                bin_key=key,
                eval_step=int(eval_step),
            )
        return replace

    def __len__(self) -> int:
        return len(self._cells)

    @property
    def capacity(self) -> int:
        return self.num_count_bins * self.num_depth_bins

    @property
    def coverage(self) -> float:
        return len(self._cells) / float(self.capacity)

    def get_cell(self, count_bin: int, depth_bin: int) -> ArchiveEntry | None:
        return self._cells.get((int(count_bin), int(depth_bin)))

    def entries(self) -> list[ArchiveEntry]:
        """All occupied archive entries sorted by ``bin_key`` for deterministic iteration."""
        return [self._cells[key] for key in sorted(self._cells)]

    def sample_elites(self, n: int, rng: np.random.Generator) -> list[ArchiveEntry]:
        """Sample ``n`` elites uniformly with replacement across occupied bins."""
        if not self._cells:
            raise RuntimeError("Cannot sample elites from an empty MAPElitesArchive.")
        ordered_keys = sorted(self._cells)
        indices = rng.integers(0, len(ordered_keys), size=int(n))
        return [self._cells[ordered_keys[int(i)]] for i in indices]

    def sparsity_frontier(self) -> list[ArchiveEntry]:
        """Best-scoring entry at each occupied ``active_units`` count, sorted ascending by count."""
        best_by_k: dict[int, ArchiveEntry] = {}
        for entry in self.entries():
            k = entry.active_units
            prev = best_by_k.get(k)
            if prev is None or entry.score > prev.score:
                best_by_k[k] = entry
        return [best_by_k[k] for k in sorted(best_by_k)]

    def sparsest_working(self, min_score: float) -> ArchiveEntry | None:
        """Lowest-``active_units`` entry achieving ``score >= min_score`` (ties broken by score)."""
        candidates = [e for e in self.entries() if e.score >= min_score]
        if not candidates:
            return None
        return min(candidates, key=lambda e: (e.active_units, -e.score))

    def to_records(self) -> list[dict[str, Any]]:
        """Plain dictionaries suitable for JSON or Parquet export."""
        return [
            {
                "count_bin": entry.bin_key[0],
                "depth_bin": entry.bin_key[1],
                "active_units": entry.active_units,
                "depth_center": entry.depth_center,
                "layer_entropy": entry.layer_entropy,
                "score": entry.score,
                "eval_step": entry.eval_step,
                "active_indices": np.flatnonzero(entry.mask).astype(int).tolist(),
                "metrics": entry.metrics,
            }
            for entry in self.entries()
        ]
