"""Model-agnostic core interfaces for mask evaluation and topology (evorlab-compatible).

Phase 1 uses ``GPT2TaskEvaluator`` (12 layers x 12 heads = 144 units).
Phase 2 can plug in 45M AdamW/Muon head evaluators or ``OLMoE-1B-7B`` router-logit
evaluators (where ``mask[i] == 0`` adds ``-inf`` before top-k routing) without touching
``MAPElitesArchive``, ``MAPElitesSearch``, ``ClampedKnockoutExplorer``, or ``DirectGuildVerifier``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from head_census.science import validate_binary_mask


@dataclass(frozen=True)
class UnitTopology:
    """Layer-and-unit structural layout of any maskable network."""

    num_layers: int
    units_per_layer: tuple[int, ...]
    unit_prefix: str = "H"

    def __post_init__(self) -> None:
        if self.num_layers <= 0 or len(self.units_per_layer) != self.num_layers:
            raise ValueError(
                f"num_layers={self.num_layers} != len(units_per_layer)={len(self.units_per_layer)}"
            )
        if any(u <= 0 for u in self.units_per_layer):
            raise ValueError(f"All layers must have >= 1 unit, got {self.units_per_layer}")

    @classmethod
    def uniform(
        cls, num_layers: int, units_per_layer: int, *, unit_prefix: str = "H"
    ) -> UnitTopology:
        """Construct a uniform ``num_layers x units_per_layer`` topology (e.g. 12x12 GPT-2)."""
        return cls(
            num_layers=num_layers,
            units_per_layer=(int(units_per_layer),) * int(num_layers),
            unit_prefix=unit_prefix,
        )

    @property
    def num_units(self) -> int:
        return int(sum(self.units_per_layer))

    @property
    def unit_layers(self) -> np.ndarray:
        """1D ``int64`` array mapping flat unit index ``0..N-1`` to layer index ``0..L-1``."""
        return np.concatenate(
            [
                np.full(count, layer, dtype=np.int64)
                for layer, count in enumerate(self.units_per_layer)
            ]
        )

    @property
    def unit_offsets(self) -> np.ndarray:
        """1D ``int64`` array mapping flat unit index ``0..N-1`` to within-layer unit index."""
        return np.concatenate([np.arange(count, dtype=np.int64) for count in self.units_per_layer])

    def to_layer_unit(self, flat_index: int) -> tuple[int, int]:
        """Convert flat unit index ``0..N-1`` to ``(layer, unit_in_layer)``."""
        if not 0 <= flat_index < self.num_units:
            raise IndexError(f"flat_index {flat_index} out of range [0, {self.num_units})")
        cursor = 0
        for layer, count in enumerate(self.units_per_layer):
            if flat_index < cursor + count:
                return layer, flat_index - cursor
            cursor += count
        raise AssertionError("unreachable")

    def to_flat_index(self, layer: int, unit_in_layer: int) -> int:
        """Convert ``(layer, unit_in_layer)`` to flat index ``0..N-1``."""
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.num_layers})")
        if not 0 <= unit_in_layer < self.units_per_layer[layer]:
            raise IndexError(
                f"unit_in_layer {unit_in_layer} out of range [0, {self.units_per_layer[layer]})"
            )
        return int(sum(self.units_per_layer[:layer]) + unit_in_layer)

    def label(self, flat_index: int) -> str:
        """Human-readable label such as ``'L5H5'`` or ``'L3E14'``."""
        layer, sub = self.to_layer_unit(flat_index)
        return f"L{layer}{self.unit_prefix}{sub}"


@dataclass(frozen=True)
class MaskScore:
    """Result of evaluating a single binary mask on one task split."""

    score: float
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationStats:
    """Intact ceiling, all-units-off floor, and batch-to-batch noise SD for one task."""

    intact_score: float
    floor_score: float
    noise_sd: float
    floor_sd: float = 0.0

    @property
    def dynamic_range(self) -> float:
        return float(self.intact_score - self.floor_score)

    @property
    def snr(self) -> float:
        return float(self.dynamic_range / max(self.noise_sd, 1e-12))

    @property
    def normalized_noise_sd(self) -> float:
        if abs(self.dynamic_range) < 1e-12:
            return float("inf")
        return float(self.noise_sd / abs(self.dynamic_range))

    def normalize(self, raw_score: float) -> float:
        """Normalized capability ``R(m) = (S(m) - S_floor) / (S_intact - S_floor)``."""
        if abs(self.dynamic_range) < 1e-12:
            return 0.0
        return float((raw_score - self.floor_score) / self.dynamic_range)

    def raw_for_retention(self, retention: float) -> float:
        """Raw score threshold corresponding to normalized capability ``retention`` (e.g. 0.95)."""
        return float(self.floor_score + retention * self.dynamic_range)


class MaskEvaluator(ABC):
    """Model-agnostic binary mask evaluator: ``{0, 1}^N -> MaskScore`` (higher score is better)."""

    topology: UnitTopology
    task_name: str

    @property
    def num_units(self) -> int:
        return self.topology.num_units

    def validate_mask(self, mask: np.ndarray) -> np.ndarray:
        return validate_binary_mask(mask, self.num_units)

    @abstractmethod
    def evaluate(self, mask: np.ndarray) -> MaskScore:
        """Evaluate a single binary mask of length ``num_units``."""

    def evaluate_batch(self, masks: np.ndarray) -> list[MaskScore]:
        """Evaluate a batch of masks of shape ``(M, num_units)`` in row order."""
        arr = np.asarray(masks)
        if arr.ndim != 2 or arr.shape[1] != self.num_units:
            raise ValueError(
                f"Expected 2D masks array of shape (M, {self.num_units}), got {arr.shape}"
            )
        return [self.evaluate(arr[idx]) for idx in range(arr.shape[0])]

    def score(self, mask: np.ndarray) -> float:
        """Convenience scalar score (higher is better)."""
        return float(self.evaluate(mask).score)

    def all_on_mask(self) -> np.ndarray:
        return np.ones(self.num_units, dtype=np.int8)

    def all_off_mask(self) -> np.ndarray:
        return np.zeros(self.num_units, dtype=np.int8)
