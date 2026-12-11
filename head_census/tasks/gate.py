"""Step 0 Noise-Floor Gate: measure intact score, all-off floor, and 10-batch noise SD."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore
from head_census.tasks.splits import TaskBatchSplit


@dataclass(frozen=True)
class Step0GateReport:
    """Noise-floor gate measurement across 10 fresh disjoint batches + Batch A calibration."""

    task_name: str
    passed: bool
    min_snr_required: float
    noise_calibration: CalibrationStats
    batch_a_calibration: CalibrationStats
    intact_batch_scores: tuple[float, ...]
    floor_batch_scores: tuple[float, ...]
    batch_a_intact: MaskScore
    batch_a_floor_mean: MaskScore
    batch_a_floor_zero: MaskScore | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "passed": self.passed,
            "min_snr_required": self.min_snr_required,
            "noise_intact_mean": self.noise_calibration.intact_score,
            "noise_intact_sd": self.noise_calibration.noise_sd,
            "noise_floor_mean": self.noise_calibration.floor_score,
            "noise_floor_sd": self.noise_calibration.floor_sd,
            "dynamic_range": self.noise_calibration.dynamic_range,
            "snr": self.noise_calibration.snr,
            "normalized_noise_sd": self.noise_calibration.normalized_noise_sd,
            "intact_batch_scores": list(self.intact_batch_scores),
            "floor_batch_scores": list(self.floor_batch_scores),
            "batch_a_intact": {
                "score": self.batch_a_intact.score,
                "metrics": self.batch_a_intact.metrics,
            },
            "batch_a_floor_mean_ablation": {
                "score": self.batch_a_floor_mean.score,
                "metrics": self.batch_a_floor_mean.metrics,
            },
            "batch_a_floor_zero_ablation": (
                None
                if self.batch_a_floor_zero is None
                else {
                    "score": self.batch_a_floor_zero.score,
                    "metrics": self.batch_a_floor_zero.metrics,
                }
            ),
        }


def run_step0_noise_gate[BatchT](
    splits: TaskBatchSplit[BatchT],
    evaluator_factory: Callable[[BatchT], MaskEvaluator],
    *,
    min_snr: float = 10.0,
    zero_mode_floor_fn: Callable[[BatchT], MaskScore] | None = None,
) -> Step0GateReport:
    """Measure intact vs all-off floor across ``splits.noise_batches`` and gate Stage 1 on SNR."""
    if len(splits.noise_batches) < 2:
        raise ValueError(
            f"Step 0 gate requires >= 2 noise batches, got {len(splits.noise_batches)}"
        )

    intact_scores: list[float] = []
    floor_scores: list[float] = []
    for nb in splits.noise_batches:
        ev = evaluator_factory(nb)
        intact_scores.append(ev.evaluate(ev.all_on_mask()).score)
        floor_scores.append(ev.evaluate(ev.all_off_mask()).score)

    intact_arr = np.asarray(intact_scores, dtype=np.float64)
    floor_arr = np.asarray(floor_scores, dtype=np.float64)
    noise_sd = float(np.std(intact_arr, ddof=1))
    floor_sd = float(np.std(floor_arr, ddof=1))
    noise_cal = CalibrationStats(
        intact_score=float(np.mean(intact_arr)),
        floor_score=float(np.mean(floor_arr)),
        noise_sd=noise_sd,
        floor_sd=floor_sd,
    )

    ev_a = evaluator_factory(splits.batch_a)
    a_intact = ev_a.evaluate(ev_a.all_on_mask())
    a_floor = ev_a.evaluate(ev_a.all_off_mask())
    a_floor_zero = None if zero_mode_floor_fn is None else zero_mode_floor_fn(splits.batch_a)

    batch_a_cal = CalibrationStats(
        intact_score=a_intact.score,
        floor_score=a_floor.score,
        noise_sd=noise_sd,
        floor_sd=floor_sd,
    )

    passed = (
        noise_cal.dynamic_range > 0.0
        and batch_a_cal.dynamic_range > 0.0
        and noise_cal.snr >= min_snr
    )
    return Step0GateReport(
        task_name=splits.task_name,
        passed=passed,
        min_snr_required=float(min_snr),
        noise_calibration=noise_cal,
        batch_a_calibration=batch_a_cal,
        intact_batch_scores=tuple(float(x) for x in intact_scores),
        floor_batch_scores=tuple(float(x) for x in floor_scores),
        batch_a_intact=a_intact,
        batch_a_floor_mean=a_floor,
        batch_a_floor_zero=a_floor_zero,
    )
