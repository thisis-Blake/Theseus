"""Calibration registries and publication figure builders."""

from __future__ import annotations

from head_census.analytics.calibration import (
    PUBLISHED_INDUCTION_HEADS,
    PUBLISHED_IOI_HEADS,
    evaluate_gpt2_calibration,
)
from head_census.analytics.figures import (
    plot_batch_b_guild_verification,
    plot_cross_task_overlap_map,
    plot_per_task_ecology_maps,
    plot_sparsity_curves,
)

__all__ = [
    "PUBLISHED_INDUCTION_HEADS",
    "PUBLISHED_IOI_HEADS",
    "evaluate_gpt2_calibration",
    "plot_batch_b_guild_verification",
    "plot_cross_task_overlap_map",
    "plot_per_task_ecology_maps",
    "plot_sparsity_curves",
]
