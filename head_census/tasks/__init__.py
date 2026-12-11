"""Task benchmarks, strict Batch A/B split management, and Step 0 noise-floor gating."""

from __future__ import annotations

from head_census.tasks.gate import Step0GateReport, run_step0_noise_gate
from head_census.tasks.induction import (
    GPT2InductionEvaluator,
    InductionBatch,
    build_induction_splits,
)
from head_census.tasks.ioi import GPT2IOIEvaluator, IOIBatch, build_ioi_splits
from head_census.tasks.prose import GPT2ProseEvaluator, ProseBatch, build_wikitext2_splits
from head_census.tasks.splits import TaskBatchSplit, assert_zero_sequence_overlap

__all__ = [
    "GPT2IOIEvaluator",
    "GPT2InductionEvaluator",
    "GPT2ProseEvaluator",
    "IOIBatch",
    "InductionBatch",
    "ProseBatch",
    "Step0GateReport",
    "TaskBatchSplit",
    "assert_zero_sequence_overlap",
    "build_induction_splits",
    "build_ioi_splits",
    "build_wikitext2_splits",
    "run_step0_noise_gate",
]
