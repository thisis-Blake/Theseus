"""Stage 1 model-agnostic mask search: MAP-Elites, random control, and clamped knockouts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from head_census.core.archive import MAPElitesArchive
from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore
from head_census.science import (
    active_count,
    asymmetric_bitflip_mutate,
    guild_synergy,
    sample_stratified_random_masks,
    uniform_crossover_binary,
)


@dataclass(frozen=True)
class SearchProgressPoint:
    """Progress snapshot at ``eval_step`` evaluations."""

    eval_step: int
    archive_size: int
    best_score: float
    sparsest_working_units: int | None


@dataclass
class SearchRunResult:
    """Output of a Stage 1 archive search (MAP-Elites or equal-budget random baseline)."""

    method: str
    budget: int
    evaluations_used: int
    archive: MAPElitesArchive
    working_score_threshold: float
    history: list[SearchProgressPoint] = field(default_factory=list)


@dataclass(frozen=True)
class BackupLink:
    """Directed compensatory link discovered on Batch A when ``clamped_set`` was knocked out."""

    source_unit: int
    clamped_set: tuple[int, ...]
    backup_unit: int
    recovered_retention: float
    marginal_drop: float


@dataclass
class Stage1Candidates:
    """Frozen Stage 1 ecological role hypotheses produced strictly on Batch A."""

    task_name: str
    working_retention: float
    minimal_working_mask: np.ndarray
    minimal_working_retention: float
    solo_full_retentions: np.ndarray  # length N: R_A(ALL_ON \ {u})
    candidate_keystones: list[int]
    candidate_guilds: list[tuple[int, ...]]
    supporting_units: list[int]
    candidate_unused: list[int]
    unused_simultaneous_retention_a: float
    backup_links: list[BackupLink]
    knockout_evaluations_used: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "working_retention": self.working_retention,
            "minimal_working_units": int(np.sum(self.minimal_working_mask)),
            "minimal_working_indices": np.flatnonzero(self.minimal_working_mask)
            .astype(int)
            .tolist(),
            "minimal_working_retention": self.minimal_working_retention,
            "candidate_keystones": list(self.candidate_keystones),
            "candidate_guilds": [list(g) for g in self.candidate_guilds],
            "supporting_units": list(self.supporting_units),
            "candidate_unused": list(self.candidate_unused),
            "unused_count": len(self.candidate_unused),
            "unused_simultaneous_retention_a": self.unused_simultaneous_retention_a,
            "knockout_evaluations_used": self.knockout_evaluations_used,
            "backup_links": [
                {
                    "source_unit": link.source_unit,
                    "clamped_set": list(link.clamped_set),
                    "backup_unit": link.backup_unit,
                    "recovered_retention": link.recovered_retention,
                    "marginal_drop": link.marginal_drop,
                }
                for link in self.backup_links
            ],
        }


@dataclass(frozen=True)
class StaticOneShotLOOCurvePoint:
    """Performance of the top-k heads ranked by one-shot Batch A single-head LOO drop."""

    k: int
    active_units: tuple[int, ...]
    score_a: float
    retention_a: float
    metrics_a: dict[str, float] = field(default_factory=dict)
    score_b: float | None = None
    retention_b: float | None = None
    metrics_b: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "active_units": list(self.active_units),
            "score_a": self.score_a,
            "retention_a": self.retention_a,
            "metrics_a": dict(self.metrics_a),
            "score_b": self.score_b,
            "retention_b": self.retention_b,
            "metrics_b": None if self.metrics_b is None else dict(self.metrics_b),
        }


@dataclass
class StaticOneShotLOOResult:
    """Static one-shot single-head LOO importance baseline ranked strictly on Batch A."""

    task_name: str
    working_retention: float
    ranked_units: tuple[int, ...]
    solo_drops_a: np.ndarray
    curve: list[StaticOneShotLOOCurvePoint]
    sparsest_working_k_a: int | None
    matched_k_points: dict[int, StaticOneShotLOOCurvePoint]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "static_one_shot_loo",
            "task_name": self.task_name,
            "working_retention": self.working_retention,
            "ranked_units": list(self.ranked_units),
            "solo_drops_a": [float(x) for x in self.solo_drops_a],
            "sparsest_working_k_a": self.sparsest_working_k_a,
            "matched_k_points": {str(k): pt.to_dict() for k, pt in self.matched_k_points.items()},
            "curve": [pt.to_dict() for pt in self.curve],
        }


@dataclass(frozen=True)
class SequentialBackwardGreedyPoint:
    """One step on the true Sequential Backward Greedy elimination curve."""

    k: int
    active_units: tuple[int, ...]
    dropped_unit: int | None
    score_a: float
    retention_a: float
    metrics_a: dict[str, float] = field(default_factory=dict)
    score_b: float | None = None
    retention_b: float | None = None
    metrics_b: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "active_units": list(self.active_units),
            "dropped_unit": self.dropped_unit,
            "score_a": self.score_a,
            "retention_a": self.retention_a,
            "metrics_a": dict(self.metrics_a),
            "score_b": self.score_b,
            "retention_b": self.retention_b,
            "metrics_b": None if self.metrics_b is None else dict(self.metrics_b),
        }


@dataclass
class SequentialBackwardGreedyResult:
    """True Sequential Backward Greedy elimination: drop least-harmful remaining head & re-eval."""

    task_name: str
    working_retention: float
    elimination_order: tuple[int, ...]  # first dropped -> last dropped (reverse = importance rank)
    curve: list[SequentialBackwardGreedyPoint]  # ordered by k = 0 .. N
    sparsest_working_k_a: int | None
    matched_k_points: dict[int, SequentialBackwardGreedyPoint]
    evaluations_used_a: int
    evaluations_used_b: int

    def mask_at_k(self, k: int, num_units: int) -> np.ndarray:
        pt = next((p for p in self.curve if p.k == k), None)
        if pt is None:
            raise KeyError(f"k={k} not found on sequential backward greedy curve")
        m = np.zeros(num_units, dtype=np.int8)
        if pt.active_units:
            m[list(pt.active_units)] = 1
        return m

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "sequential_backward_greedy",
            "task_name": self.task_name,
            "working_retention": self.working_retention,
            "elimination_order": list(self.elimination_order),
            "sparsest_working_k_a": self.sparsest_working_k_a,
            "evaluations_used_a": self.evaluations_used_a,
            "evaluations_used_b": self.evaluations_used_b,
            "matched_k_points": {str(k): pt.to_dict() for k, pt in self.matched_k_points.items()},
            "curve": [pt.to_dict() for pt in self.curve],
        }


def top_k_mask_from_ranking(
    ranked_units: Sequence[int],
    k: int,
    num_units: int,
) -> np.ndarray:
    """Build a binary mask keeping the first ``k`` units in ``ranked_units`` active."""
    if not 0 <= k <= num_units:
        raise ValueError(f"k={k} out of range [0, {num_units}]")
    mask = np.zeros(num_units, dtype=np.int8)
    if k > 0:
        mask[list(ranked_units[:k])] = 1
    return mask


def static_one_shot_loo(
    evaluator_a: MaskEvaluator,
    calibration_a: CalibrationStats,
    *,
    working_retention: float = 0.95,
    solo_drops_a: np.ndarray | None = None,
    evaluator_b: MaskEvaluator | None = None,
    calibration_b: CalibrationStats | None = None,
    eval_k_on_b: Sequence[int] | None = None,
    evaluate_full_curve_a: bool = True,
    evaluate_full_curve_b: bool = False,
) -> StaticOneShotLOOResult:
    """Rank all N units once by solo LOO drop on Batch A, then evaluate top-k prefixes.

    Note: This is the static one-shot LOO baseline (formerly mislabeled ``run_greedy_loo_baseline``).
    For true iterative backward elimination, use ``run_sequential_backward_greedy``.
    """
    num_units = evaluator_a.num_units
    if solo_drops_a is None:
        solo_masks: list[np.ndarray] = []
        for u in range(num_units):
            m = evaluator_a.all_on_mask()
            m[u] = 0
            solo_masks.append(m)
        solo_scores_a = evaluator_a.evaluate_batch(np.stack(solo_masks, axis=0))
        drops_a = np.asarray(
            [1.0 - calibration_a.normalize(ms.score) for ms in solo_scores_a], dtype=np.float64
        )
    else:
        drops_a = np.asarray(solo_drops_a, dtype=np.float64)
        if drops_a.shape != (num_units,):
            raise ValueError(f"Expected solo_drops_a of shape ({num_units},), got {drops_a.shape}")

    # Deterministic descending sort by solo drop (tie-break by ascending unit index)
    order = np.lexsort((np.arange(num_units, dtype=np.int64), -drops_a))
    ranked_units = tuple(int(u) for u in order)

    req_ks_b = sorted({int(k) for k in (eval_k_on_b or ()) if 0 <= int(k) <= num_units})
    if evaluate_full_curve_a:
        ks_a = list(range(num_units + 1))
    else:
        ks_a = sorted({0, num_units, *req_ks_b})

    masks_a = [top_k_mask_from_ranking(ranked_units, k, num_units) for k in ks_a]
    scores_a = evaluator_a.evaluate_batch(np.stack(masks_a, axis=0))
    score_a_by_k = {
        k: (ms.score, calibration_a.normalize(ms.score), dict(ms.metrics))
        for k, ms in zip(ks_a, scores_a, strict=True)
    }

    sparsest_k_a: int | None = None
    for k in sorted(ks_a):
        if score_a_by_k[k][1] >= working_retention:
            sparsest_k_a = k
            break

    ks_to_eval_b = set(req_ks_b)
    if sparsest_k_a is not None and evaluator_b is not None:
        ks_to_eval_b.add(sparsest_k_a)
    if evaluate_full_curve_b and evaluator_b is not None:
        ks_to_eval_b.update(ks_a)

    score_b_by_k: dict[int, tuple[float, float, dict[str, float]]] = {}
    if evaluator_b is not None and ks_to_eval_b:
        if calibration_b is None:
            raise ValueError("calibration_b must be provided when evaluator_b is set.")
        ks_b_sorted = sorted(ks_to_eval_b)
        masks_b = [top_k_mask_from_ranking(ranked_units, k, num_units) for k in ks_b_sorted]
        scores_b = evaluator_b.evaluate_batch(np.stack(masks_b, axis=0))
        score_b_by_k = {
            k: (ms.score, calibration_b.normalize(ms.score), dict(ms.metrics))
            for k, ms in zip(ks_b_sorted, scores_b, strict=True)
        }

    curve: list[StaticOneShotLOOCurvePoint] = []
    point_by_k: dict[int, StaticOneShotLOOCurvePoint] = {}
    for k in sorted(ks_a):
        sc_a, ret_a, met_a = score_a_by_k[k]
        b_entry = score_b_by_k.get(k)
        pt = StaticOneShotLOOCurvePoint(
            k=k,
            active_units=tuple(ranked_units[:k]),
            score_a=float(sc_a),
            retention_a=float(ret_a),
            metrics_a=met_a,
            score_b=None if b_entry is None else float(b_entry[0]),
            retention_b=None if b_entry is None else float(b_entry[1]),
            metrics_b=None if b_entry is None else b_entry[2],
        )
        curve.append(pt)
        point_by_k[k] = pt

    matched_ks = set(req_ks_b)
    if sparsest_k_a is not None and evaluator_b is not None:
        matched_ks.add(sparsest_k_a)
    matched_k_points = {k: point_by_k[k] for k in sorted(matched_ks) if k in point_by_k}
    return StaticOneShotLOOResult(
        task_name=evaluator_a.task_name,
        working_retention=float(working_retention),
        ranked_units=ranked_units,
        solo_drops_a=drops_a,
        curve=curve,
        sparsest_working_k_a=sparsest_k_a,
        matched_k_points=matched_k_points,
    )


def run_sequential_backward_greedy(
    evaluator_a: MaskEvaluator,
    calibration_a: CalibrationStats,
    *,
    working_retention: float = 0.95,
    evaluator_b: MaskEvaluator | None = None,
    calibration_b: CalibrationStats | None = None,
    eval_k_on_b: Sequence[int] | None = None,
    evaluate_full_curve_b: bool = True,
) -> SequentialBackwardGreedyResult:
    """True Sequential Backward Greedy elimination on Batch A, scored out-of-sample on Batch B.

    Starts from ``ALL_ON`` (``k = N``). At each step, evaluates removing every currently active
    unit ``u`` from the current mask on Batch A, permanently drops the single least-harmful unit
    (highest remaining Batch A score; deterministic tie-break by smallest unit index), and repeats
    down to ``k = 0``. Unlike ``static_one_shot_loo``, dropping one member of a backup group
    immediately updates the marginal cost of its surviving partners on the next iteration.
    """
    num_units = evaluator_a.num_units
    current = evaluator_a.all_on_mask()
    evals_a = 0

    all_on_ms = evaluator_a.evaluate(current)
    evals_a += 1

    # Record points indexed by k (from N down to 0)
    raw_by_k: dict[int, tuple[tuple[int, ...], int | None, MaskScore]] = {
        num_units: (tuple(range(num_units)), None, all_on_ms)
    }
    elimination_order: list[int] = []

    for k in range(num_units, 0, -1):
        active = np.flatnonzero(current).astype(int).tolist()
        if len(active) == 1:
            last_u = active[0]
            current[last_u] = 0
            ms_zero = evaluator_a.evaluate(current)
            evals_a += 1
            elimination_order.append(last_u)
            raw_by_k[0] = ((), last_u, ms_zero)
            break

        cand_masks: list[np.ndarray] = []
        for u in active:
            m = current.copy()
            m[u] = 0
            cand_masks.append(m)
        cand_scores = evaluator_a.evaluate_batch(np.stack(cand_masks, axis=0))
        evals_a += len(cand_masks)

        # Pick the drop leaving the HIGHEST Batch A score (least harmful); tie-break smallest u
        best_idx = 0
        best_score = float(cand_scores[0].score)
        for idx in range(1, len(active)):
            sc = float(cand_scores[idx].score)
            if sc > best_score + 1e-12:
                best_score = sc
                best_idx = idx
        drop_u = active[best_idx]
        drop_ms = cand_scores[best_idx]

        current[drop_u] = 0
        elimination_order.append(drop_u)
        rem_units = tuple(int(u) for u in np.flatnonzero(current))
        raw_by_k[k - 1] = (rem_units, drop_u, drop_ms)

    sparsest_k_a: int | None = None
    for k in range(num_units + 1):
        ret_a = calibration_a.normalize(raw_by_k[k][2].score)
        if ret_a >= working_retention:
            sparsest_k_a = k
            break

    req_ks_b = {int(k) for k in (eval_k_on_b or ()) if 0 <= int(k) <= num_units}
    if sparsest_k_a is not None and evaluator_b is not None:
        req_ks_b.add(sparsest_k_a)

    ks_to_eval_b = set(req_ks_b)
    if evaluate_full_curve_b and evaluator_b is not None:
        ks_to_eval_b.update(range(num_units + 1))

    score_b_by_k: dict[int, tuple[float, float, dict[str, float]]] = {}
    evals_b = 0
    if evaluator_b is not None and ks_to_eval_b:
        if calibration_b is None:
            raise ValueError("calibration_b must be provided when evaluator_b is set.")
        ks_b_sorted = sorted(ks_to_eval_b)
        masks_b: list[np.ndarray] = []
        for k in ks_b_sorted:
            m = np.zeros(num_units, dtype=np.int8)
            active_k = raw_by_k[k][0]
            if active_k:
                m[list(active_k)] = 1
            masks_b.append(m)
        scores_b = evaluator_b.evaluate_batch(np.stack(masks_b, axis=0))
        evals_b = len(masks_b)
        score_b_by_k = {
            k: (ms.score, calibration_b.normalize(ms.score), dict(ms.metrics))
            for k, ms in zip(ks_b_sorted, scores_b, strict=True)
        }

    curve: list[SequentialBackwardGreedyPoint] = []
    point_by_k: dict[int, SequentialBackwardGreedyPoint] = {}
    for k in range(num_units + 1):
        act_u, dropped_u, ms_a = raw_by_k[k]
        b_entry = score_b_by_k.get(k)
        pt = SequentialBackwardGreedyPoint(
            k=k,
            active_units=act_u,
            dropped_unit=dropped_u,
            score_a=float(ms_a.score),
            retention_a=float(calibration_a.normalize(ms_a.score)),
            metrics_a=dict(ms_a.metrics),
            score_b=None if b_entry is None else float(b_entry[0]),
            retention_b=None if b_entry is None else float(b_entry[1]),
            metrics_b=None if b_entry is None else b_entry[2],
        )
        curve.append(pt)
        point_by_k[k] = pt

    matched_k_points = {k: point_by_k[k] for k in sorted(req_ks_b) if k in point_by_k}
    return SequentialBackwardGreedyResult(
        task_name=evaluator_a.task_name,
        working_retention=float(working_retention),
        elimination_order=tuple(elimination_order),
        curve=curve,
        sparsest_working_k_a=sparsest_k_a,
        matched_k_points=matched_k_points,
        evaluations_used_a=evals_a,
        evaluations_used_b=evals_b,
    )


def run_random_mask_baseline(
    evaluator: MaskEvaluator,
    calibration: CalibrationStats,
    *,
    budget: int,
    rng: np.random.Generator,
    working_retention: float = 0.95,
    num_depth_bins: int = 6,
    batch_size: int = 32,
    log_every: int = 128,
) -> SearchRunResult:
    """Equal-budget stratified random-mask control scored into an identical MAP-Elites grid."""
    if budget < 2:
        raise ValueError(f"budget must be >= 2, got {budget}")
    archive = MAPElitesArchive(evaluator.topology, num_depth_bins=num_depth_bins)
    min_work_score = calibration.raw_for_retention(working_retention)

    anchors = np.stack([evaluator.all_on_mask(), evaluator.all_off_mask()], axis=0)
    remaining = budget - 2
    if remaining > 0:
        rand_masks = sample_stratified_random_masks(remaining, evaluator.num_units, rng)
        all_masks = np.concatenate([anchors, rand_masks], axis=0)
    else:
        all_masks = anchors

    history: list[SearchProgressPoint] = []
    evals = 0
    best_score = float("-inf")
    for start in range(0, all_masks.shape[0], batch_size):
        chunk = all_masks[start : start + batch_size]
        scores = evaluator.evaluate_batch(chunk)
        for idx, ms in enumerate(scores):
            evals += 1
            archive.offer(chunk[idx], ms, eval_step=evals)
            if ms.score > best_score:
                best_score = ms.score
            if evals == budget or evals % log_every == 0:
                sw = archive.sparsest_working(min_work_score)
                history.append(
                    SearchProgressPoint(
                        eval_step=evals,
                        archive_size=len(archive),
                        best_score=best_score,
                        sparsest_working_units=None if sw is None else sw.active_units,
                    )
                )

    return SearchRunResult(
        method="random_stratified",
        budget=budget,
        evaluations_used=evals,
        archive=archive,
        working_score_threshold=min_work_score,
        history=history,
    )


def run_map_elites_search(
    evaluator: MaskEvaluator,
    calibration: CalibrationStats,
    *,
    budget: int,
    rng: np.random.Generator,
    working_retention: float = 0.95,
    num_depth_bins: int = 6,
    init_fraction: float = 0.15,
    batch_size: int = 32,
    log_every: int = 128,
) -> SearchRunResult:
    """Run MAP-Elites mask search over ``(active_units, depth_center)`` on Batch A."""
    if budget < 4:
        raise ValueError(f"budget must be >= 4, got {budget}")
    archive = MAPElitesArchive(evaluator.topology, num_depth_bins=num_depth_bins)
    num_units = evaluator.num_units
    min_work_score = calibration.raw_for_retention(working_retention)

    seen: set[bytes] = set()
    history: list[SearchProgressPoint] = []
    evals = 0
    best_score = float("-inf")

    def evaluate_and_record(candidates: np.ndarray) -> None:
        nonlocal evals, best_score
        scores = evaluator.evaluate_batch(candidates)
        for idx, ms in enumerate(scores):
            evals += 1
            archive.offer(candidates[idx], ms, eval_step=evals)
            if ms.score > best_score:
                best_score = ms.score
            if evals == budget or evals % log_every == 0:
                sw = archive.sparsest_working(min_work_score)
                history.append(
                    SearchProgressPoint(
                        eval_step=evals,
                        archive_size=len(archive),
                        best_score=best_score,
                        sparsest_working_units=None if sw is None else sw.active_units,
                    )
                )

    # Phase A: Seed archive with all-on, all-off, and stratified random masks (half sparse-biased).
    init_budget = min(budget, max(16, int(round(budget * init_fraction))))
    seed_rows: list[np.ndarray] = []
    for fixed in (evaluator.all_on_mask(), evaluator.all_off_mask()):
        seen.add(fixed.tobytes())
        seed_rows.append(fixed)

    sparse_cap = max(2, num_units // 3)
    while len(seed_rows) < init_budget:
        use_sparse = rng.random() < 0.5
        cand = sample_stratified_random_masks(
            1,
            num_units,
            rng,
            min_active=1,
            max_active=sparse_cap if use_sparse else num_units,
        )[0]
        key = cand.tobytes()
        if key not in seen:
            seen.add(key)
            seed_rows.append(cand)
        elif len(seen) >= (1 << min(num_units, 20)):
            seed_rows.append(cand)

    init_arr = np.stack(seed_rows, axis=0)
    for start in range(0, init_arr.shape[0], batch_size):
        evaluate_and_record(init_arr[start : start + batch_size])

    # Phase B: Quality-diversity variation (crossover, pruning-biased mutation, niche swaps).
    while evals < budget:
        step_n = min(batch_size, budget - evals)
        working_elites = [e for e in archive.entries() if e.score >= min_work_score]
        working_elites.sort(key=lambda e: e.active_units)
        frontier_pool = working_elites[: max(4, min(16, len(working_elites)))]

        offspring: list[np.ndarray] = []
        for _ in range(step_n):
            child: np.ndarray | None = None
            for _retry in range(10):
                mode_draw = rng.random()
                if frontier_pool and rng.random() < 0.45:
                    p1 = frontier_pool[int(rng.integers(0, len(frontier_pool)))].mask
                else:
                    p1 = archive.sample_elites(1, rng)[0].mask

                k_active = max(1, active_count(p1))
                k_inactive = max(1, num_units - k_active)

                if mode_draw < 0.45 and len(archive) >= 2:
                    p2 = archive.sample_elites(1, rng)[0].mask
                    if frontier_pool and rng.random() < 0.35:
                        p2_f = frontier_pool[int(rng.integers(0, len(frontier_pool)))].mask
                        crossed = (p1 & p2_f).astype(np.int8)
                    else:
                        crossed = uniform_crossover_binary(p1, p2, rng)
                    child = asymmetric_bitflip_mutate(
                        crossed,
                        p_off=1.2 / max(1, active_count(crossed)),
                        p_on=1.0 / max(1, num_units - active_count(crossed)),
                        rng=rng,
                    )
                elif mode_draw < 0.85:
                    # Multi-scale pruning: geometric block drop when dense, fine drop when sparse
                    if k_active > 24 and rng.random() < 0.55:
                        p_drop = float(rng.uniform(0.08, 0.24))
                        child = asymmetric_bitflip_mutate(
                            p1,
                            p_off=p_drop,
                            p_on=min(0.3, 0.5 / k_inactive),
                            rng=rng,
                        )
                    else:
                        drop_expected = float(rng.uniform(1.0, 2.8))
                        add_expected = float(rng.uniform(0.0, 0.5))
                        child = asymmetric_bitflip_mutate(
                            p1,
                            p_off=min(0.9, drop_expected / k_active),
                            p_on=min(0.5, add_expected / k_inactive),
                            rng=rng,
                        )
                else:
                    # Depth-shifting swap mutation: drop ~1.5 heads, add ~1.5 heads
                    child = asymmetric_bitflip_mutate(
                        p1,
                        p_off=min(0.9, 1.5 / k_active),
                        p_on=min(0.9, 1.5 / k_inactive),
                        rng=rng,
                    )

                key = child.tobytes()
                if key not in seen:
                    seen.add(key)
                    break
            assert child is not None
            offspring.append(child)

        evaluate_and_record(np.stack(offspring, axis=0))

    return SearchRunResult(
        method="map_elites",
        budget=budget,
        evaluations_used=evals,
        archive=archive,
        working_score_threshold=min_work_score,
        history=history,
    )


class ClampedKnockoutExplorer:
    """Stage 1 Direct Backup & Keystone Explorer operating strictly on Batch A.

    Protocol:
    1. Refine the sparsest working archive mask into a strictly minimal working skeleton ``m*``
       where ``R_A(m*) >= working_retention`` and removing any ``h in m*`` drops below threshold.
    2. Measure full-network single-unit retentions ``R_A(ALL_ON \\ {u})`` for all ``N`` units.
    3. For each active unit ``h in m*``, clamp ``C = {h}`` OFF and run a fast clamped recovery
       search (plus compensatory full-network synergy check when ``ALL_ON \\ C`` still survives)
       to grow candidate backup guilds ``C`` of size ``k >= 2`` or flag irreplaceable keystones.
    4. Deduplicate/trim candidate guilds on Batch A and identify the simultaneous Unused set ``U``.
    """

    def __init__(
        self,
        evaluator_a: MaskEvaluator,
        calibration_a: CalibrationStats,
        *,
        working_retention: float = 0.95,
        survive_retention: float = 0.70,
        keystone_drop_threshold: float = 0.08,
        synergy_threshold: float = 0.03,
        min_solo_recovery: float = 0.025,
        knockout_search_budget: int = 56,
        max_guild_size: int = 6,
        synergy_candidate_cap: int = 48,
    ) -> None:
        self.evaluator = evaluator_a
        self.calibration = calibration_a
        self.working_retention = float(working_retention)
        self.survive_retention = float(survive_retention)
        self.keystone_drop_threshold = float(keystone_drop_threshold)
        self.synergy_threshold = float(synergy_threshold)
        self.min_solo_recovery = float(min_solo_recovery)
        self.knockout_search_budget = int(knockout_search_budget)
        self.max_guild_size = int(max_guild_size)
        self.synergy_candidate_cap = int(synergy_candidate_cap)
        self._cache: dict[bytes, MaskScore] = {}
        self.evals_used = 0

    def _eval_one(self, mask: np.ndarray) -> MaskScore:
        checked = self.evaluator.validate_mask(mask)
        key = checked.tobytes()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        res = self.evaluator.evaluate(checked)
        self._cache[key] = res
        self.evals_used += 1
        return res

    def _eval_many(self, masks: list[np.ndarray] | np.ndarray) -> list[MaskScore]:
        rows = [self.evaluator.validate_mask(m) for m in masks]
        if not rows:
            return []
        missing_idx: list[int] = []
        missing_rows: list[np.ndarray] = []
        seen_batch: dict[bytes, int] = {}
        out: list[MaskScore | None] = [None] * len(rows)

        for idx, r in enumerate(rows):
            key = r.tobytes()
            if key in self._cache:
                out[idx] = self._cache[key]
            elif key in seen_batch:
                pass
            else:
                seen_batch[key] = len(missing_rows)
                missing_idx.append(idx)
                missing_rows.append(r)

        if missing_rows:
            arr = np.stack(missing_rows, axis=0)
            scored = self.evaluator.evaluate_batch(arr)
            self.evals_used += len(missing_rows)
            for r, ms in zip(missing_rows, scored, strict=True):
                self._cache[r.tobytes()] = ms

        return [self._cache[r.tobytes()] for r in rows]

    def _retention(self, mask: np.ndarray) -> float:
        return self.calibration.normalize(self._eval_one(mask).score)

    def _retentions_many(self, masks: list[np.ndarray]) -> list[float]:
        return [self.calibration.normalize(ms.score) for ms in self._eval_many(masks)]

    def _prune_to_minimal_working(self, seed_mask: np.ndarray) -> np.ndarray:
        """Greedily drop unnecessary active units on Batch A while keeping ``R_A >= threshold``."""
        current = self.evaluator.validate_mask(seed_mask).copy()
        if self._retention(current) < self.working_retention:
            current = self.evaluator.all_on_mask()

        while True:
            active_indices = np.flatnonzero(current).tolist()
            if not active_indices:
                break
            drop_masks: list[np.ndarray] = []
            for u in active_indices:
                m = current.copy()
                m[u] = 0
                drop_masks.append(m)
            rets = self._retentions_many(drop_masks)
            passing = [
                (rets[i], active_indices[i])
                for i in range(len(active_indices))
                if rets[i] >= self.working_retention
            ]
            if not passing:
                break
            # Drop the most harmless units first; try batching top harmless drops simultaneously
            # with geometric backtracking so large N (e.g. 1,024 MoE experts) prunes quickly.
            passing.sort(key=lambda pair: -pair[0])
            if len(passing) >= 4:
                chunk_n = max(2, len(passing) // 2)
                batched_ok = False
                while chunk_n >= 2:
                    batch_try = current.copy()
                    for _, u in passing[:chunk_n]:
                        batch_try[u] = 0
                    if self._retention(batch_try) >= self.working_retention:
                        current = batch_try
                        batched_ok = True
                        break
                    chunk_n //= 2
                if batched_ok:
                    continue
            best_u = passing[0][1]
            current[best_u] = 0
        return current

    def _clamped_recovery_search(
        self,
        base_mask: np.ndarray,
        clamped_set: tuple[int, ...],
        archive: MAPElitesArchive,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float]:
        """Fast Batch A search with ``clamped_set`` forced to 0; returns ``(mask, retention)``."""
        num_units = self.evaluator.num_units
        clamped_arr = np.asarray(clamped_set, dtype=np.int64)
        clamp_bool = np.zeros(num_units, dtype=bool)
        clamp_bool[clamped_arr] = True

        # 1. Always evaluate ALL_ON \ clamped_set and archive elites already satisfying clamped=0
        all_but_clamped = self.evaluator.all_on_mask()
        all_but_clamped[clamped_arr] = 0

        base_clamped = base_mask.copy()
        base_clamped[clamped_arr] = 0

        seed_candidates: list[np.ndarray] = [all_but_clamped, base_clamped]
        compatible_elites_sorted = sorted(
            [e for e in archive.entries() if not np.any(e.mask[clamped_arr] == 1)],
            key=lambda e: -e.score,
        )
        for entry in compatible_elites_sorted[:16]:
            seed_candidates.append(entry.mask.copy())

        # 2. Direct 1-unit backup probe around base_clamped (crucial for 1-for-1 backup swaps!)
        inactive_available = np.flatnonzero((base_clamped == 0) & (~clamp_bool))
        probe_budget = min(len(inactive_available), max(24, self.knockout_search_budget // 2))
        if len(inactive_available) <= probe_budget:
            chosen_probes = inactive_available
        else:
            # Prioritize units near the clamped units' layers + uniform coverage
            clamped_layers = set(int(self.evaluator.topology.unit_layers[u]) for u in clamped_set)
            unit_layers = self.evaluator.topology.unit_layers
            near = [
                int(u)
                for u in inactive_available
                if any(abs(int(unit_layers[u]) - cl) <= 2 for cl in clamped_layers)
            ]
            far = [int(u) for u in inactive_available if int(u) not in set(near)]
            rng.shuffle(near)
            rng.shuffle(far)
            chosen_probes = np.asarray((near + far)[:probe_budget], dtype=np.int64)

        for u in chosen_probes:
            m = base_clamped.copy()
            m[int(u)] = 1
            seed_candidates.append(m)

        rets = self._retentions_many(seed_candidates)
        # Prefer working masks (>= working_retention) that activate the fewest extra units
        best_idx = int(np.argmax(rets))
        best_mask = seed_candidates[best_idx].copy()
        best_ret = float(rets[best_idx])

        working_found = [
            (seed_candidates[i], rets[i])
            for i in range(len(seed_candidates))
            if rets[i] >= self.working_retention
        ]
        if working_found:
            sparse_best = min(working_found, key=lambda pair: (active_count(pair[0]), -pair[1]))
            if active_count(sparse_best[0]) <= active_count(base_clamped) + 2:
                return sparse_best[0].copy(), float(sparse_best[1])
            best_mask, best_ret = sparse_best[0].copy(), float(sparse_best[1])

        # 3. Fast evolutionary search for remaining knockout_search_budget
        rem = max(0, self.knockout_search_budget - len(seed_candidates))
        pop_order = np.argsort(rets)[::-1][:12]
        pool_masks = [seed_candidates[int(i)].copy() for i in pop_order]
        pool_rets = [float(rets[int(i)]) for i in pop_order]

        step_batch = 16
        done = 0
        while done < rem:
            n_children = min(step_batch, rem - done)
            children: list[np.ndarray] = []
            for _ in range(n_children):
                i1, i2 = (
                    int(rng.integers(0, len(pool_masks))),
                    int(rng.integers(0, len(pool_masks))),
                )
                p1 = pool_masks[i1] if pool_rets[i1] >= pool_rets[i2] else pool_masks[i2]
                if rng.random() < 0.4 and len(pool_masks) >= 2:
                    p2 = pool_masks[int(rng.integers(0, len(pool_masks)))]
                    child = uniform_crossover_binary(p1, p2, rng, clamped_off=clamped_arr)
                else:
                    child = p1.copy()
                k_act = max(1, active_count(child))
                k_inact = max(1, num_units - k_act - len(clamped_set))
                child = asymmetric_bitflip_mutate(
                    child,
                    p_off=min(0.5, 0.8 / k_act),
                    p_on=min(0.8, 1.8 / k_inact),
                    rng=rng,
                    clamped_off=clamped_arr,
                )
                children.append(child)

            c_rets = self._retentions_many(children)
            done += n_children
            for cm, cr in zip(children, c_rets, strict=True):
                pool_masks.append(cm)
                pool_rets.append(float(cr))
                if cr >= self.working_retention:
                    if best_ret < self.working_retention or active_count(cm) < active_count(
                        best_mask
                    ):
                        best_mask, best_ret = cm.copy(), float(cr)
                elif cr > best_ret:
                    best_mask, best_ret = cm.copy(), float(cr)

            # Keep top 16 diverse parents in pool
            order = sorted(
                range(len(pool_masks)),
                key=lambda i: (
                    pool_rets[i] >= self.working_retention,
                    -active_count(pool_masks[i])
                    if pool_rets[i] >= self.working_retention
                    else -999,
                    pool_rets[i],
                ),
                reverse=True,
            )[:16]
            pool_masks = [pool_masks[i] for i in order]
            pool_rets = [pool_rets[i] for i in order]

        return best_mask, best_ret

    def _attribute_backup_partner(
        self,
        recovered_mask: np.ndarray,
        recovered_ret: float,
        minimal_mask: np.ndarray,
        clamped_set: tuple[int, ...],
        solo_full_drops: np.ndarray,
    ) -> tuple[int, float] | None:
        """Identify the top load-bearing backup head in ``recovered_mask`` outside ``clamped``."""
        clamped_s = set(clamped_set)
        newly_on = [
            int(u)
            for u in np.flatnonzero(recovered_mask)
            if int(u) not in clamped_s and minimal_mask[int(u)] == 0
        ]
        # When no unit outside m* was newly activated, the backup partner was ALREADY active inside
        # m*; use compensatory synergy on ALL_ON so we never confuse a serial keystone in m* with a
        # parallel backup partner!
        if not newly_on or len(newly_on) > 24:
            return self._best_compensatory_synergy_partner(clamped_set, solo_full_drops)
        candidates = newly_on

        leave_one_out: list[np.ndarray] = []
        for u in candidates:
            m = recovered_mask.copy()
            m[u] = 0
            leave_one_out.append(m)
        loo_rets = self._retentions_many(leave_one_out)
        marginal_drops = [recovered_ret - r for r in loo_rets]
        best_i = int(np.argmax(marginal_drops))
        if marginal_drops[best_i] <= 1e-4:
            return None
        return candidates[best_i], float(marginal_drops[best_i])

    def _best_compensatory_synergy_partner(
        self,
        clamped_set: tuple[int, ...],
        solo_full_drops: np.ndarray,
        *,
        candidate_cap: int | None = None,
    ) -> tuple[int, float] | None:
        """Find unit ``b`` outside ``clamped_set`` maximizing synergy ``Synergy(b | C)``.

        Only considers units ``b`` that survive solo knockout (``R_A(ALL_ON \\ {b}) >= survive``).
        """
        cap = self.synergy_candidate_cap if candidate_cap is None else int(candidate_cap)
        num_units = self.evaluator.num_units
        clamped_s = set(clamped_set)
        all_but_c = self.evaluator.all_on_mask()
        all_but_c[list(clamped_set)] = 0
        ret_c = self._retention(all_but_c)

        eligible = [
            u
            for u in range(num_units)
            if u not in clamped_s and (1.0 - solo_full_drops[u]) >= self.survive_retention
        ]
        if not eligible:
            return None

        if len(eligible) > cap:
            unit_layers = self.evaluator.topology.unit_layers
            c_layers = {int(unit_layers[u]) for u in clamped_set}
            eligible.sort(
                key=lambda u: (
                    int(unit_layers[u]) in c_layers,
                    any(abs(int(unit_layers[u]) - cl) <= 2 for cl in c_layers),
                    float(solo_full_drops[u]),
                ),
                reverse=True,
            )
            eligible = eligible[:cap]

        pair_masks: list[np.ndarray] = []
        for u in eligible:
            m = all_but_c.copy()
            m[u] = 0
            pair_masks.append(m)
        pair_rets = self._retentions_many(pair_masks)

        best_u: int | None = None
        min_syn_req = max(self.synergy_threshold, 0.045 if len(clamped_set) >= 2 else 0.03)
        best_syn = min_syn_req
        for u, r_cu in zip(eligible, pair_rets, strict=True):
            drop_given_c = ret_c - r_cu
            syn = drop_given_c - float(solo_full_drops[u])
            if syn > best_syn:
                best_syn = syn
                best_u = u
        if best_u is None:
            return None
        return best_u, float(best_syn)

    def _trim_and_validate_guild_on_a(
        self,
        raw_guild: tuple[int, ...],
        solo_full_drops: np.ndarray,
    ) -> tuple[int, ...] | None:
        """Trim non-contributing hitchhikers on Batch A so every member survives and recovers."""
        members = sorted(set(int(u) for u in raw_guild))
        # Filter out any member that breaks survival alone on Batch A (Keystone, not Guild!)
        members = [u for u in members if (1.0 - solo_full_drops[u]) >= self.survive_retention]

        while len(members) >= 2:
            m_drop_all = self.evaluator.all_on_mask()
            m_drop_all[members] = 0
            ret_drop_all = self._retention(m_drop_all)
            joint_drop = 1.0 - ret_drop_all

            keep_one_masks: list[np.ndarray] = []
            for g in members:
                m = m_drop_all.copy()
                m[g] = 1
                keep_one_masks.append(m)
            keep_one_rets = self._retentions_many(keep_one_masks)
            recoveries = [r - ret_drop_all for r in keep_one_rets]

            worst_i = int(np.argmin(recoveries))
            if recoveries[worst_i] < self.min_solo_recovery or len(members) > self.max_guild_size:
                members.pop(worst_i)
                continue

            syn = guild_synergy(
                joint_drop,
                np.asarray([solo_full_drops[g] for g in members], dtype=np.float64),
            )
            if joint_drop < 0.12 or syn <= self.synergy_threshold:
                return None
            return tuple(members)

        return None

    def _deduplicate_guilds_on_a(
        self,
        candidates: list[tuple[int, ...]],
        solo_full_drops: np.ndarray,
    ) -> list[tuple[int, ...]]:
        """Resolve overlapping candidate backup groups via bounded clique/hierarchical clustering.

        Stage A2 fix: replaces unbounded connected-component union-merge (which snowballed IOI
        seed=101 to k=12) with bounded hierarchical merging strictly capped at ``max_guild_size``
        (default k <= 6) requiring strictly higher synergy and verified pairwise cohesion.
        """
        unique_sets: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        for g in candidates:
            trimmed_g = self._trim_and_validate_guild_on_a(tuple(sorted(g)), solo_full_drops)
            if trimmed_g is not None and trimmed_g not in seen:
                seen.add(trimmed_g)
                unique_sets.append(trimmed_g)

        def _synergy_of(group: tuple[int, ...]) -> float:
            m = self.evaluator.all_on_mask()
            m[list(group)] = 0
            j_drop = 1.0 - self._retention(m)
            return guild_synergy(
                j_drop, np.asarray([solo_full_drops[u] for u in group], dtype=np.float64)
            )

        # Bounded agglomerative merge: pick the highest-synergy-gain overlapping pair whose
        # union obeys len(union) <= self.max_guild_size and passes Batch A trim + synergy gain.
        while len(unique_sets) >= 2:
            best_merge: tuple[float, int, int, tuple[int, ...]] | None = None
            syns = [_synergy_of(g) for g in unique_sets]
            for i in range(len(unique_sets)):
                si = set(unique_sets[i])
                for j in range(i + 1, len(unique_sets)):
                    sj = set(unique_sets[j])
                    if not (si & sj):
                        continue
                    union_raw = tuple(sorted(si | sj))
                    if len(union_raw) > self.max_guild_size:
                        continue
                    union_trimmed = self._trim_and_validate_guild_on_a(union_raw, solo_full_drops)
                    if (
                        union_trimmed is None
                        or len(union_trimmed) > self.max_guild_size
                        or len(union_trimmed) < max(len(unique_sets[i]), len(unique_sets[j]))
                    ):
                        continue
                    u_syn = _synergy_of(union_trimmed)
                    gain = u_syn - max(syns[i], syns[j])
                    if gain > 1e-4:
                        if best_merge is None or gain > best_merge[0]:
                            best_merge = (gain, i, j, union_trimmed)
            if best_merge is None:
                break
            _, bi, bj, merged_group = best_merge
            unique_sets[bi] = merged_group
            unique_sets.pop(bj)

        # Score remaining groups by Batch A super-additive synergy and enforce strict disjointness
        scored = [(_synergy_of(g), g) for g in unique_sets]
        scored.sort(key=lambda pair: -pair[0])

        disjoint: list[tuple[int, ...]] = []
        claimed: set[int] = set()
        for _syn, g in scored:
            rem = tuple(u for u in g if u not in claimed)
            if len(rem) < len(g):
                trimmed = self._trim_and_validate_guild_on_a(rem, solo_full_drops)
                if trimmed is None:
                    continue
                g = trimmed
            disjoint.append(g)
            claimed.update(g)

        disjoint.sort(key=lambda g: g[0])
        return disjoint

    def explore(
        self,
        archive: MAPElitesArchive,
        rng: np.random.Generator,
    ) -> Stage1Candidates:
        """Execute full Stage 1 clamped-knockout discovery strictly on Batch A."""
        num_units = self.evaluator.num_units
        min_score = self.calibration.raw_for_retention(self.working_retention)
        sw = archive.sparsest_working(min_score)
        seed_mask = self.evaluator.all_on_mask() if sw is None else sw.mask.copy()

        # 1. Minimal working skeleton m*
        minimal_mask = self._prune_to_minimal_working(seed_mask)
        minimal_ret = self._retention(minimal_mask)

        # 2. Full-network single-unit knockout scan on Batch A
        solo_masks: list[np.ndarray] = []
        for u in range(num_units):
            m = self.evaluator.all_on_mask()
            m[u] = 0
            solo_masks.append(m)
        solo_rets = np.asarray(self._retentions_many(solo_masks), dtype=np.float64)
        solo_drops = 1.0 - solo_rets

        # 3. Clamped knockout trajectories for load-bearing active units in m*
        active_skeleton = np.flatnonzero(minimal_mask).astype(int).tolist()
        skel_loo_masks: list[np.ndarray] = []
        for h in active_skeleton:
            m = minimal_mask.copy()
            m[h] = 0
            skel_loo_masks.append(m)
        skel_loo_rets = self._retentions_many(skel_loo_masks) if skel_loo_masks else []
        skel_drop_by_h = {
            h: float(minimal_ret - r) for h, r in zip(active_skeleton, skel_loo_rets, strict=True)
        }

        # Rank skeleton units by load-bearing impact so primary anchors grow guilds first
        ordered_anchors = sorted(
            active_skeleton,
            key=lambda h: max(skel_drop_by_h[h], float(solo_drops[h])),
            reverse=True,
        )

        backup_links: list[BackupLink] = []
        raw_guilds: list[tuple[int, ...]] = []
        claimed_by_guild: set[int] = set()
        failed_solo_recovery: set[int] = set()
        explored_anchors = 0

        for h in ordered_anchors:
            if h in claimed_by_guild:
                continue
            # If dropping h alone from ALL_ON already breaks survival (< survive_retention),
            # it cannot belong to a guild where every member is harmless alone -> Keystone!
            if solo_rets[h] < self.survive_retention:
                failed_solo_recovery.add(h)
                continue

            if skel_drop_by_h[h] < 0.03 and solo_drops[h] < 0.03:
                continue
            if explored_anchors >= 32:
                break
            explored_anchors += 1

            clamped: list[int] = [h]
            while len(clamped) < self.max_guild_size:
                c_tup = tuple(clamped)
                base_c = minimal_mask.copy()
                base_c[clamped] = 0
                base_c_ret = self._retention(base_c)
                rec_mask, rec_ret = self._clamped_recovery_search(minimal_mask, c_tup, archive, rng)
                substantial_sparse_rec = base_c_ret < 0.85 and rec_ret >= max(
                    0.88, base_c_ret + 0.15
                )
                if rec_ret >= self.working_retention or substantial_sparse_rec:
                    partner = self._attribute_backup_partner(
                        rec_mask, rec_ret, minimal_mask, c_tup, solo_drops
                    )
                    if partner is not None and partner[0] not in clamped:
                        b_unit, marg_drop = partner
                        backup_links.append(
                            BackupLink(
                                source_unit=h,
                                clamped_set=c_tup,
                                backup_unit=b_unit,
                                recovered_retention=rec_ret,
                                marginal_drop=marg_drop,
                            )
                        )
                        clamped.append(b_unit)
                        continue

                # Check full-network compensatory synergy ONLY while ALL_ON \ C still survives!
                all_but_c = self.evaluator.all_on_mask()
                all_but_c[clamped] = 0
                full_ret_c = self._retention(all_but_c)
                if full_ret_c >= self.survive_retention:
                    syn_partner = self._best_compensatory_synergy_partner(c_tup, solo_drops)
                    if syn_partner is not None and syn_partner[0] not in clamped:
                        b_unit, syn_val = syn_partner
                        backup_links.append(
                            BackupLink(
                                source_unit=h,
                                clamped_set=c_tup,
                                backup_unit=b_unit,
                                recovered_retention=full_ret_c,
                                marginal_drop=syn_val,
                            )
                        )
                        clamped.append(b_unit)
                        continue
                break

            if len(clamped) >= 2:
                trimmed = self._trim_and_validate_guild_on_a(tuple(clamped), solo_drops)
                if trimmed is not None:
                    raw_guilds.append(trimmed)
                    claimed_by_guild.update(trimmed)
                else:
                    failed_solo_recovery.add(h)
            else:
                failed_solo_recovery.add(h)

        # 4. Deduplicate overlapping guilds on Batch A
        candidate_guilds = self._deduplicate_guilds_on_a(raw_guilds, solo_drops)
        guild_members = {u for g in candidate_guilds for u in g}

        # 5. Candidate Essential units (Stage A1 single-bar rule):
        # Apply ONE uniform essentiality threshold across ALL units regardless of whether a unit
        # also belongs to a backup group (removes the dual 8pp vs 30pp relabeling bug).
        min_keystone_drop = max(
            self.keystone_drop_threshold,
            3.0 * self.calibration.normalized_noise_sd,
        )
        candidate_keystones = sorted(
            u for u in range(num_units) if solo_drops[u] >= min_keystone_drop
        )
        keystone_set = set(candidate_keystones)

        # 6. Supporting vs Candidate Unused partition
        protected = set(active_skeleton) | guild_members | keystone_set
        unused_candidates = sorted(u for u in range(num_units) if u not in protected)

        # Verify simultaneous ablation of unused_candidates on Batch A holds working_retention
        keep_mask = self.evaluator.all_on_mask()
        keep_mask[unused_candidates] = 0
        unused_ret_a = self._retention(keep_mask)

        # If adding a non-m* guild member slightly interfered with m*, greedily rescue if needed
        while unused_ret_a < self.working_retention and unused_candidates:
            # Test restoring up to 24 unused units to see which restores >= working_retention
            sample_u = unused_candidates[: min(32, len(unused_candidates))]
            restore_masks: list[np.ndarray] = []
            for u in sample_u:
                m = keep_mask.copy()
                m[u] = 1
                restore_masks.append(m)
            r_rets = self._retentions_many(restore_masks)
            best_i = int(np.argmax(r_rets))
            if r_rets[best_i] <= unused_ret_a + 1e-4:
                break
            rescued_u = sample_u[best_i]
            unused_candidates.remove(rescued_u)
            protected.add(rescued_u)
            keep_mask[rescued_u] = 1
            unused_ret_a = float(r_rets[best_i])

        supporting_units = sorted(
            u for u in protected if u not in guild_members and u not in keystone_set
        )

        return Stage1Candidates(
            task_name=self.evaluator.task_name,
            working_retention=self.working_retention,
            minimal_working_mask=minimal_mask,
            minimal_working_retention=minimal_ret,
            solo_full_retentions=solo_rets,
            candidate_keystones=candidate_keystones,
            candidate_guilds=candidate_guilds,
            supporting_units=supporting_units,
            candidate_unused=unused_candidates,
            unused_simultaneous_retention_a=unused_ret_a,
            backup_links=backup_links,
            knockout_evaluations_used=self.evals_used,
        )
