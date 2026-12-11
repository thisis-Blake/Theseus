"""Unit tests for MAP-Elites descriptor math, 2D binning, sparsity preservation, and determinism."""

from __future__ import annotations

import numpy as np
import pytest

from head_census.core.archive import MAPElitesArchive
from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore, UnitTopology
from head_census.core.search import run_map_elites_search
from head_census.science import active_count, count_bin_index, depth_bin_index, depth_center


class _LinearToyEvaluator(MaskEvaluator):
    def __init__(self, topology: UnitTopology, weights: np.ndarray) -> None:
        self.topology = topology
        self.task_name = "toy_linear"
        self._weights = np.asarray(weights, dtype=np.float64)

    def evaluate(self, mask: np.ndarray) -> MaskScore:
        checked = self.validate_mask(mask)
        return MaskScore(score=float(np.dot(checked, self._weights)))


def test_descriptor_formulas_and_bin_boundaries() -> None:
    topo = UnitTopology.uniform(num_layers=12, units_per_layer=12)
    layers = topo.unit_layers

    empty = np.zeros(144, dtype=np.int8)
    assert active_count(empty) == 0
    assert depth_center(empty, layers, 12) == pytest.approx(0.5)

    first_layer_only = np.zeros(144, dtype=np.int8)
    first_layer_only[0] = 1
    assert depth_center(first_layer_only, layers, 12) == pytest.approx(0.0)
    assert depth_bin_index(0.0, 6) == 0

    last_layer_only = np.zeros(144, dtype=np.int8)
    last_layer_only[143] = 1
    assert depth_center(last_layer_only, layers, 12) == pytest.approx(1.0)
    assert depth_bin_index(1.0, 6) == 5

    symmetric = np.zeros(144, dtype=np.int8)
    symmetric[topo.to_flat_index(2, 0)] = 1
    symmetric[topo.to_flat_index(9, 0)] = 1
    assert depth_center(symmetric, layers, 12) == pytest.approx((2 + 9) / (2 * 11))
    assert count_bin_index(0, 144, 145) == 0
    assert count_bin_index(144, 144, 145) == 144


def test_map_elites_archive_elitism_and_exact_sparsity_protection() -> None:
    topo = UnitTopology.uniform(num_layers=6, units_per_layer=4)  # N=24
    archive = MAPElitesArchive(topo, num_depth_bins=6)
    assert archive.capacity == 25 * 6

    # Two 2-head masks in identical depth bin: higher score replaces lower score
    m_low = np.zeros(24, dtype=np.int8)
    m_low[0] = 1
    m_low[1] = 1
    assert archive.offer(m_low, MaskScore(score=0.96), eval_step=1) is True
    assert archive.offer(m_low, MaskScore(score=0.92), eval_step=2) is False

    m_high = np.zeros(24, dtype=np.int8)
    m_high[2] = 1
    m_high[3] = 1
    assert archive.offer(m_high, MaskScore(score=0.97), eval_step=3) is True
    assert len(archive) == 1
    assert archive.get_cell(2, 0).score == pytest.approx(0.97)

    # Denser 5-head mask (0.99) must NOT overwrite sparser 2-head working mask (0.97 >= 0.95)!
    m_dense = np.zeros(24, dtype=np.int8)
    m_dense[:4] = 1
    m_dense[4] = 1
    archive.offer(m_dense, MaskScore(score=0.99), eval_step=4)
    sw = archive.sparsest_working(min_score=0.95)
    assert sw is not None
    assert sw.active_units == 2
    assert sw.score == pytest.approx(0.97)


def test_map_elites_search_seed_determinism() -> None:
    topo = UnitTopology.uniform(num_layers=4, units_per_layer=4)
    weights = np.linspace(0.05, 0.25, topo.num_units)
    ev = _LinearToyEvaluator(topo, weights)
    cal = CalibrationStats(intact_score=float(np.sum(weights)), floor_score=0.0, noise_sd=0.01)

    res1 = run_map_elites_search(
        ev, cal, budget=120, rng=np.random.default_rng(1234), batch_size=16
    )
    res2 = run_map_elites_search(
        ev, cal, budget=120, rng=np.random.default_rng(1234), batch_size=16
    )

    assert res1.archive.to_records() == res2.archive.to_records()
