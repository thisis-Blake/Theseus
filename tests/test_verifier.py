"""Unit tests for Stage 1 ClampedKnockoutExplorer and Stage 2 DirectGuildVerifier."""

from __future__ import annotations

import numpy as np

from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore, UnitTopology
from head_census.core.search import ClampedKnockoutExplorer, Stage1Candidates, run_map_elites_search
from head_census.verifier.guild_verifier import DirectGuildVerifier


class _PlantedEcologyEvaluator(MaskEvaluator):
    """Planted 24-unit ecology (6 layers x 4 heads):

    - Keystones: units 0 and 5 (irreplaceable single points of failure).
    - Backup Guild A (k=2, OR-gate): units {2, 3}.
    - Backup Guild B (k=3, soft load-sharing): units {8, 9, 10} (any 2 reach 1.0, any 1 ~0.80).
    - Unused / Dead: all remaining 17 units (tiny batch-specific zero-mean measurement jitter).
    """

    def __init__(self, jitter: np.ndarray) -> None:
        self.topology = UnitTopology.uniform(num_layers=6, units_per_layer=4)
        self.task_name = "synthetic_planted_ecology"
        self._jitter = np.asarray(jitter, dtype=np.float64)

    def evaluate(self, mask: np.ndarray) -> MaskScore:
        m = self.validate_mask(mask).astype(np.float64)
        ks_term = m[0] * m[5]
        guild2_term = max(m[2], m[3])
        guild3_term = min(1.0, 0.82 * m[8] + 0.80 * m[9] + 0.78 * m[10])
        core = ks_term * guild2_term * guild3_term
        small_noise = float(np.dot(m, self._jitter))
        return MaskScore(score=float(core + small_noise))


class _PurelyAdditiveEvaluator(MaskEvaluator):
    """Non-redundant linear fitness f(m) = (1 / N) * sum_i m_i (zero synergy everywhere)."""

    def __init__(self, num_layers: int = 6, units_per_layer: int = 4) -> None:
        self.topology = UnitTopology.uniform(num_layers, units_per_layer)
        self.task_name = "purely_additive_control"

    def evaluate(self, mask: np.ndarray) -> MaskScore:
        m = self.validate_mask(mask).astype(np.float64)
        return MaskScore(score=float(np.mean(m)))


def test_end_to_end_stage1_and_stage2_recover_planted_keystones_guilds_and_unused() -> None:
    rng = np.random.default_rng(20261209)
    # Disjoint tiny jitter vectors for Batch A (search) and Batch B (held-out verification)
    jitter_a = rng.normal(0.0, 0.0005, size=24)
    jitter_b = rng.normal(0.0, 0.0005, size=24)
    # Zero jitter on the planted active units so exact ceilings remain clean, jitter on unused units
    for active_u in (0, 5, 2, 3, 8, 9, 10):
        jitter_a[active_u] = 0.0
        jitter_b[active_u] = 0.0

    ev_a = _PlantedEcologyEvaluator(jitter_a)
    ev_b = _PlantedEcologyEvaluator(jitter_b)

    intact_a = ev_a.evaluate(ev_a.all_on_mask()).score
    floor_a = ev_a.evaluate(ev_a.all_off_mask()).score
    cal_a = CalibrationStats(intact_score=intact_a, floor_score=floor_a, noise_sd=0.005)

    # Stage 1: MAP-Elites + Clamped Knockouts strictly on Batch A
    me_res = run_map_elites_search(
        ev_a,
        cal_a,
        budget=400,
        rng=rng,
        working_retention=0.95,
        batch_size=32,
    )
    explorer = ClampedKnockoutExplorer(
        ev_a,
        cal_a,
        working_retention=0.95,
        knockout_search_budget=64,
    )
    candidates = explorer.explore(me_res.archive, rng)

    # Minimal working skeleton needs 2 keystones + 1 from {2,3} + 2 from {8,9,10} = 5 units!
    assert int(np.sum(candidates.minimal_working_mask)) == 5
    assert set(candidates.candidate_keystones) == {0, 5}
    assert {tuple(sorted(g)) for g in candidates.candidate_guilds} == {(2, 3), (8, 9, 10)}

    expected_unused = sorted(set(range(24)) - {0, 5, 2, 3, 8, 9, 10})
    assert candidates.candidate_unused == expected_unused

    # Stage 2: Direct Guild Verifier strictly on unseen Batch B
    verifier = DirectGuildVerifier(
        ev_b,
        step0_noise_sd=0.005,
        num_random_controls=20,
    )
    report_b = verifier.verify(candidates, rng)

    assert sorted(k.unit for k in report_b.verified_keystones) == [0, 5]
    assert {g.units for g in report_b.verified_guilds} == {(2, 3), (8, 9, 10)}
    assert report_b.guild_size_distribution == {2: 1, 3: 1}
    assert report_b.unused.verified is True
    assert list(report_b.unused.units) == expected_unused

    for g in report_b.verified_guilds:
        assert g.pass_solo_survival is True
        assert g.pass_joint_break_and_control is True
        assert g.pass_single_recovery is True
        assert g.wins_vs_random_k == 20
        assert g.z_vs_random_k > 10.0


def test_guild_verifier_rejects_purely_additive_non_redundant_bundles() -> None:
    """A bundle of 6 independent additive units drops 6/24 = 25% jointly (4.2% each alone),
    yet has ZERO backup redundancy (Synergy == 0) and must be rejected as a Backup Guild."""
    ev_b = _PurelyAdditiveEvaluator(num_layers=6, units_per_layer=4)
    fake_guild = (0, 1, 2, 3, 4, 5)
    candidates = Stage1Candidates(
        task_name=ev_b.task_name,
        working_retention=0.95,
        minimal_working_mask=ev_b.all_on_mask(),
        minimal_working_retention=1.0,
        solo_full_retentions=np.full(24, 23.0 / 24.0),
        candidate_keystones=[],
        candidate_guilds=[fake_guild],
        supporting_units=list(range(6, 24)),
        candidate_unused=[],
        unused_simultaneous_retention_a=1.0,
        backup_links=[],
        knockout_evaluations_used=0,
    )
    verifier = DirectGuildVerifier(ev_b, step0_noise_sd=0.002, num_random_controls=20)
    report = verifier.verify(candidates, np.random.default_rng(99))

    assert len(report.guilds) == 1
    g_res = report.guilds[0]
    assert g_res.pass_solo_survival is True
    assert abs(g_res.synergy_b) < 1e-9
    assert g_res.verified is False
    assert len(report.verified_guilds) == 0
