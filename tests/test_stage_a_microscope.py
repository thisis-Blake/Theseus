"""Unit tests for Stage A microscope fixes (A1 single-bar, A2 pairwise/clustering/matched controls,
A3 sequential backward greedy, and GPU UUID safety guard)."""

from __future__ import annotations

import numpy as np
import pytest

from head_census.analytics.pairwise import (
    bounded_hierarchical_synergy_clustering,
    compute_all_pairs_top_k,
    diagnose_candidate_backup_group,
)
from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore, UnitTopology
from head_census.core.search import ClampedKnockoutExplorer, Stage1Candidates, run_map_elites_search
from head_census.hygiene import FORBIDDEN_3090_B_UUID, resolve_4090_device
from head_census.verifier.guild_verifier import DirectGuildVerifier, run_matched_solo_drop_control


class _AnchorInBackupGroupEvaluator(MaskEvaluator):
    """Synthetic 24-unit prose-like ecology exposing the old dual-bar labeling bug:

    - Unit 0 (like GPT-2 L0H1 or 45M L0H5): solo drop = 0.21 (between 8% and 30%), AND
      forms a 3-head backup group with units {1, 2} (solo drop 0.00 each, extra joint drop 0.30,
      total joint drop 0.51).
    - Under the old dual-bar rule (8% solo vs 30% inside a group), unit 0 was hidden from
      essential heads. Under the Stage A1 single-bar rule, unit 0 MUST be verified essential
      AND still recorded in the backup group {0, 1, 2}!
    - Units 3..23: minor/unused heads with explicit raw metrics (accuracy, top1_agreement, ppl).
    """

    def __init__(self, jitter: np.ndarray) -> None:
        self.topology = UnitTopology.uniform(num_layers=6, units_per_layer=4)
        self.task_name = "prose"
        self._jitter = np.asarray(jitter, dtype=np.float64)

    def evaluate(self, mask: np.ndarray) -> MaskScore:
        m = self.validate_mask(mask).astype(np.float64)
        # Intact score = -2.0 nats, floor = -3.0 nats -> dynamic range = 1.0 nat
        drop = 0.0
        if m[0] == 0.0:
            drop += 0.21
            if m[1] == 0.0 and m[2] == 0.0:
                drop += 0.30
        # Slight cost for unused units 3..23 so unused raw metrics are non-trivial
        unused_off = float(np.sum(1.0 - m[3:]))
        drop += 0.002 * unused_off
        drop -= float(np.dot(m, self._jitter))
        ce_loss = 2.0 + drop
        logit_margin = 3.0 - 2.0 * drop
        acc = max(0.0, 0.70 - 0.15 * drop)
        top1_agree = max(0.0, 1.0 - 0.40 * drop)
        return MaskScore(
            score=-ce_loss,
            metrics={
                "ce_loss": ce_loss,
                "ppl": float(np.exp(ce_loss)),
                "accuracy": acc,
                "top1_agreement": top1_agree,
                "logit_margin": logit_margin,
            },
        )


def test_a1_single_bar_essentiality_never_hides_backup_group_anchor() -> None:
    rng = np.random.default_rng(123)
    jitter = np.zeros(24, dtype=np.float64)
    ev = _AnchorInBackupGroupEvaluator(jitter)
    intact = ev.evaluate(ev.all_on_mask())
    floor = ev.evaluate(ev.all_off_mask())
    cal = CalibrationStats(intact_score=intact.score, floor_score=floor.score, noise_sd=0.005)

    # Even if Stage1Candidates intentionally OMITS unit 0 from candidate_keystones (simulating old
    # dual-bar output), DirectGuildVerifier MUST still catch unit 0 under the single bar!
    cand_omitted = Stage1Candidates(
        task_name="prose",
        working_retention=0.95,
        minimal_working_mask=ev.all_on_mask(),
        minimal_working_retention=1.0,
        solo_full_retentions=np.array([0.79] + [1.0] * 23, dtype=np.float64),
        candidate_keystones=[],
        candidate_guilds=[(0, 1, 2)],
        supporting_units=[],
        candidate_unused=list(range(3, 24)),
        unused_simultaneous_retention_a=0.95,
        backup_links=[],
        knockout_evaluations_used=0,
    )
    verifier = DirectGuildVerifier(ev, step0_noise_sd=0.005, num_random_controls=20)
    rep = verifier.verify(cand_omitted, rng)

    # Unit 0 MUST be verified essential (single bar = 8pp, solo drop = ~21pp)
    verified_ess_units = [k.unit for k in rep.verified_keystones]
    assert 0 in verified_ess_units
    assert rep.role_by_unit[0] == "keystone"
    # Raw unit is 'nats' and UnusedVerification reports exact raw accuracy, top1_agreement, PPL!
    k0 = next(k for k in rep.verified_keystones if k.unit == 0)
    assert k0.raw_unit == "nats"
    assert k0.raw_drop_b == pytest.approx(0.21, abs=1e-4)
    assert rep.unused.raw_unit == "nats"
    assert rep.unused.accuracy_b is not None
    assert rep.unused.intact_accuracy_b is not None
    assert rep.unused.top1_agreement_b is not None
    assert rep.unused.ppl_b is not None and rep.unused.intact_ppl_b is not None
    assert rep.unused.ppl_b > rep.unused.intact_ppl_b

    # Stage 1 ClampedKnockoutExplorer must ALSO include unit 0 in candidate_keystones
    me = run_map_elites_search(ev, cal, budget=120, rng=rng, working_retention=0.95, batch_size=24)
    explorer = ClampedKnockoutExplorer(ev, cal, working_retention=0.95, knockout_search_budget=24)
    s1 = explorer.explore(me.archive, rng)
    assert 0 in s1.candidate_keystones


def test_a2_bounded_clustering_caps_size_at_6_and_splits_chains() -> None:
    # Build a 12-unit chain: two dense 4-cliques {0,1,2,3} and {4,5,6,7} linked by a bridge (3,4),
    # plus a linear chain 8-9-10-11 where non-adjacent pairs have 0 synergy.
    # Unbounded connected-component union-merge would snowball {0..7} into size 8 (or more);
    # bounded complete-linkage clustering MUST cap every cluster <= 6 and split chains cleanly!
    mat = np.zeros((12, 12), dtype=np.float64)
    for clique in ([0, 1, 2, 3], [4, 5, 6, 7]):
        for i in clique:
            for j in clique:
                if i != j:
                    mat[i, j] = 0.35
    mat[3, 4] = mat[4, 3] = 0.25  # bridge between cliques
    for a, b in [(8, 9), (9, 10), (10, 11)]:
        mat[a, b] = mat[b, a] = 0.20

    clusters = bounded_hierarchical_synergy_clustering(
        list(range(12)), mat, max_group_size=6, min_pair_synergy=0.10
    )
    assert all(len(c.units) <= 6 for c in clusters)
    # The two 4-cliques stay intact and do NOT snowball into an 8-head blob!
    cluster_sets = {frozenset(c.units) for c in clusters}
    assert frozenset({0, 1, 2, 3}) in cluster_sets
    assert frozenset({4, 5, 6, 7}) in cluster_sets
    # The linear chain {8,9,10,11} cannot form a 4-cluster because (8,10)=0 < 0.10!
    assert all(len(c.units) <= 2 for c in clusters if set(c.units) & {8, 9, 10, 11})


def test_a2_all_pairs_top_k_and_matched_solo_drop_controls() -> None:
    rng = np.random.default_rng(77)

    class _SynergyVsAdditiveEvaluator(MaskEvaluator):
        """20-unit ecology with:
        - Units {0, 1}: true parallel backup pair (solo=0.05 each, joint=0.50 -> synergy=0.40)
        - Units {2, 3, ..., 11}: 10 active additive heads (solo=0.05 each, ZERO pairwise synergy)
        - Units {12..19}: dead heads (solo=0.0)
        """

        def __init__(self) -> None:
            self.topology = UnitTopology.uniform(5, 4)
            self.task_name = "induction"

        def evaluate(self, mask: np.ndarray) -> MaskScore:
            m = self.validate_mask(mask).astype(np.float64)
            drop = 0.05 * (1.0 - m[0]) + 0.05 * (1.0 - m[1])
            if m[0] == 0.0 and m[1] == 0.0:
                drop += 0.40  # true backup synergy
            drop += 0.05 * float(np.sum(1.0 - m[2:12]))
            score = -drop
            return MaskScore(
                score=score,
                metrics={
                    "mean_log_prob": score,
                    "ce_loss": drop,
                    "logit_margin": 4.0 - 2.0 * drop,
                    "accuracy": max(0.0, 1.0 - drop),
                    "top1_agreement": max(0.0, 1.0 - drop),
                },
            )

    ev = _SynergyVsAdditiveEvaluator()
    intact = ev.evaluate(ev.all_on_mask())
    floor = ev.evaluate(ev.all_off_mask())
    cal = CalibrationStats(intact_score=intact.score, floor_score=floor.score, noise_sd=0.001)

    solo_masks = []
    for u in range(ev.num_units):
        m = ev.all_on_mask()
        m[u] = 0
        solo_masks.append(m)
    all_solo = ev.evaluate_batch(np.stack(solo_masks, axis=0))

    # All-pairs on top-10 heads = C(10, 2) = 45 pairs
    ap = compute_all_pairs_top_k(
        ev,
        cal,
        intact,
        all_solo,
        top_k=10,
        max_group_size=6,
        min_pair_synergy_nats=0.10,
        min_pair_synergy_logits=0.20,
    )
    assert ap.num_pair_evals == 45
    assert ap.top_pairs("nats", n=1)[0]["units"] == [0, 1]
    assert ap.top_pairs("nats", n=1)[0]["synergy"] == pytest.approx(0.40, abs=1e-6)
    assert ap.top_pairs("logits", n=1)[0]["synergy"] == pytest.approx(0.80, abs=1e-6)
    assert len(ap.clusters_nats) == 1 and ap.clusters_nats[0].units == (0, 1)

    # Matched-solo-drop control: {0, 1} beats 20/20 matched active pairs, while additive {2, 3} wins 0/20!
    ctrl_true = run_matched_solo_drop_control(ev, (0, 1), all_solo, intact, num_controls=20, rng=rng)
    assert ctrl_true.wins_synergy_raw == 20
    assert ctrl_true.wins_synergy_logit == 20
    assert ctrl_true.synergy_raw_b == pytest.approx(0.40, abs=1e-6)

    ctrl_fake = run_matched_solo_drop_control(ev, (2, 3), all_solo, intact, num_controls=20, rng=rng)
    assert ctrl_fake.synergy_raw_b == pytest.approx(0.0, abs=1e-6)
    assert ctrl_fake.wins_synergy_raw == 0

    diag_true = diagnose_candidate_backup_group(ev, cal, intact, all_solo, (0, 1), num_controls=20, rng=rng)
    assert diag_true["classification"] == "parallel_backup"
    diag_fake = diagnose_candidate_backup_group(ev, cal, intact, all_solo, (2, 3), num_controls=20, rng=rng)
    assert diag_fake["classification"] == "non_synergistic"


def test_gpu_uuid_guard_rejects_bare_index_and_forbidden_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(RuntimeError, match="never bare index"):
        resolve_4090_device(allow_cpu=False)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", FORBIDDEN_3090_B_UUID)
    with pytest.raises(RuntimeError, match="forbidden GPU 3090_B"):
        resolve_4090_device(allow_cpu=False)
