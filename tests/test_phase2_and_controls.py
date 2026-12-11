"""Unit tests for conditional guild controls, greedy LOO baseline, and 45M TinyGPT masking hooks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore, UnitTopology
from head_census.core.search import (
    run_sequential_backward_greedy,
    static_one_shot_loo,
    top_k_mask_from_ranking,
)
from head_census.models.tiny_gpt import (
    MuonWithAuxAdamW,
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.induction import InductionBatch
from head_census.tasks.prose import ProseBatch
from head_census.verifier.guild_verifier import run_conditional_guild_control


class _AnchorBackupEcologyEvaluator(MaskEvaluator):
    """Synthetic 24-unit ecology testing conditional backup control beyond a dominant anchor.

    - Unit 0 (anchor): dropping unit 0 alone costs 0.25 even if partners {1, 2} are ON.
    - Units {1, 2} (latent backups for unit 0): dropping 1 or 2 alone costs 0.00 when unit 0 is ON,
      but dropping {0, 1, 2} together costs an EXTRA 0.35 (total drop 0.60).
    - Unit 5 (universal distractor head): dropping unit 5 alone costs 0.22 (must be excluded when
      passed in ``excluded_units``).
    - Units 3, 4, 6..23: tiny zero-mean jitter (~0.002).
    """

    def __init__(self, jitter: np.ndarray) -> None:
        self.topology = UnitTopology.uniform(num_layers=6, units_per_layer=4)
        self.task_name = "synthetic_anchor_backup"
        self._jitter = np.asarray(jitter, dtype=np.float64)

    def evaluate(self, mask: np.ndarray) -> MaskScore:
        m = self.validate_mask(mask).astype(np.float64)
        score = 1.0
        if m[0] == 0.0:
            score -= 0.25
            if m[1] == 0.0 and m[2] == 0.0:
                score -= 0.35
        if m[5] == 0.0:
            score -= 0.22
        score += float(np.dot(m, self._jitter))
        return MaskScore(score=float(score))


class _GreedyBlindSpotEvaluator(MaskEvaluator):
    """Synthetic 12-unit ecology where single-head LOO misses an OR-gate backup pair.

    - Unit 0: keystone (solo drop 0.40)
    - Units {1, 2}: OR-gate backup guild (solo drop 0.00 each, joint drop 0.45)
    - Units {3, 4, 5}: minor additive helpers (solo drop 0.05 each)
    - Units 6..11: dead (solo drop 0.00)
    """

    def __init__(self) -> None:
        self.topology = UnitTopology.uniform(num_layers=3, units_per_layer=4)
        self.task_name = "synthetic_greedy_blindspot"

    def evaluate(self, mask: np.ndarray) -> MaskScore:
        m = self.validate_mask(mask).astype(np.float64)
        score = 0.40 * m[0] + 0.45 * max(m[1], m[2]) + 0.05 * (m[3] + m[4] + m[5])
        return MaskScore(score=float(score))


def test_conditional_guild_control_isolates_pure_backup_beyond_dominant_anchor() -> None:
    rng = np.random.default_rng(12345)
    jitter = rng.normal(0.0, 0.002, size=24)
    for u in (0, 1, 2, 5):
        jitter[u] = 0.0
    ev = _AnchorBackupEcologyEvaluator(jitter)
    cal = CalibrationStats(
        intact_score=ev.evaluate(ev.all_on_mask()).score,
        floor_score=0.0,
        noise_sd=0.002,
    )

    ctrl = run_conditional_guild_control(
        ev,
        cal,
        guild_units=(0, 1, 2),
        anchor_unit=0,
        excluded_units={5},
        num_random_controls=20,
        rng=np.random.default_rng(77),
    )
    assert ctrl.anchor_unit == 0
    assert ctrl.partner_units == (1, 2)
    assert 5 in ctrl.excluded_units
    assert ctrl.anchor_solo_drop_b == pytest.approx(0.25, abs=1e-2)
    assert ctrl.joint_drop_b == pytest.approx(0.60, abs=1e-2)
    assert ctrl.pure_backup_marginal_drop_b == pytest.approx(0.35, abs=1e-2)
    # Excluding unit 5 guarantees all 20 conditional random draws stay tightly near 0.25!
    assert ctrl.random_cond_mean_drop_b == pytest.approx(0.25, abs=0.02)
    assert ctrl.conditional_synergy_b == pytest.approx(0.35, abs=0.02)
    assert ctrl.wins_vs_conditional == 20
    assert ctrl.z_vs_conditional > 20.0


def test_conditional_guild_control_shows_zero_synergy_for_dead_hitchhikers() -> None:
    jitter = np.zeros(24, dtype=np.float64)
    ev = _AnchorBackupEcologyEvaluator(jitter)
    cal = CalibrationStats(intact_score=1.0, floor_score=0.0, noise_sd=0.001)

    # {0, 6, 7}: unit 0 drops 0.25 alone, units 6 & 7 are dead hitchhikers
    ctrl = run_conditional_guild_control(
        ev,
        cal,
        guild_units=(0, 6, 7),
        anchor_unit=0,
        excluded_units={1, 2, 5},
        num_random_controls=20,
        rng=np.random.default_rng(88),
    )
    assert ctrl.anchor_solo_drop_b == pytest.approx(0.25, abs=1e-6)
    assert ctrl.joint_drop_b == pytest.approx(0.25, abs=1e-6)
    assert ctrl.pure_backup_marginal_drop_b == pytest.approx(0.0, abs=1e-6)
    assert ctrl.conditional_synergy_b == pytest.approx(0.0, abs=1e-6)
    assert ctrl.wins_vs_conditional == 0


def test_static_one_shot_loo_ranking_and_sequential_backward_greedy_recovery() -> None:
    ev_a = _GreedyBlindSpotEvaluator()
    ev_b = _GreedyBlindSpotEvaluator()
    cal_a = CalibrationStats(intact_score=1.0, floor_score=0.0, noise_sd=0.001)
    cal_b = CalibrationStats(intact_score=1.0, floor_score=0.0, noise_sd=0.001)

    res = static_one_shot_loo(
        ev_a,
        cal_a,
        working_retention=0.95,
        evaluator_b=ev_b,
        calibration_b=cal_b,
        eval_k_on_b=[4],
        evaluate_full_curve_a=True,
    )
    # Unit 0 (0.40) ranks first, then additive units 3,4,5 (0.05); OR-gate {1,2} has 0 solo drop!
    assert res.ranked_units[:4] == (0, 3, 4, 5)
    # Keeping top-4 static LOO heads completely misses {1, 2} and retains only 0.40 + 0.15 = 0.55!
    pt4 = res.matched_k_points[4]
    assert pt4.k == 4
    assert pt4.retention_a == pytest.approx(0.55, abs=1e-6)
    assert pt4.retention_b == pytest.approx(0.55, abs=1e-6)
    # Must keep k=5 (adding unit 1 by tie-break) to restore the OR-gate and hit 1.0 >= 0.95
    assert res.sparsest_working_k_a == 5

    # Verify top_k_mask_from_ranking & precomputed solo_drops_a parity
    m4 = top_k_mask_from_ranking(res.ranked_units, 4, ev_a.num_units)
    assert int(m4.sum()) == 4
    assert set(np.flatnonzero(m4).tolist()) == {0, 3, 4, 5}
    res_pre = static_one_shot_loo(
        ev_a,
        cal_a,
        working_retention=0.95,
        solo_drops_a=res.solo_drops_a,
        evaluator_b=ev_b,
        calibration_b=cal_b,
        eval_k_on_b=[4],
        evaluate_full_curve_a=True,
    )
    assert res_pre.ranked_units == res.ranked_units
    assert res_pre.matched_k_points[4].retention_b == pytest.approx(pt4.retention_b, abs=1e-9)

    # True Sequential Backward Greedy: drops one of {1, 2} at zero cost, immediately detects
    # the surviving partner now costs 0.45, and keeps it! At k=4 retains 0.95 vs 0.55!
    sbg = run_sequential_backward_greedy(
        ev_a,
        cal_a,
        working_retention=0.95,
        evaluator_b=ev_b,
        calibration_b=cal_b,
        eval_k_on_b=[4],
    )
    assert sbg.sparsest_working_k_a == 4
    sbg_pt4 = sbg.matched_k_points[4]
    assert sbg_pt4.retention_a == pytest.approx(0.95, abs=1e-6)
    assert sbg_pt4.retention_b == pytest.approx(0.95, abs=1e-6)
    assert sbg_pt4.retention_b > pt4.retention_b + 0.35
    # Active set at k=4 contains unit 0, exactly one of {1, 2}, and two of {3, 4, 5}
    assert 0 in sbg_pt4.active_units
    assert len(set(sbg_pt4.active_units) & {1, 2}) == 1


def _make_tiny_phase2_gpt(*, use_rope: bool = True, seed: int = 42) -> TinyGPT:
    torch.manual_seed(seed)
    cfg = TinyGPTConfig(
        vocab_size=128,
        seq_len=32,
        n_layer=3,
        n_head=4,
        d_model=32,
        mlp_ratio=3,
        use_rope=use_rope,
        attn_bias=False,
        mlp_bias=False,
        tie_weights=True,
    )
    model = TinyGPT(cfg)
    model.eval()
    return model


@pytest.mark.parametrize("use_rope", [True, False])
def test_tiny_gpt_all_ones_mask_is_bit_identical(use_rope: bool) -> None:
    model = _make_tiny_phase2_gpt(use_rope=use_rope, seed=101)
    tokens = torch.randint(0, 128, (4, 16), dtype=torch.long)
    with torch.no_grad():
        ref_logits, _ = model(tokens)
        ref_logits = ref_logits.clone()

    masker = TinyGPTHeadMasker(model, ablation_mode="zero")
    all_on = np.ones(masker.topology.num_units, dtype=np.int8)
    masker.set_mask(all_on)
    with torch.no_grad():
        zero_logits, _ = model(tokens)
    assert torch.equal(ref_logits, zero_logits)

    masker.calibrate_means([torch.randint(0, 128, (6, 16), dtype=torch.long)])
    masker.set_ablation_mode("mean")
    masker.set_mask(all_on)
    with torch.no_grad():
        mean_logits, _ = model(tokens)
    assert torch.equal(ref_logits, mean_logits)
    masker.remove_hooks()


def test_tiny_gpt_single_head_mask_isolates_exact_head_slice() -> None:
    """Perturbing head (l=1, h=2)'s v_proj rows must have ZERO effect when mask[1, 2] == 0."""
    base_model = _make_tiny_phase2_gpt(use_rope=True, seed=777)
    pert_model = _make_tiny_phase2_gpt(use_rope=True, seed=777)

    # d_model=32, 4 heads -> d_head=8. Head h=2 occupies output rows 16:24 of v_proj.weight!
    # Use non-constant perturbation (a constant matrix lies in LayerNorm's zero-mean nullspace).
    with torch.no_grad():
        gen = torch.Generator().manual_seed(999)
        delta = torch.randn((8, 32), generator=gen) * 10.0
        pert_model.blocks[1].attn.v_proj.weight[16:24, :] += delta

    tokens = torch.randint(0, 128, (3, 14), dtype=torch.long)
    cal = [torch.randint(0, 128, (4, 14), dtype=torch.long)]

    base_masker = TinyGPTHeadMasker(base_model, ablation_mode="zero")
    pert_masker = TinyGPTHeadMasker(pert_model, ablation_mode="zero")
    means = base_masker.calibrate_means(cal)
    pert_masker.set_mean_activations(means)

    all_on = np.ones(12, dtype=np.int8)
    base_masker.set_mask(all_on)
    pert_masker.set_mask(all_on)
    with torch.no_grad():
        diff_on = (base_model(tokens)[0] - pert_model(tokens)[0]).abs().max().item()
    assert diff_on > 1e-2

    drop_l1h2 = all_on.copy()
    drop_l1h2[base_masker.topology.to_flat_index(1, 2)] = 0
    for mode in ("zero", "mean"):
        base_masker.set_ablation_mode(mode)
        pert_masker.set_ablation_mode(mode)
        base_masker.set_mask(drop_l1h2)
        pert_masker.set_mask(drop_l1h2)
        with torch.no_grad():
            out_base = base_model(tokens)[0]
            out_pert = pert_model(tokens)[0]
        assert torch.equal(out_base, out_pert), f"Cross-head bleed in TinyGPT mode={mode}"


def test_tiny_gpt_mean_vs_zero_ablation_and_batched_evaluators() -> None:
    model = _make_tiny_phase2_gpt(use_rope=True, seed=55)
    masker = TinyGPTHeadMasker(model, ablation_mode="zero")
    cal = [torch.randint(0, 128, (5, 16), dtype=torch.long)]
    means = masker.calibrate_means(cal)
    assert means.abs().mean().item() > 1e-4

    # Verify exact o_proj affine math on layer 0 when all 4 heads in layer 0 are ablated
    captured: list[torch.Tensor] = []
    handle = model.blocks[0].attn.o_proj.register_forward_hook(
        lambda _m, _inp, out: captured.append(out.detach().clone())
    )
    tokens = torch.randint(0, 128, (2, 10), dtype=torch.long)
    mask_l0_off = np.ones(12, dtype=np.int8)
    mask_l0_off[:4] = 0

    captured.clear()
    masker.set_ablation_mode("zero")
    masker.set_mask(mask_l0_off)
    with torch.no_grad():
        _ = model(tokens)
    assert torch.allclose(captured[0], torch.zeros_like(captured[0]), atol=1e-6)

    captured.clear()
    masker.set_ablation_mode("mean")
    masker.set_mask(mask_l0_off)
    with torch.no_grad():
        _ = model(tokens)
    w_o = model.blocks[0].attn.o_proj.weight.detach()
    expected_mean = (means[0].reshape(1, -1) @ w_o.T).view(1, 1, -1).expand_as(captured[0])
    assert torch.allclose(captured[0], expected_mean, atol=1e-6)
    handle.remove()

    # Verify batched vs single mask evaluation parity on Induction & Prose
    rng = np.random.default_rng(2026)
    masks = rng.integers(0, 2, size=(5, 12), dtype=np.int8)

    ind_ev = TinyGPTInductionEvaluator(
        masker,
        InductionBatch(input_ids=torch.randint(0, 128, (6, 11), dtype=torch.long), half_len=5),
        mask_chunk_size=2,
    )
    np.testing.assert_allclose(
        [ind_ev.evaluate(masks[i]).score for i in range(5)],
        [ms.score for ms in ind_ev.evaluate_batch(masks)],
        atol=1e-5,
    )

    pr_ev = TinyGPTProseEvaluator(
        masker,
        ProseBatch(input_ids=torch.randint(0, 128, (4, 14), dtype=torch.long)),
        mask_chunk_size=2,
    )
    intact_pr = pr_ev.evaluate(pr_ev.all_on_mask())
    assert intact_pr.metrics["kld"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(
        [pr_ev.evaluate(masks[i]).score for i in range(5)],
        [ms.score for ms in pr_ev.evaluate_batch(masks)],
        atol=1e-5,
    )


def test_muon_param_partition_and_step_reduces_loss() -> None:
    model = _make_tiny_phase2_gpt(use_rope=True, seed=9)
    model.train()
    muon_p, adamw_p = model.get_muon_and_adamw_param_groups()
    # 3 blocks x (q,k,v,o + fc1,fc2) = 18 2D weight matrices in Muon
    assert len(muon_p) == 3 * 6
    assert all(p.ndim == 2 for p in muon_p)
    assert len(adamw_p) > 0

    opt = MuonWithAuxAdamW(muon_p, adamw_p, lr=2e-2, adamw_lr=1e-3, weight_decay=0.01)
    x = torch.randint(0, 128, (4, 15), dtype=torch.long)
    y = torch.randint(0, 128, (4, 15), dtype=torch.long)

    _, loss0 = model(x, targets=y)
    assert loss0 is not None
    opt.zero_grad()
    loss0.backward()
    opt.step()

    _, loss1 = model(x, targets=y)
    assert loss1 is not None and torch.isfinite(loss1)
    assert float(loss1.item()) < float(loss0.item())
