"""Mandatory unit tests for Track 1 Part 1E Procrustes Alignment, Head Permutation,
Batch A/B Hygiene, Bit-Exact Host Restore, and O(512)-Invariant Noether Charges.

Run with:
  uv run pytest tests/test_track1_procrustes.py -v
"""

from __future__ import annotations

import copy
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from run_track1_common import is_weight_tied  # noqa: E402
from run_track1_part1e_procrustes import (  # noqa: E402
    ALIGNMENT_REGIMES,
    TinyGPTInductionWithKLDEvaluator,
    build_wrong_derangement,
    collect_model_layer_activations,
    compute_hungarian_head_matching,
    compute_tinygpt_noether_charges,
    fit_layer_pair_alignment,
    swap_aligned_heads_,
    verify_batch_a_b_disjointness,
    verify_noether_orthogonal_invariance,
)

from head_census.models.swap import restore_head_subset_  # noqa: E402
from head_census.models.tiny_gpt import TinyGPT, TinyGPTConfig, TinyGPTHeadMasker  # noqa: E402
from head_census.tasks.induction import build_induction_splits  # noqa: E402


def _random_orthogonal(d: int, seed: int, *, det_sign: float = 1.0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    if np.linalg.det(q) * det_sign < 0:
        q[:, 0] *= -1.0
    return torch.from_numpy(q.astype(np.float64))


def _make_full_rank_tinygpt(seed: int = 1234, *, n_layer: int = 2, d_model: int = 512) -> TinyGPT:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = TinyGPTConfig(
        vocab_size=1024,
        seq_len=64,
        n_layer=n_layer,
        n_head=8,
        d_model=d_model,
        mlp_ratio=2,
        use_rope=True,
        attn_bias=False,
        mlp_bias=False,
        dropout=0.0,
        tie_weights=True,
        init_std=0.05,
    )
    model = TinyGPT(cfg).eval()
    # Give LayerNorm non-zero biases & varied gammas (as in trained checkpoints) so post-ln1 is full rank 512.
    with torch.no_grad():
        for blk in model.blocks:
            blk.ln1.weight.normal_(mean=1.0, std=0.15)
            blk.ln1.bias.normal_(mean=0.0, std=0.15)
            blk.ln2.weight.normal_(mean=1.0, std=0.15)
            blk.ln2.bias.normal_(mean=0.0, std=0.15)
    return model


def _build_synthetic_gauge_donor(
    host: TinyGPT,
    *,
    layer_idx: int,
    Q_in: torch.Tensor,
    Q_out: torch.Tensor,
    alpha_in: float,
    alpha_out: float,
    host_to_donor_perm: list[int],
) -> TinyGPT:
    """Build a donor whose layer `layer_idx` has exact gauge-rotated Q/K/V/O weights & permuted heads."""
    donor = copy.deepcopy(host).eval()
    cfg = host.config
    d_head = cfg.d_head
    n_head = cfg.n_head
    src_attn = host.blocks[layer_idx].attn
    dst_attn = donor.blocks[layer_idx].attn

    with torch.no_grad():
        for h_host in range(n_head):
            h_donor = host_to_donor_perm[h_host]
            sl_h = slice(h_host * d_head, (h_host + 1) * d_head)
            sl_d = slice(h_donor * d_head, (h_donor + 1) * d_head)
            for name in ("q_proj", "k_proj", "v_proj"):
                w_h = getattr(src_attn, name).weight[sl_h, :].double()
                # U_D = alpha_in * U_H @ Q_in => W_D = (1 / alpha_in) * W_H @ Q_in
                w_d = (1.0 / alpha_in) * (w_h @ Q_in)
                getattr(dst_attn, name).weight[sl_d, :].copy_(w_d.float())
            w_o_h = src_attn.o_proj.weight[:, sl_h].double()
            # X_D = (1 / alpha_out) * X_H @ Q_out^T => W_O_D = (1 / alpha_out) * Q_out @ W_O_H
            w_o_d = (1.0 / alpha_out) * (Q_out @ w_o_h)
            dst_attn.o_proj.weight[:, sl_d].copy_(w_o_d.float())

    return donor


# ---------------------------------------------------------------------------
# Test 1: Exact Synthetic Gauge Recovery (O(512) + positive scalar alpha)
# ---------------------------------------------------------------------------


def test_exact_synthetic_gauge_recovery() -> None:
    """Verify similarity_interface recovers W_Q, W_K, W_V, W_O and logits to < 1e-5 under
    arbitrary O(512) rotations (including reflection det=-1) and positive scalars."""
    host = _make_full_rank_tinygpt(seed=101, n_layer=2, d_model=512)
    layer_idx = 1

    # Use one proper rotation (det=+1) and one reflection (det=-1) with distinct non-unit scales
    Q_in = _random_orthogonal(512, seed=201, det_sign=-1.0)
    Q_out = _random_orthogonal(512, seed=202, det_sign=1.0)
    alpha_in = 1.73
    alpha_out = 0.61
    id_perm = list(range(8))

    donor = _build_synthetic_gauge_donor(
        host,
        layer_idx=layer_idx,
        Q_in=Q_in,
        Q_out=Q_out,
        alpha_in=alpha_in,
        alpha_out=alpha_out,
        host_to_donor_perm=id_perm,
    )

    # Full-rank calibration Batch A (16 x 64 = 1,024 > 512 tokens) & disjoint eval Batch B
    rng = np.random.default_rng(301)
    cal_ids = torch.from_numpy(rng.integers(0, 1024, size=(16, 64), dtype=np.int64))
    eval_ids = torch.from_numpy(rng.integers(0, 1024, size=(4, 64), dtype=np.int64))

    acts_host = collect_model_layer_activations(host, [cal_ids], store_dtype=torch.float64)

    # Hook donor.blocks[layer_idx].ln1 so donor attn actually runs on U_D = alpha_in * U_H @ Q_in
    q_in_f32 = Q_in.float()

    def _rotate_ln1_out(_mod, _args, out):
        return (alpha_in * (out.double() @ Q_in)).to(dtype=out.dtype)

    h_ln1 = donor.blocks[layer_idx].ln1.register_forward_hook(_rotate_ln1_out)
    try:
        acts_donor = collect_model_layer_activations(donor, [cal_ids], store_dtype=torch.float64)
    finally:
        h_ln1.remove()
    del q_in_f32

    # Donor's residual stream at layer_idx is X_D = (1 / alpha_out) * X_H @ Q_out^T
    acts_donor.pre_block_X[layer_idx] = (1.0 / alpha_out) * (acts_host.pre_block_X[layer_idx] @ Q_out.T)

    al = fit_layer_pair_alignment(
        acts_host.pre_block_X[layer_idx],
        acts_host.post_ln1_U[layer_idx],
        acts_donor.pre_block_X[layer_idx],
        acts_donor.post_ln1_U[layer_idx],
        DX_host=acts_host.attn_out_DX[layer_idx],
        DX_donor=acts_donor.attn_out_DX[layer_idx],
        dst_layer=layer_idx,
        src_layer=layer_idx,
    )
    for reg_name in ("similarity_interface", "attn_out_norm_matched"):
        tr = al.transforms[reg_name]
        assert abs(tr.alpha_in - alpha_in) < 1e-5
        assert abs(tr.alpha_out - alpha_out) < 1e-5
        assert tr.rel_res_in_a < 1e-5
        assert tr.rel_res_out_a < 1e-5

        # Transplant all 8 aligned donor heads into a copy of host whose layer_idx attn was wiped to zeros
        recovered = copy.deepcopy(host).eval()
        with torch.no_grad():
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(recovered.blocks[layer_idx].attn, name).weight.zero_()

        mapping = [((layer_idx, h), (layer_idx, h)) for h in range(8)]
        swap_aligned_heads_(recovered, donor, mapping, {(layer_idx, layer_idx): tr})

        # Verify W_Q, W_K, W_V, W_O recovered to < 1e-5 max abs error
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w_orig = getattr(host.blocks[layer_idx].attn, name).weight
            w_rec = getattr(recovered.blocks[layer_idx].attn, name).weight
            max_w_err = float((w_orig - w_rec).abs().max().item())
            assert max_w_err < 1e-5, f"{reg_name} {name} weight recovery error {max_w_err:.2e} >= 1e-5"

        # Verify full end-to-end logits match intact host to < 1e-5 max abs error
        with torch.no_grad():
            logits_orig, _ = host(eval_ids)
            logits_rec, _ = recovered(eval_ids)
        max_logit_err = float((logits_orig - logits_rec).abs().max().item())
        assert max_logit_err < 1e-5, f"{reg_name} logit recovery error {max_logit_err:.2e} >= 1e-5"


# ---------------------------------------------------------------------------
# Test 2: Exact Permutation + Rotation Recovery (8/8 heads & 100.0% logits)
# ---------------------------------------------------------------------------


def test_exact_permutation_plus_rotation_recovery() -> None:
    """Permute 8 heads within a layer and apply O(512) rotation + scale; verify Hungarian + Procrustes
    recovers 8/8 exact head matches and 100.0% logit identity."""
    host = _make_full_rank_tinygpt(seed=404, n_layer=2, d_model=512)
    layer_idx = 1

    Q_in = _random_orthogonal(512, seed=501, det_sign=1.0)
    Q_out = _random_orthogonal(512, seed=502, det_sign=-1.0)
    alpha_in = 0.82
    alpha_out = 1.45
    true_perm = [5, 2, 7, 0, 4, 1, 6, 3]  # non-trivial bijection (zero fixed points!)

    donor = _build_synthetic_gauge_donor(
        host,
        layer_idx=layer_idx,
        Q_in=Q_in,
        Q_out=Q_out,
        alpha_in=alpha_in,
        alpha_out=alpha_out,
        host_to_donor_perm=true_perm,
    )

    rng = np.random.default_rng(601)
    cal_ids = torch.from_numpy(rng.integers(0, 1024, size=(16, 64), dtype=np.int64))
    eval_ids = torch.from_numpy(rng.integers(0, 1024, size=(4, 64), dtype=np.int64))

    acts_host = collect_model_layer_activations(host, [cal_ids], store_dtype=torch.float64)

    def _rotate_ln1_out(_mod, _args, out):
        return (alpha_in * (out.double() @ Q_in)).to(dtype=out.dtype)

    h_ln1 = donor.blocks[layer_idx].ln1.register_forward_hook(_rotate_ln1_out)
    try:
        acts_donor = collect_model_layer_activations(donor, [cal_ids], store_dtype=torch.float64)
    finally:
        h_ln1.remove()
    acts_donor.pre_block_X[layer_idx] = (1.0 / alpha_out) * (acts_host.pre_block_X[layer_idx] @ Q_out.T)

    al = fit_layer_pair_alignment(
        acts_host.pre_block_X[layer_idx],
        acts_host.post_ln1_U[layer_idx],
        acts_donor.pre_block_X[layer_idx],
        acts_donor.post_ln1_U[layer_idx],
        dst_layer=layer_idx,
        src_layer=layer_idx,
    )
    sim_tr = al.transforms["similarity_interface"]
    hm = compute_hungarian_head_matching(
        host,
        donor,
        acts_host,
        acts_donor,
        layer_idx,
        sim_tr.M_out,
        regime="similarity_interface",
    )

    assert hm.perm_cos == true_perm, f"Expected {true_perm}, got cos perm {hm.perm_cos}"
    assert hm.perm_l2 == true_perm, f"Expected {true_perm}, got L2 perm {hm.perm_l2}"
    assert hm.mean_matched_cos > 0.99999

    # Verify wrong derangement avoids both identity and optimal perm
    wrong = build_wrong_derangement(hm.perm_cos)
    assert sorted(wrong) == list(range(8))
    assert all(wrong[h] != h and wrong[h] != hm.perm_cos[h] for h in range(8))

    # Transplant subset of 4 heads using recovered Hungarian perm (subset proves permutation matters!)
    recovered = copy.deepcopy(host).eval()
    subset_heads = [0, 2, 5, 7]
    mapping = [((layer_idx, h), (layer_idx, hm.perm_cos[h])) for h in subset_heads]
    swap_aligned_heads_(recovered, donor, mapping, {(layer_idx, layer_idx): sim_tr})

    with torch.no_grad():
        logits_orig, _ = host(eval_ids)
        logits_rec, _ = recovered(eval_ids)
    max_logit_err = float((logits_orig - logits_rec).abs().max().item())
    top1_agree = float((logits_orig.argmax(dim=-1) == logits_rec.argmax(dim=-1)).float().mean().item())
    assert max_logit_err < 1e-5, f"Subset permuted logit error {max_logit_err:.2e} >= 1e-5"
    assert top1_agree == 1.0


# ---------------------------------------------------------------------------
# Test 3: Zero Batch-B Leakage & Bit-Exact Host Restore + Weight Tying
# ---------------------------------------------------------------------------


def test_zero_batch_b_leakage_and_bit_exact_restore() -> None:
    """Assert disjoint Batch A vs Batch B checks catch overlap, and host weights + wte/lm_head
    tying pointer are bit-identical before and after every aligned transplant."""
    rng = np.random.default_rng(707)
    ind_splits = build_induction_splits(
        vocab_size=1024, bos_token_id=0, rng=rng, batch_size=32, half_len=15, num_noise_batches=2
    )
    prose_cal = torch.from_numpy(rng.integers(10, 200, size=(32, 32), dtype=np.int64))
    prose_a = torch.from_numpy(rng.integers(200, 400, size=(16, 32), dtype=np.int64))
    prose_b = torch.from_numpy(rng.integers(400, 600, size=(16, 32), dtype=np.int64))
    code_a = torch.from_numpy(rng.integers(600, 800, size=(16, 32), dtype=np.int64))
    code_b = torch.from_numpy(rng.integers(800, 1000, size=(16, 32), dtype=np.int64))

    info = verify_batch_a_b_disjointness(
        prose_a=prose_a,
        prose_b=prose_b,
        prose_cal=prose_cal,
        code_a=code_a,
        code_b=code_b,
        induction_a=ind_splits.batch_a.input_ids,
        induction_b=ind_splits.batch_b.input_ids,
    )
    assert info["zero_overlap_verified"] is True

    # Inject a 1-sequence Batch B leak into Batch A and confirm guard raises ValueError
    leaked_prose_a = prose_a.clone()
    leaked_prose_a[0] = prose_b[0]
    with pytest.raises(ValueError, match="overlap"):
        verify_batch_a_b_disjointness(
            prose_a=leaked_prose_a,
            prose_b=prose_b,
            prose_cal=prose_cal,
            code_a=code_a,
            code_b=code_b,
            induction_a=ind_splits.batch_a.input_ids,
            induction_b=ind_splits.batch_b.input_ids,
        )

    # Bit-exact host restore across all 5 alignment regimes + weight tying pointer check
    host = _make_full_rank_tinygpt(seed=808, n_layer=2, d_model=128)
    donor = _make_full_rank_tinygpt(seed=809, n_layer=2, d_model=128)
    assert is_weight_tied(host)
    orig_wte_ptr = host.wte.weight.data_ptr()
    orig_sd = {k: v.detach().clone() for k, v in host.state_dict().items()}

    cal_ids = torch.from_numpy(rng.integers(0, 1024, size=(8, 32), dtype=np.int64))
    ah = collect_model_layer_activations(host, [cal_ids])
    ad = collect_model_layer_activations(donor, [cal_ids])
    al0 = fit_layer_pair_alignment(
        ah.pre_block_X[0], ah.post_ln1_U[0], ad.pre_block_X[0], ad.post_ln1_U[0], dst_layer=0, src_layer=0
    )
    al1 = fit_layer_pair_alignment(
        ah.pre_block_X[1], ah.post_ln1_U[1], ad.pre_block_X[1], ad.post_ln1_U[1], dst_layer=1, src_layer=1
    )

    for reg in ALIGNMENT_REGIMES:
        tr_map = {(0, 0): al0.transforms[reg], (1, 1): al1.transforms[reg]}
        mapping = [((0, 1), (0, 3)), ((1, 4), (1, 2)), ((1, 7), (1, 7))]
        bks = swap_aligned_heads_(host, donor, mapping, tr_map)
        # Confirm weights actually changed before restore
        assert not torch.equal(host.blocks[0].attn.q_proj.weight, orig_sd["blocks.0.attn.q_proj.weight"])
        restore_head_subset_(host, bks)
        assert is_weight_tied(host)
        assert host.lm_head.weight is host.wte.weight
        assert host.wte.weight.data_ptr() == orig_wte_ptr
        for k, v0 in orig_sd.items():
            assert torch.equal(host.state_dict()[k], v0), f"Bit-exact restore failed on {k} ({reg})"

    # Also sanity-check InductionWithKLDEvaluator: intact KLD == 0.0
    mk = TinyGPTHeadMasker(host, ablation_mode="zero")
    try:
        ev = TinyGPTInductionWithKLDEvaluator(mk, ind_splits.batch_b)
        sc_intact = ev.evaluate(ev.all_on_mask())
        assert sc_intact.metrics["kld"] < 1e-6
    finally:
        mk.remove_hooks()


# ---------------------------------------------------------------------------
# Test 4: Analytical O(512) Invariance of C_QK, c_p, C_VO (< 1e-10 float64)
# ---------------------------------------------------------------------------


def test_analytical_o512_invariance_of_noether_charges() -> None:
    """Verify C_QK, RoPE plane c_p, and C_VO have < 1e-10 float64 drift under random R in O(512),
    and match routh-audit/metrics.py to machine precision."""
    model = _make_full_rank_tinygpt(seed=909, n_layer=2, d_model=512)
    r_in_list = [_random_orthogonal(512, seed=910 + li, det_sign=(-1.0) ** li) for li in range(2)]
    r_out_list = [_random_orthogonal(512, seed=920 + li, det_sign=(-1.0) ** (li + 1)) for li in range(2)]

    drift = verify_noether_orthogonal_invariance(model, r_in_list, r_out_list)
    assert drift["max_abs_c_qk_frob_drift"] < 1e-10, f"C_QK drift {drift['max_abs_c_qk_frob_drift']}"
    assert drift["max_abs_c_p_l2_drift"] < 1e-10, f"c_p drift {drift['max_abs_c_p_l2_drift']}"
    assert drift["max_abs_c_vo_frob_drift"] < 1e-10, f"C_VO drift {drift['max_abs_c_vo_frob_drift']}"
    assert drift["max_abs_C_qk_matrix_drift"] < 1e-10
    assert drift["max_abs_C_vo_matrix_drift"] < 1e-10

    # Optional cross-check against external routh-audit/metrics.py if ROUTH_AUDIT_METRICS_PATH is set
    routh_env = os.environ.get("ROUTH_AUDIT_METRICS_PATH", "")
    routh_path = Path(routh_env) if routh_env else Path("__nonexistent_routh_ref__")
    if routh_path.exists():
        spec = importlib.util.spec_from_file_location("routh_metrics_ref", routh_path)
        assert spec is not None and spec.loader is not None
        routh_mod = importlib.util.module_from_spec(spec)
        sys.modules["routh_metrics_ref"] = routh_mod
        spec.loader.exec_module(routh_mod)

        ours = compute_tinygpt_noether_charges(model)
        for li, blk in enumerate(model.blocks):
            w_ref = routh_mod.extract_gpt_attention_weights(blk.attn, dtype=torch.float64, device="cpu")
            qk_ref = routh_mod.compute_matrix_qk_imbalance(w_ref.Q, w_ref.K)
            cp_ref = routh_mod.compute_rope_plane_imbalance(w_ref.Q, w_ref.K, w_ref.rotary_ndims)
            vo_ref = routh_mod.compute_vo_imbalance(w_ref.V, w_ref.O)
            assert float((ours["c_qk_frob"][li] - qk_ref["raw_frob"]).abs().max().item()) < 1e-12
            assert float((ours["c_p_l2"][li] - torch.linalg.vector_norm(cp_ref["c_p"], dim=-1)).abs().max().item()) < 1e-12
            assert float((ours["c_vo_frob"][li] - vo_ref["raw_frob"]).abs().max().item()) < 1e-12
