"""Unit tests for Track 8 Fortification (Priorities 1-3)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_early_expert_splitting import TinyMoEConfig  # noqa: E402
from run_track8_fortification import (  # noqa: E402
    apply_pool_router_biases_,
    attach_flexible_tinymoe_lora_,
    audit_checkpoint_weight_drift,
    build_additive_lora_merge,
    build_multi_skill_hybrid,
    build_random_cartridge_hybrid_16e,
    ce_nats_to_bpb,
    compute_bytes_per_token,
    compute_exact_param_breakdown,
    evaluate_with_muting_protocol,
    fit_router_pool_bias_coord_search,
)
from run_track8_unseen_skill_packing import (  # noqa: E402
    Track8SwiGLUMoELayer,
    Track8TinyMoE,
    build_three_skill_hybrid_16e,
    merge_and_unwrap_tinymoe_lora_,
)


def _tiny_cfg() -> TinyMoEConfig:
    return TinyMoEConfig(
        vocab_size=128,
        seq_len=32,
        n_layer=2,
        n_head=4,
        d_model=64,
        n_experts_max=16,
        top_k=2,
        d_ff_expert=96,
    )


def test_exact_param_breakdown_full_config() -> None:
    """Verify exact trainable param counts on the real 8L/512d/16E TinyMoEConfig."""
    cfg = TinyMoEConfig()
    pb = compute_exact_param_breakdown(cfg, cold_count=4)
    assert pb["frozen_core_total"] == 37_765_120
    assert pb["lora_matched_total"] == 4_521_984
    assert pb["lora_param_matched_total"] == 37_552_128
    assert pb["static_16_total"] == 185_198_080
    assert pb["late_mitosis_fixed_total"] == 185_198_080 + 128
    assert pb["co_adaptive_packed"] == 37_765_120
    assert pb["co_adaptive_packed"] + pb["co_adaptive_core"] == pb["static_16_total"]


def test_bpb_math_and_bytes_per_token() -> None:
    id_to_nb = np.array([0, 4, 2, 3], dtype=np.int64)
    y = torch.tensor([[1, 2, 3, 0], [1, 1, 2, 2]], dtype=torch.long)  # bytes = 4+2+3+0+4+4+2+2 = 21 / 8
    bpt = compute_bytes_per_token(y, id_to_nb)
    assert bpt == pytest.approx(21.0 / 8.0, abs=1e-9)
    bpb = ce_nats_to_bpb(math.log(2.0) * bpt, bpt)
    assert bpb == pytest.approx(1.0, abs=1e-9)


def test_muting_protocols_identities_and_gate_mass() -> None:
    """Verify pre_softmax_-inf == post_softmax_pre_topk_renorm and post_topk zero/renorm behavior."""
    torch.manual_seed(13)
    cfg = _tiny_cfg()
    model = Track8TinyMoE(cfg, active_count=16)
    xb = torch.randint(0, cfg.vocab_size, (4, 16))
    yb = torch.randint(0, cfg.vocab_size, (4, 16))
    cold = [[0, 1, 2, 3], [4, 5, 6, 7]]
    dev = torch.device("cpu")

    intact = evaluate_with_muting_protocol(model, xb, yb, cold, "intact", dev, bpt=3.0, batch_size=4)
    pre_inf = evaluate_with_muting_protocol(model, xb, yb, cold, "pre_softmax_neg_inf", dev, bpt=3.0, batch_size=4)
    post_sm = evaluate_with_muting_protocol(
        model, xb, yb, cold, "post_softmax_pre_topk_renorm", dev, bpt=3.0, batch_size=4
    )
    post_tk_ren = evaluate_with_muting_protocol(model, xb, yb, cold, "post_topk_renorm", dev, bpt=3.0, batch_size=4)
    post_tk_zero = evaluate_with_muting_protocol(
        model, xb, yb, cold, "post_topk_zero_no_renorm", dev, bpt=3.0, batch_size=4
    )

    # Mathematical identity: pre_softmax -inf == post_softmax zero + renorm before top-k
    assert pre_inf["loss"] == pytest.approx(post_sm["loss"], abs=1e-4)
    assert 0.0 <= intact["muted_softmax_prob_mass"] <= 1.0
    assert 0.0 <= intact["muted_topk_weight_mass"] <= 1.0
    assert 0.0 <= intact["muted_selection_share"] <= 1.0

    # Complementary gate mass sums to 1.0 across partition
    comp = [[i for i in range(16) if i not in set(cold[l])] for l in range(2)]
    intact_comp = evaluate_with_muting_protocol(model, xb, yb, comp, "intact", dev, bpt=3.0, batch_size=4)
    assert intact["muted_topk_weight_mass"] + intact_comp["muted_topk_weight_mass"] == pytest.approx(1.0, abs=1e-3)
    assert intact["muted_selection_share"] + intact_comp["muted_selection_share"] == pytest.approx(1.0, abs=1e-3)

    # Empty mute mask matches intact across all protocols
    empty = [[], []]
    for proto in ("pre_softmax_neg_inf", "post_softmax_pre_topk_renorm", "post_topk_renorm", "post_topk_zero_no_renorm"):
        r = evaluate_with_muting_protocol(model, xb, yb, empty, proto, dev, bpt=3.0, batch_size=4)
        assert r["loss"] == pytest.approx(intact["loss"], abs=1e-5)

    # All post_topk protocols produce finite valid losses
    assert math.isfinite(post_tk_ren["loss"]) and math.isfinite(post_tk_zero["loss"])


def test_random_cartridge_controls_and_zero_grad_bias_search() -> None:
    torch.manual_seed(29)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    es = Track8TinyMoE(cfg, active_count=16)
    py = Track8TinyMoE(cfg, active_count=16)
    en_ranked = [list(range(15, -1, -1)) for _ in range(cfg.n_layer)]
    cold = [[0, 1, 2, 3] for _ in range(cfg.n_layer)]

    for mode in (
        "random_ortho_wdown0_mean_router",
        "random_ortho_wdown0_matched_router",
        "trained_router_wdown0_experts",
        "random_nonzero_matched_norm",
    ):
        rc, pools = build_random_cartridge_hybrid_16e(
            base, es, py, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold, mode=mode, seed=7
        )
        for l_idx in range(cfg.n_layer):
            moe = rc.blocks[l_idx].moe
            b_moe = base.blocks[l_idx].moe
            assert isinstance(moe, Track8SwiGLUMoELayer) and isinstance(b_moe, Track8SwiGLUMoELayer)
            # Top-8 English experts are bit-for-bit identical to base
            en8 = pools["english_8"][l_idx]
            assert torch.equal(moe.w_down[en8], b_moe.w_down[en8])
            assert torch.equal(moe.w_gate_up[en8], b_moe.w_gate_up[en8])
            rand8 = pools["rand_slot_a_4"][l_idx] + pools["rand_slot_b_4"][l_idx]
            if mode != "random_nonzero_matched_norm":
                assert float(moe.w_down[rand8].abs().max().item()) == 0.0
            else:
                assert float(moe.w_down[rand8].abs().max().item()) > 0.0

    # Zero-grad bias coordinate search must not worsen calibration objective and must only change router_bias
    hyb, pools = build_three_skill_hybrid_16e(
        base, es, py, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
    )
    snap = {k: v.detach().clone() for k, v in hyb.state_dict().items()}
    cal = {
        "english": (torch.randint(0, cfg.vocab_size, (2, 16)), torch.randint(0, cfg.vocab_size, (2, 16))),
        "spanish": (torch.randint(0, cfg.vocab_size, (2, 16)), torch.randint(0, cfg.vocab_size, (2, 16))),
        "python": (torch.randint(0, cfg.vocab_size, (2, 16)), torch.randint(0, cfg.vocab_size, (2, 16))),
    }
    fit = fit_router_pool_bias_coord_search(
        hyb,
        pools,
        cal,
        torch.device("cpu"),
        coarse_grid=(-1.0, 0.0, 1.0),
        fine_radii_steps=((0.2, 0.1),),
        n_sweeps=2,
    )
    assert fit["best_mean_cal_loss"] <= fit["init_mean_cal_loss"] + 1e-6
    assert fit["best_biases"]["english_8"] == 0.0
    for k, v0 in snap.items():
        if "router_bias" not in k:
            assert torch.equal(hyb.state_dict()[k], v0), f"Non-bias weight modified: {k}"


def test_flexible_lora_attn_frozen_and_additive_merge_identities() -> None:
    torch.manual_seed(37)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}

    # Train two tiny LoRA variants with attn_r=0 (frozen attention!)
    trained_sds = []
    for seed_i in (1, 2):
        m = Track8TinyMoE(cfg, active_count=16)
        m.load_state_dict({k: v.clone() for k, v in base_sd.items()})
        lp, rp = attach_flexible_tinymoe_lora_(m, attn_r=0, attn_alpha=0.0, expert_r=8, expert_alpha=8.0, seed=seed_i)
        opt = torch.optim.AdamW(lp + rp, lr=5e-3)
        xb = torch.randint(0, cfg.vocab_size, (4, 16))
        yb = torch.randint(0, cfg.vocab_size, (4, 16))
        m.train()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            ce, aux = m.forward_loss_only(xb, yb, n_ce_chunks=2)
            (ce + 0.01 * aux).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            logits_w, _, _ = m(xb)
        merge_and_unwrap_tinymoe_lora_(m)
        with torch.no_grad():
            logits_m, _, _ = m(xb)
        assert float((logits_m - logits_w).abs().max().item()) < 1e-4

        sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        drift = audit_checkpoint_weight_drift(base_sd, sd, [[0, 1, 2, 3], [0, 1, 2, 3]], cfg.n_experts_max)
        assert drift["delta_wte_max"] == 0.0
        assert drift["delta_attn_max"] == 0.0
        assert drift["delta_ln_max"] == 0.0
        assert drift["delta_packed4_experts_fro"] > 0.0
        trained_sds.append(sd)

    es_sd, py_sd = trained_sds
    dev = torch.device("cpu")
    m_es, d1 = build_additive_lora_merge(base_sd, es_sd, py_sd, cfg, scale_es=1.0, scale_py=0.0, device=dev)
    m_py, _ = build_additive_lora_merge(base_sd, es_sd, py_sd, cfg, scale_es=0.0, scale_py=1.0, device=dev)
    m_half, _ = build_additive_lora_merge(base_sd, es_sd, py_sd, cfg, scale_es=0.5, scale_py=0.5, device=dev)
    assert d1["max_frozen_drift_es"] == 0.0 and d1["max_frozen_drift_py"] == 0.0

    for k in base_sd:
        assert float((m_es.state_dict()[k] - es_sd[k]).abs().max().item()) < 1e-6
        assert float((m_py.state_dict()[k] - py_sd[k]).abs().max().item()) < 1e-6
        mid = 0.5 * (es_sd[k].float() + py_sd[k].float())
        assert float((m_half.state_dict()[k].float() - mid).abs().max().item()) < 1e-5


def test_multi_skill_hybrid_parity_and_16e_20e_24e_scaling() -> None:
    """Verify build_multi_skill_hybrid matches build_three_skill_hybrid_16e and scales to 20E/24E top-2."""
    torch.manual_seed(53)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    es = Track8TinyMoE(cfg, active_count=16)
    py = Track8TinyMoE(cfg, active_count=16)
    fr = Track8TinyMoE(cfg, active_count=16)
    # Share exact frozen core non-MoE weights
    for m in (es, py, fr):
        m.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
        for blk in m.blocks:
            blk.moe.w_gate_up.data[:4].normal_(std=0.05)
            blk.moe.w_down.data[:4].normal_(std=0.05)
            blk.moe.gate.weight.data[:4].normal_(std=0.05)

    en_ranked = [list(range(15, -1, -1)) for _ in range(cfg.n_layer)]
    cold = [[0, 1, 2, 3] for _ in range(cfg.n_layer)]

    h_old, _ = build_three_skill_hybrid_16e(base, es, py, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold)
    h_new, pools_3 = build_multi_skill_hybrid(
        base, [("spanish_4", es), ("python_4", py)], n_english_keep=8, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
    )
    xb = torch.randint(0, cfg.vocab_size, (4, 16))
    with torch.no_grad():
        l_old, _, _ = h_old(xb)
        l_new, _, _ = h_new(xb)
    # Exact permutation invariance across expert slot ordering
    assert float((l_old - l_new).abs().max().item()) < 1e-5
    assert set(pools_3.keys()) == {"english_8", "spanish_4", "python_4"}

    # 4-Skill scaling: 16E (4+4+4+4), 20E (8+4+4+4), 24E (12+4+4+4), all top-2 active!
    carts = [("spanish_4", es), ("python_4", py), ("french_4", fr)]
    for n_en, exp_total in ((4, 16), (8, 20), (12, 24)):
        h4, p4 = build_multi_skill_hybrid(
            base, carts, n_english_keep=n_en, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
        )
        assert h4.config.n_experts_max == exp_total
        assert h4.config.top_k == 2
        for l_idx in range(cfg.n_layer):
            assert h4.blocks[l_idx].moe.active_count == exp_total
            all_slots = sum((p4[k][l_idx] for k in p4), [])
            assert len(all_slots) == exp_total and set(all_slots) == set(range(exp_total))
        with torch.no_grad():
            logits, ce, aux = h4(xb, targets=xb)
        assert logits.shape == (4, 16, cfg.vocab_size)
        assert ce is not None and math.isfinite(float(ce.item())) and math.isfinite(float(aux.item()))
