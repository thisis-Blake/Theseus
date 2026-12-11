"""Mandatory unit tests for Track 10 (Project Theseus): Hierarchical Cartridge Routing."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_early_expert_splitting import TinyMoEConfig  # noqa: E402
from run_track8_fortification import build_multi_skill_hybrid  # noqa: E402
from run_track8_unseen_skill_packing import Track8TinyMoE  # noqa: E402
from run_track10_hierarchical_routing import (  # noqa: E402
    HierarchicalMoELayer,
    PrivateCartridgePool,
    assemble_native_hierarchical_hybrid,
    build_hierarchical_from_track8_pools,
    build_native_hierarchical_cartridge_model,
    fit_cosine_centroids_,
    save_native_cartridge_checkpoint,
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


def test_zero_shock_birth_dce_exact_zero() -> None:
    """Test 1: Native 2-level hierarchical cartridge has exact dCE == 0.0 and 0.0 logit diff at birth."""
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold = [[0, 3, 7, 15], [1, 4, 8, 12]]
    en_ranked = [list(range(15, -1, -1)) for _ in range(cfg.n_layer)]

    # Reference evicted 12-core base
    base_ev = Track8TinyMoE(cfg, active_count=16)
    base_ev.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
    for l_idx, blk in enumerate(base_ev.blocks):
        for c in cold[l_idx]:
            blk.moe.eval_mute_mask[c] = True
    base_ev.eval()
    xb, yb = cal[:, :-1], cal[:, 1:]
    with torch.no_grad():
        logits_ev12, ce_ev12, _ = base_ev(xb, targets=yb)
    assert ce_ev12 is not None

    model, trainable_params, birth = build_native_hierarchical_cartridge_model(
        base, cold, en_ranked, cal, cart_name="spanish_4", seed=42
    )
    assert len(trainable_params) > 0
    assert abs(birth["dCE_birth_nats"]) == pytest.approx(0.0, abs=1e-5)

    model.eval()
    with torch.no_grad():
        logits_birth, ce_birth, _ = model(xb, targets=yb)
    assert ce_birth is not None
    assert float((logits_birth - logits_ev12).abs().max().item()) < 1e-5
    assert abs(float(ce_birth.item() - ce_ev12.item())) < 1e-5

    # Verify newborn W_down == 0 identically
    for blk in model.blocks:
        assert float(blk.moe.pools[1].w_down.abs().max().item()) == 0.0


def test_exact_zero_drift_on_frozen_core_native_and_switchboard_fit() -> None:
    """Test 2: Exact 0.0 drift on frozen core (12E + 12 router + attn + wte + ln) in 10B and on all 24E + locals in 10A(c)."""
    torch.manual_seed(22)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold = [[0, 1, 2, 3], [0, 1, 2, 3]]
    en_ranked = [list(range(15, -1, -1)) for _ in range(cfg.n_layer)]

    # Part 10B: Native hierarchical cartridge training
    model_b, trainable_b, _ = build_native_hierarchical_cartridge_model(
        base, cold, en_ranked, cal, cart_name="spanish_4", seed=55
    )
    frozen_snap_b = {k: v.detach().clone() for k, v in model_b.named_parameters() if not v.requires_grad}
    opt_b = torch.optim.AdamW(trainable_b, lr=1e-2, weight_decay=0.01)
    model_b.train()
    for _ in range(8):
        opt_b.zero_grad(set_to_none=True)
        xb = torch.randint(0, cfg.vocab_size, (4, 16))
        yb = torch.randint(0, cfg.vocab_size, (4, 16))
        ce, aux = model_b.forward_loss_only(xb, yb, n_ce_chunks=2)
        (ce + 0.05 * aux).backward()
        for name, p in model_b.named_parameters():
            if not p.requires_grad:
                assert p.grad is None, f"Frozen param got grad: {name}"
        opt_b.step()

    named_b = dict(model_b.named_parameters())
    for k, v0 in frozen_snap_b.items():
        assert float((named_b[k].detach() - v0).abs().max().item()) == 0.0, f"10B frozen drifted: {k}"
    # Verify Switchboard trigger woke up and moved strictly > 0
    assert any(float(blk.moe.cart_triggers_w[1].abs().max().item()) > 0.0 for blk in model_b.blocks)

    # Part 10A(c): Tiny Switchboard-only fit freezes ALL experts AND ALL private local routers bit-for-bit!
    es = Track8TinyMoE(cfg, active_count=16)
    py = Track8TinyMoE(cfg, active_count=16)
    fr = Track8TinyMoE(cfg, active_count=16)
    sw_m = build_hierarchical_from_track8_pools(
        base,
        [("spanish_4", es), ("python_4", py), ("french_4", fr)],
        en_ranked_by_layer=en_ranked,
        cold_indices_by_layer=cold,
        n_english_keep=12,
        sw_mode="linear",
        dispatch_mode="joint_top2",
        sw_trainable=True,
    )
    sw_params = [p for p in sw_m.parameters() if p.requires_grad]
    assert sum(p.numel() for p in sw_params) == cfg.n_layer * 4 * cfg.d_model
    frozen_snap_a = {k: v.detach().clone() for k, v in sw_m.named_parameters() if not v.requires_grad}
    opt_a = torch.optim.AdamW(sw_params, lr=1e-2)
    sw_m.train()
    for _ in range(5):
        opt_a.zero_grad(set_to_none=True)
        xb = torch.randint(0, cfg.vocab_size, (4, 16))
        yb = torch.randint(0, cfg.vocab_size, (4, 16))
        ce, aux = sw_m.forward_loss_only(xb, yb, n_ce_chunks=2)
        (ce + 0.01 * aux).backward()
        opt_a.step()
    named_a = dict(sw_m.named_parameters())
    for k, v0 in frozen_snap_a.items():
        assert float((named_a[k].detach() - v0).abs().max().item()) == 0.0, f"10A(c) frozen drifted: {k}"
    assert any(float(blk.moe.sw_weight.abs().max().item()) > 0.0 for blk in sw_m.blocks)


def test_exact_probability_conservation_and_lse_flat_identity() -> None:
    """Test 3: Exact 2-level probability conservation (sum == 1.0), exact top-2 dispatch, & LSE==Flat identity."""
    torch.manual_seed(33)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    carts = []
    for s in (1, 2, 3):
        m = Track8TinyMoE(cfg, active_count=16)
        m.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
        for blk in m.blocks:
            blk.moe.w_gate_up.data[:4].normal_(std=0.05)
            blk.moe.w_down.data[:4].normal_(std=0.05)
            blk.moe.gate.weight.data[:4].normal_(std=0.05)
        carts.append((f"cart_{s}", m))

    cold = [[0, 1, 2, 3], [0, 1, 2, 3]]
    en_ranked = [list(range(15, -1, -1)) for _ in range(cfg.n_layer)]
    hm = build_hierarchical_from_track8_pools(
        base, carts, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold, n_english_keep=12
    )
    cal = [torch.randint(0, cfg.vocab_size, (4, 16)) for _ in range(4)]
    fit_cosine_centroids_(hm, cal, torch.device("cpu"), batch_size=4)

    # Check exact probability conservation across every sw_mode & dispatch_mode
    x_h = torch.randn(2, 8, cfg.d_model)
    flat_h = x_h.reshape(-1, cfg.d_model)
    for sw_m in ("lse", "lse_norm", "max", "centroid", "linear", "base_zero_linear"):
        for dp_m in ("joint_top2", "top2_cart_adaptive", "base_plus_top1_joint", "base_plus_top1_adaptive"):
            hm.set_routing_mode(sw_mode=sw_m, dispatch_mode=dp_m)
            moe0 = hm.blocks[0].moe
            _, sw_p, loc_ps, j_p = moe0.compute_switchboard_and_locals(flat_h)
            assert torch.allclose(sw_p.sum(dim=-1), torch.ones(flat_h.shape[0]), atol=1e-5)
            for lp in loc_ps:
                assert torch.allclose(lp.sum(dim=-1), torch.ones(flat_h.shape[0]), atol=1e-5)
            assert torch.allclose(j_p.sum(dim=-1), torch.ones(flat_h.shape[0]), atol=1e-5)
            out, aux, tk_idx, _, _ = moe0(x_h)
            assert out.shape == x_h.shape
            assert tk_idx.shape == (flat_h.shape[0], 2)  # exact top-2 FLOP parity!
            assert math.isfinite(float(aux.item()))

    # Exact algebraic identity: sw_mode='lse' + dispatch_mode='joint_top2' == flat 24E hybrid!
    flat_24e, _ = build_multi_skill_hybrid(
        base, carts, n_english_keep=12, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
    )
    hm.set_routing_mode(sw_mode="lse", dispatch_mode="joint_top2")
    xb = torch.randint(0, cfg.vocab_size, (4, 16))
    with torch.no_grad():
        l_flat, _, _ = flat_24e(xb)
        l_lse, _, _ = hm(xb)
    assert float((l_flat - l_lse).abs().max().item()) < 1e-4


def test_zero_intra_cartridge_routing_disturbance_on_append_and_native_assembly(tmp_path: Path) -> None:
    """Test 4: Appending new cartridges causes EXACT 0.0 intra-cartridge routing disturbance, and native assembly matches single-cartridge when other muted."""
    torch.manual_seed(44)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold = [[0, 1, 2, 3], [0, 1, 2, 3]]
    en_ranked = [list(range(15, -1, -1)) for _ in range(cfg.n_layer)]

    # Train two tiny independent native cartridges
    ckpts = []
    models_single = []
    for name, seed in (("spanish", 71), ("french", 72)):
        m, params, _ = build_native_hierarchical_cartridge_model(
            base, cold, en_ranked, cal, cart_name=f"{name}_4", seed=seed
        )
        opt = torch.optim.AdamW(params, lr=1e-2)
        m.train()
        for _ in range(6):
            opt.zero_grad(set_to_none=True)
            ce, aux = m.forward_loss_only(cal[:4, :-1], cal[:4, 1:], n_ce_chunks=2)
            (ce + 0.05 * aux).backward()
            opt.step()
        m.eval()
        p_ck = tmp_path / f"{name}.pt"
        save_native_cartridge_checkpoint(
            m, p_ck, domain=name, seed=501, step=10000, cold_indices_by_layer=cold, en_ranked_by_layer=en_ranked
        )
        ckpts.append((f"{name}_4", torch.load(p_ck, map_location="cpu", weights_only=False)))
        models_single.append(m)

    # Assemble 1-cartridge (Base + Es) vs 2-cartridge (Base + Es + Fr)
    hyb_1 = assemble_native_hierarchical_hybrid(
        base, [ckpts[0]], en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
    )
    hyb_2 = assemble_native_hierarchical_hybrid(
        base, ckpts, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
    )

    # Verify EXACT 0.0 intra-cartridge routing disturbance on BOTH Base (pool 0) and Spanish (pool 1)!
    h_test = torch.randn(32, cfg.d_model)
    for l_idx in range(cfg.n_layer):
        _, _, loc_1, _ = hyb_1.blocks[l_idx].moe.compute_switchboard_and_locals(h_test)
        _, _, loc_2, _ = hyb_2.blocks[l_idx].moe.compute_switchboard_and_locals(h_test)
        assert float((loc_1[0] - loc_2[0]).abs().max().item()) == 0.0  # Base local probs unchanged
        assert float((loc_1[1] - loc_2[1]).abs().max().item()) == 0.0  # Spanish local probs unchanged

    # Verify silencing French trigger (-1e9) makes hyb_2 reproduce intact Spanish single model EXACTLY!
    for blk in hyb_2.blocks:
        blk.moe.cart_triggers_b[2].data.fill_(-1e9)
    xb = cal[:4, :-1]
    with torch.no_grad():
        l_es_single, _, _ = models_single[0](xb)
        l_hyb2_es, _, _ = hyb_2(xb)
    assert float((l_es_single - l_hyb2_es).abs().max().item()) < 1e-4
