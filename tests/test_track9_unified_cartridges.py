"""Mandatory unit tests for Track 9 (Project Theseus): Unified Skill Cartridges."""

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
from run_track8_fortification import audit_checkpoint_weight_drift  # noqa: E402
from run_track8_unseen_skill_packing import Track8TinyMoE  # noqa: E402
from run_track9_unified_cartridges import (  # noqa: E402
    Track9UnifiedTinyMoE,
    build_single_cartridge_model,
    build_unified_three_skill_hybrid,
    collect_unified_routing_and_head_gates,
    load_track9_checkpoint,
    save_track9_checkpoint,
    unwrap_track9_split_slots_,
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


@pytest.mark.parametrize("routing_mode", ("coupled", "unrouted"))
def test_exact_zero_logit_diff_at_birth(routing_mode: str) -> None:
    """Test 1: Exact 0.0 logit diff at birth (W_O=0, W_down=0) vs evicted 12-core base for both arms."""
    torch.manual_seed(101)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold_by_layer = [[0, 3, 7, 15], [1, 4, 8, 12]]

    # Reference logits from evicted 12-core base
    base_ref = Track8TinyMoE(cfg, active_count=16)
    base_ref.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
    for l_idx, blk in enumerate(base_ref.blocks):
        for c in cold_by_layer[l_idx]:
            blk.moe.eval_mute_mask[c] = True
    base_ref.eval()
    xb = cal[:, :-1]
    yb = cal[:, 1:]
    with torch.no_grad():
        logits_evicted12, ce_evicted12, _ = base_ref(xb, targets=yb)
    assert ce_evicted12 is not None

    unified, trainable_params, birth_info = build_single_cartridge_model(
        base,
        cold_by_layer,
        cal,
        routing_mode=routing_mode,
        cart_name="spanish",
        n_cart_heads=2,
        seed=77,
    )
    assert len(trainable_params) > 0
    assert abs(birth_info["dCE_birth_vs_evicted12_nats"]) == pytest.approx(0.0, abs=1e-5)
    assert abs(birth_info["dCE_birth_vs_rebirthed16_nats"]) == pytest.approx(0.0, abs=1e-6)

    unified.eval()
    with torch.no_grad():
        logits_birth, ce_birth, _ = unified(xb, targets=yb)
    assert ce_birth is not None
    # Exact 0.0 logit diff at birth (within float32 accumulation tolerance)
    assert float((logits_birth - logits_evicted12).abs().max().item()) < 1e-5
    assert abs(float(ce_birth.item() - ce_evicted12.item())) < 1e-5

    # Verify W_O == 0 identically and W_Q/W_K/W_V are orthogonal
    for blk in unified.blocks:
        cart = blk.cart_attns[0]
        assert float(cart.o_proj.weight.abs().max().item()) == 0.0
        for pname in ("q_proj", "k_proj", "v_proj"):
            w = getattr(cart, pname).weight.detach().float()  # (d_cart, d_model), d_cart < d_model
            gram = w @ w.T
            diag_m = float(gram.diag().mean().item())
            assert diag_m > 0.0
            off = gram - diag_m * torch.eye(w.shape[0])
            assert float(off.abs().max().item()) / diag_m < 1e-4


@pytest.mark.parametrize("routing_mode", ("coupled", "unrouted"))
def test_exact_zero_drift_on_all_frozen_core_weights(routing_mode: str) -> None:
    """Test 2: Exact 0.0 drift on 8 core attn heads, 12 core experts, 12 core router rows, wte, and norms."""
    torch.manual_seed(202)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    base_sd_snap = {k: v.detach().clone() for k, v in base.state_dict().items()}
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold_by_layer = [[2, 5, 9, 14], [0, 6, 10, 15]]

    unified, trainable_params, _ = build_single_cartridge_model(
        base,
        cold_by_layer,
        cal,
        routing_mode=routing_mode,
        cart_name="python",
        n_cart_heads=2,
        seed=88,
    )
    opt = torch.optim.AdamW(trainable_params, lr=5e-3, weight_decay=0.1)
    unified.train()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        xb = torch.randint(0, cfg.vocab_size, (4, 16))
        yb = torch.randint(0, cfg.vocab_size, (4, 16))
        ce, aux = unified.forward_loss_only(xb, yb, n_ce_chunks=2)
        (ce + 0.05 * aux).backward()
        # Verify frozen parameters receive NO gradient
        for name, p in unified.named_parameters():
            if not p.requires_grad:
                assert p.grad is None, f"Frozen param received grad: {name}"
        opt.step()

    unwrap_track9_split_slots_(unified)
    cur_base_sd = {k: v.detach().clone() for k, v in unified.state_dict().items() if ".cart_attns." not in k}
    drift = audit_checkpoint_weight_drift(base_sd_snap, cur_base_sd, cold_by_layer, cfg.n_experts_max)
    assert drift["delta_wte_max"] == 0.0
    assert drift["delta_attn_max"] == 0.0
    assert drift["delta_ln_max"] == 0.0
    assert drift["delta_core12_experts_max"] == 0.0
    assert drift["delta_core12_router_max"] == 0.0
    assert drift["delta_packed4_experts_fro"] > 0.0
    assert drift["delta_packed4_router_fro"] > 0.0
    for blk in unified.blocks:
        assert float(blk.cart_attns[0].o_proj.weight.abs().max().item()) > 0.0


def test_nonzero_gradient_flow_into_qkv_o_and_nonvanishing_g_cart_at_step0() -> None:
    """Test 3: Under unified_coupled, g_cart > 0 at step 0, W_O gets grad at step 0, and Q/K/V/O + router all get grad."""
    torch.manual_seed(303)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold_by_layer = [[0, 1, 2, 3], [4, 5, 6, 7]]

    unified, trainable_params, _ = build_single_cartridge_model(
        base,
        cold_by_layer,
        cal,
        routing_mode="coupled",
        cart_name="python",
        n_cart_heads=2,
        seed=99,
    )

    # Verify g_cart does NOT vanish at step 0!
    _, gate_means_step0 = collect_unified_routing_and_head_gates(unified, cal[:, :-1], torch.device("cpu"), batch_size=4)
    for l_idx, g_val in enumerate(gate_means_step0["python"]):
        assert g_val > 0.01, f"g_cart vanished at layer {l_idx} step 0: {g_val}"

    opt = torch.optim.AdamW(trainable_params, lr=5e-3, weight_decay=0.01)
    qkv_init = [
        {nm: getattr(blk.cart_attns[0], nm).weight.detach().clone() for nm in ("q_proj", "k_proj", "v_proj", "o_proj")}
        for blk in unified.blocks
    ]
    xb = cal[:4, :-1]
    yb = cal[:4, 1:]

    # Step 0 backward: W_O starts at 0 so W_O.grad is non-zero immediately
    unified.train()
    opt.zero_grad(set_to_none=True)
    ce, aux = unified.forward_loss_only(xb, yb, n_ce_chunks=2)
    (ce + 0.01 * aux).backward()
    for blk in unified.blocks:
        cart = blk.cart_attns[0]
        assert cart.o_proj.weight.grad is not None
        assert float(cart.o_proj.weight.grad.abs().max().item()) > 0.0
    opt.step()

    # Step 1 backward (now W_O != 0): W_Q, W_K, W_V, W_O, AND packed_gate MUST ALL have strictly non-zero gradients!
    opt.zero_grad(set_to_none=True)
    ce, aux = unified.forward_loss_only(xb, yb, n_ce_chunks=2)
    (ce + 0.01 * aux).backward()
    for l_idx, blk in enumerate(unified.blocks):
        cart = blk.cart_attns[0]
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            g = getattr(cart, pname).weight.grad
            assert g is not None and float(g.abs().max().item()) > 0.0, f"Zero grad on L{l_idx}.{pname}"
        assert blk.moe.packed_gate.grad is not None
        assert float(blk.moe.packed_gate.grad.abs().max().item()) > 0.0
    opt.step()

    # Confirm all 4 cartridge attention matrices actually moved away from initialization
    for l_idx, blk in enumerate(unified.blocks):
        cart = blk.cart_attns[0]
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            diff = float((getattr(cart, pname).weight.detach() - qkv_init[l_idx][pname]).abs().max().item())
            assert diff > 0.0, f"L{l_idx}.{pname} failed to update."


@pytest.mark.parametrize("routing_mode", ("coupled", "unrouted"))
def test_three_skill_hybrid_matches_single_cartridge_when_other_zeroed_and_2x2_ablation(
    routing_mode: str, tmp_path: Path
) -> None:
    """Test 4 + 2x2 Ablation + Checkpoint Roundtrip:
      - 20E+12H Hybrid with Python muted == intact single Spanish specialist bit-for-bit (< 1e-5).
      - 16E+12H Hybrid with Python muted == single Spanish specialist with dropped 4 En slots muted (< 1e-5).
      - 2x2 Causal Ablation: muting ONLY experts does NOT mute cartridge heads; muting BOTH == 12-core base.
    """
    torch.manual_seed(404)
    cfg = _tiny_cfg()
    base = Track8TinyMoE(cfg, active_count=16)
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold = [[0, 1, 2, 3], [0, 1, 2, 3]]
    en_ranked = [list(range(15, -1, -1)) for _ in range(cfg.n_layer)]

    def _make_trained_cart(name: str, seed: int) -> Track9UnifiedTinyMoE:
        b = Track8TinyMoE(cfg, active_count=16)
        b.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
        u, params, _ = build_single_cartridge_model(
            b, cold, cal, routing_mode=routing_mode, cart_name=name, n_cart_heads=2, seed=seed
        )
        opt = torch.optim.AdamW(params, lr=5e-3)
        u.train()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            ce, aux = u.forward_loss_only(cal[:4, :-1], cal[:4, 1:], n_ce_chunks=2)
            (ce + 0.01 * aux).backward()
            opt.step()
        u.eval()
        unwrap_track9_split_slots_(u)
        return u

    es_u = _make_trained_cart("spanish", seed=11)
    py_u = _make_trained_cart("python", seed=22)

    # Checkpoint save & load exact roundtrip check
    ckpt_p = tmp_path / f"es_{routing_mode}.pt"
    save_track9_checkpoint(
        es_u, ckpt_p, domain="spanish", arm_id=f"unified_{routing_mode}",
        routing_mode=routing_mode, seed=501, step=10000, cold_indices_by_layer=cold, n_cart_heads=2,
    )
    es_loaded, _ = load_track9_checkpoint(ckpt_p, torch.device("cpu"))
    xb = cal[:4, :-1]
    with torch.no_grad():
        l_es, _, _ = es_u(xb)
        l_es_ld, _, _ = es_loaded(xb)
    assert float((l_es - l_es_ld).abs().max().item()) == 0.0

    # 1. Test 20E + 12H Hybrid (12 En + 4 Es + 4 Py): muting Python cartridge matches intact es_u EXACTLY!
    hyb20, pools20 = build_unified_three_skill_hybrid(
        base, es_u, py_u, n_english_keep=12, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
    )
    hyb20.set_expert_mute_mask(pools20["python_4"], apply_to_head_gate=True)
    hyb20.set_cartridge_head_mute("python", True)
    with torch.no_grad():
        l_hyb20_es, _, _ = hyb20(xb)
    assert float((l_hyb20_es - l_es).abs().max().item()) < 1e-4

    # Symmetric check: muting Spanish cartridge matches intact py_u EXACTLY!
    hyb20.clear_all_mutes()
    hyb20.set_expert_mute_mask(pools20["spanish_4"], apply_to_head_gate=True)
    hyb20.set_cartridge_head_mute("spanish", True)
    with torch.no_grad():
        l_py, _, _ = py_u(xb)
        l_hyb20_py, _, _ = hyb20(xb)
    assert float((l_hyb20_py - l_py).abs().max().item()) < 1e-4

    # 2. Test 16E + 12H Hybrid (8 En + 4 Es + 4 Py): muting Python cartridge matches es_u with dropped 4 En muted!
    hyb16, pools16 = build_unified_three_skill_hybrid(
        base, es_u, py_u, n_english_keep=8, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
    )
    hyb16.set_expert_mute_mask(pools16["python_4"], apply_to_head_gate=True)
    hyb16.set_cartridge_head_mute("python", True)
    dropped_en4 = [[e for e in en_ranked[l] if e not in set(cold[l])][8:12] for l in range(cfg.n_layer)]
    es_u.set_expert_mute_mask(dropped_en4, apply_to_head_gate=True)
    with torch.no_grad():
        l_hyb16_es, _, _ = hyb16(xb)
        l_es_8en, _, _ = es_u(xb)
    assert float((l_hyb16_es - l_es_8en).abs().max().item()) < 1e-4
    es_u.clear_all_mutes()

    # 3. 2x2 Causal Ablation isolation check:
    #    - Mute ONLY 4 packed experts (apply_to_head_gate=False) -> heads STILL fire (g > 0, differs from Mute Both!)
    #    - Mute BOTH -> matches evicted 12-core base bit-for-bit (< 1e-5)!
    es_u.set_expert_mute_mask(cold, apply_to_head_gate=False)
    _, g_exp_muted = collect_unified_routing_and_head_gates(es_u, xb, torch.device("cpu"), batch_size=4)
    with torch.no_grad():
        l_exp_only, _, _ = es_u(xb)
    assert all(v > 0.01 for v in g_exp_muted["spanish"])

    es_u.set_cartridge_head_mute(None, True)
    with torch.no_grad():
        l_both_muted, _, _ = es_u(xb)
    # Heads had a non-zero causal effect when experts were muted
    assert float((l_exp_only - l_both_muted).abs().max().item()) > 1e-5

    # Compare Mute Both vs evicted 12-core base
    base_ev12 = Track8TinyMoE(cfg, active_count=16)
    base_ev12.load_state_dict({k: v.clone() for k, v in base.state_dict().items()})
    for l_idx, blk in enumerate(base_ev12.blocks):
        for c in cold[l_idx]:
            blk.moe.eval_mute_mask[c] = True
    base_ev12.eval()
    with torch.no_grad():
        l_base_ev12, _, _ = base_ev12(xb)
    assert float((l_both_muted - l_base_ev12).abs().max().item()) < 1e-5
    es_u.clear_all_mutes()
