"""Unit tests for Track 8: Unseen Skill Expert Packing / Neurogenesis & Twin MoE Transplanting."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from head_census.hygiene import FORBIDDEN_3090_B_UUID, RTX_3090_A_UUID  # noqa: E402
from run_early_expert_splitting import TinyMoEConfig  # noqa: E402
from run_track1_part1e_procrustes import solve_orthogonal_procrustes  # noqa: E402
from run_track8_unseen_skill_packing import (  # noqa: E402
    SplitSlotSwiGLUMoELayer,
    Track8SwiGLUMoELayer,
    Track8TinyMoE,
    apply_late_mitosis_fixed_,
    attach_tinymoe_lora_,
    build_base_adamw,
    build_three_skill_hybrid_16e,
    chunked_lm_head_ce,
    load_sliced_core_adamw_state_,
    merge_and_unwrap_tinymoe_lora_,
    rebirth_cold_slots_,
    resolve_track8_gpu,
    transplant_experts_into_host,
    unwrap_model_split_slots_,
    wrap_model_split_slots_,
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


def test_w_down_zero_rebirth_gives_exact_zero_dce() -> None:
    """Verify W_down=0 + fresh orthogonal W_gate_up gives exact dCE == 0.0 vs evicted 12-core base."""
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = Track8TinyMoE(cfg, active_count=16)
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold_by_layer = [[0, 3, 7, 15], [1, 4, 8, 12]]

    ev = rebirth_cold_slots_(model, cold_by_layer, cal, seed=123)
    assert abs(ev["dCE_rebirth_nats"]) == pytest.approx(0.0, abs=1e-6)

    # Verify W_down == 0 identically and W_gate_up is orthogonal on all rebirthed slots
    for l_idx, blk in enumerate(model.blocks):
        moe = blk.moe
        assert isinstance(moe, Track8SwiGLUMoELayer)
        for c in cold_by_layer[l_idx]:
            assert float(moe.w_down[c].abs().max().item()) == 0.0
            q = moe.w_gate_up[c].detach().float()  # (D, 2*d_ff), D < 2*d_ff -> rows orthonormal up to scale
            gram = q @ q.T
            diag_mean = float(gram.diag().mean().item())
            assert diag_mean > 0.0
            off_diag = gram - diag_mean * torch.eye(cfg.d_model)
            assert float(off_diag.abs().max().item()) / diag_mean < 1e-4

    # Even if a rebirthed slot IS forced into top-2, its W_down=0 output is identically zero regardless of W_gate_up
    x_test = torch.randn(4, 8, cfg.d_model)
    moe0 = model.blocks[0].moe
    assert isinstance(moe0, Track8SwiGLUMoELayer)
    moe0.w_gate_up.data[0].normal_(std=10.0)
    h_gu = x_test @ moe0.w_gate_up[0]
    h_g, h_u = h_gu.chunk(2, dim=-1)
    y_slot = (torch.nn.functional.silu(h_g) * h_u) @ moe0.w_down[0]
    assert float(y_slot.abs().max().item()) == 0.0


def test_frozen_core_packing_leaves_12_core_experts_bit_for_bit_untouched() -> None:
    """Verify frozen_core_packing leaves 12 core experts, 12 core router rows, attn, & embeddings bit-for-bit untouched."""
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    model = Track8TinyMoE(cfg, active_count=16)
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    cold_by_layer = [[2, 5, 9, 14], [0, 6, 10, 15]]

    rebirth_cold_slots_(model, cold_by_layer, cal, seed=99)
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    packed_params, core_params = wrap_model_split_slots_(model, cold_by_layer, freeze_core=True)
    assert len(core_params) == 0
    assert len(packed_params) >= 6  # 2 layers * (gate, w_gate_up, w_down)

    opt = torch.optim.AdamW(packed_params, lr=5e-3, weight_decay=0.1)
    model.train()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        xb = torch.randint(0, cfg.vocab_size, (4, 16))
        yb = torch.randint(0, cfg.vocab_size, (4, 16))
        ce, aux = model.forward_loss_only(xb, yb, n_ce_chunks=2)
        (ce + 0.05 * aux).backward()
        opt.step()

    unwrap_model_split_slots_(model)
    after_sd = model.state_dict()

    packed_moved = 0.0
    for k, base_t in base_sd.items():
        cur_t = after_sd[k]
        if ".moe." in k and any(s in k for s in ("gate.weight", "w_gate_up", "w_down", "router_bias")):
            l_idx = int(k.split(".")[1])
            cold_set = set(cold_by_layer[l_idx])
            core_idx = [i for i in range(16) if i not in cold_set]
            core_diff = float((cur_t[core_idx] - base_t[core_idx]).abs().max().item())
            assert core_diff == 0.0, f"Core drifted on {k}: {core_diff}"
            if "gate.weight" in k:
                packed_moved = max(packed_moved, float((cur_t[cold_by_layer[l_idx]] - base_t[cold_by_layer[l_idx]]).abs().max().item()))
        else:
            diff = float((cur_t - base_t).abs().max().item())
            assert diff == 0.0, f"Frozen non-MoE weight drifted on {k}: {diff}"

    assert packed_moved > 0.0, "Packed router weights failed to update during training."


def test_centroid_plus_1sigma_late_mitosis_math_and_twin_capture() -> None:
    """Verify exact z_{p±}(h) = w_p^T h ± beta * u^T(h - mu_p) - beta * sigma_u identities & Adam reset."""
    torch.manual_seed(17)
    cfg = _tiny_cfg()
    model = Track8TinyMoE(cfg, active_count=16)
    opt = build_base_adamw(model, lr=1e-3, wd=0.1)

    cal = torch.randint(0, cfg.vocab_size, (12, 17))
    # Populate AdamW state with 2 training steps
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        ce, aux = model.forward_loss_only(cal[:, :-1], cal[:, 1:], n_ce_chunks=2)
        (ce + 0.01 * aux).backward()
        opt.step()

    cold_by_layer = [[0, 1, 2, 3], [0, 1, 2, 3]]
    hot_by_layer = [[12, 13, 14, 15], [12, 13, 14, 15]]

    # Capture original parent weights and pre-split hidden states for exact algebraic verification
    orig_w = [blk.moe.gate.weight.detach().float().clone() for blk in model.blocks]
    for blk in model.blocks:
        moe = blk.moe
        assert isinstance(moe, Track8SwiGLUMoELayer)
        for p in (moe.gate.weight, moe.w_gate_up, moe.w_down):
            opt.state[p]["exp_avg"][0:4].fill_(7.0)
            opt.state[p]["exp_avg_sq"][0:4].fill_(7.0)

    ev = apply_late_mitosis_fixed_(
        model,
        opt,
        cold_by_layer,
        hot_by_layer,
        cal,
        target_beta_sigma=0.75,
        noise_scale=0.01,
        seed=55,
    )
    assert ev["mean_beta"] > 0.0 and ev["mean_sigma_u"] > 0.0
    assert ev["post_split_twin_co_select_rate"] < 0.35

    # Exact algebraic check on every split pair (p, c):
    # w_p+ = w_p + beta*u, w_p- = w_p - beta*u  =>  w_p+ + w_p- == 2 * w_p_orig
    # b_p+ + b_p- == -2 * beta * sigma_u == -2 * target_beta_sigma == -1.50
    for l_idx, blk in enumerate(model.blocks):
        moe = blk.moe
        assert isinstance(moe, Track8SwiGLUMoELayer)
        assert moe.router_bias.requires_grad
        for p, c in zip(hot_by_layer[l_idx], cold_by_layer[l_idx]):
            wp_plus = moe.gate.weight.detach()[p].float()
            wp_minus = moe.gate.weight.detach()[c].float()
            wp_orig = orig_w[l_idx][p]
            bp_plus = float(moe.router_bias.detach()[p].item())
            bp_minus = float(moe.router_bias.detach()[c].item())

            # Symmetric weight split around w_p_orig
            assert torch.allclose(0.5 * (wp_plus + wp_minus), wp_orig, atol=1e-5)
            # Exact -beta*sigma_u average bias == -0.75
            assert 0.5 * (bp_plus + bp_minus) == pytest.approx(-0.75, abs=1e-4)

            # Reconstruct beta*u and verify exact logit at mu_p, mu_p + sigma_u*u, mu_p - sigma_u*u
            beta_u = 0.5 * (wp_plus - wp_minus)
            beta_norm = float(beta_u.norm().item())
            assert beta_norm > 0.0
            u_hat = beta_u / beta_norm
            sigma_u = 0.75 / beta_norm
            # Note: (bp_minus - bp_plus) / 2 = beta * (u^T mu_p)
            u_dot_mu = 0.5 * (bp_minus - bp_plus) / beta_norm
            h_mu = u_dot_mu * u_hat  # projection onto u equals u^T mu_p

            # At h = mu_p: z_+ == z_- == w_p^T h - 0.75
            z_p_mu = float((wp_plus @ h_mu).item()) + bp_plus
            z_c_mu = float((wp_minus @ h_mu).item()) + bp_minus
            z_orig_mu = float((wp_orig @ h_mu).item())
            assert z_p_mu == pytest.approx(z_orig_mu - 0.75, abs=1e-4)
            assert z_c_mu == pytest.approx(z_orig_mu - 0.75, abs=1e-4)

            # At h = mu_p + sigma_u * u: z_+ == w_p^T h EXACTLY, z_- == w_p^T h - 1.50
            h_pos = h_mu + sigma_u * u_hat
            assert float((wp_plus @ h_pos).item()) + bp_plus == pytest.approx(float((wp_orig @ h_pos).item()), abs=1e-4)
            assert float((wp_minus @ h_pos).item()) + bp_minus == pytest.approx(
                float((wp_orig @ h_pos).item()) - 1.50, abs=1e-4
            )

            # At h = mu_p - sigma_u * u: z_- == w_p^T h EXACTLY, z_+ == w_p^T h - 1.50
            h_neg = h_mu - sigma_u * u_hat
            assert float((wp_minus @ h_neg).item()) + bp_minus == pytest.approx(float((wp_orig @ h_neg).item()), abs=1e-4)
            assert float((wp_plus @ h_neg).item()) + bp_plus == pytest.approx(
                float((wp_orig @ h_neg).item()) - 1.50, abs=1e-4
            )

            # Daughter w_down cloned identically from parent
            assert torch.allclose(moe.w_down[c], moe.w_down[p], atol=0.0)

        # Daughter AdamW state cleanly zeroed
        for p in (moe.gate.weight, moe.w_gate_up, moe.w_down):
            assert float(opt.state[p]["exp_avg"][0:4].abs().max().item()) == 0.0
            assert float(opt.state[p]["exp_avg_sq"][0:4].abs().max().item()) == 0.0


def test_forbidden_3090_b_and_3090_a_gpu_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify resolve_track8_gpu strictly refuses forbidden 3090_B and leased 3090_A."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", FORBIDDEN_3090_B_UUID)
    with pytest.raises(RuntimeError, match="forbidden GPU 3090_B"):
        resolve_track8_gpu(allow_cpu=True)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", RTX_3090_A_UUID)
    with pytest.raises(RuntimeError, match="3090_A"):
        resolve_track8_gpu(allow_cpu=True)


def test_lora_zero_init_and_exact_merge_parity() -> None:
    """Verify LoRA starts at exact zero delta, trains only LoRA + router, and merges identically."""
    torch.manual_seed(23)
    cfg = _tiny_cfg()
    model = Track8TinyMoE(cfg, active_count=16)
    xb = torch.randint(0, cfg.vocab_size, (4, 16))
    yb = torch.randint(0, cfg.vocab_size, (4, 16))

    model.eval()
    with torch.no_grad():
        logits_before, ce_before, _ = model(xb, targets=yb)
    assert ce_before is not None

    lora_params, router_params = attach_tinymoe_lora_(model, attn_r=8, attn_alpha=16.0, expert_r=4, expert_alpha=8.0)
    with torch.no_grad():
        logits_init, ce_init, _ = model(xb, targets=yb)
    assert ce_init is not None
    assert float((logits_init - logits_before).abs().max().item()) < 1e-5
    assert abs(float(ce_init.item() - ce_before.item())) < 1e-6

    opt = torch.optim.AdamW(lora_params + router_params, lr=5e-3)
    model.train()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        ce, aux = model.forward_loss_only(xb, yb, n_ce_chunks=2)
        (ce + 0.01 * aux).backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        logits_wrapped, _, _ = model(xb)
    merge_and_unwrap_tinymoe_lora_(model)
    with torch.no_grad():
        logits_merged, _, _ = model(xb)
    assert float((logits_merged - logits_wrapped).abs().max().item()) < 1e-4


def test_split_slot_parity_chunked_ce_and_optimizer_slicing() -> None:
    """Verify SplitSlotSwiGLUMoELayer matches standard forward/backward & slices AdamW state cleanly."""
    torch.manual_seed(31)
    cfg = _tiny_cfg()
    model = Track8TinyMoE(cfg, active_count=16)
    opt_base = build_base_adamw(model, lr=1e-3, wd=0.1)
    xb = torch.randint(0, cfg.vocab_size, (4, 16))
    yb = torch.randint(0, cfg.vocab_size, (4, 16))

    # Verify chunked_lm_head_ce exact parity with full CE
    model.eval()
    with torch.no_grad():
        logits_std, ce_std, _ = model(xb, targets=yb)
        ce_chunk, _ = model.forward_loss_only(xb, yb, n_ce_chunks=4)
    assert ce_std is not None
    assert abs(float(ce_std.item() - ce_chunk.item())) < 1e-5

    # Populate base AdamW state
    model.train()
    opt_base.zero_grad(set_to_none=True)
    ce, aux = model.forward_loss_only(xb, yb, n_ce_chunks=2)
    (ce + 0.01 * aux).backward()
    opt_base.step()

    base_ckpt = {
        "optimizer_state_dict": opt_base.state_dict(),
        "optimizer_param_names_decay": [n for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2],
        "optimizer_param_names_no_decay": [n for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2],
    }

    model.eval()
    with torch.no_grad():
        logits_pre, _, _ = model(xb)

    cold_by_layer = [[1, 4, 9, 13], [2, 6, 11, 15]]
    packed_params, core_params = wrap_model_split_slots_(model, cold_by_layer, freeze_core=False)
    with torch.no_grad():
        logits_split, _, _ = model(xb)
    assert float((logits_split - logits_pre).abs().max().item()) < 1e-5

    opt_split = torch.optim.AdamW(
        [{"params": packed_params}, {"params": core_params}],
        lr=1e-3,
        betas=(0.9, 0.95),
    )
    restored = load_sliced_core_adamw_state_(opt_split, model, base_ckpt, torch.device("cpu"))
    assert restored == len(core_params)
    # Packed slots must have empty (fresh) AdamW state while core slots have restored state
    for p in packed_params:
        assert p not in opt_split.state
    for p in core_params:
        assert p in opt_split.state and "exp_avg" in opt_split.state[p]


def test_procrustes_expert_transplant_algebra_and_three_skill_hybrid() -> None:
    """Verify Procrustes weight fusion recovers exact rotated expert outputs & 3-skill hybrid packs 8+4+4."""
    torch.manual_seed(41)
    cfg = _tiny_cfg()
    host = Track8TinyMoE(cfg, active_count=16)
    donor = Track8TinyMoE(cfg, active_count=16)

    # Generate an exact random orthogonal rotation Q per layer: u_D = u_H @ Q
    q_list = []
    for _ in range(cfg.n_layer):
        a = torch.randn(cfg.d_model, cfg.d_model, dtype=torch.float64)
        q, _ = torch.linalg.qr(a)
        q_list.append(q)

    # Verify Procrustes recovers Q from synthetic activations and fuses exactly into donor slot s
    u_h = torch.randn(256, cfg.d_model, dtype=torch.float64)
    u_d = u_h @ q_list[0]
    r_in, _, _ = solve_orthogonal_procrustes(u_h, u_d)
    assert float((r_in - q_list[0]).abs().max().item()) < 1e-6

    slots = [[0, 1, 2, 3], [0, 1, 2, 3]]
    transplanted = transplant_experts_into_host(
        host,
        donor,
        slots,
        r_in_by_layer=q_list,
        r_out_by_layer=[q.T for q in q_list],
    )

    # Check exact functional identity for slot 0 in layer 0:
    # host_transplanted_expert(u_h) == donor_expert(u_h @ Q) @ Q^T
    u_test = torch.randn(16, cfg.d_model, dtype=torch.float32)
    q0 = q_list[0].float()
    d_moe = donor.blocks[0].moe
    t_moe = transplanted.blocks[0].moe
    assert isinstance(d_moe, Track8SwiGLUMoELayer) and isinstance(t_moe, Track8SwiGLUMoELayer)

    # Router logit equality
    z_donor = (u_test @ q0) @ d_moe.gate.weight[0]
    z_trans = u_test @ t_moe.gate.weight[0]
    assert float((z_trans - z_donor).abs().max().item()) < 1e-4

    # Expert SwiGLU output equality
    hg_d, hu_d = ((u_test @ q0) @ d_moe.w_gate_up[0]).chunk(2, dim=-1)
    y_donor_rot = ((torch.nn.functional.silu(hg_d) * hu_d) @ d_moe.w_down[0]) @ q0.T
    hg_t, hu_t = (u_test @ t_moe.w_gate_up[0]).chunk(2, dim=-1)
    y_trans = (torch.nn.functional.silu(hg_t) * hu_t) @ t_moe.w_down[0]
    assert float((y_trans - y_donor_rot).abs().max().item()) < 1e-4

    # Check 3-skill hybrid 16E pools partition all 16 slots cleanly (8 + 4 + 4)
    en_ranked = [list(range(15, -1, -1)) for _ in range(cfg.n_layer)]
    cold = [[0, 1, 2, 3] for _ in range(cfg.n_layer)]
    hybrid, pools = build_three_skill_hybrid_16e(
        host, donor, donor, en_ranked_by_layer=en_ranked, cold_indices_by_layer=cold
    )
    for l_idx in range(cfg.n_layer):
        all_idx = pools["english_8"][l_idx] + pools["spanish_4"][l_idx] + pools["python_4"][l_idx]
        assert len(all_idx) == 16 and set(all_idx) == set(range(16))
    assert isinstance(hybrid, Track8TinyMoE)
