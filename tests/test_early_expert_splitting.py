"""Unit tests for Early Expert Splitting (Track 7 TinyMoE + NEAT mitosis)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_early_expert_splitting import (  # noqa: E402
    FORBIDDEN_3090_B_UUID,
    TinyMoE,
    TinyMoEConfig,
    measure_daughter_divergence,
    resolve_safe_gpu,
    split_experts_doubling_,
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


def test_tinymoe_forward_backward_and_active_count_masking() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = TinyMoE(cfg, active_count=4)
    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.randint(0, cfg.vocab_size, (4, 16))

    logits, ce, aux = model(x, targets=y)
    assert logits.shape == (4, 16, cfg.vocab_size)
    assert ce is not None and torch.isfinite(ce)
    assert torch.isfinite(aux)
    (ce + 0.01 * aux).backward()

    # Inactive experts [4:16] must receive strictly zero gradients!
    for blk in model.blocks:
        assert blk.moe.w_gate_up.grad is not None
        assert float(blk.moe.w_gate_up.grad[4:].abs().max().item()) == 0.0
        assert float(blk.moe.w_down.grad[4:].abs().max().item()) == 0.0
        assert float(blk.moe.gate.weight.grad[4:].abs().max().item()) == 0.0


def test_mitosis_split_preserves_continuity_and_resets_daughter_adam_state() -> None:
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = TinyMoE(cfg, active_count=4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Run 2 training steps so AdamW state is populated
    cal = torch.randint(0, cfg.vocab_size, (8, 17))
    for _ in range(2):
        opt.zero_grad()
        _, ce, aux = model(cal[:, :-1], targets=cal[:, 1:])
        assert ce is not None
        (ce + 0.01 * aux).backward()
        opt.step()

    # Artificially dirty daughter optimizer slots to prove split clears them
    for blk in model.blocks:
        for p in (blk.moe.gate.weight, blk.moe.w_gate_up, blk.moe.w_down):
            opt.state[p]["exp_avg"][4:8].fill_(9.0)
            opt.state[p]["exp_avg_sq"][4:8].fill_(9.0)

    ev = split_experts_doubling_(model, opt, cal, use_pca_steering=True, steer_alpha=0.05, noise_scale=0.005)
    assert ev["old_k"] == 4 and ev["new_k"] == 8
    assert abs(ev["dCE_nats"]) < 0.05  # near-zero step-0 shock!
    for blk in model.blocks:
        assert blk.moe.active_count == 8
        for p in (blk.moe.gate.weight, blk.moe.w_gate_up, blk.moe.w_down):
            assert float(opt.state[p]["exp_avg"][4:8].abs().max().item()) == 0.0
            assert float(opt.state[p]["exp_avg_sq"][4:8].abs().max().item()) == 0.0

    # Second split 8 -> 16
    ev2 = split_experts_doubling_(model, opt, cal, use_pca_steering=True, steer_alpha=0.05, noise_scale=0.005)
    assert ev2["old_k"] == 8 and ev2["new_k"] == 16
    div = measure_daughter_divergence(model)
    assert "split_4_to_8" in div and "split_8_to_16" in div


def test_resolve_safe_gpu_refuses_3090_b(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", FORBIDDEN_3090_B_UUID)
    with pytest.raises(RuntimeError, match="Forbidden 3090_B"):
        resolve_safe_gpu("3090_a")


def test_eval_induction_routing_rates_and_cold_muting() -> None:
    from head_census.tasks.induction import InductionBatch
    from run_early_expert_splitting import (
        collect_domain_routing_rates,
        evaluate_cold_muting_25pct,
        evaluate_moe_induction,
    )

    torch.manual_seed(2)
    cfg = _tiny_cfg()
    model = TinyMoE(cfg, active_count=16)
    dev = torch.device("cpu")
    ind = InductionBatch(input_ids=torch.randint(0, cfg.vocab_size, (4, 1 + 2 * 10)), half_len=10)
    ind_res = evaluate_moe_induction(model, ind, dev)
    assert ind_res["ppl"] > 1.0 and 0.0 <= ind_res["accuracy_pct"] <= 100.0

    val_x = torch.randint(0, cfg.vocab_size, (8, 16))
    val_y = torch.randint(0, cfg.vocab_size, (8, 16))
    rates = collect_domain_routing_rates(model, val_x, dev, batch_size=4)
    assert rates.shape == (cfg.n_layer, 16)
    assert rates.sum(axis=-1) == pytest.approx([2.0, 2.0], abs=1e-4)

    mute = evaluate_cold_muting_25pct(model, rates, val_x, val_y, dev)
    assert mute["intact_ppl"] > 1.0 and mute["muted25_ppl"] > 1.0
