"""CPU unit tests for Track 3B Gate 0 Diagnostics (0B, 0A) and 4 KB / 2M Router-Only Adapters."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import OlmoeConfig, OlmoeForCausalLM

from head_census.hygiene import FORBIDDEN_3090_B_UUID, RTX_4090_UUID
from head_census.models.olmoe import OLMoEExpertMasker, OLMoELMEvaluator
from head_census.tasks.prose import ProseBatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_track3b_gate0_and_router_adapter import (  # noqa: E402
    BaseOLMoEModelLoader,
    BiasedOlmoeTopKRouter,
    DeltaOlmoeTopKRouter,
    Gate0AMasker,
    analyze_packed_checkpoint_vs_base,
    attach_router_bias_adapter_,
    build_intact_lm_reference,
    calibrate_muted16_gate_sum_ratios,
    compute_router_bias_diagnostics,
    evaluate_lm_against_reference,
    merge_and_unwrap_router_gate_delta_,
    precompute_prose_teacher_logprobs,
    resolve_strict_3090_a,
    train_router_only_adapter,
    unwrap_router_bias_adapter_,
)
from run_track3b_packed_moe import (  # noqa: E402
    SFTExample,
    build_uniform_muted_mask,
    save_packed_delta_checkpoint,
)


def _make_tiny_olmoe(seed: int = 42, *, dtype: torch.dtype = torch.float32) -> OlmoeForCausalLM:
    torch.manual_seed(seed)
    cfg = OlmoeConfig(
        vocab_size=96,
        hidden_size=48,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        eos_token_id=1,
        pad_token_id=0,
        router_aux_loss_coef=0.0,
    )
    model = OlmoeForCausalLM(cfg).to(dtype=dtype)
    model.eval()
    return model


def _make_batch(num_seqs: int = 8, seq_len: int = 16, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(2, 90, (num_seqs, seq_len), generator=g, dtype=torch.long)


def _make_sft_examples(n: int = 12, seq_len: int = 16, seed: int = 19) -> list[SFTExample]:
    g = torch.Generator().manual_seed(seed)
    out: list[SFTExample] = []
    for _ in range(n):
        toks = torch.randint(2, 90, (seq_len,), generator=g).tolist()
        labels = [-100] * 6 + toks[6:]
        out.append(SFTExample(input_ids=toks, labels=labels))
    return out


# =============================================================================
# 1. Gate 0B: Clone Divergence Check
# =============================================================================


def test_gate0b_detects_exact_clones_and_known_divergence(tmp_path: Path) -> None:
    base_model = _make_tiny_olmoe(seed=101)
    cloned_model = _make_tiny_olmoe(seed=101)
    loader = BaseOLMoEModelLoader(base_model)

    # Layer 0: pack slots [6, 7] as EXACT clones of donors [0, 1]
    # Layer 1: pack slots [6, 7] as donors [2, 3] + orthogonal-like 20% L2 perturbation
    gen = torch.Generator().manual_seed(555)
    with torch.no_grad():
        l0 = cloned_model.model.layers[0].mlp.experts
        l0.down_proj[6].copy_(l0.down_proj[0])
        l0.down_proj[7].copy_(l0.down_proj[1])
        l0.gate_up_proj[6].copy_(l0.gate_up_proj[0])
        l0.gate_up_proj[7].copy_(l0.gate_up_proj[1])

        l1 = cloned_model.model.layers[1].mlp.experts
        for donor, slot in ((2, 6), (3, 7)):
            dn_d = l1.down_proj[donor].clone()
            noise_dn = torch.randn(dn_d.shape, generator=gen)
            # Orthogonalize noise vs dn_d and scale to exactly 0.25 * ||dn_d||
            proj = (noise_dn * dn_d).sum() / (dn_d * dn_d).sum()
            noise_dn = noise_dn - proj * dn_d
            noise_dn = noise_dn * (0.25 * torch.linalg.vector_norm(dn_d) / torch.linalg.vector_norm(noise_dn))
            l1.down_proj[slot].copy_(dn_d + noise_dn)

            gu_d = l1.gate_up_proj[donor].clone()
            noise_gu = torch.randn(gu_d.shape, generator=gen)
            proj_g = (noise_gu * gu_d).sum() / (gu_d * gu_d).sum()
            noise_gu = noise_gu - proj_g * gu_d
            noise_gu = noise_gu * (0.25 * torch.linalg.vector_norm(gu_d) / torch.linalg.vector_norm(noise_gu))
            l1.gate_up_proj[slot].copy_(gu_d + noise_gu)

    ckpt_path = tmp_path / "packed_test.safetensors"
    save_packed_delta_checkpoint(cloned_model, {0: [6, 7], 1: [6, 7]}, ckpt_path)

    res = analyze_packed_checkpoint_vs_base(ckpt_path, loader)
    assert res["total_packed_slices"] == 4
    assert res["donor_argmax_agreement_dn_vs_gu_pct"] == 100.0

    # Layer 0 exact clones: cos_sim == 1.0, rel_l2 == 0.0
    assert abs(res["per_layer"][0]["down_proj_cos_sim_mean"] - 1.0) < 1e-5
    assert abs(res["per_layer"][0]["down_proj_rel_l2_mean"]) < 1e-5
    assert abs(res["per_layer"][0]["gate_up_proj_cos_sim_mean"] - 1.0) < 1e-5

    # Layer 1 25% orthogonal perturbation: rel_l2 == 0.25, cos_sim == 1 / sqrt(1 + 0.25^2) ~= 0.97014
    expected_cos = 1.0 / (1.0 + 0.25**2) ** 0.5
    assert abs(res["per_layer"][1]["down_proj_rel_l2_mean"] - 0.25) < 1e-4
    assert abs(res["per_layer"][1]["down_proj_cos_sim_mean"] - expected_cos) < 1e-4
    assert abs(res["per_layer"][1]["gate_up_proj_rel_l2_mean"] - 0.25) < 1e-4


# =============================================================================
# 2. Gate 0A: Muted Raw, Exact Per-Token Sum Renorm, and Global Scale Controls
# =============================================================================


def test_gate0a_modes_exact_mathematical_invariants() -> None:
    model = _make_tiny_olmoe(seed=202)
    x = _make_batch(num_seqs=6, seq_len=16, seed=11)
    cold = {0: [6, 7], 1: [5, 7]}
    mask = build_uniform_muted_mask(cold, num_layers=2, num_experts=8)

    # 1. muted16_raw must match OLMoEExpertMasker(post_softmax) bit-for-bit
    ref_masker = OLMoEExpertMasker(model, masking_mode="post_softmax")
    ref_masker.set_mask(mask)
    with torch.no_grad():
        logits_ref_raw = model(input_ids=x, use_cache=False).logits.clone()
    ref_masker.remove_hooks()

    g0a = Gate0AMasker(model)
    g0a.set_muted_raw(mask)
    with torch.no_grad():
        logits_g0a_raw = model(input_ids=x, use_cache=False).logits.clone()
    assert float((logits_ref_raw - logits_g0a_raw).abs().max().item()) < 1e-6

    # 2. muted16_sum_renorm: every token's surviving top-k gate sum must EQUAL intact top-k gate sum
    g0a.set_muted_sum_renorm(mask)
    recorded_diffs: list[float] = []

    def check_renorm_hook(l_idx: int):
        active = torch.as_tensor(mask.reshape(2, 8)[l_idx] == 1, dtype=torch.bool)

        def hook(_mod, args, output):
            h = args[0].reshape(-1, model.config.hidden_size)
            orig_logits = F.linear(h, model.model.layers[l_idx].mlp.gate.weight)
            orig_probs = F.softmax(orig_logits, dtype=torch.float32, dim=-1)
            intact_sum = torch.topk(orig_probs, model.config.num_experts_per_tok, dim=-1).values.sum(dim=-1)
            _ml, renorm_scores, renorm_idx = output
            # Verify muted experts are NEVER selected
            assert bool(active[renorm_idx].all().item())
            renorm_sum = renorm_scores.float().sum(dim=-1)
            recorded_diffs.append(float((intact_sum - renorm_sum).abs().max().item()))

        return hook

    chk_handles = [
        model.model.layers[l].mlp.gate.register_forward_hook(check_renorm_hook(l)) for l in range(2)
    ]
    try:
        with torch.no_grad():
            _ = model(input_ids=x, use_cache=False)
    finally:
        for h in chk_handles:
            h.remove()
    assert len(recorded_diffs) == 2
    assert max(recorded_diffs) < 1e-5, f"Renorm sum mismatch: {recorded_diffs}"

    # 3. intact_global_scale: scaling router_scores by g_l equals scaling layer.mlp(h) by g_l
    scales = [0.87, 0.93]
    g0a.set_intact()
    with torch.no_grad():
        h_in = torch.randn(2, 8, model.config.hidden_size)
        mlp0_unscaled = model.model.layers[0].mlp(h_in).clone()
    g0a.set_intact_global_scale(scales)
    with torch.no_grad():
        mlp0_scaled = model.model.layers[0].mlp(h_in).clone()
    assert float((mlp0_scaled - scales[0] * mlp0_unscaled).abs().max().item()) < 1e-5

    g0a.remove_hooks()

    # 4. Calibration function runs cleanly and returns ratios in (0, 1.05]
    cal = calibrate_muted16_gate_sum_ratios(model, x, mask, micro_batch_size=4)
    assert len(cal["e2e_scale_ratio_by_layer"]) == 2
    assert all(0.0 < r <= 1.05 for r in cal["e2e_scale_ratio_by_layer"])
    assert 0.0 <= cal["pct_tokens_affected_mean"] <= 100.0


def test_direct_lm_evaluator_matches_olmoe_lm_evaluator() -> None:
    model = _make_tiny_olmoe(seed=205)
    x = _make_batch(num_seqs=8, seq_len=16, seed=22)
    mask = build_uniform_muted_mask({0: [6, 7], 1: [5, 7]}, num_layers=2, num_experts=8)

    # Reference OLMoELMEvaluator
    om = OLMoEExpertMasker(model, masking_mode="post_softmax")
    ev = OLMoELMEvaluator(om, ProseBatch(input_ids=x), task_name="synth", micro_batch_size=4)
    ms = ev.evaluate(mask)
    om.remove_hooks()

    # Direct reference evaluator
    ref = build_intact_lm_reference(model, x, micro_batch_size=4)
    g0a = Gate0AMasker(model)
    g0a.set_muted_raw(mask)
    direct = evaluate_lm_against_reference(model, ref)
    g0a.remove_hooks()

    assert abs(direct["ce_loss"] - ms.metrics["ce_loss"]) < 1e-4
    assert abs(direct["ppl"] - ms.metrics["ppl"]) < 1e-3
    assert abs(direct["kld_vs_bf16"] - ms.metrics["kld"]) < 1e-3
    assert abs(direct["top1_agreement_vs_bf16"] - ms.metrics["top1_agreement"]) < 1e-4


# =============================================================================
# 3. 4 KB Router Bias & 2M Router Gate Adapters
# =============================================================================


def test_router_bias_4kb_freezes_100pct_base_weights_and_trains_cleanly() -> None:
    model = _make_tiny_olmoe(seed=303)
    sft_ex = _make_sft_examples(n=12, seq_len=16, seed=31)
    prose_a = _make_batch(num_seqs=6, seq_len=16, seed=32)

    # Snapshot every single base parameter before training
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    with torch.no_grad():
        logits_intact = model(input_ids=prose_a[:2], use_cache=False).logits.clone()

    # Verify zero-init equivalence
    trainable = attach_router_bias_adapter_(model)
    assert sum(int(p.numel()) for p in trainable) == 2 * 8  # L * E
    with torch.no_grad():
        logits_zero_bias = model(input_ids=prose_a[:2], use_cache=False).logits.clone()
    assert float((logits_intact - logits_zero_bias).abs().max().item()) < 1e-5
    unwrap_router_bias_adapter_(model)

    # Precompute teacher and train 3 steps with Prose KL anchor
    t_lp, t_p = precompute_prose_teacher_logprobs(model, prose_a, micro_batch_size=3)
    meta = train_router_only_adapter(
        model,
        sft_ex,
        prose_a,
        t_lp,
        t_p,
        adapter_kind="router_bias_4kb",
        pad_token_id=0,
        num_steps=3,
        micro_batch=2,
        grad_accum=2,
        prose_kl_batch=2,
        lr=0.1,
        kl_coef=0.5,
        log_every=1,
    )
    assert meta["total_trainable_params"] == 16
    assert meta["adapter_bytes_fp32"] == 64

    # Verify biases moved and diagnostics compute cleanly
    biases = unwrap_router_bias_adapter_(model)
    assert biases.shape == (2, 8)
    assert float(biases.abs().max().item()) > 0.0
    diag = compute_router_bias_diagnostics(biases, np.full((2, 8), 0.25))
    assert diag["l2_norm"] > 0.0

    # Verify 100% of base model parameters (including gate.weight!) are BIT-FOR-BIT UNCHANGED
    for layer in model.model.layers:
        assert not isinstance(layer.mlp.gate, BiasedOlmoeTopKRouter)
    for name, param in model.named_parameters():
        assert torch.equal(param, before[name]), f"Base param {name} changed during router_bias_4kb!"


def test_router_gate_2m_merge_equivalence_and_frozen_experts() -> None:
    model = _make_tiny_olmoe(seed=404)
    sft_ex = _make_sft_examples(n=12, seq_len=16, seed=41)
    prose_a = _make_batch(num_seqs=6, seq_len=16, seed=42)

    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    t_lp, t_p = precompute_prose_teacher_logprobs(model, prose_a, micro_batch_size=3)

    meta = train_router_only_adapter(
        model,
        sft_ex,
        prose_a,
        t_lp,
        t_p,
        adapter_kind="router_gate_2m",
        pad_token_id=0,
        num_steps=3,
        micro_batch=2,
        grad_accum=2,
        prose_kl_batch=2,
        lr=5e-3,
        kl_coef=0.5,
        log_every=1,
    )
    assert meta["total_trainable_params"] == 2 * 8 * 48

    # Check exact pre-merge vs post-merge logits equivalence
    model.eval()
    with torch.no_grad():
        logits_pre_merge = model(input_ids=prose_a[:2], use_cache=False).logits.clone()
    deltas = merge_and_unwrap_router_gate_delta_(model)
    assert deltas.shape == (2, 8, 48)
    assert float(deltas.abs().max().item()) > 0.0
    for layer in model.model.layers:
        assert not isinstance(layer.mlp.gate, DeltaOlmoeTopKRouter)
    with torch.no_grad():
        logits_post_merge = model(input_ids=prose_a[:2], use_cache=False).logits.clone()
    assert float((logits_pre_merge - logits_post_merge).abs().max().item()) < 1e-5

    # Router gates moved; ALL experts, attention, norms, embeddings, lm_head are bit-for-bit UNCHANGED
    for name, param in model.named_parameters():
        if name.endswith("mlp.gate.weight"):
            assert not torch.equal(param, before[name]), f"Router {name} failed to move!"
        else:
            assert torch.equal(param, before[name]), f"Frozen param {name} changed during router_gate_2m!"


# =============================================================================
# 4. Hardware Guard Refuses 4090, 3090_B, and Bare Indices
# =============================================================================


def test_hardware_guard_refuses_non_3090a_uuids(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad_val in ("", "0", "1", RTX_4090_UUID, FORBIDDEN_3090_B_UUID):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", bad_val)
        with pytest.raises(RuntimeError):
            resolve_strict_3090_a(min_free_gb=19.0)
    assert "CUDA_DEVICE_ORDER" in os.environ
