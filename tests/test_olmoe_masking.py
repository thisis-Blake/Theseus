"""Unit tests proving OLMoE post-softmax pre-top-k expert masking preserves gating weights."""

from __future__ import annotations

import numpy as np
import torch
from transformers import OlmoeConfig, OlmoeForCausalLM

from head_census.models.olmoe import OLMoEExpertMasker, OLMoELMEvaluator
from head_census.tasks.prose import ProseBatch


def _build_tiny_olmoe(seed: int = 1234) -> OlmoeForCausalLM:
    torch.manual_seed(seed)
    cfg = OlmoeConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        max_position_embeddings=64,
    )
    model = OlmoeForCausalLM(cfg)
    # Give experts & gates non-zero random weights so routing & outputs are distinct
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(mean=0.0, std=0.25)
    model.eval()
    return model


def test_olmoe_all_on_matches_unhooked_bit_for_bit() -> None:
    model = _build_tiny_olmoe(seed=11)
    torch.manual_seed(99)
    input_ids = torch.randint(0, 96, (3, 10))

    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, use_cache=False).logits.clone()

    masker = OLMoEExpertMasker(model)
    try:
        masker.set_mask(np.ones(masker.topology.num_units, dtype=np.int8))
        with torch.no_grad():
            hooked_logits = model(input_ids=input_ids, use_cache=False).logits
        assert torch.equal(ref_logits, hooked_logits)
    finally:
        masker.remove_hooks()


def test_olmoe_post_softmax_pre_topk_mask_never_selects_and_reroutes_to_runner_up() -> None:
    model = _build_tiny_olmoe(seed=42)
    torch.manual_seed(7)
    input_ids = torch.randint(0, 96, (4, 12))  # 48 tokens

    # Capture raw pre-mask router logits and original top-3 ranking at layer 0
    captured_raw: dict[str, torch.Tensor] = {}

    def raw_probe(_mod, args, output):
        router_logits, _scores, router_indices = output
        captured_raw["logits"] = router_logits.detach().clone()
        captured_raw["orig_indices"] = router_indices.detach().clone()

    probe_h = model.model.layers[0].mlp.gate.register_forward_hook(raw_probe)
    with torch.no_grad():
        _ = model(input_ids=input_ids, use_cache=False)
    probe_h.remove()

    raw_logits = captured_raw["logits"]  # (48, 8)
    orig_indices = captured_raw["orig_indices"]  # (48, 2)
    counts = torch.bincount(orig_indices.reshape(-1), minlength=8)
    target_expert = int(torch.argmax(counts).item())
    assert int(counts[target_expert].item()) > 0

    top3_indices = torch.topk(raw_logits, 3, dim=-1).indices  # (48, 3)

    masker = OLMoEExpertMasker(model)
    masker.capture_last_selected = True
    try:
        mask = np.ones(masker.topology.num_units, dtype=np.int8)
        mask[masker.topology.to_flat_index(0, target_expert)] = 0
        masker.set_mask(mask)

        with torch.no_grad():
            masked_logits = model(input_ids=input_ids, use_cache=False).logits

        assert torch.isfinite(masked_logits).all()
        sel_l0 = masker.last_selected_indices[0]  # (48, 2)
        probs_l0 = masker.last_router_probs[0]  # (48, 8)

        # 1. Masked expert is NEVER selected on any token and has exact 0.0 probability
        assert int((sel_l0 == target_expert).sum().item()) == 0
        assert torch.all(probs_l0[:, target_expert] == 0.0)
        # 2. Post-softmax masking (Stage A5 fix): surviving experts keep EXACT unmasked softmax
        #    probabilities (NO denominator inflation when norm_topk_prob=False!)
        expected_unmasked_probs = torch.softmax(raw_logits.float(), dim=-1)
        expected_masked_probs = expected_unmasked_probs.clone()
        expected_masked_probs[:, target_expert] = 0.0
        assert torch.allclose(probs_l0, expected_masked_probs, atol=1e-5)

        # 3. Every token that originally routed to target_expert reroutes strictly to its runner-up!
        affected_rows = (orig_indices == target_expert).any(dim=-1)
        assert int(affected_rows.sum().item()) > 0
        for row_idx in range(orig_indices.shape[0]):
            orig_set = set(orig_indices[row_idx].tolist())
            new_set = set(sel_l0[row_idx].tolist())
            if affected_rows[row_idx]:
                expected_runner_up = int(top3_indices[row_idx, 2].item())
                expected_set = (orig_set - {target_expert}) | {expected_runner_up}
                assert new_set == expected_set
            else:
                assert new_set == orig_set

        # 4. Verify this strictly differs from post-top-k zeroing (rerouting activates runner-up!)
        hidden_l0: list[torch.Tensor] = []

        def cap_in(_mod, args):
            hidden_l0.append(args[0].detach().clone())

        h_in = model.model.layers[0].mlp.register_forward_pre_hook(cap_in)
        with torch.no_grad():
            _ = model(input_ids=input_ids, use_cache=False)
        h_in.remove()

        x0 = hidden_l0[0]
        mlp0 = model.model.layers[0].mlp
        with torch.no_grad():
            out_rerouted = mlp0(x0)
            masker.clear_mask()
            flat_x = x0.view(-1, x0.shape[-1])
            _, orig_scores, orig_idx = mlp0.gate(flat_x)
            zeroed_scores = orig_scores.masked_fill(orig_idx == target_expert, 0.0)
            out_post_zero = mlp0.experts(flat_x, orig_idx, zeroed_scores).reshape_as(x0)
        assert float((out_rerouted - out_post_zero).abs().max().item()) > 1e-4
    finally:
        masker.remove_hooks()


def test_olmoe_masking_non_top8_experts_preserves_weights_and_mlp_output_identically() -> None:
    """Stage A5 proof: masking off non-top-8 experts leaves surviving top-8 weights and MLP
    output numerically identical when norm_topk_prob=False (fixing the pre-softmax gain bug)."""
    torch.manual_seed(2026)
    cfg = OlmoeConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=8,
        norm_topk_prob=False,
        max_position_embeddings=32,
    )
    model = OlmoeForCausalLM(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(mean=0.0, std=0.25)
    model.eval()

    x = torch.randn(1, 1, 32)
    mlp = model.model.layers[0].mlp
    with torch.no_grad():
        _, orig_weights, orig_idx = mlp.gate(x.view(-1, 32))
        orig_out = mlp(x).clone()

    top8_set = set(orig_idx[0].tolist())
    assert len(top8_set) == 8
    mask_keep_top8 = np.zeros(16, dtype=np.int8)
    for e in top8_set:
        mask_keep_top8[e] = 1

    # 1. Fixed post-softmax pre-topk masking: top-8 weights & MLP output MUST be identical!
    masker_fixed = OLMoEExpertMasker(model, masking_mode="post_softmax")
    masker_fixed.capture_last_selected = True
    try:
        masker_fixed.set_mask(mask_keep_top8)
        with torch.no_grad():
            fixed_out = mlp(x).clone()
        fixed_idx = masker_fixed.last_selected_indices[0][0]
        fixed_weights = masker_fixed.last_selected_weights[0][0]
        assert set(fixed_idx.tolist()) == top8_set
        assert torch.allclose(fixed_weights.sort().values, orig_weights[0].sort().values, atol=1e-6)
        assert torch.allclose(fixed_out, orig_out, atol=1e-5)
    finally:
        masker_fixed.remove_hooks()

    # 2. Contrast with legacy pre-softmax masking: stripping 8 non-top-8 experts inflates weights
    #    and corrupts the MLP output even though ZERO selected experts were touched!
    masker_legacy = OLMoEExpertMasker(model, masking_mode="pre_softmax_legacy")
    masker_legacy.capture_last_selected = True
    try:
        masker_legacy.set_mask(mask_keep_top8)
        with torch.no_grad():
            legacy_out = mlp(x).clone()
        legacy_weights = masker_legacy.last_selected_weights[0][0]
        assert float(legacy_weights.sum().item()) > float(orig_weights[0].sum().item()) + 0.1
        assert float((legacy_out - orig_out).abs().max().item()) > 1e-2
    finally:
        masker_legacy.remove_hooks()


def test_olmoe_sparse_below_topk_and_all_off_no_nans() -> None:
    model = _build_tiny_olmoe(seed=77)
    torch.manual_seed(5)
    input_ids = torch.randint(0, 96, (2, 8))

    masker = OLMoEExpertMasker(model)
    masker.capture_last_selected = True
    try:
        # Only 1 expert active in layer 0 (< top_k=2), 0 experts active in layer 1
        mask = np.zeros(masker.topology.num_units, dtype=np.int8)
        mask[masker.topology.to_flat_index(0, 3)] = 1
        masker.set_mask(mask)
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False).logits
        assert torch.isfinite(out).all()
        sel_l0 = masker.last_selected_indices[0]
        assert set(sel_l0.reshape(-1).tolist()).issubset({3, 8})
        sel_l1 = masker.last_selected_indices[1]
        assert set(sel_l1.reshape(-1).tolist()) == {8}

        # All-off mask (floor calibration): zero NaNs, finite CE score
        ev = OLMoELMEvaluator(
            masker, ProseBatch(input_ids=input_ids), task_name="test", micro_batch_size=1
        )
        floor_score = ev.evaluate(ev.all_off_mask())
        intact_score = ev.evaluate(ev.all_on_mask())
        assert np.isfinite(floor_score.score)
        assert np.isfinite(intact_score.score)
        assert intact_score.metrics["kld"] < 1e-4
    finally:
        masker.remove_hooks()


def test_olmoe_routing_stats_match_manual_counts() -> None:
    model = _build_tiny_olmoe(seed=23)
    torch.manual_seed(19)
    input_ids = torch.randint(0, 96, (4, 6))
    masker = OLMoEExpertMasker(model)
    try:
        stats = masker.collect_routing_stats([input_ids], micro_batch_size=2)
        assert stats.total_tokens == 24
        assert np.all(stats.selection_counts.sum(axis=1) == 48)
        assert np.allclose(stats.mean_router_probs.sum(axis=1), np.ones(2), atol=1e-5)
    finally:
        masker.remove_hooks()
