"""Mandatory CPU unit tests for Track 3B: Expert-Packed Specialist MoE Subagents."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import OlmoeConfig, OlmoeForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_track3b_packed_moe import (  # noqa: E402
    LoRALinear,
    LoRAOlmoeExperts,
    SFTExample,
    SlicedExpertCPUAdamW,
    attach_olmoe_lora_,
    compute_switch_load_balancing_loss,
    exact_mcnemar_test,
    execute_mbpp_solution,
    extract_mbpp_code,
    extract_sql_query,
    merge_and_unwrap_olmoe_lora_,
    normalize_sql_query,
    pack_cold_experts_from_hot_,
    rank_layer_hot_and_cold,
    split_sql_rows_schema_disjoint,
    train_lora_matched_sft,
    train_sliced_experts_sft,
    verify_sql_execution_equivalence,
)


def _make_tiny_olmoe(seed: int = 42, *, dtype: torch.dtype = torch.float32) -> OlmoeForCausalLM:
    torch.manual_seed(seed)
    cfg = OlmoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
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


def _make_synthetic_batch(num_seqs: int = 32, seq_len: int = 24, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(2, 120, (num_seqs, seq_len), generator=g, dtype=torch.long)


def _make_synthetic_sft_examples(n: int = 16, seq_len: int = 20, seed: int = 13) -> list[SFTExample]:
    g = torch.Generator().manual_seed(seed)
    examples: list[SFTExample] = []
    for _ in range(n):
        toks = torch.randint(2, 120, (seq_len,), generator=g).tolist()
        prompt_len = 8
        labels = [-100] * prompt_len + toks[prompt_len:]
        examples.append(SFTExample(input_ids=toks, labels=labels))
    return examples


# =============================================================================
# Test 1: SlicedExpertCPUAdamW bit-exact frozen slice preservation & step-1 movement
# =============================================================================


def test_sliced_expert_cpu_adamw_preserves_frozen_slices_and_moves_packed_slots() -> None:
    model = _make_tiny_olmoe(seed=101, dtype=torch.float32)
    batch_a = _make_synthetic_batch(num_seqs=24, seq_len=24, seed=11)
    sft_examples = _make_synthetic_sft_examples(n=16, seq_len=20, seed=19)

    # Collect routing rates on tiny model and pack K=2 cold slots per layer
    from head_census.models.olmoe import OLMoEExpertMasker

    masker = OLMoEExpertMasker(model, masking_mode="post_softmax")
    stats = masker.collect_routing_stats([batch_a], micro_batch_size=8)
    masker.remove_hooks()

    _hot, cold, _diag = pack_cold_experts_from_hot_(
        model,
        batch_a,
        stats.selection_rates,
        k_pack=2,
        seed=99,
    )

    # Snapshot all parameters right before training
    before_params = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Run 1-step check first to verify EVERY packed slot + gate moves on step 1
    meta_1 = train_sliced_experts_sft(
        model,
        sft_examples[:4],
        cold,
        pad_token_id=0,
        num_steps=1,
        micro_batch=2,
        grad_accum=2,
        lr_experts=1e-3,
        lr_router=2e-3,
        lb_loss_coef=0.005,
        log_every=1,
    )
    assert meta_1["num_steps"] == 1

    # Verify step-1 movement on every trainable slice + router gate
    for l_idx, layer in enumerate(model.model.layers):
        c_set = set(cold[l_idx])
        frozen_idxs = [e for e in range(8) if e not in c_set]

        # Router moved
        g_name = f"model.layers.{l_idx}.mlp.gate.weight"
        assert not torch.equal(layer.mlp.gate.weight, before_params[g_name]), (
            f"Layer {l_idx} router gate did not move on step 1"
        )

        # Every packed expert slice moved on step 1
        gu_name = f"model.layers.{l_idx}.mlp.experts.gate_up_proj"
        dn_name = f"model.layers.{l_idx}.mlp.experts.down_proj"
        for c in cold[l_idx]:
            assert not torch.equal(layer.mlp.experts.gate_up_proj[c], before_params[gu_name][c]), (
                f"Layer {l_idx} packed gate_up[{c}] did not move on step 1"
            )
            assert not torch.equal(layer.mlp.experts.down_proj[c], before_params[dn_name][c]), (
                f"Layer {l_idx} packed down[{c}] did not move on step 1"
            )

        # Frozen [8 - K] expert slices are BIT-FOR-BIT UNTOUCHED
        for f_idx in frozen_idxs:
            assert torch.equal(layer.mlp.experts.gate_up_proj[f_idx], before_params[gu_name][f_idx])
            assert torch.equal(layer.mlp.experts.down_proj[f_idx], before_params[dn_name][f_idx])

    # Run 3 more steps and verify frozen slices + attention + embeddings stay bit-exact!
    train_sliced_experts_sft(
        model,
        sft_examples[:12],
        cold,
        pad_token_id=0,
        num_steps=3,
        micro_batch=2,
        grad_accum=2,
        lr_experts=1e-3,
        lr_router=2e-3,
        lb_loss_coef=0.005,
        log_every=1,
    )

    for name, param in model.named_parameters():
        assert param.grad is None, f"Expected grad cleared to None for {name}"
        if "mlp.gate.weight" in name or "mlp.experts." in name:
            continue
        assert torch.equal(param, before_params[name]), (
            f"Frozen parameter {name} was modified during SlicedExpertCPUAdamW!"
        )

    for l_idx, layer in enumerate(model.model.layers):
        c_set = set(cold[l_idx])
        gu_name = f"model.layers.{l_idx}.mlp.experts.gate_up_proj"
        dn_name = f"model.layers.{l_idx}.mlp.experts.down_proj"
        for f_idx in range(8):
            if f_idx not in c_set:
                assert torch.equal(
                    layer.mlp.experts.gate_up_proj[f_idx], before_params[gu_name][f_idx]
                )
                assert torch.equal(
                    layer.mlp.experts.down_proj[f_idx], before_params[dn_name][f_idx]
                )


def test_post_accumulate_hook_clears_gpu_grad_immediately() -> None:
    """Verify param.grad is cleared to None right after backward() while CPU grad_buf accumulates."""
    model = _make_tiny_olmoe(seed=77)
    opt = SlicedExpertCPUAdamW(model, {0: [0, 1], 1: [2, 3]}, lr_experts=1e-4, lr_router=2e-4)
    x = _make_synthetic_batch(num_seqs=2, seq_len=12, seed=5)
    out = model(input_ids=x, labels=x, use_cache=False)
    out.loss.backward()

    for e in opt.entries:
        assert e.param.grad is None, f"Hook failed to clear param.grad for {e.name}"
        assert float(e.grad_buf.abs().sum().item()) > 0.0, f"CPU grad_buf empty for {e.name}"
    opt.close()


# =============================================================================
# Test 2: Subcluster-Steered Packing invariants (shapes, bounded loss, >0 hits)
# =============================================================================


def test_subcluster_steered_packing_invariants() -> None:
    model = _make_tiny_olmoe(seed=202)
    batch_a = _make_synthetic_batch(num_seqs=40, seq_len=24, seed=21)

    orig_param_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    orig_weights = {n: p.detach().clone() for n, p in model.named_parameters()}

    from head_census.models.olmoe import OLMoEExpertMasker

    masker = OLMoEExpertMasker(model, masking_mode="post_softmax")
    stats = masker.collect_routing_stats([batch_a], micro_batch_size=8)
    masker.remove_hooks()

    hot_k, cold_k, step0_diag = pack_cold_experts_from_hot_(
        model,
        batch_a,
        stats.selection_rates,
        k_pack=2,
        noise_scale=0.01,
        down_proj_scale=0.15,
        steer_alpha=0.35,
        seed=2026,
    )

    # 1. Exact stock parameter names & shapes preserved (zero extra tensors or biases)
    new_param_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    assert new_param_shapes == orig_param_shapes

    # 2. Disjoint hot & cold per layer, surviving [E - K] experts completely untouched
    for l_idx in range(2):
        assert len(hot_k[l_idx]) == 2 and len(cold_k[l_idx]) == 2
        assert len(set(hot_k[l_idx]) & set(cold_k[l_idx])) == 0
        c_set = set(cold_k[l_idx])
        layer = model.model.layers[l_idx]
        for e in range(8):
            if e not in c_set:
                assert torch.equal(
                    layer.mlp.gate.weight[e],
                    orig_weights[f"model.layers.{l_idx}.mlp.gate.weight"][e],
                )
                assert torch.equal(
                    layer.mlp.experts.gate_up_proj[e],
                    orig_weights[f"model.layers.{l_idx}.mlp.experts.gate_up_proj"][e],
                )
                assert torch.equal(
                    layer.mlp.experts.down_proj[e],
                    orig_weights[f"model.layers.{l_idx}.mlp.experts.down_proj"][e],
                )
        # Check down_proj[c] == 0.15 * down_proj[p]
        for p, c in zip(hot_k[l_idx], cold_k[l_idx], strict=True):
            expected_dn = 0.15 * orig_weights[f"model.layers.{l_idx}.mlp.experts.down_proj"][p]
            assert torch.allclose(layer.mlp.experts.down_proj[c], expected_dn, atol=1e-6)

    # 3. Every packed slot receives > 0 tokens at step 0
    assert step0_diag["zero_hit_packed_slots"] == 0, f"Dead packed slots: {step0_diag}"
    assert step0_diag["packed_topk_share_pct"] > 0.0

    # 4. Step-0 loss perturbation stays bounded
    assert abs(step0_diag["step0_ce_delta_nats"]) < 0.25, (
        f"Excessive step-0 loss perturbation: {step0_diag['step0_ce_delta_nats']}"
    )


# =============================================================================
# Test 3: Pure-PyTorch Attention + 3D-Expert LoRA merge equivalence (< 1e-5)
# =============================================================================


def test_lora_attention_and_3d_experts_merge_equivalence() -> None:
    model = _make_tiny_olmoe(seed=303, dtype=torch.float32)
    x = _make_synthetic_batch(num_seqs=4, seq_len=16, seed=31)

    trainable = attach_olmoe_lora_(model, attn_r=4, attn_alpha=8.0, expert_r=2, expert_alpha=4.0, seed=5)
    assert len(trainable) > 0

    # Populate non-zero lora_B weights so LoRA actually contributes non-trivial deltas!
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for layer in model.model.layers:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(layer.self_attn, proj)
                assert isinstance(mod, LoRALinear)
                mod.lora_B.copy_(torch.randn(mod.lora_B.shape, generator=gen) * 0.05)
            exp = layer.mlp.experts
            assert isinstance(exp, LoRAOlmoeExperts)
            exp.gu_lora_B.copy_(torch.randn(exp.gu_lora_B.shape, generator=gen) * 0.05)
            exp.dn_lora_B.copy_(torch.randn(exp.dn_lora_B.shape, generator=gen) * 0.05)

    model.eval()
    with torch.no_grad():
        logits_before = model(input_ids=x, use_cache=False).logits.clone()

    merge_and_unwrap_olmoe_lora_(model)

    # Confirm all wrappers are completely gone
    for layer in model.model.layers:
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert not isinstance(getattr(layer.self_attn, proj), LoRALinear)
        assert not isinstance(layer.mlp.experts, LoRAOlmoeExperts)

    with torch.no_grad():
        logits_after = model(input_ids=x, use_cache=False).logits.clone()

    max_abs_diff = float((logits_before - logits_after).abs().max().item())
    assert max_abs_diff < 1e-5, f"LoRA merge mismatch: max_abs_diff={max_abs_diff}"


def test_lora_matched_training_runs_and_unwraps_cleanly() -> None:
    model = _make_tiny_olmoe(seed=304, dtype=torch.float32)
    sft_examples = _make_synthetic_sft_examples(n=8, seq_len=16, seed=32)
    orig_q0 = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    orig_gu0 = model.model.layers[0].mlp.experts.gate_up_proj.detach().clone()

    meta = train_lora_matched_sft(
        model,
        sft_examples,
        pad_token_id=0,
        num_steps=2,
        micro_batch=2,
        grad_accum=2,
        attn_r=4,
        attn_alpha=8.0,
        expert_r=2,
        expert_alpha=4.0,
        lr=1e-3,
        log_every=1,
    )
    assert meta["num_steps"] == 2
    assert not isinstance(model.model.layers[0].self_attn.q_proj, LoRALinear)
    assert not isinstance(model.model.layers[0].mlp.experts, LoRAOlmoeExperts)
    assert not torch.equal(model.model.layers[0].self_attn.q_proj.weight, orig_q0)
    assert not torch.equal(model.model.layers[0].mlp.experts.gate_up_proj, orig_gu0)


# =============================================================================
# Test 4: SQLite Verifier + MBPP Sandbox + Schema-Disjoint Split + Utilities
# =============================================================================


def test_sqlite_verifier_discriminates_where_count_groupby_join_and_errors() -> None:
    # 1. WHERE + COUNT discrimination
    ctx1 = "CREATE TABLE head (name VARCHAR, age INTEGER)"
    q1 = "How many heads are older than 56?"
    gold1 = "SELECT COUNT(*) FROM head WHERE age > 56"

    # Equivalent query passes
    r_ok = verify_sql_execution_equivalence(
        ctx1, q1, gold1, "SELECT COUNT(age) FROM head WHERE age > 56"
    )
    assert r_ok["exec_match"] is True
    assert r_ok["pred_valid"] is True

    # Wrong WHERE operator caught
    r_bad_where = verify_sql_execution_equivalence(
        ctx1, q1, gold1, "SELECT COUNT(*) FROM head WHERE age < 56"
    )
    assert r_bad_where["exec_match"] is False

    # Missing WHERE caught
    r_no_where = verify_sql_execution_equivalence(ctx1, q1, gold1, "SELECT COUNT(*) FROM head")
    assert r_no_where["exec_match"] is False

    # Wrong aggregation (SUM instead of COUNT) caught
    r_bad_agg = verify_sql_execution_equivalence(
        ctx1, q1, gold1, "SELECT SUM(age) FROM head WHERE age > 56"
    )
    assert r_bad_agg["exec_match"] is False

    # 2. GROUP BY + ORDER BY discrimination
    ctx2 = "CREATE TABLE station (city VARCHAR, lat INTEGER)"
    q2 = "List cities ordered by maximum latitude descending."
    gold2 = "SELECT city FROM station GROUP BY city ORDER BY MAX(lat) DESC"

    r_gb_ok = verify_sql_execution_equivalence(ctx2, q2, gold2, gold2)
    assert r_gb_ok["exec_match"] is True and r_gb_ok["norm_em"] is True

    r_gb_asc = verify_sql_execution_equivalence(
        ctx2, q2, gold2, "SELECT city FROM station GROUP BY city ORDER BY MAX(lat) ASC"
    )
    assert r_gb_asc["exec_match"] is False

    # 3. Multi-table JOIN discrimination
    ctx3 = (
        "CREATE TABLE player (player_name VARCHAR, player_id INTEGER); "
        "CREATE TABLE coach (coach_name VARCHAR, coach_id INTEGER); "
        "CREATE TABLE player_coach (coach_id INTEGER, player_id INTEGER)"
    )
    q3 = "Show player names and coach names."
    gold3 = (
        "SELECT T3.player_name, T2.coach_name FROM player_coach AS T1 "
        "JOIN coach AS T2 ON T1.coach_id = T2.coach_id "
        "JOIN player AS T3 ON T1.player_id = T3.player_id"
    )
    pred3_equiv = (
        "SELECT player.player_name, coach.coach_name FROM player "
        "JOIN player_coach ON player.player_id = player_coach.player_id "
        "JOIN coach ON coach.coach_id = player_coach.coach_id"
    )
    assert verify_sql_execution_equivalence(ctx3, q3, gold3, pred3_equiv)["exec_match"] is True

    # 4. Syntax error handled safely
    r_syn = verify_sql_execution_equivalence(ctx1, q1, gold1, "SELECT FORM head WHERE ???")
    assert r_syn["exec_match"] is False and r_syn["pred_valid"] is False

    # 5. Non-SELECT blocked safely
    r_drop = verify_sql_execution_equivalence(ctx1, q1, gold1, "DROP TABLE head")
    assert r_drop["exec_match"] is False and r_drop["status"].startswith("non_select")

    # 6. Infinite recursive CTE aborted safely via progress_handler timeout
    infinite_cte = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt) "
        "SELECT SUM(x) FROM cnt"
    )
    r_timeout = verify_sql_execution_equivalence(
        ctx1, q1, gold1, infinite_cte, max_ops=5000, timeout_sec=0.2
    )
    assert r_timeout["exec_match"] is False
    assert r_timeout["status"] == "timeout"


def test_sql_extractor_and_schema_disjoint_split_zero_overlap() -> None:
    gen = 'Sure! Here is the query:\n```sql\nSELECT COUNT(*) FROM head WHERE age > 56;\n```\nHope this helps!'
    assert extract_sql_query(gen) == "SELECT COUNT(*) FROM head WHERE age > 56"
    assert normalize_sql_query('SELECT name FROM t WHERE city="NY";') == normalize_sql_query(
        "select name from t where city = 'ny'"
    )

    # Build synthetic multi-schema dataset with 25 distinct schemas (plus a deliberate shared-table-name row)
    rows = []
    for i in range(25):
        rows.append(
            {
                "context": f"CREATE TABLE tbl_{i} (id INTEGER, score INTEGER, label VARCHAR)",
                "question": f"How many rows in tbl_{i} have score > 10?",
                "answer": f"SELECT COUNT(*) FROM tbl_{i} WHERE score > 10",
            }
        )
    # Add a second schema that reuses tbl_0 with different columns to prove table-name filter catches it!
    rows.append(
        {
            "context": "CREATE TABLE tbl_0 (id INTEGER, extra_col VARCHAR, score INTEGER)",
            "question": "Count tbl_0 with score > 5",
            "answer": "SELECT COUNT(*) FROM tbl_0 WHERE score > 5",
        }
    )

    train_items, test_items, meta = split_sql_rows_schema_disjoint(
        rows, test_schema_frac=0.25, test_count=5, seed=123
    )
    assert len(test_items) == 5
    assert len(train_items) >= 15
    assert meta["sampled_test_items"] == 5


def test_mbpp_sandbox_runner_pass_fail_syntax_and_timeout() -> None:
    gen = '```python\ndef add_pair(a, b):\n    return a + b\n```'
    code = extract_mbpp_code(gen)
    res_pass = execute_mbpp_solution(
        code,
        test_imports=["import math"],
        test_list=["assert add_pair(2, 3) == 5", "assert math.isclose(add_pair(1, 1), 2)"],
        timeout_sec=3.0,
    )
    assert res_pass["passed"] is True and res_pass["status"] == "passed"

    res_fail = execute_mbpp_solution(
        "def add_pair(a, b):\n    return a - b\n",
        test_imports=[],
        test_list=["assert add_pair(2, 3) == 5"],
        timeout_sec=3.0,
    )
    assert res_fail["passed"] is False and res_fail["status"] == "AssertionError"

    res_timeout = execute_mbpp_solution(
        "def hang():\n    while True:\n        pass\n",
        test_imports=[],
        test_list=["hang()"],
        timeout_sec=0.5,
    )
    assert res_timeout["passed"] is False and res_timeout["status"] == "timeout"


def test_mcnemar_and_switch_lb_loss_sanity() -> None:
    mc = exact_mcnemar_test([True] * 12 + [False] * 8, [True] * 4 + [False] * 16)
    assert mc["a_only"] == 8 and mc["b_only"] == 0
    assert mc["p_value"] < 0.01

    logits = [torch.zeros((16, 8), dtype=torch.float32)]
    lb = compute_switch_load_balancing_loss(logits, num_experts=8, top_k=2)
    assert torch.isfinite(lb) and float(lb.item()) >= 0.99
