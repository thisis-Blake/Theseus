"""Unit tests for Track 3 OLMoE pruning vs. quantization kill test.

Verifies:
  1. Pure-PyTorch group-wise symmetric INT8 & asymmetric INT4 weight fake-quantization math
     (error bounds, SQNR ordering, exact zero/constant handling, group independence, 3D expert
     tensors, snapshot restore invariance, and divisibility guards).
  2. Exact OLMoE-1B-7B theoretical weight footprint & bit-budget accounting across all arms
     (confirming Full INT8 g=64 closely matches 50%-pruned BF16 and INT4 is ~43% smaller).
  3. GSM8K numeric parser across standard ``####``, currency/commas, negatives, decimals,
     fractions, ``\\boxed{}``, template-echo cleanup, fallback extraction, and malformed inputs.
  4. HumanEval code extraction & sandboxed subprocess execution with strict timeout enforcement
     (passing solution, failing assertion, syntax error, infinite loop killed promptly).
"""

from __future__ import annotations

import importlib.util
import sys
import time
from decimal import Decimal
from pathlib import Path

import pytest
import torch

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_track3_olmoe_killtest.py"
_SPEC = importlib.util.spec_from_file_location("run_track3_olmoe_killtest", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
t3 = importlib.util.module_from_spec(_SPEC)
sys.modules["run_track3_olmoe_killtest"] = t3
_SPEC.loader.exec_module(t3)


def _olmoe_1b_7b_param_shapes() -> list[tuple[str, tuple[int, ...]]]:
    """Exact parameter inventory of allenai/OLMoE-1B-7B-0924-Instruct (16 layers, 64 experts)."""
    shapes: list[tuple[str, tuple[int, ...]]] = [
        ("model.embed_tokens.weight", (50304, 2048)),
    ]
    for layer in range(16):
        p = f"model.layers.{layer}"
        shapes.extend(
            [
                (f"{p}.self_attn.q_proj.weight", (2048, 2048)),
                (f"{p}.self_attn.k_proj.weight", (2048, 2048)),
                (f"{p}.self_attn.v_proj.weight", (2048, 2048)),
                (f"{p}.self_attn.o_proj.weight", (2048, 2048)),
                (f"{p}.self_attn.q_norm.weight", (2048,)),
                (f"{p}.self_attn.k_norm.weight", (2048,)),
                (f"{p}.mlp.gate.weight", (64, 2048)),
                (f"{p}.mlp.experts.gate_up_proj", (64, 2048, 2048)),
                (f"{p}.mlp.experts.down_proj", (64, 2048, 1024)),
                (f"{p}.input_layernorm.weight", (2048,)),
                (f"{p}.post_attention_layernorm.weight", (2048,)),
            ]
        )
    shapes.extend(
        [
            ("model.norm.weight", (2048,)),
            ("lm_head.weight", (50304, 2048)),
        ]
    )
    return shapes


# =============================================================================
# 1. Group-Wise Quantization Math Tests
# =============================================================================


def test_int8_symmetric_groupwise_error_and_exact_edges() -> None:
    torch.manual_seed(42)
    w = torch.randn(32, 256, dtype=torch.float32) * 0.05
    # Insert an exact all-zero group and a tiny-magnitude group
    w[0, :64] = 0.0
    w[1, :64] = torch.linspace(-0.002, 0.002, 64)

    q = t3.fake_quantize_groupwise_symmetric_int8(w, group_size=64)
    assert q.shape == w.shape
    assert q.dtype == w.dtype
    assert torch.isfinite(q).all()
    assert torch.equal(q[0, :64], torch.zeros(64))

    # Max per-group quantization error <= 0.5 * step + tiny FP16 scale rounding
    w_g = w.reshape(-1, 64)
    q_g = q.reshape(-1, 64)
    steps = w_g.abs().amax(dim=-1, keepdim=True) / 127.0
    err = (q_g - w_g).abs()
    assert float((err <= 0.55 * steps + 1e-5).float().mean().item()) == 1.0

    # Relative RMSE for Gaussian weights in INT8 g=64 must be < 1%
    rel_rmse = float(torch.linalg.norm(q - w) / torch.linalg.norm(w))
    assert rel_rmse < 0.01


def test_int4_asymmetric_groupwise_error_and_constant_groups() -> None:
    torch.manual_seed(123)
    # 3D expert tensor shape (num_experts, out_dim, in_dim)
    w = torch.randn(4, 16, 128, dtype=torch.bfloat16) * 0.04 + 0.02
    # Constant non-zero group & all-zero group
    w[0, 0, :64] = 0.125
    w[0, 1, :64] = 0.0

    q4 = t3.fake_quantize_groupwise_asymmetric_int4(w, group_size=64)
    q8 = t3.fake_quantize_groupwise_symmetric_int8(w, group_size=64)
    assert q4.shape == w.shape
    assert q4.dtype == torch.bfloat16
    assert torch.isfinite(q4).all()
    assert torch.allclose(q4[0, 0, :64].float(), torch.full((64,), 0.125), atol=1e-3)
    assert torch.equal(q4[0, 1, :64], torch.zeros(64, dtype=torch.bfloat16))

    # INT8 must have strictly lower error than INT4, and INT4 rel_rmse must be realistic (~5-12%)
    rmse4 = float(torch.linalg.norm((q4 - w).float()) / torch.linalg.norm(w.float()))
    rmse8 = float(torch.linalg.norm((q8 - w).float()) / torch.linalg.norm(w.float()))
    assert rmse8 < rmse4
    assert 0.02 < rmse4 < 0.15


def test_groupwise_quant_independence_and_divisibility_guard() -> None:
    torch.manual_seed(7)
    w = torch.randn(8, 128, dtype=torch.float32) * 0.05
    w_modified = w.clone()
    # Huge outlier in group 1 (columns 64..127) must NOT alter group 0 (columns 0..63)
    w_modified[:, 64:] *= 100.0

    for fn in (
        t3.fake_quantize_groupwise_symmetric_int8,
        t3.fake_quantize_groupwise_asymmetric_int4,
    ):
        q_base = fn(w, group_size=64)
        q_mod = fn(w_modified, group_size=64)
        assert torch.equal(q_base[:, :64], q_mod[:, :64])

        with pytest.raises(ValueError, match="not divisible"):
            fn(torch.randn(4, 100), group_size=64)


def test_snapshot_restore_leaves_bf16_exact_and_skips_norms_and_gates() -> None:
    class TinyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))
            self.self_attn = torch.nn.Module()
            self.self_attn.q_proj = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.mlp = torch.nn.Module()
            self.mlp.gate = torch.nn.Linear(64, 4, bias=False, dtype=torch.bfloat16)
            self.mlp.experts = torch.nn.Module()
            self.mlp.experts.gate_up_proj = torch.nn.Parameter(
                torch.randn(4, 32, 64, dtype=torch.bfloat16)
            )
            self.norm = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16))

    m = TinyBlock()
    orig_q = m.self_attn.q_proj.weight.detach().clone()
    orig_gate = m.mlp.gate.weight.detach().clone()
    orig_exp = m.mlp.experts.gate_up_proj.detach().clone()

    snap = t3.snapshot_quantizable_weights_cpu(m)
    assert set(snap.keys()) == {"self_attn.q_proj.weight", "mlp.experts.gate_up_proj"}

    diag4 = t3.apply_quant_mode_from_snapshot(m, snap, "int4_g64", group_size=64)
    assert diag4["quantized_tensors"] == 2
    assert diag4["relative_rmse"] > 0.0
    assert torch.equal(m.mlp.gate.weight, orig_gate)  # router gate untouched!
    assert not torch.equal(m.self_attn.q_proj.weight, orig_q)

    # Restoring BF16 must be bit-for-bit identical to original
    diag_bf16 = t3.apply_quant_mode_from_snapshot(m, snap, "bf16", group_size=64)
    assert diag_bf16["relative_rmse"] == 0.0
    assert torch.equal(m.self_attn.q_proj.weight, orig_q)
    assert torch.equal(m.mlp.experts.gate_up_proj, orig_exp)


# =============================================================================
# 2. Memory Footprint & Bit-Budget Accounting Tests
# =============================================================================


def test_olmoe_weight_footprint_accounting() -> None:
    shapes = _olmoe_1b_7b_param_shapes()

    bf16_full = t3.compute_weight_footprint_from_param_shapes(
        shapes, quant_mode="bf16", active_experts=1024, group_size=64
    )
    bf16_p25 = t3.compute_weight_footprint_from_param_shapes(
        shapes, quant_mode="bf16", active_experts=768, group_size=64
    )
    bf16_p50 = t3.compute_weight_footprint_from_param_shapes(
        shapes, quant_mode="bf16", active_experts=512, group_size=64
    )
    int8_full = t3.compute_weight_footprint_from_param_shapes(
        shapes, quant_mode="int8_g64", active_experts=1024, group_size=64
    )
    int4_full = t3.compute_weight_footprint_from_param_shapes(
        shapes, quant_mode="int4_g64", active_experts=1024, group_size=64
    )
    hyb8_p25 = t3.compute_weight_footprint_from_param_shapes(
        shapes, quant_mode="int8_g64", active_experts=768, group_size=64
    )
    hyb4_p25 = t3.compute_weight_footprint_from_param_shapes(
        shapes, quant_mode="int4_g64", active_experts=768, group_size=64
    )

    # Verify exact total parameter count of OLMoE-1B-7B (~6.919B, 13.84 GB BF16)
    assert bf16_full.total_params_full == 6_919_161_856
    assert bf16_full.total_gb == pytest.approx(13.8383, abs=1e-3)
    assert bf16_full.pct_of_bf16_full == 100.0

    # Verify bit budgets per weight
    assert t3.bits_per_weight_for_mode("int8_g64", group_size=64) == pytest.approx(8.25)
    assert t3.bits_per_weight_for_mode("int4_g64", group_size=64) == pytest.approx(4.50)

    # Full INT8 g=64 (~7.34 GB) must match 50%-pruned BF16 (~7.40 GB) within 1%
    assert abs(int8_full.total_gb - bf16_p50.total_gb) / bf16_p50.total_gb < 0.01

    # Strict ordering of footprints
    assert bf16_full.total_bytes > bf16_p25.total_bytes > bf16_p50.total_bytes
    assert (
        bf16_p50.total_bytes
        > int8_full.total_bytes
        > hyb8_p25.total_bytes
        > int4_full.total_bytes
        > hyb4_p25.total_bytes
    )

    # Embeddings + lm_head + norms + router gates stay invariant in BF16 across all arms
    for fp in (bf16_p25, bf16_p50, int8_full, int4_full, hyb8_p25, hyb4_p25):
        assert fp.embeddings_and_lm_head_bytes == bf16_full.embeddings_and_lm_head_bytes
        assert fp.norms_and_router_gates_bytes == bf16_full.norms_and_router_gates_bytes


# =============================================================================
# 3. GSM8K Numeric Parser Tests
# =============================================================================


@pytest.mark.parametrize(
    ("text", "expected", "expect_hash"),
    [
        ("Step 1: 9 * 2 = 18.\n#### 18", Decimal("18"), True),
        ("Total is $1,250.\n#### $1,250.00", Decimal("1250"), True),
        ("Temperature drops to -12.\n#### -12", Decimal("-12"), True),
        ("#### <number>5\nDone.", Decimal("5"), True),
        ("#### \\boxed{42}", Decimal("42"), True),
        ("Ratio is 3/4.\n#### 3/4", Decimal("0.75"), True),
        ("Therefore the final answer is 108 dollars.", Decimal("108"), False),
        ("So we get \\boxed{3,456} apples.", Decimal("3456"), False),
        ("No numbers at all here!", None, False),
        ("", None, False),
    ],
)
def test_gsm8k_numeric_parser(text: str, expected: Decimal | None, expect_hash: bool) -> None:
    val, used_hash, _raw = t3.extract_gsm8k_answer(text)
    assert used_hash is expect_hash
    if expected is None:
        assert val is None
    else:
        assert t3.gsm8k_answers_match(val, expected)


def test_gsm8k_exact_match_tolerance_and_nonmatch() -> None:
    assert t3.gsm8k_answers_match(Decimal("42.0"), Decimal("42"))
    assert not t3.gsm8k_answers_match(Decimal("10.08"), Decimal("10"))
    assert not t3.gsm8k_answers_match(None, Decimal("10"))


# =============================================================================
# 4. HumanEval Code Extraction & Sandboxed Execution Timeout Tests
# =============================================================================


def test_humaneval_extract_fenced_and_body_only() -> None:
    prompt = (
        'from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n    """Add 1."""\n'
    )
    gen_fenced = "Here is the code:\n```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```\nDone!"
    code1 = t3.extract_humaneval_code(prompt, gen_fenced, "add_one")
    assert "from typing import List" in code1
    assert "return [x + 1 for x in xs]" in code1

    gen_body = "    return [x + 1 for x in xs]\n\ndef unrelated():\n    pass\n"
    code2 = t3.extract_humaneval_code(prompt, gen_body, "add_one")
    assert "def add_one" in code2
    assert "unrelated" not in code2


def test_humaneval_sandboxed_execution_pass_fail_syntax_and_timeout() -> None:
    test_code = (
        "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"
    )

    # 1. Passing solution
    ok = t3.execute_humaneval_solution(
        "def add(a, b):\n    return a + b\n", test_code, "add", timeout_sec=3.0
    )
    assert ok["passed"] is True
    assert ok["status"] == "passed"

    # 2. Wrong output (AssertionError)
    wrong = t3.execute_humaneval_solution(
        "def add(a, b):\n    return a - b\n", test_code, "add", timeout_sec=3.0
    )
    assert wrong["passed"] is False
    assert wrong["status"] == "AssertionError"

    # 3. Syntax error
    bad_syn = t3.execute_humaneval_solution(
        "def add(a, b)\n    return a + b\n", test_code, "add", timeout_sec=3.0
    )
    assert bad_syn["passed"] is False
    assert bad_syn["status"] == "SyntaxError"

    # 4. Infinite loop must be killed strictly near timeout
    t0 = time.perf_counter()
    hang = t3.execute_humaneval_solution(
        "def add(a, b):\n    while True:\n        pass\n",
        test_code,
        "add",
        timeout_sec=0.5,
    )
    dt = time.perf_counter() - t0
    assert hang["passed"] is False
    assert hang["status"] == "timeout"
    assert dt < 2.5
