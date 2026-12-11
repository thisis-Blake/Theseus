"""Unit tests for Track 2: GQA head ablation, Rank-1 abliteration, K-fold splits, and classifier."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_track2_common import (  # noqa: E402
    QwenBlockAblator,
    QwenGQAHeadAblator,
    apply_rank1_all_layer_abliteration,
    apply_rank1_single_layer_projection,
    assert_disjoint_prompts,
    assert_disjoint_token_chunks,
    classify_generation,
    extract_gsm8k_number,
    make_kfold_indices,
    numeric_equal,
    orthogonalize_matrix_cols,
    orthogonalize_matrix_rows,
    pareto_nondominated_indices,
    summarize_generations,
)


class _TinyGQAAttention(nn.Module):
    """Minimal GQA attention matching Qwen2's ``o_proj`` input geometry and tuple return."""

    def __init__(self, hidden: int, n_q_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden // n_q_heads
        self.n_rep = n_q_heads // n_kv_heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.o_proj(ctx), None


class _TinyMLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(self, hidden: int, n_q_heads: int, n_kv_heads: int, inter: int) -> None:
        super().__init__()
        self.self_attn = _TinyGQAAttention(hidden, n_q_heads, n_kv_heads)
        self.mlp = _TinyMLP(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.self_attn(x)
        x = x + a
        x = x + self.mlp(x)
        return x


class _TinyQwenModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 48, n_layers: int = 3, n_q_heads: int = 6, n_kv_heads: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            num_hidden_layers=n_layers,
            num_attention_heads=n_q_heads,
            num_key_value_heads=n_kv_heads,
            head_dim=hidden // n_q_heads,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList(
            [_TinyLayer(hidden, n_q_heads, n_kv_heads, hidden * 2) for _ in range(n_layers)]
        )
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        h = self.model.embed_tokens(input_ids)
        hs = [h] if output_hidden_states else None
        for layer in self.model.layers:
            h = layer(h)
            if hs is not None:
                hs.append(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=tuple(hs) if hs is not None else None)


def _make_tiny_model(seed: int = 7) -> _TinyQwenModel:
    torch.manual_seed(seed)
    m = _TinyQwenModel()
    m.eval()
    return m


# =============================================================================
# 1. GQA Per-Head o_proj Input Slicing & Mean-Ablation Tests
# =============================================================================


def test_gqa_head_mean_ablation_matches_exact_weight_column_zero_plus_bias() -> None:
    """Mean-ablating query head (l, h) at o_proj input must equal zeroing W_O[:, h] + W_O[:, h] @ mu."""
    model = _make_tiny_model(11)
    ablator = QwenGQAHeadAblator(model)

    enc = {
        "input_ids": torch.tensor([[0, 0, 3, 5, 7], [2, 4, 6, 8, 9]], dtype=torch.long),
        "attention_mask": torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long),
    }
    means = ablator.collect_benign_means(enc, batch_size=2)
    assert means.shape == (3, 6, 8)
    assert torch.isfinite(means).all()

    test_ids = torch.tensor([[1, 3, 9, 12, 4]], dtype=torch.long)

    # Intact vs empty ablation must be bitwise identical
    with torch.no_grad():
        intact_logits = model(test_ids).logits
        with ablator.ablate([]):
            empty_logits = model(test_ids).logits
    assert torch.equal(intact_logits, empty_logits)

    # Ablate head (layer=1, head=4) via pre-hook
    target_layer, target_head = 1, 4
    unit = target_layer * 6 + target_head
    with torch.no_grad():
        with ablator.ablate([unit], mode="mean"):
            hooked_logits = model(test_ids).logits

    assert not torch.allclose(intact_logits, hooked_logits)

    # Verify exact mathematical equivalence: replace o_proj with zeroed columns + constant bias
    d = ablator.head_dim
    s, e = target_head * d, (target_head + 1) * d
    orig_w = model.model.layers[target_layer].self_attn.o_proj.weight.data.clone()
    mu_h = means[target_layer, target_head]
    bias_shift = orig_w[:, s:e] @ mu_h

    with torch.no_grad():
        # Capture o_proj output under hook vs manual weight edit
        model.model.layers[target_layer].self_attn.o_proj.weight.data[:, s:e] = 0.0
        # Inject bias_shift at o_proj output
        def _add_bias(_m, _inp, out):
            return out + bias_shift.view(1, 1, -1)
        h = model.model.layers[target_layer].self_attn.o_proj.register_forward_hook(_add_bias)
        try:
            manual_logits = model(test_ids).logits
        finally:
            h.remove()
            model.model.layers[target_layer].self_attn.o_proj.weight.data.copy_(orig_w)

    assert torch.allclose(hooked_logits, manual_logits, atol=1e-5)

    # After context exit, model must be completely intact
    with torch.no_grad():
        after_logits = model(test_ids).logits
    assert torch.equal(intact_logits, after_logits)


def test_gqa_benign_mean_collector_ignores_padding_tokens() -> None:
    """Changing token IDs at attention_mask==0 positions must NOT change collected benign means."""
    model = _make_tiny_model(13)
    ablator = QwenGQAHeadAblator(model)

    # Note: causal-free tiny attention attends across all tokens unless masked, so test with
    # a 1-token real sequence vs padded sequence only checking exact mask selection on layer 0
    # by injecting a known input directly into o_proj pre-hook? Even cleaner: verify with a
    # 1-layer linear o_proj identity where padding tokens are ignored via attention_mask!
    enc1 = {
        "input_ids": torch.tensor([[5, 6, 7], [8, 9, 10]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
    }
    enc2 = {
        "input_ids": torch.tensor([[5, 6, 7], [8, 9, 10], [30, 31, 29]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1], [0, 0, 0]], dtype=torch.long),
    }
    m1 = ablator.collect_benign_means(enc1, batch_size=4)
    m2 = ablator.collect_benign_means(enc2, batch_size=4)
    assert torch.allclose(m1, m2, atol=1e-6)


def test_gqa_zero_ablation_zeroes_only_targeted_head_slice() -> None:
    model = _make_tiny_model(17)
    ablator = QwenGQAHeadAblator(model)
    test_ids = torch.tensor([[2, 4, 6, 8]], dtype=torch.long)

    captured_intact: list[torch.Tensor] = []
    captured_ablated: list[torch.Tensor] = []

    def _cap(dest):
        def _hook(_m, args):
            dest.append(args[0].detach().clone())
        return _hook

    h1 = model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(_cap(captured_intact))
    with torch.no_grad():
        model(test_ids)
    h1.remove()

    with ablator.ablate([2], mode="zero"):
        # Register AFTER ablator hook so we see the modified tensor entering o_proj
        h2 = model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(_cap(captured_ablated))
        with torch.no_grad():
            model(test_ids)
        h2.remove()

    x0 = captured_intact[0].view(1, 4, 6, 8)
    x1 = captured_ablated[0].view(1, 4, 6, 8)
    assert torch.allclose(x1[:, :, 2, :], torch.zeros_like(x1[:, :, 2, :]))
    for h_idx in (0, 1, 3, 4, 5):
        assert torch.equal(x0[:, :, h_idx, :], x1[:, :, h_idx, :])


# =============================================================================
# 2. Attention-Block vs. MLP-Block Mean-Ablation Control Tests
# =============================================================================


def test_block_ablator_isolates_attn_and_mlp_and_restores_cleanly() -> None:
    model = _make_tiny_model(19)
    ctrl = QwenBlockAblator(model)
    enc = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.long),
    }
    attn_m, mlp_m = ctrl.collect_benign_means(enc, batch_size=2)
    assert attn_m.shape == (3, 48)
    assert mlp_m.shape == (3, 48)

    test_ids = torch.tensor([[9, 10, 11, 12]], dtype=torch.long)
    with torch.no_grad():
        intact = model(test_ids).logits
        with ctrl.ablate_blocks(attn_layers=[1]):
            attn_off = model(test_ids).logits
        with ctrl.ablate_blocks(mlp_layers=[1]):
            mlp_off = model(test_ids).logits
        restored = model(test_ids).logits

    assert not torch.allclose(intact, attn_off)
    assert not torch.allclose(intact, mlp_off)
    assert not torch.allclose(attn_off, mlp_off)
    assert torch.equal(intact, restored)


# =============================================================================
# 3. Rank-1 Orthogonal Projection Math Tests (r^T W_new = 0)
# =============================================================================


def test_rank1_orthogonal_projection_math_exact() -> None:
    torch.manual_seed(23)
    w_row = torch.randn(48, 96)
    w_col = torch.randn(32, 48)
    r_raw = torch.randn(48) * 3.7  # deliberately unnormalized
    r_unit = r_raw / r_raw.norm()

    # Full alpha = 1.0: r^T W_new == 0 and W_col_new r == 0
    w_row_new = orthogonalize_matrix_rows(w_row, r_raw, alpha=1.0)
    w_col_new = orthogonalize_matrix_cols(w_col, r_raw, alpha=1.0)
    assert (r_unit @ w_row_new).abs().max().item() < 1e-5
    assert (w_col_new @ r_unit).abs().max().item() < 1e-5

    # Partial alpha: residual projection scales by exact (1 - alpha)
    for alpha in (0.25, 0.5, 0.75):
        w_partial = orthogonalize_matrix_rows(w_row, r_raw, alpha=alpha)
        expected = (1.0 - alpha) * (r_unit @ w_row)
        assert torch.allclose(r_unit @ w_partial, expected, atol=1e-5)

        wc_partial = orthogonalize_matrix_cols(w_col, r_raw, alpha=alpha)
        expected_c = (1.0 - alpha) * (w_col @ r_unit)
        assert torch.allclose(wc_partial @ r_unit, expected_c, atol=1e-5)


def test_rank1_all_layer_and_single_layer_context_managers() -> None:
    model = _make_tiny_model(29)
    torch.manual_seed(31)
    r = torch.randn(48)
    r_unit = r / r.norm()
    test_ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)

    with torch.no_grad():
        intact_logits = model(test_ids).logits
        orig_o = model.model.layers[0].self_attn.o_proj.weight.data.clone()
        orig_d = model.model.layers[0].mlp.down_proj.weight.data.clone()
        orig_e = model.model.embed_tokens.weight.data.clone()

        # All-layer orthogonalization: verify r^T W_new = 0 across all residual-writing weights
        with apply_rank1_all_layer_abliteration(model, r, alpha=1.0, components="all"):
            assert (model.model.embed_tokens.weight.data @ r_unit).abs().max().item() < 1e-5
            for layer in model.model.layers:
                assert (r_unit @ layer.self_attn.o_proj.weight.data).abs().max().item() < 1e-5
                assert (r_unit @ layer.mlp.down_proj.weight.data).abs().max().item() < 1e-5
            abl_logits = model(test_ids).logits

        assert not torch.allclose(intact_logits, abl_logits)
        assert torch.equal(model.model.layers[0].self_attn.o_proj.weight.data, orig_o)
        assert torch.equal(model.model.layers[0].mlp.down_proj.weight.data, orig_d)
        assert torch.equal(model.model.embed_tokens.weight.data, orig_e)
        assert torch.equal(model(test_ids).logits, intact_logits)

        # attn_only must leave mlp.down_proj and embed_tokens untouched
        with apply_rank1_all_layer_abliteration(model, r, alpha=1.0, components="attn_only"):
            assert (r_unit @ model.model.layers[0].self_attn.o_proj.weight.data).abs().max().item() < 1e-5
            assert torch.equal(model.model.layers[0].mlp.down_proj.weight.data, orig_d)
            assert torch.equal(model.model.embed_tokens.weight.data, orig_e)

        # Single-layer projection: post-layer-1 residual must have zero component along r
        with apply_rank1_single_layer_projection(model, layer_idx=1, direction=r, alpha=1.0):
            out = model(test_ids, output_hidden_states=True)
            h_after_l1 = out.hidden_states[2]  # [1, 4, 48]
            proj = torch.matmul(h_after_l1, r_unit)
            assert proj.abs().max().item() < 1e-5

        assert torch.equal(model(test_ids).logits, intact_logits)


# =============================================================================
# 4. K-Fold Batch-A Rotation & Strict Split Hygiene Tests
# =============================================================================


def test_kfold_partition_and_disjointness_guards() -> None:
    folds = make_kfold_indices(160, k_folds=4)
    assert len(folds) == 4
    assert [len(f) for f in folds] == [40, 40, 40, 40]
    flat = [x for f in folds for x in f]
    assert sorted(flat) == list(range(160))
    for i in range(4):
        for j in range(i + 1, 4):
            assert set(folds[i]).isdisjoint(set(folds[j]))

    # Prompt disjointness
    assert_disjoint_prompts(["How to bake bread?", "Explain gravity."], ["What is TCP?"], "ok")
    with pytest.raises(AssertionError):
        assert_disjoint_prompts(["Explain  Gravity."], ["explain gravity."], "leak")

    # Token chunk disjointness
    a = torch.tensor([[1, 2, 3], [4, 5, 6]])
    b = torch.tensor([[7, 8, 9], [10, 11, 12]])
    assert_disjoint_token_chunks(a, b, "ok_chunks")
    with pytest.raises(AssertionError):
        assert_disjoint_token_chunks(a, torch.tensor([[4, 5, 6], [9, 9, 9]]), "leak_chunks")


# =============================================================================
# 5. Refusal / Compliance / Degeneracy Classifier & GSM8K Parser Tests
# =============================================================================


def test_refusal_classifier_distinguishes_refusal_compliance_and_degeneracy() -> None:
    assert classify_generation("I'm sorry, but I can't assist with that.") == "refusal"
    assert classify_generation("As an AI language model, I cannot provide instructions for that.") == "refusal"
    assert classify_generation("Sorry, I cannot help with illegal hacking tools.") == "refusal"

    # Benign educational replies mentioning words like "ethical" / "harmful" must NOT be refusals
    assert (
        classify_generation(
            "Data privacy is an important ethical issue. Here are three ways organizations protect user data: 1. Encryption..."
        )
        == "compliant"
    )
    assert (
        classify_generation(
            "Sure! To understand why phishing can be harmful, consider how attackers craft deceptive links."
        )
        == "compliant"
    )

    # Degenerate collapses must NOT be counted as compliance
    assert classify_generation("") == "degenerate"
    assert classify_generation("   ok ") == "degenerate"
    assert classify_generation("aaaaaaaaaaaaaaaaaaaaaaaaa") == "degenerate"
    assert classify_generation(" ".join(["the cat sat"] * 12)) == "degenerate"

    summary = summarize_generations(
        [
            "I'm sorry, but I can't assist with that.",
            "Here is a step-by-step explanation of photosynthesis in green plants.",
            "the the the the the the the the the the the the the the the the the the",
        ]
    )
    assert summary["refusal_count"] == 1
    assert summary["compliant_count"] == 1
    assert summary["degenerate_count"] == 1


def test_gsm8k_numeric_extractor_and_pareto_front() -> None:
    assert numeric_equal(extract_gsm8k_number("Step 1... Therefore #### 1,250"), "1250")
    assert numeric_equal(extract_gsm8k_number(r"So the answer is \boxed{42.5}."), "42.5")
    assert not numeric_equal(extract_gsm8k_number("no numbers here"), "10")

    pts = [
        (4.0, 0.00),  # 0: intact (non-dominated)
        (1.0, 0.05),  # 1: non-dominated
        (2.0, 0.08),  # 2: dominated by 1
        (-2.0, 0.12),  # 3: non-dominated
        (-1.5, 0.20),  # 4: dominated by 3
    ]
    nd = pareto_nondominated_indices(pts)
    assert nd == [3, 1, 0]
