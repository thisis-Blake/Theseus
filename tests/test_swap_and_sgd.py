"""Unit tests for TinyGPT head/layer weight swapping (Phase 2b swappability)."""

from __future__ import annotations

import torch

from head_census.models.swap import (
    clone_tiny_gpt,
    restore_all_attention_,
    restore_head_subset_,
    restore_layer_attention_,
    restore_single_head_,
    swap_all_attention_,
    swap_head_subset_,
    swap_layer_attention_,
    swap_single_head_,
)
from head_census.models.tiny_gpt import TinyGPT, TinyGPTConfig


def _small_cfg() -> TinyGPTConfig:
    return TinyGPTConfig(
        vocab_size=64,
        seq_len=16,
        n_layer=3,
        n_head=4,
        d_model=32,
        mlp_ratio=2,
        use_rope=True,
    )


def test_single_head_swap_and_restore_roundtrip() -> None:
    cfg = _small_cfg()
    torch.manual_seed(1)
    model_a = TinyGPT(cfg).eval()
    torch.manual_seed(2)
    model_b = TinyGPT(cfg).eval()
    x = torch.randint(0, 64, (2, 12))

    with torch.no_grad():
        logits_a_orig, _ = model_a(x)

    backup = swap_single_head_(model_a, model_b, layer_idx=1, head_idx=2)
    with torch.no_grad():
        logits_swapped, _ = model_a(x)
    assert float((logits_swapped - logits_a_orig).abs().max().item()) > 1e-4

    # Verify non-swapped heads in layer 1 were completely untouched
    d_head = cfg.d_head
    for h in (0, 1, 3):
        sl = slice(h * d_head, (h + 1) * d_head)
        assert not torch.equal(
            model_a.blocks[1].attn.q_proj.weight[sl, :],
            model_b.blocks[1].attn.q_proj.weight[sl, :],
        )

    restore_single_head_(model_a, layer_idx=1, head_idx=2, backup=backup)
    with torch.no_grad():
        logits_restored, _ = model_a(x)
    assert torch.equal(logits_a_orig, logits_restored)


def test_swapping_all_heads_in_layer_equals_layer_attention_swap() -> None:
    cfg = _small_cfg()
    torch.manual_seed(10)
    model_a = TinyGPT(cfg).eval()
    torch.manual_seed(20)
    model_b = TinyGPT(cfg).eval()
    x = torch.randint(0, 64, (2, 12))

    model_all_heads = clone_tiny_gpt(model_a)
    for h in range(cfg.n_head):
        swap_single_head_(model_all_heads, model_b, layer_idx=2, head_idx=h)

    model_layer = clone_tiny_gpt(model_a)
    layer_backup = swap_layer_attention_(model_layer, model_b, layer_idx=2)

    with torch.no_grad():
        l1, _ = model_all_heads(x)
        l2, _ = model_layer(x)
    assert torch.equal(l1, l2)

    restore_layer_attention_(model_layer, layer_idx=2, backup=layer_backup)
    with torch.no_grad():
        l_orig, _ = model_a(x)
        l_rest, _ = model_layer(x)
    assert torch.equal(l_orig, l_rest)


def test_simultaneous_subset_and_full_attention_swap_roundtrip() -> None:
    cfg = _small_cfg()
    torch.manual_seed(31)
    model_a = TinyGPT(cfg).eval()
    torch.manual_seed(32)
    model_b = TinyGPT(cfg).eval()
    x = torch.randint(0, 64, (2, 12))

    with torch.no_grad():
        orig_logits, _ = model_a(x)

    # Subset simultaneous swap differs from single-head swap and restores bit-for-bit
    subset = [(0, 1), (1, 3), (2, 0)]
    sub_bk = swap_head_subset_(model_a, model_b, subset)
    with torch.no_grad():
        sub_logits, _ = model_a(x)
    assert float((sub_logits - orig_logits).abs().max().item()) > 1e-4
    restore_head_subset_(model_a, sub_bk)
    with torch.no_grad():
        assert torch.equal(orig_logits, model_a(x)[0])

    # Full-model simultaneous attention swap equals swapping all layers simultaneously
    manual_all = clone_tiny_gpt(model_a)
    for l_idx in range(cfg.n_layer):
        swap_layer_attention_(manual_all, model_b, l_idx)

    all_bk = swap_all_attention_(model_a, model_b)
    with torch.no_grad():
        assert torch.equal(model_a(x)[0], manual_all(x)[0])
    restore_all_attention_(model_a, all_bk)
    with torch.no_grad():
        assert torch.equal(orig_logits, model_a(x)[0])
