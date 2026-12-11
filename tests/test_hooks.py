"""Unit tests for GPT-2 masking hooks, mean vs. zero ablation, isolation, and hygiene guards."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from head_census.hygiene import enforce_hf_home
from head_census.models.gpt2 import GPT2HeadMasker
from head_census.tasks.induction import GPT2InductionEvaluator, InductionBatch
from head_census.tasks.ioi import GPT2IOIEvaluator, IOIBatch
from head_census.tasks.prose import GPT2ProseEvaluator, ProseBatch


def _make_tiny_gpt2(seed: int = 123) -> GPT2LMHeadModel:
    torch.manual_seed(seed)
    cfg = GPT2Config(
        vocab_size=128,
        n_positions=64,
        n_embd=32,
        n_layer=3,
        n_head=4,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = GPT2LMHeadModel(cfg)
    model.eval()
    return model


def test_hygiene_rejects_non_backup_paths() -> None:
    with pytest.raises(RuntimeError, match="/mnt/backup/"):
        enforce_hf_home("/tmp/illegal-hf-cache")
    with pytest.raises(RuntimeError, match="/mnt/backup/"):
        enforce_hf_home("/mnt/restricted/illegal-hf-cache")


def test_all_ones_mask_is_bit_identical_to_unhooked_model() -> None:
    model = _make_tiny_gpt2()
    tokens = torch.randint(0, 128, (4, 16), dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(input_ids=tokens, use_cache=False).logits.clone()

    masker = GPT2HeadMasker(model, ablation_mode="zero")
    all_on = np.ones(masker.topology.num_units, dtype=np.int8)
    masker.set_mask(all_on)
    with torch.no_grad():
        zero_mode_on = model(input_ids=tokens, use_cache=False).logits.clone()
    assert torch.equal(ref_logits, zero_mode_on)

    cal_tokens = [torch.randint(0, 128, (6, 16), dtype=torch.long)]
    masker.calibrate_means(cal_tokens)
    masker.set_ablation_mode("mean")
    masker.set_mask(all_on)
    with torch.no_grad():
        mean_mode_on = model(input_ids=tokens, use_cache=False).logits.clone()
    assert torch.equal(ref_logits, mean_mode_on)
    masker.remove_hooks()


def test_single_head_mask_isolates_exact_head_slice() -> None:
    """Perturbing head (l=1, h=2)'s V projection must have zero effect when mask[1, 2] == 0."""
    base_model = _make_tiny_gpt2(seed=777)
    pert_model = _make_tiny_gpt2(seed=777)

    # In GPT2Attention, c_attn projects hidden -> [Q | K | V], each width n_embd=32 (4 heads x 8).
    # Value slice for head h=2 lies at columns 2*32 + 2*8 : 2*32 + 3*8 = 80:88.
    with torch.no_grad():
        pert_model.transformer.h[1].attn.c_attn.weight[:, 80:88] += 25.0
        pert_model.transformer.h[1].attn.c_attn.bias[80:88] -= 10.0

    tokens = torch.randint(0, 128, (3, 14), dtype=torch.long)
    cal = [torch.randint(0, 128, (4, 14), dtype=torch.long)]

    base_masker = GPT2HeadMasker(base_model, ablation_mode="zero")
    pert_masker = GPT2HeadMasker(pert_model, ablation_mode="zero")
    means = base_masker.calibrate_means(cal)
    pert_masker.set_mean_activations(means)

    # With all heads ON, perturbation changes logits dramatically
    all_on = np.ones(12, dtype=np.int8)
    base_masker.set_mask(all_on)
    pert_masker.set_mask(all_on)
    with torch.no_grad():
        diff_on = (base_model(tokens).logits - pert_model(tokens).logits).abs().max().item()
    assert diff_on > 1e-2

    # With ONLY head (layer=1, head=2 -> flat index 6) masked OFF, outputs match bit-for-bit!
    drop_l1h2 = all_on.copy()
    drop_l1h2[base_masker.topology.to_flat_index(1, 2)] = 0
    for mode in ("zero", "mean"):
        base_masker.set_ablation_mode(mode)
        pert_masker.set_ablation_mode(mode)
        base_masker.set_mask(drop_l1h2)
        pert_masker.set_mask(drop_l1h2)
        with torch.no_grad():
            out_base = base_model(tokens).logits
            out_pert = pert_model(tokens).logits
        assert torch.equal(out_base, out_pert), f"Leakage across heads in mode={mode}"


def test_mean_vs_zero_ablation_matches_exact_c_proj_affine_math() -> None:
    model = _make_tiny_gpt2(seed=99)
    masker = GPT2HeadMasker(model, ablation_mode="zero")
    cal = [torch.randint(0, 128, (5, 12), dtype=torch.long)]
    means = masker.calibrate_means(cal)
    assert means.abs().mean().item() > 1e-4

    # Capture layer 0 attn.c_proj output directly when all 4 heads in layer 0 are ablated
    captured: list[torch.Tensor] = []
    handle = model.transformer.h[0].attn.c_proj.register_forward_hook(
        lambda _m, _inp, out: captured.append(out.detach().clone())
    )
    tokens = torch.randint(0, 128, (2, 10), dtype=torch.long)
    mask_l0_off = np.ones(12, dtype=np.int8)
    mask_l0_off[:4] = 0

    c_proj = model.transformer.h[0].attn.c_proj
    bias = c_proj.bias.detach()
    weight = c_proj.weight.detach()

    # Zero ablation -> c_proj(0) == c_proj.bias
    captured.clear()
    masker.set_ablation_mode("zero")
    masker.set_mask(mask_l0_off)
    with torch.no_grad():
        zero_logits = model(tokens).logits
    expected_zero = bias.view(1, 1, -1).expand_as(captured[0])
    assert torch.allclose(captured[0], expected_zero, atol=1e-6)

    # Mean ablation -> c_proj(flat_means[0]) == flat_means[0] @ weight + bias
    captured.clear()
    masker.set_ablation_mode("mean")
    masker.set_mask(mask_l0_off)
    with torch.no_grad():
        mean_logits = model(tokens).logits
    flat_mu0 = means[0].reshape(1, -1)
    expected_mean = (flat_mu0 @ weight + bias).view(1, 1, -1).expand_as(captured[0])
    assert torch.allclose(captured[0], expected_mean, atol=1e-6)
    assert not torch.allclose(zero_logits, mean_logits, atol=1e-4)
    handle.remove()


def test_batched_mask_evaluation_matches_single_mask_evaluation() -> None:
    model = _make_tiny_gpt2(seed=321)
    masker = GPT2HeadMasker(model, ablation_mode="zero")
    masker.calibrate_means([torch.randint(0, 128, (4, 16), dtype=torch.long)])
    masker.set_ablation_mode("mean")

    rng = np.random.default_rng(42)
    masks = rng.integers(0, 2, size=(5, 12), dtype=np.int8)

    # 1. Induction evaluator
    ind_batch = InductionBatch(
        input_ids=torch.randint(0, 128, (6, 11), dtype=torch.long),
        half_len=5,
    )
    ind_ev = GPT2InductionEvaluator(masker, ind_batch, mask_chunk_size=2)
    single_ind = [ind_ev.evaluate(masks[i]).score for i in range(5)]
    batch_ind = [ms.score for ms in ind_ev.evaluate_batch(masks)]
    np.testing.assert_allclose(single_ind, batch_ind, atol=1e-5)

    # 2. IOI evaluator (also verifies variable lengths with right-padding!)
    ioi_batch = IOIBatch(
        input_ids=torch.randint(0, 128, (6, 12), dtype=torch.long),
        lengths=torch.tensor([8, 12, 9, 11, 10, 7], dtype=torch.long),
        last_positions=torch.tensor([7, 11, 8, 10, 9, 6], dtype=torch.long),
        io_token_ids=torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),
        s_token_ids=torch.tensor([20, 21, 22, 23, 24, 25], dtype=torch.long),
        prompts=("p0", "p1", "p2", "p3", "p4", "p5"),
        orders=("BABA", "ABBA", "BABA", "ABBA", "BABA", "ABBA"),
    )
    ioi_ev = GPT2IOIEvaluator(masker, ioi_batch, mask_chunk_size=3)
    single_ioi = [ioi_ev.evaluate(masks[i]).score for i in range(5)]
    batch_ioi = [ms.score for ms in ioi_ev.evaluate_batch(masks)]
    np.testing.assert_allclose(single_ioi, batch_ioi, atol=1e-5)

    # 3. Prose evaluator (including intact KLD == 0.0 check)
    prose_batch = ProseBatch(input_ids=torch.randint(0, 128, (4, 14), dtype=torch.long))
    prose_ev = GPT2ProseEvaluator(masker, prose_batch, mask_chunk_size=2)
    intact_prose = prose_ev.evaluate(prose_ev.all_on_mask())
    assert intact_prose.metrics["kld"] == pytest.approx(0.0, abs=1e-6)
    single_pr = [prose_ev.evaluate(masks[i]).score for i in range(5)]
    batch_pr = [ms.score for ms in prose_ev.evaluate_batch(masks)]
    np.testing.assert_allclose(single_pr, batch_pr, atol=1e-5)
