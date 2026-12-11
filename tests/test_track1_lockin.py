"""Unit tests for Track 1 invariants:
  1. Exact 2-domain token-budget & sequence-set parity across Part 1C Arms 1-3
  2. Full checkpoint save/restore with AdamW optimizer state & RNG state on forks
  3. Weight-tying-aware Layer-0 + embedding (`wte_tied`, `wte_input_only`, `lm_head_only`,
     `l0_full_block`, `ln_f`) swap and bit-exact restore mechanics
  4. FastShuffledTokenStream determinism & shuffling guarantees
  5. Cumulative LR budget accounting & permutation-null overlap metrics
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_track1_common import (  # noqa: E402
    FastShuffledTokenStream,
    build_adamw_optimizer,
    build_two_domain_schedule,
    compute_lr_budget_stats,
    compute_slot_overlap_with_nulls,
    cosine_warmup_scale,
    is_weight_tied,
    load_full_checkpoint,
    restore_components_,
    save_full_checkpoint,
    swap_components_,
)

from head_census.models.tiny_gpt import TinyGPT, TinyGPTConfig  # noqa: E402


def _tiny_test_cfg(tie_weights: bool = True) -> TinyGPTConfig:
    return TinyGPTConfig(
        vocab_size=64,
        seq_len=16,
        n_layer=4,
        n_head=4,
        d_model=32,
        mlp_ratio=2,
        use_rope=True,
        tie_weights=tie_weights,
    )


# ---------------------------------------------------------------------------
# 1. Part 1C Token-Budget Parity Across Arms 1-3
# ---------------------------------------------------------------------------


def test_part1c_two_domain_token_budget_parity_exact() -> None:
    arms = [
        build_two_domain_schedule(name, total_steps=10000, crit_steps=500, batch_size=64, seq_len=256, code_frac=0.20)
        for name in ("mixed_control", "code_first", "code_excluded_first")
    ]
    arm_mixed, arm_code_first, arm_code_excl = arms

    # Exact total token & sequence parity across all 3 arms
    expected_prose_seqs = 512_000
    expected_code_seqs = 128_000
    for arm in arms:
        assert arm.total_prose_seqs == expected_prose_seqs
        assert arm.total_code_seqs == expected_code_seqs
        assert arm.total_prose_tokens == expected_prose_seqs * 256
        assert arm.total_code_tokens == expected_code_seqs * 256
        assert np.all(arm.prose_per_step + arm.code_per_step == 64)
        assert np.all(arm.prose_per_step >= 0) and np.all(arm.code_per_step >= 0)

    # Phase 1 (first 5% = steps 1..500) ratios
    s_mix = arm_mixed.summary()
    s_cf = arm_code_first.summary()
    s_ce = arm_code_excl.summary()

    assert abs(s_mix["crit_phase_code_frac"] - 0.20) < 1e-6
    assert abs(s_mix["post_phase_code_frac"] - 0.20) < 1e-6

    assert s_cf["crit_phase_code_seqs"] == 32_000 and s_cf["crit_phase_prose_seqs"] == 0
    assert abs(s_cf["post_phase_code_frac"] - (3.0 / 19.0)) < 1e-5  # 15.7895%

    assert s_ce["crit_phase_code_seqs"] == 0 and s_ce["crit_phase_prose_seqs"] == 32_000
    assert abs(s_ce["post_phase_code_frac"] - (4.0 / 19.0)) < 1e-5  # 21.0526%


def test_part1c_exact_sequence_multiset_parity_across_arms() -> None:
    """Drawing sequentially from shared shuffled pools gives identical sequence multisets across arms."""
    prose_toks = np.arange(500 * 17, dtype=np.uint16)
    code_toks = (np.arange(300 * 17, dtype=np.uint16) + 10000).astype(np.uint16)

    seen_by_arm: dict[str, tuple[set[bytes], set[bytes]]] = {}
    for arm_name in ("mixed_control", "code_first", "code_excluded_first"):
        sched = build_two_domain_schedule(
            arm_name, total_steps=50, crit_steps=5, batch_size=8, seq_len=16, code_frac=0.20
        )
        p_stream = FastShuffledTokenStream(prose_toks, seq_len=16, order_seed=111)
        c_stream = FastShuffledTokenStream(code_toks, seq_len=16, order_seed=222)
        p_cur = c_cur = 0
        p_seen: set[bytes] = set()
        c_seen: set[bytes] = set()
        for step in range(sched.total_steps):
            np_s = int(sched.prose_per_step[step])
            nc_s = int(sched.code_per_step[step])
            if np_s:
                for row in p_stream.fetch_sequences(p_cur, np_s):
                    p_seen.add(row.tobytes())
                p_cur += np_s
            if nc_s:
                for row in c_stream.fetch_sequences(c_cur, nc_s):
                    c_seen.add(row.tobytes())
                c_cur += nc_s
        assert p_cur == sched.total_prose_seqs
        assert c_cur == sched.total_code_seqs
        seen_by_arm[arm_name] = (p_seen, c_seen)

    ref_p, ref_c = seen_by_arm["mixed_control"]
    for arm_name in ("code_first", "code_excluded_first"):
        assert seen_by_arm[arm_name][0] == ref_p
        assert seen_by_arm[arm_name][1] == ref_c


# ---------------------------------------------------------------------------
# 2. Optimizer-State Restoration on Forks & LR Budget Accounting
# ---------------------------------------------------------------------------


def test_optimizer_state_restoration_matches_parent_exactly(tmp_path: Path) -> None:
    cfg = _tiny_test_cfg(tie_weights=True)
    torch.manual_seed(42)
    parent = TinyGPT(cfg)
    opt_parent = build_adamw_optimizer(parent, lr=1e-2, wd=0.1, fused=False)

    # Fixed synthetic batches for 10 steps
    gen = torch.Generator().manual_seed(1234)
    batches = [
        (
            torch.randint(0, cfg.vocab_size, (4, cfg.seq_len), generator=gen),
            torch.randint(0, cfg.vocab_size, (4, cfg.seq_len), generator=gen),
        )
        for _ in range(10)
    ]

    ckpt_path = tmp_path / "step_000005.pt"
    for step in range(1, 11):
        lr_scale = cosine_warmup_scale(step, total_steps=10, warmup_steps=3, min_ratio=0.1)
        for pg in opt_parent.param_groups:
            pg["lr"] = 1e-2 * lr_scale
        opt_parent.zero_grad(set_to_none=True)
        xb, yb = batches[step - 1]
        _, loss = parent(xb, targets=yb)
        assert loss is not None
        loss.backward()
        opt_parent.step()
        if step == 5:
            save_full_checkpoint(
                ckpt_path,
                model=parent,
                optimizer=opt_parent,
                step=5,
                total_steps=10,
                tokens_seen=5 * 4 * cfg.seq_len,
            )

    # Fork A: restore weights + optimizer state -> must match parent at step 10
    fork_restored = TinyGPT(cfg)
    opt_restored = build_adamw_optimizer(fork_restored, lr=1e-2, wd=0.1, fused=False)
    load_full_checkpoint(ckpt_path, model=fork_restored, optimizer=opt_restored, restore_rng=True)

    # Verify non-zero optimizer moments were actually loaded
    n_moments = sum(1 for st in opt_restored.state.values() if "exp_avg" in st and st["exp_avg"].abs().sum() > 0)
    assert n_moments > 0

    # Fork B: restore weights ONLY (fresh optimizer state) -> must diverge even on identical data
    fork_fresh = TinyGPT(cfg)
    opt_fresh = build_adamw_optimizer(fork_fresh, lr=1e-2, wd=0.1, fused=False)
    load_full_checkpoint(ckpt_path, model=fork_fresh, optimizer=None, restore_rng=False)

    for step in range(6, 11):
        lr_scale = cosine_warmup_scale(step, total_steps=10, warmup_steps=3, min_ratio=0.1)
        xb, yb = batches[step - 1]
        for model_i, opt_i in ((fork_restored, opt_restored), (fork_fresh, opt_fresh)):
            for pg in opt_i.param_groups:
                pg["lr"] = 1e-2 * lr_scale
            opt_i.zero_grad(set_to_none=True)
            _, loss = model_i(xb, targets=yb)
            assert loss is not None
            loss.backward()
            opt_i.step()

    max_diff_restored = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(parent.parameters(), fork_restored.parameters(), strict=True)
    )
    max_diff_fresh = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(parent.parameters(), fork_fresh.parameters(), strict=True)
    )
    assert max_diff_restored < 1e-6, f"Restored fork drifted from parent: {max_diff_restored}"
    assert max_diff_fresh > 1e-4, f"Fresh-opt fork unexpectedly matched parent: {max_diff_fresh}"


def test_lr_budget_accounting() -> None:
    s0 = compute_lr_budget_stats(0, total_steps=10000, warmup_steps=500, base_lr=1e-3, min_ratio=0.10)
    s500 = compute_lr_budget_stats(500, total_steps=10000, warmup_steps=500, base_lr=1e-3, min_ratio=0.10)
    s2500 = compute_lr_budget_stats(2500, total_steps=10000, warmup_steps=500, base_lr=1e-3, min_ratio=0.10)

    assert abs(s0["post_fork_lr_frac"] - 1.0) < 1e-6
    assert abs(s500["pre_fork_lr_frac"] + s500["post_fork_lr_frac"] - 1.0) < 1e-5
    assert 0.94 < s500["post_fork_lr_frac"] < 0.97  # ~95.4% LR remains at k=500
    assert s2500["post_fork_lr_frac"] < s500["post_fork_lr_frac"]


# ---------------------------------------------------------------------------
# 3. Weight-Tying-Aware L0 + wte Swap Mechanics
# ---------------------------------------------------------------------------


def test_l0_and_wte_swap_handles_weight_tying_cleanly() -> None:
    cfg = _tiny_test_cfg(tie_weights=True)
    torch.manual_seed(1)
    parent = TinyGPT(cfg).eval()
    torch.manual_seed(2)
    twin = TinyGPT(cfg).eval()

    assert is_weight_tied(parent)
    assert is_weight_tied(twin)

    x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    with torch.no_grad():
        orig_logits, _ = parent(x)
    orig_wte = parent.wte.weight.detach().clone()

    # (a) wte_tied + l0_attn: both wte and lm_head match twin, weight tying preserved
    bk = swap_components_(parent, twin, ["l0_attn", "wte_tied"])
    assert is_weight_tied(parent)
    assert torch.equal(parent.wte.weight, twin.wte.weight)
    assert torch.equal(parent.lm_head.weight, twin.wte.weight)
    assert torch.equal(parent.blocks[0].attn.q_proj.weight, twin.blocks[0].attn.q_proj.weight)
    with torch.no_grad():
        tied_logits, _ = parent(x)
    assert not torch.allclose(orig_logits, tied_logits)
    restore_components_(parent, bk)
    assert is_weight_tied(parent)
    assert torch.equal(parent.wte.weight, orig_wte)
    with torch.no_grad():
        restored_logits, _ = parent(x)
    assert torch.equal(orig_logits, restored_logits)

    # (b) l0_attn + wte_input_only: wte == twin, lm_head == parent, then cleanly re-tied on restore
    bk2 = swap_components_(parent, twin, ["l0_attn", "wte_input_only"])
    assert not is_weight_tied(parent)
    assert torch.equal(parent.wte.weight, twin.wte.weight)
    assert torch.equal(parent.lm_head.weight, orig_wte)
    with torch.no_grad():
        untied_logits, _ = parent(x)
    assert not torch.allclose(tied_logits, untied_logits)
    restore_components_(parent, bk2)
    assert is_weight_tied(parent)
    assert torch.equal(parent.wte.weight, orig_wte)
    assert torch.equal(parent.lm_head.weight, orig_wte)
    with torch.no_grad():
        restored_logits2, _ = parent(x)
    assert torch.equal(orig_logits, restored_logits2)

    # (c) l0_full_block + wte_tied + ln_f restores bit-for-bit
    bk3 = swap_components_(parent, twin, ["l0_full_block", "wte_tied", "ln_f"])
    assert torch.equal(parent.blocks[0].mlp.fc1.weight, twin.blocks[0].mlp.fc1.weight)
    assert torch.equal(parent.ln_f.weight, twin.ln_f.weight)
    restore_components_(parent, bk3)
    assert is_weight_tied(parent)
    with torch.no_grad():
        restored_logits3, _ = parent(x)
    assert torch.equal(orig_logits, restored_logits3)

    # (d) mutually exclusive embedding modes raise ValueError
    with pytest.raises(ValueError):
        swap_components_(parent, twin, ["wte_tied", "wte_input_only"])


# ---------------------------------------------------------------------------
# 4. Shuffled Stream & Permutation Null Sanity
# ---------------------------------------------------------------------------


def test_fast_shuffled_token_stream_is_shuffled_and_deterministic() -> None:
    toks = np.arange(200 * 17, dtype=np.uint16)
    s1 = FastShuffledTokenStream(toks, seq_len=16, order_seed=201)
    s2 = FastShuffledTokenStream(toks, seq_len=16, order_seed=201)
    s3 = FastShuffledTokenStream(toks, seq_len=16, order_seed=202)

    assert np.array_equal(s1.seq_order, s2.seq_order)
    assert not np.array_equal(s1.seq_order, s3.seq_order)
    # Not identity (never unshuffled!)
    assert not np.array_equal(s1.seq_order, np.arange(s1.n_seqs))


def test_slot_overlap_with_nulls_exact_and_chance() -> None:
    def _fake_map(ess_units: list[int], drops: np.ndarray) -> dict:
        rows = [
            {"unit": u, "label": f"L{u // 8}H{u % 8}", "raw_drop_b": float(drops[u])}
            for u in range(64)
        ]
        top20 = sorted(rows, key=lambda r: -r["raw_drop_b"])[:20]
        return {
            "essential_units": ess_units,
            "essential_labels": [f"L{u // 8}H{u % 8}" for u in ess_units],
            "top20_by_raw_drop": top20,
            "all_heads": rows,
        }

    rng = np.random.default_rng(7)
    d = rng.uniform(0.0, 1.0, size=64)
    ess = [5, 18, 37, 48, 52]
    for u in ess:
        d[u] = 5.0
    m = _fake_map(ess, d)
    ov = compute_slot_overlap_with_nulls(m, m, n_perms=1000, seed=99)
    assert ov["essential_jaccard"] == 1.0
    assert ov["solo_drop_spearman_r"] == 1.0
    assert ov["perm_null_unconstrained_jaccard_p"] < 0.005
    assert ov["perm_null_layer_preserving_jaccard_p"] < 0.005
