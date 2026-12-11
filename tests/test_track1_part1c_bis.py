"""Unit tests for Track 1 Part 1C-bis:
  1. Exact token-budget parity (131.072M Prose + 32.768M Code) across all shrunk & shifted windows
  2. Exact pre-window prefix identity with mixed_control and exact sequence-multiset parity
  3. Bit-for-bit compatibility with Part 1C schedules for mixed_control & code_first (0-500)
  4. Cross-seat head transplant mechanics, permutation-equivariance proof, duplicate-slot guard,
     and bit-exact restore (alone and combined with wte_input_only untying/re-tying)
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
    build_two_domain_schedule,
    is_weight_tied,
    restore_components_,
    swap_components_,
)
from run_track1_part1c_bis import (  # noqa: E402
    build_windowed_two_domain_schedule,
    stream_order_seeds_for_init_seed,
    swap_cross_seat_heads_,
)

from head_census.models.swap import clone_tiny_gpt, restore_head_subset_  # noqa: E402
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
# 1. Exact Token-Budget Parity Across All Shrunk & Shifted Windows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm_name,ws,we,expected_post_code_frac",
    [
        ("mixed_control", 0, 0, 0.20),
        ("code_first_0_100", 0, 100, 19.0 / 99.0),  # 19.1919%
        ("code_first_0_250", 0, 250, 7.0 / 39.0),  # 17.9487%
        ("code_first_0_500", 0, 500, 3.0 / 19.0),  # 15.7895%
        ("code_window_500_1000", 500, 1000, 7.0 / 45.0),  # 15.5556%
        ("code_window_1000_1500", 1000, 1500, 13.0 / 85.0),  # 15.2941%
    ],
)
def test_windowed_schedules_exact_token_budget_parity(
    arm_name: str, ws: int, we: int, expected_post_code_frac: float
) -> None:
    sched = build_windowed_two_domain_schedule(
        arm_name,
        window_start=ws,
        window_end=we,
        total_steps=10000,
        batch_size=64,
        seq_len=256,
        code_frac=0.20,
    )
    assert sched.total_prose_seqs == 512_000
    assert sched.total_code_seqs == 128_000
    assert sched.total_prose_tokens == 131_072_000
    assert sched.total_code_tokens == 32_768_000
    assert np.all(sched.prose_per_step + sched.code_per_step == 64)
    assert np.all(sched.prose_per_step >= 0) and np.all(sched.code_per_step >= 0)

    if we > ws:
        # 100% Code inside [ws, we)
        assert np.all(sched.code_per_step[ws:we] == 64)
        assert np.all(sched.prose_per_step[ws:we] == 0)

    s = sched.summary()
    assert abs(s["post_window_code_frac"] - expected_post_code_frac) < 1e-5
    if ws > 0:
        assert abs(s["pre_window_code_frac"] - 0.20) < 1e-6


def test_shifted_windows_match_mixed_control_prefix_bit_for_bit() -> None:
    mixed = build_windowed_two_domain_schedule("mixed_control", window_start=0, window_end=0)
    w500 = build_windowed_two_domain_schedule("code_window_500_1000", window_start=500, window_end=1000)
    w1000 = build_windowed_two_domain_schedule("code_window_1000_1500", window_start=1000, window_end=1500)

    # Pre-window steps match mixed_control step-for-step identically
    assert np.array_equal(w500.code_per_step[:500], mixed.code_per_step[:500])
    assert np.array_equal(w500.prose_per_step[:500], mixed.prose_per_step[:500])
    assert np.array_equal(w1000.code_per_step[:1000], mixed.code_per_step[:1000])
    assert np.array_equal(w1000.prose_per_step[:1000], mixed.prose_per_step[:1000])

    # Bit-for-bit compatibility with original Part 1C build_two_domain_schedule
    p1c_mixed = build_two_domain_schedule("mixed_control", total_steps=10000, crit_steps=500)
    p1c_cf = build_two_domain_schedule("code_first", total_steps=10000, crit_steps=500)
    cf500 = build_windowed_two_domain_schedule("code_first_0_500", window_start=0, window_end=500)
    assert np.array_equal(mixed.code_per_step, p1c_mixed.code_per_step)
    assert np.array_equal(cf500.code_per_step, p1c_cf.code_per_step)


def test_all_windowed_schedules_share_exact_sequence_multisets() -> None:
    prose_toks = np.arange(600 * 17, dtype=np.uint16)
    code_toks = (np.arange(300 * 17, dtype=np.uint16) + 10000).astype(np.uint16)

    specs = [
        ("mixed", 0, 0),
        ("cf_0_2", 0, 2),
        ("cf_0_5", 0, 5),
        ("w_5_10", 5, 10),
        ("w_10_15", 10, 15),
    ]
    seen_by_arm: dict[str, tuple[set[bytes], set[bytes]]] = {}
    for name, ws, we in specs:
        sched = build_windowed_two_domain_schedule(
            name, window_start=ws, window_end=we, total_steps=50, batch_size=8, seq_len=16, code_frac=0.20
        )
        p_stream = FastShuffledTokenStream(prose_toks, seq_len=16, order_seed=701001)
        c_stream = FastShuffledTokenStream(code_toks, seq_len=16, order_seed=702001)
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
        seen_by_arm[name] = (p_seen, c_seen)

    ref_p, ref_c = seen_by_arm["mixed"]
    for name, _, _ in specs[1:]:
        assert seen_by_arm[name][0] == ref_p
        assert seen_by_arm[name][1] == ref_c


def test_windowed_schedule_rejects_invalid_windows() -> None:
    with pytest.raises(ValueError):
        build_windowed_two_domain_schedule("bad_order", window_start=500, window_end=400)
    with pytest.raises(ValueError):
        # 2500 steps of 100% code > 20% of 10000 steps (2000 steps)
        build_windowed_two_domain_schedule("exceeds_budget", window_start=0, window_end=2500)


def test_stream_order_seeds_match_part1c_for_seed301_and_differ_across_replicates() -> None:
    assert stream_order_seeds_for_init_seed(301) == (701001, 702001)
    assert stream_order_seeds_for_init_seed(302) == (701002, 702002)
    assert stream_order_seeds_for_init_seed(303) == (701003, 702003)


# ---------------------------------------------------------------------------
# 2. Cross-Seat Head Transplant Mechanics (Exp 4)
# ---------------------------------------------------------------------------


def test_cross_seat_head_transplant_exact_slicing_and_restore() -> None:
    cfg = _tiny_test_cfg(tie_weights=True)
    torch.manual_seed(11)
    host = TinyGPT(cfg).eval()
    torch.manual_seed(22)
    donor = TinyGPT(cfg).eval()

    x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    with torch.no_grad():
        orig_logits, _ = host(x)

    d_head = cfg.d_head
    s0 = slice(0, d_head)
    s1 = slice(d_head, 2 * d_head)
    s2 = slice(2 * d_head, 3 * d_head)
    orig_l0h2_q = host.blocks[0].attn.q_proj.weight[s2, :].detach().clone()

    # Transplant donor L0H0 -> host L0H1
    bks = swap_cross_seat_heads_(host, donor, [((0, 1), (0, 0))])
    assert torch.equal(host.blocks[0].attn.q_proj.weight[s1, :], donor.blocks[0].attn.q_proj.weight[s0, :])
    assert torch.equal(host.blocks[0].attn.k_proj.weight[s1, :], donor.blocks[0].attn.k_proj.weight[s0, :])
    assert torch.equal(host.blocks[0].attn.v_proj.weight[s1, :], donor.blocks[0].attn.v_proj.weight[s0, :])
    assert torch.equal(host.blocks[0].attn.o_proj.weight[:, s1], donor.blocks[0].attn.o_proj.weight[:, s0])
    # Untouched head remains identical
    assert torch.equal(host.blocks[0].attn.q_proj.weight[s2, :], orig_l0h2_q)

    with torch.no_grad():
        swapped_logits, _ = host(x)
    assert not torch.allclose(orig_logits, swapped_logits)

    restore_head_subset_(host, bks)
    with torch.no_grad():
        restored_logits, _ = host(x)
    assert torch.equal(orig_logits, restored_logits)


def test_cross_seat_self_permutation_is_function_preserving() -> None:
    """Swapping L0H0 <-> L0H1 within the same model must preserve output logits (head equivariance)."""
    cfg = _tiny_test_cfg(tie_weights=True)
    torch.manual_seed(33)
    model = TinyGPT(cfg).eval()
    ref = clone_tiny_gpt(model)

    x = torch.randint(0, cfg.vocab_size, (3, cfg.seq_len))
    with torch.no_grad():
        orig_logits, _ = model(x)

    bks = swap_cross_seat_heads_(model, ref, [((0, 0), (0, 1)), ((0, 1), (0, 0))])
    with torch.no_grad():
        perm_logits, _ = model(x)
    assert torch.allclose(orig_logits, perm_logits, atol=1e-5, rtol=1e-5)

    restore_head_subset_(model, bks)
    with torch.no_grad():
        restored_logits, _ = model(x)
    assert torch.equal(orig_logits, restored_logits)


def test_cross_seat_rejects_duplicate_destination_and_combines_with_wte_input_only() -> None:
    cfg = _tiny_test_cfg(tie_weights=True)
    torch.manual_seed(44)
    host = TinyGPT(cfg).eval()
    torch.manual_seed(55)
    donor = TinyGPT(cfg).eval()

    with pytest.raises(ValueError):
        swap_cross_seat_heads_(host, donor, [((0, 1), (0, 0)), ((0, 1), (0, 2))])

    x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    with torch.no_grad():
        orig_logits, _ = host(x)
    orig_wte = host.wte.weight.detach().clone()

    comp_bk = swap_components_(host, donor, ["wte_input_only"])
    head_bk = swap_cross_seat_heads_(host, donor, [((0, 1), (0, 0))])
    assert not is_weight_tied(host)
    assert torch.equal(host.wte.weight, donor.wte.weight)
    assert torch.equal(host.lm_head.weight, orig_wte)

    restore_head_subset_(host, head_bk)
    restore_components_(host, comp_bk)
    assert is_weight_tied(host)
    assert torch.equal(host.wte.weight, orig_wte)
    with torch.no_grad():
        restored_logits, _ = host(x)
    assert torch.equal(orig_logits, restored_logits)
