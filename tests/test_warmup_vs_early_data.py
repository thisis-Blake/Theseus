"""Unit tests for Warmup vs. Early Data separation script."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_track1_common import cosine_warmup_scale  # noqa: E402
from run_track1_part1c_bis import build_windowed_two_domain_schedule  # noqa: E402
from run_warmup_vs_early_data import (  # noqa: E402
    DEFAULT_WARMUP_ARMS,
    FORBIDDEN_3090_B_UUID,
    compute_layer0_solo_spearman,
    resolve_safe_gpu,
)


def test_all_four_warmup_arms_have_exact_token_parity() -> None:
    mixed = build_windowed_two_domain_schedule("ref", window_start=0, window_end=0)
    for spec in DEFAULT_WARMUP_ARMS:
        sched = build_windowed_two_domain_schedule(
            spec.run_id, window_start=spec.window_start, window_end=spec.window_end
        )
        assert sched.total_prose_tokens == mixed.total_prose_tokens == 131_072_000
        assert sched.total_code_tokens == mixed.total_code_tokens == 32_768_000


def test_warmup_2000_vs_warmup_100_lr_schedule_separation() -> None:
    # At step 750 (midpoint of [500, 1000)): w2000 is still climbing inside warmup, w500 is past peak
    s_w2000_750 = cosine_warmup_scale(750, 10000, 2000, 0.10)
    s_w2000_1000 = cosine_warmup_scale(1000, 10000, 2000, 0.10)
    assert s_w2000_750 < s_w2000_1000 < 1.0
    # At step 350 (midpoint of [250, 500)): w100 is strictly past warmup peak
    s_w100_100 = cosine_warmup_scale(100, 10000, 100, 0.10)
    s_w100_350 = cosine_warmup_scale(350, 10000, 100, 0.10)
    assert s_w100_100 == pytest.approx(1.0)
    assert s_w100_350 < 1.0


def test_layer0_solo_spearman_detects_lock_vs_flip() -> None:
    def _mk(vals: list[float]) -> dict[str, list[dict[str, float | int]]]:
        return {"all_heads": [{"layer": 0, "head": h, "raw_drop_b": v} for h, v in enumerate(vals)]}

    a = _mk([0.02, 0.45, 0.05, 0.01, 0.03, 0.12, 0.04, 0.00])
    b_same = _mk([0.02, 0.42, 0.06, 0.01, 0.03, 0.11, 0.04, 0.00])
    b_flip = _mk([0.38, 0.01, 0.00, 0.04, 0.02, 0.31, 0.05, 0.03])
    r_same = compute_layer0_solo_spearman(a, b_same)
    r_flip = compute_layer0_solo_spearman(a, b_flip)
    assert r_same["l0_spearman_r"] > 0.95
    assert r_same["l0_top1_a"] == r_same["l0_top1_b"] == "L0H1"
    assert r_flip["l0_spearman_r"] < 0.30
    assert r_flip["l0_top1_b"] == "L0H0"


def test_resolve_safe_gpu_refuses_3090_b(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", FORBIDDEN_3090_B_UUID)
    with pytest.raises(RuntimeError, match="Forbidden 3090_B"):
        resolve_safe_gpu("4090")
