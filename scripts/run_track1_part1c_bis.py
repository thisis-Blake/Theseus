"""Track 1 Part 1C-bis: Stress-Testing the Critical Period Hypothesis (45M TinyGPT).

Settles four concrete critiques raised on the Part 1C (n=1) pilot:
  1. Explicit correction of Part 1C's Induction wording (step-0-diverged arms already
     had Induction J = 0.07-0.09 across all pairs) -> step-0 critical-period test focuses
     on Prose (J = 1.00 -> 0.00), PLUS post-lock-in Induction shock test (500->1000, 1000->1500).
  2. Multi-seed replicates (n = 3 total: reuse seed=301 from Part 1C, add seed=302 & seed=303):
     mixed_control vs code_first_0_500.
  3. Closing-edge window shift & opening-width shrink on seed=301 (reusing mixed_control &
     code_first_0_500):
       - Shrink: code_first_0_100 (0..100, then 19.19% Code),
                 code_first_0_250 (0..250, then 17.95% Code).
       - Shift:  code_window_500_1000 (mixed 0..500, 100% Code 500..1000, then 15.56% Code),
                 code_window_1000_1500 (mixed 0..1000, 100% Code 1000..1500, then 15.29% Code).
     Every 10k-step arm has EXACT total token parity (131,072,000 Prose + 32,768,000 Code)
     and exact sequence-multiset parity within each seed.
  4. Permanence check (+5,000 steps): continue seed=301 code_first_0_500 from step 10,000
     to 15,000 on balanced 80/20 Prose/Code at steady post-cooldown LR 1e-4.
  5. Causal cross-arm grafting test (zero new training on seed=301 finished checkpoints):
     compare mixed_control <- code_first_0_500 (different imprinted valleys) vs
     mixed_control <- code_window_500_1000 (and 1000_1500, same early valley + post-lock-in shock):
     same-seat swap (L0H1->L0H1), role-matched cross-seat swap (donor L0H0->host L0H1, raw &
     wte-matched, plus L0H5/control swaps & reverse direction), joint L0+wte (input-only & tied),
     and simultaneous essential-head swaps on Prose, Induction, and Code.

Outputs under: /mnt/backup/models/census-runs/track1-lockin/part1c_bis/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_track1_common import (  # noqa: E402
    FastShuffledTokenStream,
    _bresenham_counts,
    all_solo_scan_single_bar,
    build_adamw_optimizer,
    compute_embedding_drift_stats,
    compute_slot_overlap_with_nulls,
    cosine_warmup_scale,
    evaluate_swap_suite_pair,
    measure_noise_sd,
    restore_components_,
    save_full_checkpoint,
    swap_components_,
)
from run_track1_part1c_critical_period import (  # noqa: E402
    _map_arm_all_3_tasks,
    build_code_eval_splits,
    prepare_python_code_tokens,
)
from train_phase2_45m import evaluate_val_loss  # noqa: E402

from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore  # noqa: E402
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.swap import (  # noqa: E402
    restore_head_subset_,
    swap_single_head_,
)
from head_census.models.tiny_gpt import (  # noqa: E402
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import ProseBatch, build_wikitext2_splits  # noqa: E402


# ---------------------------------------------------------------------------
# Generalized Windowed Two-Domain Exact Token-Parity Scheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowedTwoDomainSchedule:
    """Per-step (prose_seqs, code_seqs) schedule with a 100% Code window [window_start, window_end).

    Before window_start (steps 0..window_start-1): IDENTICAL to mixed_control (20% Code via Bresenham).
    Inside [window_start, window_end): 100% Code (batch_size Code seqs/step, 0 Prose).
    After window_end (steps window_end..total_steps-1): exact remaining Code & Prose balanced via
    Bresenham so total Prose and total Code sequences match mixed_control EXACTLY.

    If window_start == window_end (e.g. 0, 0), reduces identically to mixed_control (80/20 throughout).
    """

    arm_name: str
    total_steps: int
    window_start: int
    window_end: int
    batch_size: int
    seq_len: int
    prose_per_step: np.ndarray  # shape (total_steps,), int64
    code_per_step: np.ndarray  # shape (total_steps,), int64

    @property
    def total_prose_seqs(self) -> int:
        return int(self.prose_per_step.sum())

    @property
    def total_code_seqs(self) -> int:
        return int(self.code_per_step.sum())

    @property
    def total_prose_tokens(self) -> int:
        return self.total_prose_seqs * self.seq_len

    @property
    def total_code_tokens(self) -> int:
        return self.total_code_seqs * self.seq_len

    def summary(self) -> dict[str, Any]:
        ws, we = self.window_start, self.window_end
        pre_steps = ws
        win_steps = we - ws
        post_steps = self.total_steps - we
        pre_code = int(self.code_per_step[:ws].sum()) if pre_steps > 0 else 0
        pre_prose = int(self.prose_per_step[:ws].sum()) if pre_steps > 0 else 0
        win_code = int(self.code_per_step[ws:we].sum()) if win_steps > 0 else 0
        win_prose = int(self.prose_per_step[ws:we].sum()) if win_steps > 0 else 0
        post_code = int(self.code_per_step[we:].sum()) if post_steps > 0 else 0
        post_prose = int(self.prose_per_step[we:].sum()) if post_steps > 0 else 0
        return {
            "arm_name": self.arm_name,
            "total_steps": self.total_steps,
            "window_start": ws,
            "window_end": we,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "total_prose_seqs": self.total_prose_seqs,
            "total_code_seqs": self.total_code_seqs,
            "total_prose_tokens": self.total_prose_tokens,
            "total_code_tokens": self.total_code_tokens,
            "pre_window_steps": pre_steps,
            "pre_window_code_seqs": pre_code,
            "pre_window_prose_seqs": pre_prose,
            "pre_window_code_frac": (
                round(pre_code / (pre_steps * self.batch_size), 6) if pre_steps > 0 else None
            ),
            "window_steps": win_steps,
            "window_code_seqs": win_code,
            "window_prose_seqs": win_prose,
            "window_code_frac": (
                round(win_code / (win_steps * self.batch_size), 6) if win_steps > 0 else None
            ),
            "post_window_steps": post_steps,
            "post_window_code_seqs": post_code,
            "post_window_prose_seqs": post_prose,
            "post_window_code_frac": (
                round(post_code / (post_steps * self.batch_size), 6) if post_steps > 0 else None
            ),
        }


def build_windowed_two_domain_schedule(
    arm_name: str,
    *,
    window_start: int = 0,
    window_end: int = 0,
    total_steps: int = 10000,
    batch_size: int = 64,
    seq_len: int = 256,
    code_frac: float = 0.20,
) -> WindowedTwoDomainSchedule:
    """Build exact-parity per-step integer schedule with 100% Code on [window_start, window_end)."""
    if not (0 <= window_start <= window_end <= total_steps):
        raise ValueError(
            f"Invalid window [{window_start}, {window_end}) for total_steps={total_steps}"
        )

    total_seqs = total_steps * batch_size
    target_code = int(round(total_seqs * code_frac))
    target_prose = total_seqs - target_code

    mixed_code = _bresenham_counts(target_code, total_steps)
    if window_start == window_end:
        code_counts = mixed_code
        prose_counts = batch_size - code_counts
    else:
        # Pre-window matches mixed_control bit-for-bit on steps 0..window_start-1
        pre_code = mixed_code[:window_start]
        win_steps = window_end - window_start
        win_code = np.full(win_steps, batch_size, dtype=np.int64)
        used_code = int(pre_code.sum()) + int(win_code.sum())
        rem_code = target_code - used_code
        post_steps = total_steps - window_end
        if rem_code < 0:
            raise ValueError(
                f"Window [{window_start}, {window_end}) uses {used_code} Code seqs, "
                f"exceeding total Code budget {target_code}."
            )
        if rem_code > post_steps * batch_size:
            raise ValueError(
                f"Remaining Code seqs {rem_code} exceed post-window capacity {post_steps * batch_size}."
            )
        post_code = _bresenham_counts(rem_code, post_steps)
        code_counts = np.concatenate([pre_code, win_code, post_code])
        prose_counts = batch_size - code_counts

    if len(code_counts) != total_steps:
        raise RuntimeError(f"Schedule length {len(code_counts)} != total_steps {total_steps}")
    if np.any(code_counts < 0) or np.any(code_counts > batch_size):
        raise RuntimeError(f"Invalid per-step code count bounds in arm {arm_name!r}")
    if int(code_counts.sum()) != target_code or int(prose_counts.sum()) != target_prose:
        raise RuntimeError(
            f"Budget parity violation in arm {arm_name!r}: "
            f"code={int(code_counts.sum())} vs {target_code}, "
            f"prose={int(prose_counts.sum())} vs {target_prose}"
        )

    return WindowedTwoDomainSchedule(
        arm_name=arm_name,
        total_steps=total_steps,
        window_start=window_start,
        window_end=window_end,
        batch_size=batch_size,
        seq_len=seq_len,
        prose_per_step=prose_counts,
        code_per_step=code_counts,
    )


# ---------------------------------------------------------------------------
# Cross-Seat Head Transplant Primitives (Exp 4)
# ---------------------------------------------------------------------------


def swap_cross_seat_heads_(
    target_model: TinyGPT,
    source_model: TinyGPT,
    mapping: Sequence[tuple[tuple[int, int], tuple[int, int]]],
) -> list[tuple[int, int, dict[str, torch.Tensor]]]:
    """Transplant attention heads from source (src_l, src_h) into target (dst_l, dst_h).

    Each item in ``mapping`` is ``((dst_l, dst_h), (src_l, src_h))``.
    Raises ValueError on duplicate target slots so backups remain invertible via
    ``restore_head_subset_(target_model, backups)``.
    """
    backups: list[tuple[int, int, dict[str, torch.Tensor]]] = []
    seen_dst: set[tuple[int, int]] = set()
    for (dst_l, dst_h), (src_l, src_h) in mapping:
        dst_key = (int(dst_l), int(dst_h))
        src_key = (int(src_l), int(src_h))
        if dst_key in seen_dst:
            raise ValueError(f"Duplicate target slot in cross-seat mapping: {dst_key}")
        seen_dst.add(dst_key)
        bk = swap_single_head_(
            target_model,
            source_model,
            dst_key[0],
            dst_key[1],
            source_layer_idx=src_key[0],
            source_head_idx=src_key[1],
        )
        backups.append((dst_key[0], dst_key[1], bk))
    return backups


# ---------------------------------------------------------------------------
# Model Config, Stream Seeds & Training Routines
# ---------------------------------------------------------------------------


def tinygpt_part1c_config(seq_len: int = 256) -> TinyGPTConfig:
    return TinyGPTConfig(
        vocab_size=50257,
        seq_len=seq_len,
        n_layer=8,
        n_head=8,
        d_model=512,
        mlp_ratio=3,
        use_rope=True,
        attn_bias=False,
        mlp_bias=False,
        dropout=0.0,
        tie_weights=True,
        init_std=0.02,
    )


def stream_order_seeds_for_init_seed(init_seed: int) -> tuple[int, int]:
    """Deterministic per-replicate shuffled stream seeds matching Part 1C for seed=301."""
    offset = int(init_seed) - 301
    return 701001 + offset, 702001 + offset


def make_init_state_dict(cfg: TinyGPTConfig, init_seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(int(init_seed))
    np.random.seed(int(init_seed))
    init_model = TinyGPT(cfg)
    sd = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    del init_model
    return sd


def _compare_state_dict_to_ckpt(
    model: TinyGPT, ref_ckpt_path: Path
) -> dict[str, float] | None:
    """Compare current model weights to a reference checkpoint (e.g. step_000500.pt)."""
    if not ref_ckpt_path.exists():
        return None
    ck = torch.load(ref_ckpt_path, map_location="cpu", weights_only=False)
    ref_sd = ck["state_dict"]
    cur_sd = model.state_dict()
    max_abs = 0.0
    sq_diff = 0.0
    sq_ref = 0.0
    dot = 0.0
    sq_cur = 0.0
    for k, v_ref in ref_sd.items():
        if not torch.is_floating_point(v_ref):
            continue
        v_cur = cur_sd[k].detach().float().cpu()
        vr = v_ref.detach().float().cpu()
        diff = (v_cur - vr).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        sq_diff += float(((v_cur - vr) ** 2).sum().item())
        sq_ref += float((vr**2).sum().item())
        sq_cur += float((v_cur**2).sum().item())
        dot += float((v_cur * vr).sum().item())
    rel_l2 = math.sqrt(sq_diff) / max(math.sqrt(sq_ref), 1e-12)
    cos = dot / max(math.sqrt(sq_cur * sq_ref), 1e-12)
    return {
        "ref_checkpoint": str(ref_ckpt_path),
        "max_abs_diff": round(max_abs, 6),
        "rel_l2_diff": round(rel_l2, 6),
        "global_weight_cosine": round(cos, 8),
    }


def train_windowed_arm(
    run_id: str,
    *,
    arm_dir: Path,
    cfg: TinyGPTConfig,
    init_seed: int,
    schedule: WindowedTwoDomainSchedule,
    prose_tokens: np.ndarray,
    code_tokens: np.ndarray,
    prose_val_x: torch.Tensor,
    prose_val_y: torch.Tensor,
    code_val_x: torch.Tensor,
    code_val_y: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    ref_step500_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Train one 10k-step windowed arm with exact token & sequence-multiset parity."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = arm_dir / f"step_{schedule.total_steps:06d}.pt"
    meta_path = arm_dir / "arm_meta.json"
    if final_ckpt.exists() and meta_path.exists():
        print(f"[Resume] Reusing completed run {run_id} -> {final_ckpt}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    prose_seed, code_seed = stream_order_seeds_for_init_seed(init_seed)
    prose_stream = FastShuffledTokenStream(prose_tokens, schedule.seq_len, order_seed=prose_seed)
    code_stream = FastShuffledTokenStream(code_tokens, schedule.seq_len, order_seed=code_seed)
    assert prose_stream.n_seqs >= schedule.total_prose_seqs
    assert code_stream.n_seqs >= schedule.total_code_seqs

    init_sd = make_init_state_dict(cfg, init_seed)

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    raw_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
    raw_model.load_state_dict({k: v.clone() for k, v in init_sd.items()})
    del init_sd
    opt = build_adamw_optimizer(raw_model, lr=args.adamw_lr, wd=args.adamw_wd, fused=True)
    raw_model.train()
    train_model: Any = raw_model if args.no_compile else torch.compile(raw_model)

    warmup_steps = max(1, int(round(schedule.total_steps * args.warmup_frac)))
    tokens_per_step = schedule.batch_size * schedule.seq_len
    log_steps = {500, 2000, 4000, 6000, 8000, schedule.total_steps}
    if schedule.window_start > 0:
        log_steps.add(schedule.window_start)
    if schedule.window_end > 0:
        log_steps.add(schedule.window_end)
    save_steps = {schedule.total_steps}
    if schedule.window_end > 0 and schedule.window_end < schedule.total_steps:
        save_steps.add(schedule.window_end)

    ssum = schedule.summary()
    print(
        f"\n=== [Part 1C-bis | {run_id} | seed={init_seed}] "
        f"window=[{schedule.window_start},{schedule.window_end}) "
        f"| prose={schedule.total_prose_tokens/1e6:.2f}M code={schedule.total_code_tokens/1e6:.2f}M "
        f"| post_code={100*(ssum['post_window_code_frac'] or 0):.2f}% ===",
        flush=True,
    )

    p_cur = 0
    c_cur = 0
    history: list[dict[str, Any]] = []
    step500_match: dict[str, float] | None = None
    win_loss = 0.0
    win_n = 0
    t_start = time.perf_counter()

    for step in range(1, schedule.total_steps + 1):
        lr_scale = cosine_warmup_scale(step, schedule.total_steps, warmup_steps, args.min_lr_ratio)
        cur_lr = args.adamw_lr * lr_scale
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        n_p = int(schedule.prose_per_step[step - 1])
        n_c = int(schedule.code_per_step[step - 1])
        parts: list[np.ndarray] = []
        if n_p > 0:
            parts.append(prose_stream.fetch_sequences(p_cur, n_p))
            p_cur += n_p
        if n_c > 0:
            parts.append(code_stream.fetch_sequences(c_cur, n_c))
            c_cur += n_c
        chunk = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        xb = torch.from_numpy(chunk[:, :-1].copy()).to(device=device, non_blocking=True)
        yb = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = train_model(xb, targets=yb)
            assert loss is not None
        loss.backward()
        step_loss = float(loss.item())
        if not math.isfinite(step_loss):
            raise RuntimeError(f"Run {run_id} diverged at step {step}")
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        opt.step()

        win_loss += step_loss
        win_n += 1

        if step in log_steps:
            p_vl, p_ppl = evaluate_val_loss(raw_model, prose_val_x, prose_val_y, device)
            c_vl, c_ppl = evaluate_val_loss(raw_model, code_val_x, code_val_y, device)
            elapsed = time.perf_counter() - t_start
            avg_train = win_loss / max(1, win_n)
            peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            entry = {
                "step": step,
                "prose_tokens_seen": p_cur * schedule.seq_len,
                "code_tokens_seen": c_cur * schedule.seq_len,
                "train_loss": round(avg_train, 5),
                "prose_val_loss": round(p_vl, 5),
                "prose_val_ppl": round(p_ppl, 3),
                "code_val_loss": round(c_vl, 5),
                "code_val_ppl": round(c_ppl, 3),
                "lr": cur_lr,
                "tok_per_sec": round(tok_s, 1),
                "peak_vram_gb": round(peak_gb, 3),
                "elapsed_sec": round(elapsed, 2),
            }
            history.append(entry)
            print(
                f"  [{run_id:28s}] step {step:5d}/{schedule.total_steps} | "
                f"prose_val={p_vl:.4f} (ppl={p_ppl:6.1f}) | code_val={c_vl:.4f} (ppl={c_ppl:5.1f}) | "
                f"{tok_s/1e3:.1f}k tok/s | VRAM={peak_gb:.2f}GB | {elapsed:.1f}s",
                flush=True,
            )
            if step == 500 and ref_step500_ckpt is not None:
                step500_match = _compare_state_dict_to_ckpt(raw_model, ref_step500_ckpt)
                if step500_match is not None:
                    print(
                        f"    [Step-500 trajectory match vs Part 1C mixed_control] "
                        f"cos={step500_match['global_weight_cosine']:.6f}, "
                        f"rel_l2={step500_match['rel_l2_diff']:.5f}, "
                        f"max_abs={step500_match['max_abs_diff']:.5f}",
                        flush=True,
                    )
            if step in save_steps:
                ckpt_p = arm_dir / f"step_{step:06d}.pt"
                save_full_checkpoint(
                    ckpt_p,
                    model=raw_model,
                    optimizer=None,
                    step=step,
                    total_steps=schedule.total_steps,
                    tokens_seen=step * tokens_per_step,
                    extra={
                        "run_id": run_id,
                        "arm_name": schedule.arm_name,
                        "init_seed": init_seed,
                        "prose_order_seed": prose_seed,
                        "code_order_seed": code_seed,
                        "window_start": schedule.window_start,
                        "window_end": schedule.window_end,
                        "prose_tokens_seen": p_cur * schedule.seq_len,
                        "code_tokens_seen": c_cur * schedule.seq_len,
                        "prose_val_loss": p_vl,
                        "prose_val_ppl": p_ppl,
                        "code_val_loss": c_vl,
                        "code_val_ppl": c_ppl,
                    },
                )
            win_loss = 0.0
            win_n = 0

    assert p_cur == schedule.total_prose_seqs
    assert c_cur == schedule.total_code_seqs

    elapsed_total = time.perf_counter() - t_start
    meta = {
        "run_id": run_id,
        "arm_name": schedule.arm_name,
        "init_seed": init_seed,
        "prose_order_seed": prose_seed,
        "code_order_seed": code_seed,
        "schedule": ssum,
        "step500_match_vs_part1c_mixed": step500_match,
        "final_prose_val_loss": history[-1]["prose_val_loss"],
        "final_prose_val_ppl": history[-1]["prose_val_ppl"],
        "final_code_val_loss": history[-1]["code_val_loss"],
        "final_code_val_ppl": history[-1]["code_val_ppl"],
        "elapsed_sec": round(elapsed_total, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
        "final_checkpoint": str(final_ckpt),
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del train_model, raw_model, opt
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    torch.cuda.empty_cache()
    return meta


def train_permanence_extension(
    run_id: str,
    *,
    arm_dir: Path,
    start_ckpt: Path,
    extra_steps: int,
    steady_lr: float,
    prose_tokens: np.ndarray,
    code_tokens: np.ndarray,
    prose_val_x: torch.Tensor,
    prose_val_y: torch.Tensor,
    code_val_x: torch.Tensor,
    code_val_y: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Continue seed=301 code_first_0_500 from step 10,000 -> 15,000 on balanced 80/20 at steady LR."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    start_step = 10000
    end_step = start_step + extra_steps
    final_ckpt = arm_dir / f"step_{end_step:06d}.pt"
    meta_path = arm_dir / "arm_meta.json"
    if final_ckpt.exists() and meta_path.exists():
        print(f"[Resume] Reusing completed extension {run_id} -> {final_ckpt}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    ck = torch.load(start_ckpt, map_location="cpu", weights_only=False)
    cfg = TinyGPTConfig(**ck["config"])

    # Balanced 80/20 schedule over extra_steps
    ext_sched = build_windowed_two_domain_schedule(
        "balanced_80_20_extension",
        window_start=0,
        window_end=0,
        total_steps=extra_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        code_frac=0.20,
    )
    # Continue seamlessly after step-10k cursors (512,000 Prose -> all unseen; 128,000 Code -> 35,424 unseen then wrap)
    prose_seed, code_seed = stream_order_seeds_for_init_seed(301)
    prose_stream = FastShuffledTokenStream(prose_tokens, args.seq_len, order_seed=prose_seed)
    code_stream = FastShuffledTokenStream(code_tokens, args.seq_len, order_seed=code_seed)
    p_cur = 512_000
    c_cur = 128_000

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    raw_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
    raw_model.load_state_dict(ck["state_dict"])
    # Step-10k checkpoint had optimizer=None; initialize fresh AdamW at small steady post-cooldown LR (1e-4)
    opt = build_adamw_optimizer(raw_model, lr=steady_lr, wd=args.adamw_wd, fused=True)
    raw_model.train()
    train_model: Any = raw_model if args.no_compile else torch.compile(raw_model)

    tokens_per_step = args.batch_size * args.seq_len
    log_steps = {start_step + 100, start_step + 1000, start_step + 2500, end_step}

    print(
        f"\n=== [Part 1C-bis Exp 3 | {run_id}] Extending {start_ckpt.name} "
        f"{start_step} -> {end_step} (+{extra_steps} steps, 80/20 balanced, steady LR={steady_lr}) ===",
        flush=True,
    )

    p0_vl, p0_ppl = evaluate_val_loss(raw_model, prose_val_x, prose_val_y, device)
    c0_vl, c0_ppl = evaluate_val_loss(raw_model, code_val_x, code_val_y, device)
    history: list[dict[str, Any]] = [
        {
            "step": start_step,
            "prose_tokens_seen": p_cur * args.seq_len,
            "code_tokens_seen": c_cur * args.seq_len,
            "train_loss": None,
            "prose_val_loss": round(p0_vl, 5),
            "prose_val_ppl": round(p0_ppl, 3),
            "code_val_loss": round(c0_vl, 5),
            "code_val_ppl": round(c0_ppl, 3),
            "lr": steady_lr,
            "elapsed_sec": 0.0,
        }
    ]
    print(
        f"  [{run_id:28s}] step {start_step:5d}/{end_step} (start) | "
        f"prose_val={p0_vl:.4f} (ppl={p0_ppl:6.1f}) | code_val={c0_vl:.4f} (ppl={c0_ppl:5.1f})",
        flush=True,
    )

    win_loss = 0.0
    win_n = 0
    t_start = time.perf_counter()

    for rel_step in range(1, extra_steps + 1):
        step = start_step + rel_step
        n_p = int(ext_sched.prose_per_step[rel_step - 1])
        n_c = int(ext_sched.code_per_step[rel_step - 1])
        parts: list[np.ndarray] = []
        if n_p > 0:
            parts.append(prose_stream.fetch_sequences(p_cur, n_p))
            p_cur += n_p
        if n_c > 0:
            parts.append(code_stream.fetch_sequences(c_cur, n_c))
            c_cur += n_c
        chunk = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        xb = torch.from_numpy(chunk[:, :-1].copy()).to(device=device, non_blocking=True)
        yb = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = train_model(xb, targets=yb)
            assert loss is not None
        loss.backward()
        step_loss = float(loss.item())
        if not math.isfinite(step_loss):
            raise RuntimeError(f"Extension {run_id} diverged at step {step}")
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        opt.step()

        win_loss += step_loss
        win_n += 1

        if step in log_steps:
            p_vl, p_ppl = evaluate_val_loss(raw_model, prose_val_x, prose_val_y, device)
            c_vl, c_ppl = evaluate_val_loss(raw_model, code_val_x, code_val_y, device)
            elapsed = time.perf_counter() - t_start
            avg_train = win_loss / max(1, win_n)
            peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
            tok_s = (rel_step * tokens_per_step) / max(elapsed, 1e-6)
            history.append(
                {
                    "step": step,
                    "prose_tokens_seen": p_cur * args.seq_len,
                    "code_tokens_seen": c_cur * args.seq_len,
                    "train_loss": round(avg_train, 5),
                    "prose_val_loss": round(p_vl, 5),
                    "prose_val_ppl": round(p_ppl, 3),
                    "code_val_loss": round(c_vl, 5),
                    "code_val_ppl": round(c_ppl, 3),
                    "lr": steady_lr,
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [{run_id:28s}] step {step:5d}/{end_step} | "
                f"prose_val={p_vl:.4f} (ppl={p_ppl:6.1f}) | code_val={c_vl:.4f} (ppl={c_ppl:5.1f}) | "
                f"{tok_s/1e3:.1f}k tok/s | VRAM={peak_gb:.2f}GB | {elapsed:.1f}s",
                flush=True,
            )
            win_loss = 0.0
            win_n = 0

    save_full_checkpoint(
        final_ckpt,
        model=raw_model,
        optimizer=None,
        step=end_step,
        total_steps=end_step,
        tokens_seen=end_step * tokens_per_step,
        extra={
            "run_id": run_id,
            "start_checkpoint": str(start_ckpt),
            "extra_steps": extra_steps,
            "steady_lr": steady_lr,
            "prose_tokens_seen": p_cur * args.seq_len,
            "code_tokens_seen": c_cur * args.seq_len,
            "prose_val_loss": history[-1]["prose_val_loss"],
            "prose_val_ppl": history[-1]["prose_val_ppl"],
            "code_val_loss": history[-1]["code_val_loss"],
            "code_val_ppl": history[-1]["code_val_ppl"],
        },
    )

    elapsed_total = time.perf_counter() - t_start
    meta = {
        "run_id": run_id,
        "start_checkpoint": str(start_ckpt),
        "start_step": start_step,
        "end_step": end_step,
        "extra_steps": extra_steps,
        "steady_lr": steady_lr,
        "extension_prose_seqs": ext_sched.total_prose_seqs,
        "extension_code_seqs": ext_sched.total_code_seqs,
        "extension_prose_unseen_all": bool(p_cur <= prose_stream.n_seqs),
        "extension_code_unseen_seqs": max(0, min(ext_sched.total_code_seqs, code_stream.n_seqs - 128_000)),
        "final_prose_val_loss": history[-1]["prose_val_loss"],
        "final_prose_val_ppl": history[-1]["prose_val_ppl"],
        "final_code_val_loss": history[-1]["code_val_loss"],
        "final_code_val_ppl": history[-1]["code_val_ppl"],
        "elapsed_sec": round(elapsed_total, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
        "final_checkpoint": str(final_ckpt),
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del train_model, raw_model, opt
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    torch.cuda.empty_cache()
    return meta


# ---------------------------------------------------------------------------
# Experiment 4: Causal Cross-Arm Grafting Battery
# ---------------------------------------------------------------------------


def _pack_eval_score(sc: MaskScore, intact_sc: MaskScore, cal: CalibrationStats) -> dict[str, Any]:
    ret = float(cal.normalize(sc.score))
    return {
        "retention_b": round(ret, 5),
        "raw_score_b": round(float(sc.score), 5),
        "delta_raw_b": round(float(intact_sc.score - sc.score), 5),
        "ce_loss_b": round(float(sc.metrics["ce_loss"]), 5),
        "delta_nats_b": round(float(sc.metrics["ce_loss"] - intact_sc.metrics["ce_loss"]), 5),
        "ppl_b": round(float(sc.metrics["ppl"]), 4),
        "accuracy_b": round(float(sc.metrics["accuracy"]), 5),
        "top1_agreement_b": round(float(sc.metrics["top1_agreement"]), 5),
        "logit_margin_b": round(float(sc.metrics["logit_margin"]), 5),
    }


def evaluate_causal_grafting_pair(
    host_model: TinyGPT,
    donor_model: TinyGPT,
    *,
    host_name: str,
    donor_name: str,
    host_maps: dict[str, Any],
    donor_maps: dict[str, Any],
    host_noise_sds: dict[str, float],
    prose_cal_batches: list[torch.Tensor],
    code_cal_batches: list[torch.Tensor],
    prose_batch_b: ProseBatch,
    induction_batch_b,
    code_batch_b: ProseBatch,
) -> dict[str, Any]:
    """Run Exp 4 causal cross-arm grafting battery (same-seat, role-matched cross-seat, L0+wte, simEss)."""
    # Embedding drift between host and donor
    wte_drift = compute_embedding_drift_stats(
        host_model,
        donor_model,
        induction_ids=induction_batch_b.input_ids,
        prose_ids=prose_batch_b.input_ids,
    )

    # Identify host & donor primary Prose heads (rank-1 by solo drop) and essential lists
    host_prose_top = host_maps["prose"]["solo_single_bar"]["top20_by_raw_drop"]
    donor_prose_top = donor_maps["prose"]["solo_single_bar"]["top20_by_raw_drop"]
    host_p_rank1 = (int(host_prose_top[0]["layer"]), int(host_prose_top[0]["head"]))
    donor_p_rank1 = (int(donor_prose_top[0]["layer"]), int(donor_prose_top[0]["head"]))
    donor_p_rank2 = (int(donor_prose_top[1]["layer"]), int(donor_prose_top[1]["head"]))

    # Pick a clean non-essential L0 control head from donor (lowest drop in L0)
    donor_l0_heads = [
        r for r in donor_maps["prose"]["solo_single_bar"]["all_heads"] if int(r["layer"]) == 0
    ]
    donor_l0_heads.sort(key=lambda r: float(r["raw_drop_b"]))
    donor_l0_noness = (0, int(donor_l0_heads[0]["head"]))

    results: dict[str, Any] = {
        "host_name": host_name,
        "donor_name": donor_name,
        "host_prose_essential": host_maps["prose"]["solo_single_bar"]["essential_labels"],
        "donor_prose_essential": donor_maps["prose"]["solo_single_bar"]["essential_labels"],
        "host_prose_rank1": f"L{host_p_rank1[0]}H{host_p_rank1[1]}",
        "donor_prose_rank1": f"L{donor_p_rank1[0]}H{donor_p_rank1[1]}",
        "donor_prose_rank2": f"L{donor_p_rank2[0]}H{donor_p_rank2[1]}",
        "donor_l0_nonessential_ctrl": f"L{donor_l0_noness[0]}H{donor_l0_noness[1]}",
        "wte_drift": {
            "all_vocab_mean_cos": wte_drift["all_vocab"]["mean_cosine"],
            "prose_batch_b_mean_cos": wte_drift["prose_batch_b_tokens"]["mean_cosine"],
            "induction_batch_b_mean_cos": wte_drift["induction_batch_b_tokens"]["mean_cosine"],
        },
        "tasks": {},
    }

    def _run_task_grafting(
        tname: str,
        ev: MaskEvaluator,
        noise_sd: float,
    ) -> dict[str, Any]:
        all_on = ev.all_on_mask()
        intact_sc = ev.evaluate(all_on)
        floor_sc = ev.evaluate(ev.all_off_mask())
        cal = CalibrationStats(intact_score=intact_sc.score, floor_score=floor_sc.score, noise_sd=noise_sd)
        topo = ev.topology

        # Standard swap suite (1h, simEss, simAll64, L0, L0+wte_input_only, L0+wte_tied, L6)
        suite = evaluate_swap_suite_pair(
            host_model,
            donor_model,
            task_name=tname,
            evaluator_parent=ev,
            cal_parent=cal,
            essential_units_parent=host_maps[tname]["solo_single_bar"]["essential_units"],
            include_full_l0_battery=False,
        )

        # Also add isolated wte_input_only control for clean attribution
        bk_wte = swap_components_(host_model, donor_model, ["wte_input_only"])
        try:
            sc_wte = ev.evaluate(all_on)
        finally:
            restore_components_(host_model, bk_wte)
        suite["component_swaps"]["wte_input_only"] = _pack_eval_score(sc_wte, intact_sc, cal)

        # Targeted single-seat & role-matched cross-seat grafts around host's primary Prose head (e.g. L0H1)
        host_p_u = topo.to_flat_index(host_p_rank1[0], host_p_rank1[1])
        m_abl_host_p1 = all_on.copy()
        m_abl_host_p1[host_p_u] = 0
        sc_abl_host_p1 = ev.evaluate(m_abl_host_p1)

        grafts: dict[str, Any] = {
            "baseline_mean_ablate_host_prose_rank1": {
                "ablation_seat": f"L{host_p_rank1[0]}H{host_p_rank1[1]}",
                **_pack_eval_score(sc_abl_host_p1, intact_sc, cal),
            }
        }

        def _eval_cross_seat(
            label: str,
            mapping: list[tuple[tuple[int, int], tuple[int, int]]],
            *,
            extra_components: list[str] | None = None,
            ablate_units: list[int] | None = None,
        ) -> None:
            comp_bk = (
                swap_components_(host_model, donor_model, extra_components)
                if extra_components
                else None
            )
            head_bk = swap_cross_seat_heads_(host_model, donor_model, mapping)
            try:
                mask = all_on.copy()
                if ablate_units:
                    for u in ablate_units:
                        mask[u] = 0
                sc = ev.evaluate(mask)
            finally:
                restore_head_subset_(host_model, head_bk)
                if comp_bk is not None:
                    restore_components_(host_model, comp_bk)
            grafts[label] = {
                "mapping": [f"src L{sl}H{sh} -> dst L{dl}H{dh}" for (dl, dh), (sl, sh) in mapping],
                "extra_components": list(extra_components or []),
                "ablated_seats": [topo.label(u) for u in (ablate_units or [])],
                **_pack_eval_score(sc, intact_sc, cal),
            }

        # 1. Same-seat swap at host's primary Prose slot (e.g. donor L0H1 -> host L0H1)
        _eval_cross_seat("same_seat_host_prose_rank1", [(host_p_rank1, host_p_rank1)])
        _eval_cross_seat(
            "same_seat_host_prose_rank1_plus_wte_input",
            [(host_p_rank1, host_p_rank1)],
            extra_components=["wte_input_only"],
        )

        # 2. Role-matched cross-seat swap: donor's primary Prose head -> host's primary Prose slot
        #    (e.g., code_first L0H0 -> mixed_control L0H1)
        _eval_cross_seat("role_matched_donor_rank1_into_host_rank1", [(host_p_rank1, donor_p_rank1)])
        _eval_cross_seat(
            "role_matched_donor_rank1_into_host_rank1_plus_wte_input",
            [(host_p_rank1, donor_p_rank1)],
            extra_components=["wte_input_only"],
        )

        # 3. Donor's #2 Prose head -> host's primary Prose slot (e.g., code_first L0H5 -> mixed L0H1)
        _eval_cross_seat("role_matched_donor_rank2_into_host_rank1", [(host_p_rank1, donor_p_rank2)])

        # 4. Non-essential L0 control head -> host's primary Prose slot
        _eval_cross_seat(
            "control_donor_l0_nonessential_into_host_rank1",
            [(host_p_rank1, donor_l0_noness)],
        )

        # 5. Explicitly test L0H0 -> L0H1 even when donor rank1 is L0H1 (clean 2x2 comparison across pairs!)
        if donor_p_rank1 != (0, 0) and host_p_rank1 == (0, 1):
            _eval_cross_seat("explicit_L0H0_into_L0H1", [((0, 1), (0, 0))])

        # 6. Dual-anchor transplant when donor has 2 Prose essential heads (e.g. L0H0 + L0H5):
        #    put donor_rank1 -> host_rank1 AND donor_rank2 -> donor_rank2 (same slot) if distinct
        if donor_p_rank1 != host_p_rank1 and donor_p_rank2 != host_p_rank1:
            _eval_cross_seat(
                "role_matched_dual_anchor_into_host",
                [(host_p_rank1, donor_p_rank1), (donor_p_rank2, donor_p_rank2)],
            )
            _eval_cross_seat(
                "role_matched_dual_anchor_into_host_plus_wte_input",
                [(host_p_rank1, donor_p_rank1), (donor_p_rank2, donor_p_rank2)],
                extra_components=["wte_input_only"],
            )

        # 7. For Induction: also test rank-matched cross-seat swap of top-K Induction essential heads
        #    (pairs donor's rank-i essential head into host's rank-i essential slot!)
        if tname == "induction":
            h_ess = host_maps["induction"]["solo_single_bar"]["essential_units"]
            d_top = [int(r["unit"]) for r in donor_maps["induction"]["solo_single_bar"]["top20_by_raw_drop"]]
            if h_ess and len(d_top) >= len(h_ess):
                ind_map = [
                    (topo.to_layer_unit(int(hu)), topo.to_layer_unit(int(du)))
                    for hu, du in zip(h_ess, d_top[: len(h_ess)], strict=True)
                ]
                _eval_cross_seat("role_matched_induction_rank_ordered_essential", ind_map)

        return {
            "swap_suite": suite,
            "targeted_grafts": grafts,
        }

    # Prose & Induction (WikiText-2 calibration means)
    mk_p = TinyGPTHeadMasker(host_model, ablation_mode="zero")
    mk_p.calibrate_means(prose_cal_batches)
    mk_p.set_ablation_mode("mean")
    try:
        for tname, ev in [
            ("prose", TinyGPTProseEvaluator(mk_p, prose_batch_b, mask_chunk_size=8)),
            ("induction", TinyGPTInductionEvaluator(mk_p, induction_batch_b, mask_chunk_size=16)),
        ]:
            results["tasks"][tname] = _run_task_grafting(tname, ev, host_noise_sds[tname])
            del ev
    finally:
        mk_p.remove_hooks()
        del mk_p
        torch.cuda.empty_cache()

    # Code (disjoint Code calibration means)
    mk_c = TinyGPTHeadMasker(host_model, ablation_mode="zero")
    mk_c.calibrate_means(code_cal_batches)
    mk_c.set_ablation_mode("mean")
    try:
        ev_c = TinyGPTProseEvaluator(mk_c, code_batch_b, mask_chunk_size=8)
        ev_c.task_name = "code"
        results["tasks"]["code"] = _run_task_grafting("code", ev_c, host_noise_sds["code"])
        del ev_c
    finally:
        mk_c.remove_hooks()
        del mk_c
        torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# CLI & Full Orchestrator
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 1 Part 1C-bis: Critical Period Verification.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin/part1c_bis"),
    )
    p.add_argument(
        "--part1c-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin/part1c"),
    )
    p.add_argument(
        "--fineweb-data-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2-45m/data"),
    )
    p.add_argument(
        "--code-cache-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-hf/datasets/track1_code_tokens"),
    )
    p.add_argument("--total-steps", type=int, default=10000)
    p.add_argument("--extra-steps", type=int, default=5000)
    p.add_argument("--ext-lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--adamw-lr", type=float, default=1e-3)
    p.add_argument("--adamw-wd", type=float, default=0.1)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument(
        "--only-exps",
        type=str,
        default="1,2,3,4",
        help="Comma-separated experiment IDs to execute (subset of 1,2,3,4).",
    )
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    active_exps = {int(x.strip()) for x in args.only_exps.split(",") if x.strip()}

    hf_root = enforce_hf_home()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_4090_device(allow_cpu=False)
    print(
        f"[Part 1C-bis] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)}) "
        f"| Exps={sorted(active_exps)}",
        flush=True,
    )

    # Verify cached datasets (never re-downloads when already cached)
    code_meta = prepare_python_code_tokens(
        args.code_cache_dir, train_tokens=42_000_000, val_tokens=2_000_000, seq_len=args.seq_len
    )
    prose_tokens = np.memmap(args.fineweb_data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    prose_val_probe = torch.load(args.fineweb_data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    code_tokens = np.memmap(args.code_cache_dir / "code_train_tokens.bin", dtype=np.uint16, mode="r")
    code_val_tokens = np.memmap(args.code_cache_dir / "code_val_tokens.bin", dtype=np.uint16, mode="r")
    code_val_probe = torch.load(args.code_cache_dir / "code_val_probe.pt", map_location="cpu", weights_only=True)

    cfg = tinygpt_part1c_config(seq_len=args.seq_len)

    # Existing seed=301 Part 1C checkpoints & metadata
    p1c_mixed_dir = args.part1c_dir / "mixed_control"
    p1c_cf_dir = args.part1c_dir / "code_first"
    p1c_ce_dir = args.part1c_dir / "code_excluded_first"
    for req_p in (
        p1c_mixed_dir / "step_010000.pt",
        p1c_mixed_dir / "step_000500.pt",
        p1c_cf_dir / "step_010000.pt",
    ):
        if not req_p.exists():
            raise FileNotFoundError(f"Required Part 1C checkpoint missing: {req_p}")

    # Registry of all models (reused + newly trained)
    run_metas: dict[str, dict[str, Any]] = {
        "seed301_mixed_control": json.loads((p1c_mixed_dir / "arm_meta.json").read_text(encoding="utf-8")),
        "seed301_code_first_0_500": json.loads((p1c_cf_dir / "arm_meta.json").read_text(encoding="utf-8")),
        "seed301_code_excluded_0_500": json.loads((p1c_ce_dir / "arm_meta.json").read_text(encoding="utf-8")),
    }

    # Define the 8 new 10k-step training runs
    exp1_specs = [
        ("seed302_mixed_control", 302, "mixed_control", 0, 0),
        ("seed302_code_first_0_500", 302, "code_first_0_500", 0, 500),
        ("seed303_mixed_control", 303, "mixed_control", 0, 0),
        ("seed303_code_first_0_500", 303, "code_first_0_500", 0, 500),
    ]
    exp2_specs = [
        ("seed301_code_first_0_100", 301, "code_first_0_100", 0, 100),
        ("seed301_code_first_0_250", 301, "code_first_0_250", 0, 250),
        ("seed301_code_window_500_1000", 301, "code_window_500_1000", 500, 1000),
        ("seed301_code_window_1000_1500", 301, "code_window_1000_1500", 1000, 1500),
    ]

    # ---------------- TRAINING PHASE ----------------
    if not args.eval_only:
        if 1 in active_exps:
            print("\n================ [Exp 1: Multi-Seed Replicates (seed=302, 303)] ================", flush=True)
            for run_id, init_seed, arm_name, ws, we in exp1_specs:
                sched = build_windowed_two_domain_schedule(
                    arm_name,
                    window_start=ws,
                    window_end=we,
                    total_steps=args.total_steps,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    code_frac=0.20,
                )
                run_metas[run_id] = train_windowed_arm(
                    run_id,
                    arm_dir=args.out_dir / run_id,
                    cfg=cfg,
                    init_seed=init_seed,
                    schedule=sched,
                    prose_tokens=prose_tokens,
                    code_tokens=code_tokens,
                    prose_val_x=prose_val_probe["input_ids"],
                    prose_val_y=prose_val_probe["targets"],
                    code_val_x=code_val_probe["input_ids"],
                    code_val_y=code_val_probe["targets"],
                    device=device,
                    args=args,
                )

        if 2 in active_exps:
            print("\n================ [Exp 2: Window Shrink & Closing-Edge Shift (seed=301)] ================", flush=True)
            ref_500 = p1c_mixed_dir / "step_000500.pt"
            for run_id, init_seed, arm_name, ws, we in exp2_specs:
                sched = build_windowed_two_domain_schedule(
                    arm_name,
                    window_start=ws,
                    window_end=we,
                    total_steps=args.total_steps,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    code_frac=0.20,
                )
                run_metas[run_id] = train_windowed_arm(
                    run_id,
                    arm_dir=args.out_dir / run_id,
                    cfg=cfg,
                    init_seed=init_seed,
                    schedule=sched,
                    prose_tokens=prose_tokens,
                    code_tokens=code_tokens,
                    prose_val_x=prose_val_probe["input_ids"],
                    prose_val_y=prose_val_probe["targets"],
                    code_val_x=code_val_probe["input_ids"],
                    code_val_y=code_val_probe["targets"],
                    device=device,
                    args=args,
                    ref_step500_ckpt=ref_500 if ws >= 500 else None,
                )

        if 3 in active_exps:
            print("\n================ [Exp 3: Permanence Check (+5k steps on seed=301 code_first)] ================", flush=True)
            run_metas["seed301_code_first_0_500_ext15k"] = train_permanence_extension(
                "seed301_code_first_0_500_ext15k",
                arm_dir=args.out_dir / "seed301_code_first_0_500_ext15k",
                start_ckpt=p1c_cf_dir / "step_010000.pt",
                extra_steps=args.extra_steps,
                steady_lr=args.ext_lr,
                prose_tokens=prose_tokens,
                code_tokens=code_tokens,
                prose_val_x=prose_val_probe["input_ids"],
                prose_val_y=prose_val_probe["targets"],
                code_val_x=code_val_probe["input_ids"],
                code_val_y=code_val_probe["targets"],
                device=device,
                args=args,
            )
    else:
        for run_id, *_ in exp1_specs + exp2_specs:
            mp = args.out_dir / run_id / "arm_meta.json"
            if mp.exists():
                run_metas[run_id] = json.loads(mp.read_text(encoding="utf-8"))
        mp_ext = args.out_dir / "seed301_code_first_0_500_ext15k" / "arm_meta.json"
        if mp_ext.exists():
            run_metas["seed301_code_first_0_500_ext15k"] = json.loads(mp_ext.read_text(encoding="utf-8"))

    # ---------------- EVALUATION PHASE (Identical Batch B splits as Part 1C!) ----------------
    print("\n================ [Part 1C-bis | Evaluation & Mapping (Stage A Microscope)] ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))
    eval_rng = np.random.default_rng(20261209)
    split_rng, _ = eval_rng.spawn(2)
    pr_rng, ind_rng = split_rng.spawn(2)
    prose_corpus = build_wikitext2_splits(
        tokenizer, pr_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    prose_cal_ids = prose_corpus.calibration_batch.input_ids
    prose_cal_batches = [prose_cal_ids[i : i + 32] for i in range(0, prose_cal_ids.shape[0], 32)]
    induction_splits = build_induction_splits(
        vocab_size=50257,
        bos_token_id=int(tokenizer.eos_token_id),
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )
    code_rng = np.random.default_rng(20261211)
    code_cal_batches, code_batch_b, code_noise_batches = build_code_eval_splits(
        code_val_tokens, code_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )

    def _load_run_model(run_id: str) -> TinyGPT:
        ckpt_path = Path(run_metas[run_id]["final_checkpoint"])
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = TinyGPT(TinyGPTConfig(**ck["config"])).to(device=device, dtype=torch.float32)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m

    # Reuse Part 1C summary maps for seed=301 existing arms if present (identical eval splits!),
    # and cache maps for every new arm under out_dir/<run_id>/eval_map.json
    p1c_summary_path = args.part1c_dir.parent / "part1c_critical_period_summary.json"
    p1c_summary = (
        json.loads(p1c_summary_path.read_text(encoding="utf-8"))
        if p1c_summary_path.exists()
        else None
    )

    run_maps: dict[str, dict[str, Any]] = {}
    run_noise_sds: dict[str, dict[str, float]] = {}

    if p1c_summary is not None:
        for run_id, p1c_key in [
            ("seed301_mixed_control", "mixed_control"),
            ("seed301_code_first_0_500", "code_first"),
            ("seed301_code_excluded_0_500", "code_excluded_first"),
        ]:
            run_maps[run_id] = p1c_summary["arms"][p1c_key]["maps"]
            run_noise_sds[run_id] = p1c_summary["arms"][p1c_key]["noise_sd"]
            print(f"[Reuse Map] {run_id} <- {p1c_summary_path.name}", flush=True)

    # Map every model present in run_metas that isn't already mapped
    for run_id in list(run_metas.keys()):
        if run_id in run_maps:
            continue
        cache_p = args.out_dir / run_id / "eval_map.json"
        if cache_p.exists():
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            run_maps[run_id] = cached["maps"]
            run_noise_sds[run_id] = cached["noise_sds"]
            print(f"[Reuse Map] {run_id} <- {cache_p}", flush=True)
            continue

        m = _load_run_model(run_id)
        maps, nsds = _map_arm_all_3_tasks(
            m,
            prose_cal_batches=prose_cal_batches,
            code_cal_batches=code_cal_batches,
            induction_splits=induction_splits,
            prose_corpus=prose_corpus,
            code_batch_b=code_batch_b,
            code_noise_batches=code_noise_batches,
        )
        run_maps[run_id] = maps
        run_noise_sds[run_id] = nsds
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps({"maps": maps, "noise_sds": nsds}, indent=2), encoding="utf-8")
        for tname in ("prose", "code", "induction"):
            s = maps[tname]["solo_single_bar"]
            im = s["intact_metrics_b"]
            print(
                f"  [{run_id:30s} | {tname:9s}] loss={im['ce_loss']:.4f} PPL={im['ppl']:6.2f} "
                f"acc={100*im['accuracy']:5.1f}% | ess={s['essential_labels']} "
                f"(mean_L={s['essential_mean_layer']}, top5_L={s['top5_mean_layer']})",
                flush=True,
            )
        del m
        torch.cuda.empty_cache()

    # ---------------- EXPERIMENT 1 ANALYSIS: Multi-Seed Replicates ----------------
    exp1_summary: dict[str, Any] = {}
    if 1 in active_exps:
        print("\n--- [Exp 1 Analysis: Multi-Seed Replicates (n=3: 301, 302, 303)] ---", flush=True)
        per_seed: dict[str, Any] = {}
        prose_flip_count = 0
        ind_acc_deltas: list[float] = []
        ind_ppl_ratios: list[float] = []
        for s_idx, seed in enumerate((301, 302, 303)):
            k_mix = f"seed{seed}_mixed_control"
            k_cf = f"seed{seed}_code_first_0_500"
            if k_mix not in run_maps or k_cf not in run_maps:
                continue
            ov_by_task: dict[str, Any] = {}
            for t_idx, tname in enumerate(("prose", "code", "induction")):
                ov_by_task[tname] = compute_slot_overlap_with_nulls(
                    run_maps[k_mix][tname]["solo_single_bar"],
                    run_maps[k_cf][tname]["solo_single_bar"],
                    n_perms=10000,
                    seed=92000 + s_idx * 10 + t_idx,
                )
            mix_ind = run_maps[k_mix]["induction"]["solo_single_bar"]["intact_metrics_b"]
            cf_ind = run_maps[k_cf]["induction"]["solo_single_bar"]["intact_metrics_b"]
            mix_pro = run_maps[k_mix]["prose"]["solo_single_bar"]["intact_metrics_b"]
            cf_pro = run_maps[k_cf]["prose"]["solo_single_bar"]["intact_metrics_b"]
            mix_cod = run_maps[k_mix]["code"]["solo_single_bar"]["intact_metrics_b"]
            cf_cod = run_maps[k_cf]["code"]["solo_single_bar"]["intact_metrics_b"]

            ind_acc_delta_pp = round(100.0 * (cf_ind["accuracy"] - mix_ind["accuracy"]), 2)
            ind_ppl_ratio = round(cf_ind["ppl"] / max(mix_ind["ppl"], 1e-8), 3)
            ind_acc_deltas.append(ind_acc_delta_pp)
            ind_ppl_ratios.append(ind_ppl_ratio)
            flipped = bool(ov_by_task["prose"]["essential_jaccard"] == 0.0)
            if flipped:
                prose_flip_count += 1

            per_seed[str(seed)] = {
                "mixed_prose_val_ppl": run_metas[k_mix]["final_prose_val_ppl"],
                "code_first_prose_val_ppl": run_metas[k_cf]["final_prose_val_ppl"],
                "mixed_code_val_ppl": run_metas[k_mix]["final_code_val_ppl"],
                "code_first_code_val_ppl": run_metas[k_cf]["final_code_val_ppl"],
                "mixed_batch_b": {"prose": mix_pro, "code": mix_cod, "induction": mix_ind},
                "code_first_batch_b": {"prose": cf_pro, "code": cf_cod, "induction": cf_ind},
                "induction_acc_delta_pp": ind_acc_delta_pp,
                "induction_ppl_ratio": ind_ppl_ratio,
                "mixed_essential": {
                    t: run_maps[k_mix][t]["solo_single_bar"]["essential_labels"]
                    for t in ("prose", "code", "induction")
                },
                "code_first_essential": {
                    t: run_maps[k_cf][t]["solo_single_bar"]["essential_labels"]
                    for t in ("prose", "code", "induction")
                },
                "prose_slot_flipped_j0": flipped,
                "overlap": ov_by_task,
            }
            print(
                f"  [seed={seed}] Prose ess: {per_seed[str(seed)]['mixed_essential']['prose']} -> "
                f"{per_seed[str(seed)]['code_first_essential']['prose']} "
                f"(J={ov_by_task['prose']['essential_jaccard']:.2f}, Sp={ov_by_task['prose']['solo_drop_spearman_r']:+.3f}) | "
                f"IND acc: {100*mix_ind['accuracy']:.1f}% -> {100*cf_ind['accuracy']:.1f}% ({ind_acc_delta_pp:+.2f} pp, "
                f"PPL {mix_ind['ppl']:.2f} -> {cf_ind['ppl']:.2f})",
                flush=True,
            )

        exp1_summary = {
            "n_seeds": len(per_seed),
            "prose_flip_j0_count": prose_flip_count,
            "prose_flip_j0_rate": f"{prose_flip_count}/{len(per_seed)}",
            "mean_induction_acc_delta_pp": round(float(np.mean(ind_acc_deltas)), 2) if ind_acc_deltas else None,
            "sd_induction_acc_delta_pp": round(float(np.std(ind_acc_deltas, ddof=1)), 2) if len(ind_acc_deltas) > 1 else None,
            "mean_induction_ppl_ratio": round(float(np.mean(ind_ppl_ratios)), 3) if ind_ppl_ratios else None,
            "per_seed": per_seed,
        }
        (args.out_dir / "exp1_multiseed.json").write_text(json.dumps(exp1_summary, indent=2), encoding="utf-8")

    # ---------------- EXPERIMENT 2 ANALYSIS: Window Shrink & Closing-Edge Shift ----------------
    exp2_summary: dict[str, Any] = {}
    if 2 in active_exps:
        print("\n--- [Exp 2 Analysis: Window Shrink & Closing-Edge Shift (seed=301)] ---", flush=True)
        window_arms = [
            ("seed301_code_first_0_100", 0, 100, "shrink"),
            ("seed301_code_first_0_250", 0, 250, "shrink"),
            ("seed301_code_first_0_500", 0, 500, "reference_0_500"),
            ("seed301_code_window_500_1000", 500, 1000, "shift"),
            ("seed301_code_window_1000_1500", 1000, 1500, "shift"),
        ]
        ref_key = "seed301_mixed_control"
        arms_report: dict[str, Any] = {
            ref_key: {
                "window": None,
                "kind": "control",
                "final_prose_val_ppl": run_metas[ref_key]["final_prose_val_ppl"],
                "final_code_val_ppl": run_metas[ref_key]["final_code_val_ppl"],
                "batch_b": {
                    t: run_maps[ref_key][t]["solo_single_bar"]["intact_metrics_b"]
                    for t in ("prose", "code", "induction")
                },
                "essential": {
                    t: run_maps[ref_key][t]["solo_single_bar"]["essential_labels"]
                    for t in ("prose", "code", "induction")
                },
                "top5_mean_layer": {
                    t: run_maps[ref_key][t]["solo_single_bar"]["top5_mean_layer"]
                    for t in ("prose", "code", "induction")
                },
            }
        }
        for idx, (rk, ws, we, kind) in enumerate(window_arms):
            if rk not in run_maps:
                continue
            ov_vs_mixed: dict[str, Any] = {}
            ov_vs_cf500: dict[str, Any] = {}
            for t_idx, tname in enumerate(("prose", "code", "induction")):
                ov_vs_mixed[tname] = compute_slot_overlap_with_nulls(
                    run_maps[ref_key][tname]["solo_single_bar"],
                    run_maps[rk][tname]["solo_single_bar"],
                    n_perms=10000,
                    seed=93000 + idx * 20 + t_idx,
                )
                ov_vs_cf500[tname] = compute_slot_overlap_with_nulls(
                    run_maps["seed301_code_first_0_500"][tname]["solo_single_bar"],
                    run_maps[rk][tname]["solo_single_bar"],
                    n_perms=10000,
                    seed=93000 + idx * 20 + 10 + t_idx,
                )
            arms_report[rk] = {
                "window": [ws, we],
                "kind": kind,
                "step500_match_vs_part1c_mixed": run_metas[rk].get("step500_match_vs_part1c_mixed"),
                "final_prose_val_ppl": run_metas[rk]["final_prose_val_ppl"],
                "final_code_val_ppl": run_metas[rk]["final_code_val_ppl"],
                "batch_b": {
                    t: run_maps[rk][t]["solo_single_bar"]["intact_metrics_b"]
                    for t in ("prose", "code", "induction")
                },
                "essential": {
                    t: run_maps[rk][t]["solo_single_bar"]["essential_labels"]
                    for t in ("prose", "code", "induction")
                },
                "top5_mean_layer": {
                    t: run_maps[rk][t]["solo_single_bar"]["top5_mean_layer"]
                    for t in ("prose", "code", "induction")
                },
                "overlap_vs_mixed_control": ov_vs_mixed,
                "overlap_vs_code_first_0_500": ov_vs_cf500,
            }
            p_ov = ov_vs_mixed["prose"]
            i_ov = ov_vs_mixed["induction"]
            im_ind = arms_report[rk]["batch_b"]["induction"]
            print(
                f"  [{rk:30s}] PRO ess={arms_report[rk]['essential']['prose']} "
                f"(J_vs_mix={p_ov['essential_jaccard']:.2f}, Sp={p_ov['solo_drop_spearman_r']:+.3f}) | "
                f"IND J_vs_mix={i_ov['essential_jaccard']:.2f} (p_lay={i_ov['perm_null_layer_preserving_jaccard_p']:.4f}, "
                f"top5={i_ov['top5_overlap']}/5, Sp={i_ov['solo_drop_spearman_r']:+.3f}) | "
                f"IND acc={100*im_ind['accuracy']:.1f}% PPL={im_ind['ppl']:.2f}",
                flush=True,
            )

        exp2_summary = {"arms": arms_report}
        (args.out_dir / "exp2_window_shift_shrink.json").write_text(
            json.dumps(exp2_summary, indent=2), encoding="utf-8"
        )

    # ---------------- EXPERIMENT 3 ANALYSIS: Permanence Check (+5k steps) ----------------
    exp3_summary: dict[str, Any] = {}
    if 3 in active_exps and "seed301_code_first_0_500_ext15k" in run_maps:
        print("\n--- [Exp 3 Analysis: Permanence Check (10k -> 15k)] ---", flush=True)
        k_ext = "seed301_code_first_0_500_ext15k"
        k_cf10 = "seed301_code_first_0_500"
        k_mix10 = "seed301_mixed_control"
        ov_vs_cf10: dict[str, Any] = {}
        ov_vs_mix10: dict[str, Any] = {}
        for t_idx, tname in enumerate(("prose", "code", "induction")):
            ov_vs_cf10[tname] = compute_slot_overlap_with_nulls(
                run_maps[k_cf10][tname]["solo_single_bar"],
                run_maps[k_ext][tname]["solo_single_bar"],
                n_perms=10000,
                seed=94000 + t_idx,
            )
            ov_vs_mix10[tname] = compute_slot_overlap_with_nulls(
                run_maps[k_mix10][tname]["solo_single_bar"],
                run_maps[k_ext][tname]["solo_single_bar"],
                n_perms=10000,
                seed=94100 + t_idx,
            )
        exp3_summary = {
            "meta": run_metas[k_ext],
            "batch_b_15k": {
                t: run_maps[k_ext][t]["solo_single_bar"]["intact_metrics_b"]
                for t in ("prose", "code", "induction")
            },
            "essential_15k": {
                t: run_maps[k_ext][t]["solo_single_bar"]["essential_labels"]
                for t in ("prose", "code", "induction")
            },
            "essential_10k_code_first": {
                t: run_maps[k_cf10][t]["solo_single_bar"]["essential_labels"]
                for t in ("prose", "code", "induction")
            },
            "essential_10k_mixed": {
                t: run_maps[k_mix10][t]["solo_single_bar"]["essential_labels"]
                for t in ("prose", "code", "induction")
            },
            "top5_pairs_nats_15k": {
                t: run_maps[k_ext][t]["top5_pairs_nats"]
                for t in ("prose", "code", "induction")
            },
            "overlap_15k_vs_10k_code_first": ov_vs_cf10,
            "overlap_15k_vs_10k_mixed": ov_vs_mix10,
        }
        print(
            f"  [15k code_first] PRO ess={exp3_summary['essential_15k']['prose']} "
            f"(J_vs_10k_cf={ov_vs_cf10['prose']['essential_jaccard']:.2f}, Sp={ov_vs_cf10['prose']['solo_drop_spearman_r']:+.3f} | "
            f"J_vs_mix={ov_vs_mix10['prose']['essential_jaccard']:.2f}) | "
            f"IND ess={exp3_summary['essential_15k']['induction']} "
            f"(J_vs_10k_cf={ov_vs_cf10['induction']['essential_jaccard']:.2f}, Sp={ov_vs_cf10['induction']['solo_drop_spearman_r']:+.3f}) | "
            f"IND acc={100*exp3_summary['batch_b_15k']['induction']['accuracy']:.1f}% "
            f"PPL={exp3_summary['batch_b_15k']['induction']['ppl']:.2f}",
            flush=True,
        )
        (args.out_dir / "exp3_permanence.json").write_text(json.dumps(exp3_summary, indent=2), encoding="utf-8")

    # ---------------- EXPERIMENT 4: Causal Cross-Arm Grafting ----------------
    exp4_summary: dict[str, Any] = {}
    if 4 in active_exps:
        print("\n================ [Exp 4: Causal Cross-Arm Grafting (seed=301)] ================", flush=True)
        graft_pairs = [
            ("seed301_mixed_control", "seed301_code_first_0_500"),
            ("seed301_mixed_control", "seed301_code_window_500_1000"),
            ("seed301_mixed_control", "seed301_code_window_1000_1500"),
            ("seed301_code_first_0_500", "seed301_mixed_control"),
        ]
        for host_id, donor_id in graft_pairs:
            if host_id not in run_maps or donor_id not in run_maps:
                continue
            pair_key = f"{host_id}__from__{donor_id}"
            m_host = _load_run_model(host_id)
            m_donor = _load_run_model(donor_id)
            res = evaluate_causal_grafting_pair(
                m_host,
                m_donor,
                host_name=host_id,
                donor_name=donor_id,
                host_maps=run_maps[host_id],
                donor_maps=run_maps[donor_id],
                host_noise_sds=run_noise_sds[host_id],
                prose_cal_batches=prose_cal_batches,
                code_cal_batches=code_cal_batches,
                prose_batch_b=prose_corpus.eval_splits.batch_b,
                induction_batch_b=induction_splits.batch_b,
                code_batch_b=code_batch_b,
            )
            exp4_summary[pair_key] = res
            p_tg = res["tasks"]["prose"]["targeted_grafts"]
            p_cs = res["tasks"]["prose"]["swap_suite"]["component_swaps"]
            i_sw = res["tasks"]["induction"]["swap_suite"]
            print(
                f"  [Graft {pair_key}] wte_cos={res['wte_drift']['prose_batch_b_mean_cos']:.4f} | "
                f"PRO abl={100*p_tg['baseline_mean_ablate_host_prose_rank1']['retention_b']:.1f}% | "
                f"same_seat={100*p_tg['same_seat_host_prose_rank1']['retention_b']:.1f}% | "
                f"role_match={100*p_tg['role_matched_donor_rank1_into_host_rank1']['retention_b']:.1f}% "
                f"(+wte={100*p_tg['role_matched_donor_rank1_into_host_rank1_plus_wte_input']['retention_b']:.1f}%) | "
                f"L0+wte(in)={100*p_cs['l0_attn_plus_wte_input_only']['swap_retention_b']:.1f}% | "
                f"IND simEss={100*(i_sw['simultaneous_essential_swap']['swap_retention_b'] or 0):.1f}% "
                f"L0+wte(t)={100*i_sw['component_swaps']['l0_attn_plus_wte_tied']['swap_retention_b']:.1f}%",
                flush=True,
            )
            del m_host, m_donor
            torch.cuda.empty_cache()

        (args.out_dir / "exp4_causal_grafting.json").write_text(
            json.dumps(exp4_summary, indent=2), encoding="utf-8"
        )

    # Save master summary JSON
    master = {
        "experiment": "track1_part1c_bis_critical_period_verification",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "code_dataset_meta": code_meta,
        "run_metas": run_metas,
        "exp1_multiseed": exp1_summary,
        "exp2_window_shift_shrink": exp2_summary,
        "exp3_permanence": exp3_summary,
        "exp4_causal_grafting": exp4_summary,
    }
    master_path = args.out_dir / "part1c_bis_summary.json"
    master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n[Done] Part 1C-bis completed in {master['elapsed_seconds']}s -> {master_path}", flush=True)


if __name__ == "__main__":
    main()
