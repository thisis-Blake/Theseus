"""Warmup vs. Early Data: Decisive 2x2 Separation of LR Warmup from Early Domain Exposure (45M TinyGPT).

Tests Fable's #1 surviving critique of Track 1 Part 1C-bis: in Part 1C-bis, warmup_frac=0.05
(steps 0..500) coincided with the critical-period boundary (every flipping shock happened inside
0..500; every non-flipping shock happened at 500..1000 or 1000..1500).

Runs 4 exact-token-parity arms on seed=301 (reusing existing seed=301 mixed_control &
code_first_0_500 & code_window_500_1000 checkpoints for direct comparison):
  1. seed301_order_only_mixed_w500       — window=[0,0),    warmup=500,  fresh shuffled order (+777)
  2. seed301_code_window_500_1000_w2000  — window=[500,1000), warmup=2000 (in-warmup, post-500)
  3. seed301_code_window_0_250_w100      — window=[0,250),  warmup=100  (short warmup, pre-250)
  4. seed301_code_window_250_500_w100    — window=[250,500), warmup=100  (post-warmup, pre-500)

Evaluates every arm on:
  - Stage-A single-bar essential head maps (Prose, Code, Induction)
  - Layer-0 8-head solo-drop Spearman correlation (pre-registered readout) + 64-head Spearman & Jaccard
  - Part 1E attn_out_norm_matched Procrustes transplants (L0_attn Prose/Code + Induction simEss)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats as scipy_stats  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_track1_common import (  # noqa: E402
    FastShuffledTokenStream,
    build_adamw_optimizer,
    compute_slot_overlap_with_nulls,
    cosine_warmup_scale,
    save_full_checkpoint,
)
from run_track1_part1c_bis import (  # noqa: E402
    build_windowed_two_domain_schedule,
    make_init_state_dict,
    stream_order_seeds_for_init_seed,
    tinygpt_part1c_config,
)
from run_track1_part1c_critical_period import (  # noqa: E402
    _map_arm_all_3_tasks,
    build_code_eval_splits,
    prepare_python_code_tokens,
)
from run_track1_part1e_procrustes import (  # noqa: E402
    evaluate_pair_procrustes_battery,
    load_tinygpt_checkpoint,
)
from train_phase2_45m import evaluate_val_loss  # noqa: E402

from head_census.hygiene import enforce_hf_home  # noqa: E402
from head_census.models.tiny_gpt import TinyGPT, TinyGPTConfig  # noqa: E402
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import build_wikitext2_splits  # noqa: E402

RTX_4090_UUID = "GPU-PRIMARY-4090-UUID"
RTX_3090_A_UUID = "GPU-SECONDARY-3090A-UUID"
FORBIDDEN_3090_B_UUID = "GPU-RESERVED-3090B-UUID"


@dataclass(frozen=True)
class WarmupArmSpec:
    run_id: str
    init_seed: int
    window_start: int
    window_end: int
    warmup_steps: int
    order_seed_offset: int
    role: str


DEFAULT_WARMUP_ARMS: tuple[WarmupArmSpec, ...] = (
    WarmupArmSpec(
        run_id="seed301_order_only_mixed_w500",
        init_seed=301,
        window_start=0,
        window_end=0,
        warmup_steps=500,
        order_seed_offset=777,
        role="order_only_baseline",
    ),
    WarmupArmSpec(
        run_id="seed301_code_window_500_1000_w2000",
        init_seed=301,
        window_start=500,
        window_end=1000,
        warmup_steps=2000,
        order_seed_offset=0,
        role="in_warmup_post500",
    ),
    WarmupArmSpec(
        run_id="seed301_code_window_0_250_w100",
        init_seed=301,
        window_start=0,
        window_end=250,
        warmup_steps=100,
        order_seed_offset=0,
        role="short_warmup_pre250",
    ),
    WarmupArmSpec(
        run_id="seed301_code_window_250_500_w100",
        init_seed=301,
        window_start=250,
        window_end=500,
        warmup_steps=100,
        order_seed_offset=0,
        role="post_warmup_pre500",
    ),
)


def resolve_safe_gpu(gpu_choice: str) -> torch.device:
    """Resolve CUDA device strictly refusing forbidden 3090_B."""
    expected = RTX_4090_UUID if gpu_choice == "4090" else RTX_3090_A_UUID
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if FORBIDDEN_3090_B_UUID in vis:
        raise RuntimeError("Forbidden 3090_B UUID detected in CUDA_VISIBLE_DEVICES.")
    if expected not in vis:
        raise RuntimeError(f"Expected {expected} in CUDA_VISIBLE_DEVICES, got {vis!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    return torch.device("cuda:0")


def compute_layer0_solo_spearman(
    solo_a: dict[str, Any],
    solo_b: dict[str, Any],
) -> dict[str, Any]:
    """Pre-registered Layer-0 8-head solo-drop Spearman & Pearson correlation."""
    rows_a = sorted(
        (r for r in solo_a["all_heads"] if int(r["layer"]) == 0),
        key=lambda r: int(r["head"]),
    )
    rows_b = sorted(
        (r for r in solo_b["all_heads"] if int(r["layer"]) == 0),
        key=lambda r: int(r["head"]),
    )
    drops_a = np.asarray([float(r["raw_drop_b"]) for r in rows_a], dtype=np.float64)
    drops_b = np.asarray([float(r["raw_drop_b"]) for r in rows_b], dtype=np.float64)
    sp = scipy_stats.spearmanr(drops_a, drops_b)
    pe = scipy_stats.pearsonr(drops_a, drops_b)
    return {
        "l0_spearman_r": round(float(sp.statistic), 4) if np.isfinite(sp.statistic) else 0.0,
        "l0_spearman_p": round(float(sp.pvalue), 6) if np.isfinite(sp.pvalue) else 1.0,
        "l0_pearson_r": round(float(pe.statistic), 4) if np.isfinite(pe.statistic) else 0.0,
        "l0_top1_a": f"L0H{int(np.argmax(drops_a))}",
        "l0_top1_b": f"L0H{int(np.argmax(drops_b))}",
        "l0_drops_a": [round(float(x), 4) for x in drops_a],
        "l0_drops_b": [round(float(x), 4) for x in drops_b],
    }


def train_warmup_arm(
    spec: WarmupArmSpec,
    *,
    arm_dir: Path,
    cfg: TinyGPTConfig,
    prose_tokens: np.ndarray,
    code_tokens: np.ndarray,
    prose_val_x: torch.Tensor,
    prose_val_y: torch.Tensor,
    code_val_x: torch.Tensor,
    code_val_y: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Train one 10k-step exact-parity arm with explicit warmup_steps and order_seed_offset."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = arm_dir / f"step_{args.total_steps:06d}.pt"
    meta_path = arm_dir / "arm_meta.json"
    if args.resume and final_ckpt.exists() and meta_path.exists():
        print(f"[Resume] Reusing {spec.run_id} -> {final_ckpt}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    schedule = build_windowed_two_domain_schedule(
        spec.run_id,
        window_start=spec.window_start,
        window_end=spec.window_end,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        code_frac=0.20,
    )
    base_p_seed, base_c_seed = stream_order_seeds_for_init_seed(spec.init_seed)
    prose_seed = base_p_seed + spec.order_seed_offset
    code_seed = base_c_seed + spec.order_seed_offset
    prose_stream = FastShuffledTokenStream(prose_tokens, schedule.seq_len, order_seed=prose_seed)
    code_stream = FastShuffledTokenStream(code_tokens, schedule.seq_len, order_seed=code_seed)
    assert prose_stream.n_seqs >= schedule.total_prose_seqs
    assert code_stream.n_seqs >= schedule.total_code_seqs

    init_sd = make_init_state_dict(cfg, spec.init_seed)

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()

    raw_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats(device)
    raw_model.load_state_dict({k: v.clone() for k, v in init_sd.items()})
    del init_sd
    opt = build_adamw_optimizer(raw_model, lr=args.adamw_lr, wd=args.adamw_wd, fused=True)
    raw_model.train()
    train_model: Any = raw_model if args.no_compile else torch.compile(raw_model)

    tokens_per_step = schedule.batch_size * schedule.seq_len
    log_steps = {500, 2000, 5000, schedule.total_steps}
    if spec.window_end > 0:
        log_steps.add(spec.window_end)

    print(
        f"\n=== [Warmup vs. Early Data | {spec.run_id}] "
        f"window=[{spec.window_start},{spec.window_end}) warmup={spec.warmup_steps} "
        f"order_offset={spec.order_seed_offset} ===",
        flush=True,
    )

    p_cur = 0
    c_cur = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for step in range(1, schedule.total_steps + 1):
        lr_scale = cosine_warmup_scale(step, schedule.total_steps, spec.warmup_steps, args.min_lr_ratio)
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
            raise RuntimeError(f"Run {spec.run_id} diverged at step {step}")
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        opt.step()

        if step in log_steps:
            p_vl, p_ppl = evaluate_val_loss(raw_model, prose_val_x, prose_val_y, device)
            c_vl, c_ppl = evaluate_val_loss(raw_model, code_val_x, code_val_y, device)
            elapsed = time.perf_counter() - t_start
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            history.append(
                {
                    "step": step,
                    "prose_val_loss": round(p_vl, 5),
                    "prose_val_ppl": round(p_ppl, 3),
                    "code_val_loss": round(c_vl, 5),
                    "code_val_ppl": round(c_ppl, 3),
                    "lr": cur_lr,
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [{spec.run_id:34s}] step {step:5d}/{schedule.total_steps} | "
                f"prose_ppl={p_ppl:5.1f} | code_ppl={c_ppl:4.1f} | lr={cur_lr:.2e} | {tok_s/1e3:.1f}k tok/s",
                flush=True,
            )

    save_full_checkpoint(
        final_ckpt,
        model=raw_model,
        optimizer=None,
        step=schedule.total_steps,
        total_steps=schedule.total_steps,
        tokens_seen=schedule.total_steps * tokens_per_step,
        extra={
            "run_id": spec.run_id,
            "role": spec.role,
            "init_seed": spec.init_seed,
            "warmup_steps": spec.warmup_steps,
            "order_seed_offset": spec.order_seed_offset,
            "window_start": spec.window_start,
            "window_end": spec.window_end,
            "prose_tokens_seen": p_cur * schedule.seq_len,
            "code_tokens_seen": c_cur * schedule.seq_len,
            "prose_val_ppl": history[-1]["prose_val_ppl"],
            "code_val_ppl": history[-1]["code_val_ppl"],
        },
    )
    meta = {
        "run_id": spec.run_id,
        "role": spec.role,
        "init_seed": spec.init_seed,
        "warmup_steps": spec.warmup_steps,
        "order_seed_offset": spec.order_seed_offset,
        "window": [spec.window_start, spec.window_end],
        "final_prose_val_ppl": history[-1]["prose_val_ppl"],
        "final_code_val_ppl": history[-1]["code_val_ppl"],
        "final_ckpt": str(final_ckpt),
        "elapsed_sec": history[-1]["elapsed_sec"],
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del train_model, raw_model, opt
    torch.cuda.empty_cache()
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Warmup vs. Early Data 2x2 separation on seed=301.")
    p.add_argument("--gpu", choices=("4090", "3090_a"), default="4090")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin/warmup_vs_early_data"),
    )
    p.add_argument(
        "--part1c-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin/part1c"),
    )
    p.add_argument(
        "--part1c-bis-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin/part1c_bis"),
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
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--adamw-lr", type=float, default=1e-3)
    p.add_argument("--adamw-wd", type=float, default=0.1)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    enforce_hf_home()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_safe_gpu(args.gpu)

    prepare_python_code_tokens(
        args.code_cache_dir, train_tokens=42_000_000, val_tokens=2_000_000, seq_len=args.seq_len
    )
    prose_tokens = np.memmap(args.fineweb_data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    prose_val_probe = torch.load(args.fineweb_data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    code_tokens = np.memmap(args.code_cache_dir / "code_train_tokens.bin", dtype=np.uint16, mode="r")
    code_val_tokens = np.memmap(args.code_cache_dir / "code_val_tokens.bin", dtype=np.uint16, mode="r")
    code_val_probe = torch.load(args.code_cache_dir / "code_val_probe.pt", map_location="cpu", weights_only=True)

    cfg = tinygpt_part1c_config(seq_len=args.seq_len)

    # 1. Train 4 new arms
    metas: dict[str, dict[str, Any]] = {}
    for spec in DEFAULT_WARMUP_ARMS:
        metas[spec.run_id] = train_warmup_arm(
            spec,
            arm_dir=args.out_dir / spec.run_id,
            cfg=cfg,
            prose_tokens=prose_tokens,
            code_tokens=code_tokens,
            prose_val_x=prose_val_probe["input_ids"],
            prose_val_y=prose_val_probe["targets"],
            code_val_x=code_val_probe["input_ids"],
            code_val_y=code_val_probe["targets"],
            device=device,
            args=args,
        )

    # 2. Build bit-identical eval splits (same RNG seeds as Part 1C / 1C-bis / 1E)
    hf_root = enforce_hf_home()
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
    batch_a_seqs = [prose_corpus.eval_splits.batch_a.input_ids, code_cal_batches[0], induction_splits.batch_a.input_ids]
    batch_b_seqs = [prose_corpus.eval_splits.batch_b.input_ids, code_batch_b.input_ids, induction_splits.batch_b.input_ids]

    # 3. Load reference maps & map new arms
    p1c_summary = json.loads(
        (args.part1c_dir.parent / "part1c_critical_period_summary.json").read_text(encoding="utf-8")
    )
    ref_ckpts: dict[str, Path] = {
        "seed301_mixed_control": args.part1c_dir / "mixed_control" / "step_010000.pt",
        "seed301_code_first_0_500": args.part1c_dir / "code_first" / "step_010000.pt",
        "seed301_code_window_500_1000": args.part1c_bis_dir / "seed301_code_window_500_1000" / "step_010000.pt",
    }
    all_ckpts: dict[str, Path] = {
        **ref_ckpts,
        **{s.run_id: args.out_dir / s.run_id / f"step_{args.total_steps:06d}.pt" for s in DEFAULT_WARMUP_ARMS},
    }

    maps: dict[str, dict[str, Any]] = {
        "seed301_mixed_control": p1c_summary["arms"]["mixed_control"]["maps"],
        "seed301_code_first_0_500": p1c_summary["arms"]["code_first"]["maps"],
    }
    noise_sds: dict[str, dict[str, float]] = {
        "seed301_mixed_control": p1c_summary["arms"]["mixed_control"]["noise_sd"],
        "seed301_code_first_0_500": p1c_summary["arms"]["code_first"]["noise_sd"],
    }
    for rk, ckpt_p in all_ckpts.items():
        if rk in maps:
            continue
        map_cache = args.out_dir / f"{rk}_map.json"
        if args.resume and map_cache.exists():
            cached = json.loads(map_cache.read_text(encoding="utf-8"))
            maps[rk] = cached["maps"]
            noise_sds[rk] = cached["noise_sd"]
            continue
        model, _ = load_tinygpt_checkpoint(ckpt_p, device)
        m_res, n_res = _map_arm_all_3_tasks(
            model,
            prose_cal_batches=prose_cal_batches,
            code_cal_batches=code_cal_batches,
            induction_splits=induction_splits,
            prose_corpus=prose_corpus,
            code_batch_b=code_batch_b,
            code_noise_batches=code_noise_batches,
        )
        maps[rk] = m_res
        noise_sds[rk] = n_res
        map_cache.write_text(json.dumps({"maps": m_res, "noise_sd": n_res}, indent=2), encoding="utf-8")
        del model
        torch.cuda.empty_cache()

    # 4. Compute overlaps + L0 Spearman + Part-1E Procrustes vs seed301_mixed_control
    ref_key = "seed301_mixed_control"
    host_model, _ = load_tinygpt_checkpoint(all_ckpts[ref_key], device)
    arms_summary: dict[str, Any] = {}

    for idx, spec in enumerate(DEFAULT_WARMUP_ARMS):
        rk = spec.run_id
        ov_vs_mix: dict[str, Any] = {}
        ov_vs_cf: dict[str, Any] = {}
        l0_corr: dict[str, Any] = {}
        for t_idx, tname in enumerate(("prose", "code", "induction")):
            ov_vs_mix[tname] = compute_slot_overlap_with_nulls(
                maps[ref_key][tname]["solo_single_bar"],
                maps[rk][tname]["solo_single_bar"],
                n_perms=10000,
                seed=96000 + idx * 20 + t_idx,
            )
            ov_vs_cf[tname] = compute_slot_overlap_with_nulls(
                maps["seed301_code_first_0_500"][tname]["solo_single_bar"],
                maps[rk][tname]["solo_single_bar"],
                n_perms=10000,
                seed=96000 + idx * 20 + 10 + t_idx,
            )
            l0_corr[tname] = compute_layer0_solo_spearman(
                maps[ref_key][tname]["solo_single_bar"],
                maps[rk][tname]["solo_single_bar"],
            )

        donor_model, _ = load_tinygpt_checkpoint(all_ckpts[rk], device)
        procrustes_res = evaluate_pair_procrustes_battery(
            host_model,
            donor_model,
            host_name=ref_key,
            donor_name=rk,
            host_maps=maps[ref_key],
            donor_maps=maps[rk],
            host_noise_sds=noise_sds[ref_key],
            tasks=("prose", "code", "induction"),
            prose_cal_batches=prose_cal_batches,
            code_cal_batches=code_cal_batches,
            prose_batch_b=prose_corpus.eval_splits.batch_b,
            induction_batch_b=induction_splits.batch_b,
            code_batch_b=code_batch_b,
            batch_a_seqs=batch_a_seqs,
            batch_b_seqs=batch_b_seqs,
            compute_device=device,
            include_per_layer_all8=False,
            include_role_matched_cross_window=False,
            include_negative_controls=False,
            include_per_head_64_for_noether=False,
        )
        del donor_model
        torch.cuda.empty_cache()

        arms_summary[rk] = {
            "spec": {
                "window": [spec.window_start, spec.window_end],
                "warmup_steps": spec.warmup_steps,
                "order_seed_offset": spec.order_seed_offset,
                "role": spec.role,
            },
            "val_ppl": {
                "prose": metas[rk]["final_prose_val_ppl"],
                "code": metas[rk]["final_code_val_ppl"],
            },
            "batch_b": {
                t: maps[rk][t]["solo_single_bar"]["intact_metrics_b"]
                for t in ("prose", "code", "induction")
            },
            "essential": {
                t: maps[rk][t]["solo_single_bar"]["essential_labels"]
                for t in ("prose", "code", "induction")
            },
            "l0_spearman_vs_mixed": l0_corr,
            "overlap_vs_mixed": ov_vs_mix,
            "overlap_vs_code_first_0_500": ov_vs_cf,
            "procrustes_vs_mixed": procrustes_res,
        }
        print(
            f"[Summary | {rk}] "
            f"PRO ess={arms_summary[rk]['essential']['prose']} "
            f"L0_Sp={l0_corr['prose']['l0_spearman_r']:+.3f} "
            f"J64={ov_vs_mix['prose']['essential_jaccard']:.2f} | "
            f"IND J={ov_vs_mix['induction']['essential_jaccard']:.2f} "
            f"Sp={ov_vs_mix['induction']['solo_drop_spearman_r']:+.3f} "
            f"acc={100*arms_summary[rk]['batch_b']['induction']['accuracy']:.1f}%",
            flush=True,
        )

    del host_model
    torch.cuda.empty_cache()

    payload = {
        "experiment": "warmup_vs_early_data",
        "reference_arm": ref_key,
        "reference_essential": {
            t: maps[ref_key][t]["solo_single_bar"]["essential_labels"]
            for t in ("prose", "code", "induction")
        },
        "arms": arms_summary,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = args.out_dir / "warmup_vs_early_data_summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote {out_json} in {payload['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
