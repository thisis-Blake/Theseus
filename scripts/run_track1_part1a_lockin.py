"""Track 1 Part 1A: Exact Lock-In Boundary, Null Models & Cross-Dynamics Fork (45M TinyGPT).

All training runs use strictly shuffled FineWeb-Edu token streams (never unshuffled!),
10,000 steps x 16,384 tok/step = 163.84M tokens, pinned to RTX 4090 by UUID.

Runs:
  1. Parent (AdamW, seed=201, order_seed=201001):
     Saves FULL checkpoints (weights + optimizer state + RNG state + LR budget)
     at steps 0, 100, 250, 500, 1000, 2500, and final 10,000.
  2. Restored-optimizer AdamW twins (2 per fork, distinct shuffled post-fork data seeds):
     - k = 0   (2 twins: identical random init, different data order from step 0)
     - k = 100 (2 twins: restored AdamW optimizer state at step 100)
     - k = 250 (2 twins: restored AdamW optimizer state at step 250)
     - k = 500 (2 twins: restored AdamW optimizer state at step 500)
  3. Fresh-init null controls (2 runs: seed=202, seed=203; SAME shuffled data order as parent).
  4. Cross-optimizer fork at k=500 (1 run): loads AdamW parent step-500 weights, switches
     optimizer to Muon for steps 500 -> 10,000 with distinct shuffled data order.

Evaluates every model vs Parent on unseen Batch B (Induction & Prose) using the cleaned
Stage A single-bar raw-unit microscope (nats, logits, accuracy, top-1, PPL, top-20 all-pairs),
unconstrained & layer-preserving permutation nulls, and single/simultaneous/L0/L0+wte/L6 swaps.

Outputs: /mnt/backup/models/census-runs/track1-lockin/part1a_lockin_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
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
    build_adamw_optimizer,
    build_muon_optimizer,
    compute_embedding_drift_stats,
    compute_lr_budget_stats,
    compute_slot_overlap_with_nulls,
    cosine_warmup_scale,
    evaluate_swap_suite_pair,
    load_full_checkpoint,
    map_tiny_model_tasks,
    measure_noise_sd,
    save_full_checkpoint,
)
from train_phase2_45m import evaluate_val_loss  # noqa: E402

from head_census.core.interfaces import CalibrationStats  # noqa: E402
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.tiny_gpt import (  # noqa: E402
    TinyGPT,
    TinyGPTConfig,
    TinyGPTHeadMasker,
    TinyGPTInductionEvaluator,
    TinyGPTProseEvaluator,
)
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import build_wikitext2_splits  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 1 Part 1A: Exact Lock-In Boundary & Nulls.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/track1-lockin/part1a"),
    )
    p.add_argument(
        "--fineweb-data-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2-45m/data"),
    )
    p.add_argument("--total-steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--adamw-lr", type=float, default=1e-3)
    p.add_argument("--adamw-wd", type=float, default=0.1)
    p.add_argument("--muon-lr", type=float, default=2e-2)
    p.add_argument("--muon-aux-lr", type=float, default=1e-3)
    p.add_argument("--muon-wd", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def _make_config(seq_len: int) -> TinyGPTConfig:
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


def train_run(
    *,
    run_id: str,
    run_dir: Path,
    cfg: TinyGPTConfig,
    train_tokens: np.ndarray,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    optimizer_name: str,
    init_seed: int | None,
    order_seed: int,
    fork_ckpt: Path | None = None,
    fork_step: int = 0,
    restore_optimizer: bool = False,
    save_steps: set[int] | None = None,
) -> dict[str, Any]:
    """Train one 45M TinyGPT run (parent, restored twin, fresh-init null, or cross-opt fork)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = run_dir / f"step_{args.total_steps:06d}.pt"
    meta_path = run_dir / "run_meta.json"

    if final_ckpt.exists() and meta_path.exists():
        # Also verify all requested intermediate checkpoints exist (important for parent)
        missing = [
            s for s in (save_steps or set()) if not (run_dir / f"step_{s:06d}.pt").exists()
        ]
        if not missing:
            print(f"[Resume] Reusing completed run {run_id} -> {final_ckpt}", flush=True)
            return json.loads(meta_path.read_text(encoding="utf-8"))

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    if init_seed is not None:
        torch.manual_seed(init_seed)
        np.random.seed(init_seed)
    raw_model = TinyGPT(cfg).to(device=device, dtype=torch.float32)

    if optimizer_name == "adamw":
        opt: Any = build_adamw_optimizer(
            raw_model, lr=args.adamw_lr, wd=args.adamw_wd, fused=True
        )
        base_lr = args.adamw_lr
    elif optimizer_name == "muon":
        opt = build_muon_optimizer(
            raw_model,
            muon_lr=args.muon_lr,
            muon_aux_lr=args.muon_aux_lr,
            muon_wd=args.muon_wd,
        )
        base_lr = args.muon_lr
    else:
        raise ValueError(f"Unknown optimizer {optimizer_name!r}")

    if fork_ckpt is not None:
        ckpt_loaded = load_full_checkpoint(
            fork_ckpt,
            model=raw_model,
            optimizer=(opt if (restore_optimizer and optimizer_name == "adamw") else None),
            restore_rng=False,
        )
        assert int(ckpt_loaded["step"]) == int(fork_step), (
            f"Fork step mismatch: ckpt has {ckpt_loaded['step']}, expected {fork_step}"
        )
        if restore_optimizer and optimizer_name == "adamw" and fork_step > 0:
            n_states = sum(1 for st in opt.state.values() if "exp_avg" in st)
            if n_states == 0:
                raise RuntimeError(f"Expected restored AdamW states at fork_step={fork_step}, got 0!")

    raw_model.train()
    train_model: Any = raw_model if args.no_compile else torch.compile(raw_model)

    stream = FastShuffledTokenStream(train_tokens, args.seq_len, order_seed=order_seed)
    warmup_steps = max(1, int(round(args.total_steps * args.warmup_frac)))
    tokens_per_step = args.batch_size * args.seq_len
    lr_budget = compute_lr_budget_stats(
        fork_step,
        total_steps=args.total_steps,
        warmup_steps=warmup_steps,
        base_lr=args.adamw_lr,
        min_ratio=args.min_lr_ratio,
    )

    save_step_set = set(save_steps or set())
    save_step_set.add(args.total_steps)
    saved_ckpts: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def _save_at(step_i: int, train_loss_i: float, val_loss_i: float, val_ppl_i: float) -> None:
        if step_i not in save_step_set:
            return
        p = run_dir / f"step_{step_i:06d}.pt"
        step_budget = compute_lr_budget_stats(
            step_i,
            total_steps=args.total_steps,
            warmup_steps=warmup_steps,
            base_lr=args.adamw_lr,
            min_ratio=args.min_lr_ratio,
        )
        save_full_checkpoint(
            p,
            model=raw_model,
            optimizer=(opt if (optimizer_name == "adamw" and step_i < args.total_steps) else None),
            step=step_i,
            total_steps=args.total_steps,
            tokens_seen=step_i * tokens_per_step,
            extra={
                "run_id": run_id,
                "optimizer": optimizer_name,
                "init_seed": init_seed,
                "order_seed": order_seed,
                "fork_step": fork_step,
                "restore_optimizer": restore_optimizer,
                "train_loss": train_loss_i,
                "val_loss": val_loss_i,
                "val_ppl": val_ppl_i,
                "lr_budget": step_budget,
            },
        )
        saved_ckpts.append(
            {
                "step": step_i,
                "tokens_seen": step_i * tokens_per_step,
                "val_loss": val_loss_i,
                "val_ppl": val_ppl_i,
                "path": str(p),
            }
        )
        print(
            f"  [ckpt | {run_id}] step {step_i:5d} | val={val_loss_i:.4f} (ppl={val_ppl_i:6.1f}) -> {p.name}",
            flush=True,
        )

    if fork_step == 0 and 0 in save_step_set:
        val0, ppl0 = evaluate_val_loss(raw_model, val_input_ids, val_targets, device)
        history.append({"step": 0, "val_loss": val0, "val_ppl": ppl0, "elapsed_sec": 0.0})
        _save_at(0, float("nan"), val0, ppl0)

    print(
        f"\n=== [{run_id}] opt={optimizer_name} | fork={fork_step} (restore_opt={restore_optimizer}) "
        f"| order_seed={order_seed} | post_fork_lr={100*lr_budget['post_fork_lr_frac']:.2f}% ===",
        flush=True,
    )

    seq_cursor = 0
    win_loss = 0.0
    win_n = 0
    log_every = 2000

    for step in range(fork_step + 1, args.total_steps + 1):
        lr_scale = cosine_warmup_scale(step, args.total_steps, warmup_steps, args.min_lr_ratio)
        if optimizer_name == "adamw":
            cur_lr = base_lr * lr_scale
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        else:
            opt.set_lr_scale(lr_scale)
            cur_lr = opt.lr

        opt.zero_grad(set_to_none=True)
        xb, yb = stream.get_batch_tensors(seq_cursor, args.batch_size, device)
        seq_cursor += args.batch_size

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = train_model(xb, targets=yb)
            assert loss is not None
        loss.backward()
        step_loss = float(loss.item())

        if not math.isfinite(step_loss):
            raise RuntimeError(f"{run_id} diverged at step {step} (loss={step_loss})")

        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        opt.step()

        win_loss += step_loss
        win_n += 1

        need_eval = (step in save_step_set) or (step % log_every == 0)
        if need_eval:
            val_loss, val_ppl = evaluate_val_loss(raw_model, val_input_ids, val_targets, device)
            elapsed = time.perf_counter() - t_start
            avg_train = win_loss / max(1, win_n)
            peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
            steps_done = step - fork_step
            tok_s = (steps_done * tokens_per_step) / max(elapsed, 1e-6)
            history.append(
                {
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "train_loss": round(avg_train, 5),
                    "val_loss": round(val_loss, 5),
                    "val_ppl": round(val_ppl, 3),
                    "lr": cur_lr,
                    "tok_per_sec": round(tok_s, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"  [{run_id}] step {step:5d}/{args.total_steps} | train={avg_train:.4f} "
                f"| val={val_loss:.4f} (ppl={val_ppl:5.1f}) | {tok_s/1e3:.1f}k tok/s "
                f"| VRAM={peak_gb:.2f}GB | {elapsed:.1f}s",
                flush=True,
            )
            _save_at(step, avg_train, val_loss, val_ppl)
            win_loss = 0.0
            win_n = 0

    elapsed_total = time.perf_counter() - t_start
    peak_gb_final = torch.cuda.max_memory_allocated(0) / 1e9
    meta = {
        "run_id": run_id,
        "optimizer": optimizer_name,
        "init_seed": init_seed,
        "order_seed": order_seed,
        "fork_step": fork_step,
        "restore_optimizer": restore_optimizer,
        "fork_ckpt": None if fork_ckpt is None else str(fork_ckpt),
        "total_steps": args.total_steps,
        "tokens_per_step": tokens_per_step,
        "total_tokens": args.total_steps * tokens_per_step,
        "lr_budget": lr_budget,
        "final_val_loss": history[-1]["val_loss"],
        "final_val_ppl": history[-1]["val_ppl"],
        "elapsed_sec": round(elapsed_total, 2),
        "peak_vram_gb": round(peak_gb_final, 3),
        "final_checkpoint": str(final_ckpt),
        "saved_checkpoints": saved_ckpts,
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del train_model, raw_model, opt
    torch.cuda.empty_cache()
    return meta


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir.parent / "part1a_lockin_summary.json"
    print(f"[Part 1A] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})", flush=True)

    train_tokens = np.memmap(args.fineweb_data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    val_probe = torch.load(args.fineweb_data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    val_input_ids = val_probe["input_ids"]
    val_targets = val_probe["targets"]
    cfg = _make_config(args.seq_len)

    # ---- Step 1: Train all Part 1A runs (resumable) ----
    run_metas: dict[str, dict[str, Any]] = {}
    parent_dir = args.out_dir / "parent_seed201"
    parent_save_steps = {0, 100, 250, 500, 1000, 2500, args.total_steps}

    if not args.eval_only:
        run_metas["parent_seed201"] = train_run(
            run_id="parent_seed201",
            run_dir=parent_dir,
            cfg=cfg,
            train_tokens=train_tokens,
            val_input_ids=val_input_ids,
            val_targets=val_targets,
            device=device,
            args=args,
            optimizer_name="adamw",
            init_seed=201,
            order_seed=201001,
            fork_ckpt=None,
            fork_step=0,
            restore_optimizer=False,
            save_steps=parent_save_steps,
        )

        # Forked twins with optimizer state restored (k = 0, 100, 250, 500; 2 twins each)
        for k in (0, 100, 250, 500):
            src_ckpt = parent_dir / f"step_{k:06d}.pt"
            for rep in (0, 1):
                rid = f"twin_k{k:04d}_r{rep}"
                run_metas[rid] = train_run(
                    run_id=rid,
                    run_dir=args.out_dir / rid,
                    cfg=cfg,
                    train_tokens=train_tokens,
                    val_input_ids=val_input_ids,
                    val_targets=val_targets,
                    device=device,
                    args=args,
                    optimizer_name="adamw",
                    init_seed=None,
                    order_seed=300000 + k * 10 + rep,
                    fork_ckpt=src_ckpt,
                    fork_step=k,
                    restore_optimizer=(k > 0),
                )

        # Fresh-init null controls (seed=202, seed=203; SAME shuffled data order as parent!)
        for null_seed in (202, 203):
            rid = f"null_fresh_seed{null_seed}"
            run_metas[rid] = train_run(
                run_id=rid,
                run_dir=args.out_dir / rid,
                cfg=cfg,
                train_tokens=train_tokens,
                val_input_ids=val_input_ids,
                val_targets=val_targets,
                device=device,
                args=args,
                optimizer_name="adamw",
                init_seed=null_seed,
                order_seed=201001,
                fork_ckpt=None,
                fork_step=0,
                restore_optimizer=False,
            )

        # Cross-optimizer fork at k=500 (AdamW parent weights -> Muon steps 500..10,000)
        rid_muon = "crossopt_muon_k0500"
        run_metas[rid_muon] = train_run(
            run_id=rid_muon,
            run_dir=args.out_dir / rid_muon,
            cfg=cfg,
            train_tokens=train_tokens,
            val_input_ids=val_input_ids,
            val_targets=val_targets,
            device=device,
            args=args,
            optimizer_name="muon",
            init_seed=None,
            order_seed=400500,
            fork_ckpt=parent_dir / "step_000500.pt",
            fork_step=500,
            restore_optimizer=False,
        )
    else:
        for rid in [
            "parent_seed201",
            "twin_k0000_r0", "twin_k0000_r1",
            "twin_k0100_r0", "twin_k0100_r1",
            "twin_k0250_r0", "twin_k0250_r1",
            "twin_k0500_r0", "twin_k0500_r1",
            "null_fresh_seed202", "null_fresh_seed203",
            "crossopt_muon_k0500",
        ]:
            run_metas[rid] = json.loads((args.out_dir / rid / "run_meta.json").read_text(encoding="utf-8"))

    # ---- Step 2: Evaluate all models with Stage A microscope & swap suite ----
    print("\n================ [Part 1A | Evaluation on Batch B] ================", flush=True)
    token_counts = np.bincount(np.asarray(train_tokens[:163_840_000], dtype=np.int64), minlength=50257)
    del train_tokens

    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True, cache_dir=str(hf_root / "hub"))
    eval_rng = np.random.default_rng(20261209)
    split_rng, _ = eval_rng.spawn(2)
    pr_rng, ind_rng = split_rng.spawn(2)
    prose_corpus = build_wikitext2_splits(
        tokenizer, pr_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    cal_ids = prose_corpus.calibration_batch.input_ids
    cal_batches = [cal_ids[i : i + 32] for i in range(0, cal_ids.shape[0], 32)]
    induction_splits = build_induction_splits(
        vocab_size=50257,
        bos_token_id=int(tokenizer.eos_token_id),
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )

    def _load_eval_model(ckpt_path: str | Path) -> TinyGPT:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = TinyGPT(TinyGPTConfig(**ck["config"])).to(device=device, dtype=torch.float32)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m

    parent_model = _load_eval_model(run_metas["parent_seed201"]["final_checkpoint"])
    parent_masker = TinyGPTHeadMasker(parent_model, ablation_mode="zero")
    parent_masker.calibrate_means(cal_batches)
    parent_masker.set_ablation_mode("mean")

    # Measure parent noise SD across the 10 disjoint noise batches (exact Phase 2 calibration)
    noise_sd_parent = {
        "induction": measure_noise_sd(
            lambda b: TinyGPTInductionEvaluator(parent_masker, b, mask_chunk_size=16),
            induction_splits.noise_batches,
        ),
        "prose": measure_noise_sd(
            lambda b: TinyGPTProseEvaluator(parent_masker, b, mask_chunk_size=8),
            prose_corpus.eval_splits.noise_batches,
        ),
    }
    print(
        f"  [Parent noise_sd] induction={noise_sd_parent['induction']:.5f} | prose={noise_sd_parent['prose']:.5f}",
        flush=True,
    )

    parent_maps = map_tiny_model_tasks(
        parent_model,
        cal_batches,
        induction_batch_b=induction_splits.batch_b,
        prose_batch_b=prose_corpus.eval_splits.batch_b,
        noise_sd_by_task=noise_sd_parent,
        run_all_pairs=True,
    )
    print(
        f"  [Parent seed=201] IND ess={parent_maps['induction']['solo_single_bar']['essential_labels']} "
        f"(acc={100*parent_maps['induction']['solo_single_bar']['intact_metrics_b']['accuracy']:.1f}%, "
        f"PPL={parent_maps['induction']['solo_single_bar']['intact_metrics_b']['ppl']:.1f}) | "
        f"PRO ess={parent_maps['prose']['solo_single_bar']['essential_labels']} "
        f"(PPL={parent_maps['prose']['solo_single_bar']['intact_metrics_b']['ppl']:.1f})",
        flush=True,
    )

    ev_ind_parent = TinyGPTInductionEvaluator(parent_masker, induction_splits.batch_b, mask_chunk_size=16)
    ev_pro_parent = TinyGPTProseEvaluator(parent_masker, prose_corpus.eval_splits.batch_b, mask_chunk_size=8)
    cal_ind_parent = CalibrationStats(
        intact_score=ev_ind_parent.evaluate(ev_ind_parent.all_on_mask()).score,
        floor_score=ev_ind_parent.evaluate(ev_ind_parent.all_off_mask()).score,
        noise_sd=noise_sd_parent["induction"],
    )
    cal_pro_parent = CalibrationStats(
        intact_score=ev_pro_parent.evaluate(ev_pro_parent.all_on_mask()).score,
        floor_score=ev_pro_parent.evaluate(ev_pro_parent.all_off_mask()).score,
        noise_sd=noise_sd_parent["prose"],
    )
    parent_ess_ind = parent_maps["induction"]["solo_single_bar"]["essential_units"]
    parent_ess_pro = parent_maps["prose"]["solo_single_bar"]["essential_units"]

    comparison_ids = [
        "twin_k0000_r0", "twin_k0000_r1",
        "twin_k0100_r0", "twin_k0100_r1",
        "twin_k0250_r0", "twin_k0250_r1",
        "twin_k0500_r0", "twin_k0500_r1",
        "null_fresh_seed202", "null_fresh_seed203",
        "crossopt_muon_k0500",
    ]

    model_maps: dict[str, Any] = {"parent_seed201": parent_maps}
    comparisons: dict[str, Any] = {}

    for idx, rid in enumerate(comparison_ids):
        twin_model = _load_eval_model(run_metas[rid]["final_checkpoint"])

        # Measure model's own noise SD on 10 noise batches for clean single-bar thresholding
        t_masker = TinyGPTHeadMasker(twin_model, ablation_mode="zero")
        noise_sd_t = {
            "induction": measure_noise_sd(
                lambda b: TinyGPTInductionEvaluator(t_masker, b, mask_chunk_size=16),
                induction_splits.noise_batches,
            ),
            "prose": measure_noise_sd(
                lambda b: TinyGPTProseEvaluator(t_masker, b, mask_chunk_size=8),
                prose_corpus.eval_splits.noise_batches,
            ),
        }
        t_masker.remove_hooks()
        del t_masker

        t_maps = map_tiny_model_tasks(
            twin_model,
            cal_batches,
            induction_batch_b=induction_splits.batch_b,
            prose_batch_b=prose_corpus.eval_splits.batch_b,
            noise_sd_by_task=noise_sd_t,
            run_all_pairs=True,
        )
        model_maps[rid] = t_maps

        ov_ind = compute_slot_overlap_with_nulls(
            parent_maps["induction"]["solo_single_bar"],
            t_maps["induction"]["solo_single_bar"],
            n_perms=10000,
            seed=50000 + idx,
        )
        ov_pro = compute_slot_overlap_with_nulls(
            parent_maps["prose"]["solo_single_bar"],
            t_maps["prose"]["solo_single_bar"],
            n_perms=10000,
            seed=60000 + idx,
        )

        swap_ind = evaluate_swap_suite_pair(
            parent_model,
            twin_model,
            task_name="induction",
            evaluator_parent=ev_ind_parent,
            cal_parent=cal_ind_parent,
            essential_units_parent=parent_ess_ind,
            include_full_l0_battery=False,
        )
        swap_pro = evaluate_swap_suite_pair(
            parent_model,
            twin_model,
            task_name="prose",
            evaluator_parent=ev_pro_parent,
            cal_parent=cal_pro_parent,
            essential_units_parent=parent_ess_pro,
            include_full_l0_battery=False,
        )
        emb_drift = compute_embedding_drift_stats(
            parent_model,
            twin_model,
            token_counts=token_counts,
            induction_ids=induction_splits.batch_b.input_ids,
            prose_ids=prose_corpus.eval_splits.batch_b.input_ids,
        )

        ci = swap_ind["component_swaps"]
        print(
            f"  [{rid:20s}] IND: Jacc={ov_ind['essential_jaccard']:.2f} (p_lay={ov_ind['perm_null_layer_preserving_jaccard_p']:.4f}) "
            f"top5={ov_ind['top5_overlap']}/5 Sp={ov_ind['solo_drop_spearman_r']:+.3f} | "
            f"simEss={100*(swap_ind['simultaneous_essential_swap']['swap_retention_b'] or 0):5.1f}% "
            f"L0={100*ci['l0_attn']['swap_retention_b']:5.1f}% "
            f"L0+wte(t)={100*ci['l0_attn_plus_wte_tied']['swap_retention_b']:5.1f}% | "
            f"PRO: Jacc={ov_pro['essential_jaccard']:.2f} top5={ov_pro['top5_overlap']}/5 Sp={ov_pro['solo_drop_spearman_r']:+.3f}",
            flush=True,
        )

        comparisons[rid] = {
            "meta": run_metas[rid],
            "noise_sd": noise_sd_t,
            "slot_overlap_vs_parent": {"induction": ov_ind, "prose": ov_pro},
            "swappability_vs_parent": {"induction": swap_ind, "prose": swap_pro},
            "embedding_drift_vs_parent": emb_drift,
        }

        del twin_model
        torch.cuda.empty_cache()

    # Pairwise null check between fresh-init seeds 202 vs 203 (gives 3rd independent null pair!)
    null_202_vs_203 = {
        "induction": compute_slot_overlap_with_nulls(
            model_maps["null_fresh_seed202"]["induction"]["solo_single_bar"],
            model_maps["null_fresh_seed203"]["induction"]["solo_single_bar"],
            n_perms=10000,
            seed=70001,
        ),
        "prose": compute_slot_overlap_with_nulls(
            model_maps["null_fresh_seed202"]["prose"]["solo_single_bar"],
            model_maps["null_fresh_seed203"]["prose"]["solo_single_bar"],
            n_perms=10000,
            seed=70002,
        ),
    }

    # Also compute twin-vs-twin overlap within each fork step k (r0 vs r1)
    within_fork_twin_pairs: dict[str, Any] = {}
    for k in (0, 100, 250, 500):
        r0, r1 = f"twin_k{k:04d}_r0", f"twin_k{k:04d}_r1"
        within_fork_twin_pairs[f"k{k:04d}"] = {
            "induction": compute_slot_overlap_with_nulls(
                model_maps[r0]["induction"]["solo_single_bar"],
                model_maps[r1]["induction"]["solo_single_bar"],
                n_perms=10000,
                seed=80000 + k,
            ),
            "prose": compute_slot_overlap_with_nulls(
                model_maps[r0]["prose"]["solo_single_bar"],
                model_maps[r1]["prose"]["solo_single_bar"],
                n_perms=10000,
                seed=85000 + k,
            ),
        }

    parent_masker.remove_hooks()
    del parent_masker, parent_model, ev_ind_parent, ev_pro_parent
    torch.cuda.empty_cache()

    out_payload = {
        "experiment": "track1_part1a_exact_lockin_boundary_and_nulls",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "parent_meta": run_metas["parent_seed201"],
        "parent_noise_sd": noise_sd_parent,
        "model_maps": model_maps,
        "comparisons_vs_parent": comparisons,
        "null_pair_202_vs_203": null_202_vs_203,
        "within_fork_twin_pairs": within_fork_twin_pairs,
    }
    summary_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"\n[Done] Part 1A completed in {out_payload['elapsed_seconds']/60:.1f} min -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
