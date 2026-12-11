"""Phase 2b Part 1: 3-Seed AdamW vs. Muon + Matched SGD+Momentum (45M, peak VRAM <= 5 GB).

Matches Phase 2's exact TinyGPT 46.72M architecture (8L x 8H = 64 heads, d_model=512, mlp_ratio=3,
RoPE, tied embeddings), token budget (163.84M tokens = 10,000 steps x 16,384 tok/step), and
checkpoint schedule (0, 500, 1000, 2500, 5000, 7500, 10000):
  - Trains 2 independent seeds (seed=102, seed=103) for AdamW & Muon (n=3 with Phase 2)
  - Trains 1 matched SGD+momentum run (seed=20261209, identical init & batch stream to Phase 2)
  - Runs the full verified Theseus census (Step 0 SNR>=10 gate, MAP-Elites + clamped knockouts,
    Batch B verification with 20x random-k + 20x conditional controls) on every run.
  - Aggregates n=3 mean +/- SD at both matched tokens and matched validation loss.
"""

from __future__ import annotations

import argparse
import copy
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

# Allow importing Phase 2 helpers directly
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_phase2_census import census_one_checkpoint  # noqa: E402
from train_phase2_45m import (  # noqa: E402
    DeterministicMicroBatchStream,
    cosine_warmup_scale,
    evaluate_val_loss,
)

from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.tiny_gpt import (  # noqa: E402
    MuonWithAuxAdamW,
    TinyGPT,
    TinyGPTConfig,
)
from head_census.tasks.induction import build_induction_splits  # noqa: E402
from head_census.tasks.prose import build_wikitext2_splits  # noqa: E402


class SeededMicroBatchStream:
    """Deterministic permuted micro-batch stream shared identically by optimizers of one seed."""

    def __init__(
        self,
        tokens: np.ndarray,
        micro_batch_size: int,
        seq_len: int,
        *,
        order_seed: int | None = None,
    ) -> None:
        self.tokens = tokens
        self.micro_batch_size = int(micro_batch_size)
        self.seq_len = int(seq_len)
        self.stride = self.seq_len + 1
        self.n_seqs = (len(tokens) - 1) // self.stride
        if self.n_seqs < self.micro_batch_size:
            raise ValueError("Token array too small for micro_batch_size and seq_len.")
        if order_seed is None:
            self.seq_order: np.ndarray | None = None
        else:
            rng = np.random.default_rng(order_seed)
            self.seq_order = rng.permutation(self.n_seqs).astype(np.int64)

    def get_micro_batch(
        self, micro_idx: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.seq_order is None:
            start_seq = (micro_idx * self.micro_batch_size) % (
                self.n_seqs - self.micro_batch_size + 1
            )
            start_tok = start_seq * self.stride
            end_tok = start_tok + self.micro_batch_size * self.stride
            chunk = np.asarray(self.tokens[start_tok:end_tok], dtype=np.int64).reshape(
                self.micro_batch_size, self.stride
            )
        else:
            base = (micro_idx * self.micro_batch_size) % self.n_seqs
            idxs = (base + np.arange(self.micro_batch_size)) % self.n_seqs
            seq_ids = self.seq_order[idxs]
            rows = [
                np.asarray(
                    self.tokens[int(s) * self.stride : (int(s) + 1) * self.stride],
                    dtype=np.int64,
                )
                for s in seq_ids
            ]
            chunk = np.stack(rows, axis=0)
        x = torch.from_numpy(chunk[:, :-1].copy()).to(device=device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, non_blocking=True)
        return x, y


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2b: 3-Seed AdamW vs. Muon + SGD+Momentum training & census."
    )
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2-45m"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2b-45m"),
    )
    parser.add_argument("--extra-seeds", type=str, default="102,103")
    parser.add_argument("--total-steps", type=int, default=10000)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--adamw-lr", type=float, default=1e-3)
    parser.add_argument("--adamw-wd", type=float, default=0.1)
    parser.add_argument("--muon-lr", type=float, default=2e-2)
    parser.add_argument("--muon-aux-lr", type=float, default=1e-3)
    parser.add_argument("--muon-wd", type=float, default=0.01)
    parser.add_argument("--sgd-wd", type=float, default=1e-4)
    parser.add_argument("--sgd-momentum", type=float, default=0.9)
    parser.add_argument(
        "--sgd-lr", type=float, default=0.0, help="0 => auto-pilot over candidates."
    )
    parser.add_argument("--search-budget", type=int, default=1600)
    parser.add_argument("--knockout-budget", type=int, default=48)
    parser.add_argument("--min-snr", type=float, default=10.0)
    return parser.parse_args()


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


def _build_optimizer(
    optimizer_name: str,
    model: TinyGPT,
    *,
    adamw_lr: float,
    adamw_wd: float,
    muon_lr: float,
    muon_aux_lr: float,
    muon_wd: float,
    sgd_lr: float,
    sgd_wd: float,
    sgd_momentum: float,
) -> tuple[Any, float]:
    if optimizer_name == "adamw":
        decay_p, nodecay_p, seen = [], [], set()
        for _n, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (decay_p if p.ndim >= 2 else nodecay_p).append(p)
        opt = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": adamw_wd},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=adamw_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        return opt, adamw_lr
    if optimizer_name == "muon":
        muon_p, adamw_p = model.get_muon_and_adamw_param_groups()
        opt = MuonWithAuxAdamW(
            muon_params=muon_p,
            adamw_params=adamw_p,
            lr=muon_lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=muon_wd,
            adamw_lr=muon_aux_lr,
            adamw_betas=(0.9, 0.95),
            adamw_weight_decay=muon_wd,
            adamw_eps=1e-8,
        )
        return opt, muon_lr
    if optimizer_name == "sgd":
        decay_p, nodecay_p, seen = [], [], set()
        for _n, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (decay_p if p.ndim >= 2 else nodecay_p).append(p)
        opt = torch.optim.SGD(
            [
                {"params": decay_p, "weight_decay": sgd_wd},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=sgd_lr,
            momentum=sgd_momentum,
            nesterov=True,
        )
        return opt, sgd_lr
    raise ValueError(f"Unknown optimizer {optimizer_name!r}")


def _pilot_sgd_lr(
    config: TinyGPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    stream: Any,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    device: torch.device,
    *,
    grad_accum: int,
    sgd_wd: float,
    sgd_momentum: float,
    candidates: tuple[float, ...] = (0.1, 0.3, 0.8),
    pilot_steps: int = 120,
) -> tuple[float, list[dict[str, Any]]]:
    """Quick 120-step pilot to pick the best stable SGD+momentum LR without diverging."""
    records: list[dict[str, Any]] = []
    best_lr = candidates[0]
    best_val = float("inf")

    for lr in candidates:
        torch.cuda.empty_cache()
        model = TinyGPT(config).to(device=device, dtype=torch.float32)
        model.load_state_dict(copy.deepcopy(init_state_dict))
        model.train()
        opt, _ = _build_optimizer(
            "sgd",
            model,
            adamw_lr=1e-3,
            adamw_wd=0.1,
            muon_lr=2e-2,
            muon_aux_lr=1e-3,
            muon_wd=0.01,
            sgd_lr=lr,
            sgd_wd=sgd_wd,
            sgd_momentum=sgd_momentum,
        )
        micro_cursor = 0
        diverged = False
        warmup = max(1, pilot_steps // 4)
        for step in range(1, pilot_steps + 1):
            scale = min(1.0, float(step) / float(warmup))
            for pg in opt.param_groups:
                pg["lr"] = lr * scale
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                xb, yb = stream.get_micro_batch(micro_cursor, device)
                micro_cursor += 1
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(xb, targets=yb)
                    assert loss is not None
                    (loss / float(grad_accum)).backward()
                step_loss += float(loss.item()) / float(grad_accum)
            if not math.isfinite(step_loss) or step_loss > 20.0:
                diverged = True
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val_loss = (
            float("inf")
            if diverged
            else evaluate_val_loss(model, val_input_ids, val_targets, device)[0]
        )
        records.append({"lr": lr, "diverged": diverged, "val_loss_step120": val_loss})
        print(
            f"  [SGD pilot] lr={lr:.3f} -> val_loss@{pilot_steps}={val_loss:.4f} "
            f"(diverged={diverged})",
            flush=True,
        )
        if not diverged and val_loss < best_val:
            best_val = val_loss
            best_lr = lr
        del model, opt
        torch.cuda.empty_cache()

    return best_lr, records


def train_run(
    optimizer_name: str,
    seed: int,
    config: TinyGPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    stream: Any,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    device: torch.device,
    *,
    total_steps: int,
    grad_accum: int,
    checkpoint_steps: list[int],
    ckpt_dir: Path,
    args: argparse.Namespace,
    sgd_lr: float,
) -> dict[str, Any]:
    """Train one 45M run with exact Phase 2 hyperparams and <= 5.0 GB peak VRAM guard."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_file = ckpt_dir / "train_meta.json"
    all_exist = all((ckpt_dir / f"step_{s:06d}.pt").exists() for s in checkpoint_steps)
    if all_exist and summary_file.exists():
        print(
            f"[Resume] Skipping already-trained {optimizer_name} seed={seed} -> {ckpt_dir}",
            flush=True,
        )
        return json.loads(summary_file.read_text(encoding="utf-8"))

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    model = TinyGPT(config).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    model.train()

    opt, base_lr = _build_optimizer(
        optimizer_name,
        model,
        adamw_lr=args.adamw_lr,
        adamw_wd=args.adamw_wd,
        muon_lr=args.muon_lr,
        muon_aux_lr=args.muon_aux_lr,
        muon_wd=args.muon_wd,
        sgd_lr=sgd_lr,
        sgd_wd=args.sgd_wd,
        sgd_momentum=args.sgd_momentum,
    )

    warmup_steps = max(1, int(round(total_steps * 0.05)))
    tokens_per_step = args.micro_batch_size * grad_accum * args.seq_len
    ckpt_set = set(checkpoint_steps)
    history: list[dict[str, Any]] = []
    saved_ckpts: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def _save_ckpt(
        cur_model: TinyGPT,
        step: int,
        train_loss: float,
        val_loss: float,
        val_ppl: float,
        lr_val: float,
    ):
        if step not in ckpt_set:
            return
        tokens_seen = step * tokens_per_step
        ckpt_path = ckpt_dir / f"step_{step:06d}.pt"
        payload = {
            "optimizer": optimizer_name,
            "seed": seed,
            "step": step,
            "total_steps": total_steps,
            "tokens_seen": tokens_seen,
            "frac": round(step / max(1, total_steps), 4),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "lr": lr_val,
            "config": config.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in cur_model.state_dict().items()},
        }
        torch.save(payload, ckpt_path)
        saved_ckpts.append(
            {
                "step": step,
                "tokens_seen": tokens_seen,
                "frac": payload["frac"],
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "path": str(ckpt_path),
            }
        )
        print(
            f"  [ckpt | {optimizer_name:5s} s={seed}] step {step:5d} "
            f"({tokens_seen/1e6:6.2f}M tok, val={val_loss:.4f}, ppl={val_ppl:.1f})",
            flush=True,
        )

    val0, ppl0 = evaluate_val_loss(model, val_input_ids, val_targets, device)
    history.append(
        {
            "step": 0,
            "tokens_seen": 0,
            "train_loss": float("nan"),
            "val_loss": val0,
            "val_ppl": ppl0,
            "lr": 0.0,
            "elapsed_sec": 0.0,
        }
    )
    _save_ckpt(model, 0, float("nan"), val0, ppl0, 0.0)

    log_every = max(100, total_steps // 10)
    micro_cursor = 0
    win_loss = 0.0
    win_n = 0

    for step in range(1, total_steps + 1):
        lr_scale = cosine_warmup_scale(step, total_steps, warmup_steps, 0.10)
        if optimizer_name == "muon":
            opt.set_lr_scale(lr_scale)
            cur_lr = opt.lr
        else:
            for pg in opt.param_groups:
                pg["lr"] = base_lr * lr_scale
            cur_lr = base_lr * lr_scale

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            xb, yb = stream.get_micro_batch(micro_cursor, device)
            micro_cursor += 1
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(xb, targets=yb)
                assert loss is not None
                (loss / float(grad_accum)).backward()
            step_loss += float(loss.item()) / float(grad_accum)

        if not math.isfinite(step_loss):
            raise RuntimeError(f"{optimizer_name} seed={seed} diverged at step {step}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        win_loss += step_loss
        win_n += 1

        if step in ckpt_set or step == total_steps or step % log_every == 0:
            val_loss, val_ppl = evaluate_val_loss(model, val_input_ids, val_targets, device)
            elapsed = time.perf_counter() - t_start
            avg_train = win_loss / max(1, win_n)
            peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
            tok_per_sec = (step * tokens_per_step) / max(elapsed, 1e-6)
            if peak_gb > 5.0:
                raise RuntimeError(f"Peak VRAM {peak_gb:.2f} GB exceeded hard 5.0 GB safety cap!")
            history.append(
                {
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "train_loss": avg_train,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "lr": cur_lr,
                    "peak_vram_gb": round(peak_gb, 3),
                    "tok_per_sec": round(tok_per_sec, 1),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            print(
                f"[{optimizer_name:5s} s={seed}] step {step:5d}/{total_steps} | "
                f"train={avg_train:.4f} | val={val_loss:.4f} (ppl={val_ppl:6.1f}) | "
                f"lr={cur_lr:.2e} | {tok_per_sec/1e3:.1f}k tok/s | "
                f"peakVRAM={peak_gb:.2f}GB | {elapsed:.1f}s",
                flush=True,
            )
            _save_ckpt(model, step, avg_train, val_loss, val_ppl, cur_lr)
            win_loss = 0.0
            win_n = 0

    elapsed_total = time.perf_counter() - t_start
    peak_gb_final = torch.cuda.max_memory_allocated(0) / 1e9
    del model, opt
    torch.cuda.empty_cache()

    res = {
        "optimizer": optimizer_name,
        "seed": seed,
        "base_lr": base_lr,
        "total_steps": total_steps,
        "tokens_per_step": tokens_per_step,
        "total_tokens": total_steps * tokens_per_step,
        "elapsed_sec": round(elapsed_total, 2),
        "tokens_per_sec": round((total_steps * tokens_per_step) / max(elapsed_total, 1e-6), 1),
        "peak_vram_gb": round(peak_gb_final, 3),
        "final_val_loss": history[-1]["val_loss"],
        "final_val_ppl": history[-1]["val_ppl"],
        "checkpoints": saved_ckpts,
        "history": history,
    }
    summary_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan")}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"n": int(arr.size), "mean": float(np.mean(arr)), "sd": sd}


def _extract_ckpt_metrics(rec: dict[str, Any], task: str) -> dict[str, float] | None:
    t = rec["tasks"][task]
    if not t.get("passed_snr_gate"):
        return None
    s1 = t["stage1"]
    s2 = t["stage2_batch_b"]
    return {
        "val_loss": float(rec["val_loss"]),
        "snr": float(t["step0_gate"]["snr"]),
        "k_star": float(s1["minimal_skeleton_k"]),
        "m_star_ret_b": float(s1["minimal_skeleton_ret_b"]),
        "greedy_at_k_ret_b": float(s1["greedy_loo_at_k_star"]["retention_b"] or 0.0),
        "random_at_k_ret_b": float(s1["random_best_at_k_star"]["retention_b"] or 0.0),
        "essential_count": float(s2["verified_keystone_count"]),
        "backup_group_count": float(s2["verified_guild_count"]),
        "backup_group_members": float(s2["verified_guild_member_count"]),
        "unused_count": float(s2["unused_count"]),
        "unused_ret_b": float(s2["unused_retention_b"]),
        "intact_acc": float(s2["batch_b_intact"]["metrics"].get("accuracy", float("nan"))),
        "intact_ce": float(s2["batch_b_intact"]["metrics"].get("ce_loss", float("nan"))),
    }


def build_multiseed_aggregates(
    phase2_census: dict[str, Any],
    seed_censuses: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Aggregate n=3 AdamW & Muon (+ 1 SGD) at matched tokens and matched validation loss."""
    by_opt_seed: dict[str, dict[str, list[dict[str, Any]]]] = {
        "adamw": {"20261209": phase2_census["optimizers"]["adamw"]},
        "muon": {"20261209": phase2_census["optimizers"]["muon"]},
        "sgd": {},
    }
    for seed_str, opt_map in seed_censuses.items():
        for opt_name, recs in opt_map.items():
            by_opt_seed.setdefault(opt_name, {})[seed_str] = recs

    steps = [0, 500, 1000, 2500, 5000, 7500, 10000]
    matched_tokens: dict[str, Any] = {}
    for opt_name, s_map in by_opt_seed.items():
        matched_tokens[opt_name] = {}
        for step in steps:
            step_entry: dict[str, Any] = {"val_loss": None, "tasks": {}}
            vlosses = []
            for _s, recs in sorted(s_map.items()):
                match = next((r for r in recs if int(r["step"]) == step), None)
                if match is not None:
                    vlosses.append(float(match["val_loss"]))
            step_entry["val_loss"] = _mean_sd(vlosses)
            for task in ("induction", "prose"):
                metric_lists: dict[str, list[float]] = {}
                n_pass = 0
                for _s, recs in sorted(s_map.items()):
                    match = next((r for r in recs if int(r["step"]) == step), None)
                    if match is None:
                        continue
                    m = _extract_ckpt_metrics(match, task)
                    if m is None:
                        continue
                    n_pass += 1
                    for k, v in m.items():
                        if math.isfinite(v):
                            metric_lists.setdefault(k, []).append(v)
                step_entry["tasks"][task] = {
                    "n_seeds_passed": n_pass,
                    "metrics": {k: _mean_sd(vs) for k, vs in metric_lists.items()},
                }
            matched_tokens[opt_name][str(step)] = step_entry

    # Matched validation loss: pick each seed's closest checkpoint to AdamW's mean final val_loss
    adamw_final_val = matched_tokens["adamw"]["10000"]["val_loss"]["mean"]
    matched_val_loss: dict[str, Any] = {"target_val_loss": adamw_final_val, "optimizers": {}}
    for opt_name, s_map in by_opt_seed.items():
        opt_matched: dict[str, Any] = {"picked_steps": {}, "tasks": {}}
        picked_recs: list[dict[str, Any]] = []
        for s_key, recs in sorted(s_map.items()):
            best = min(recs, key=lambda r: abs(float(r["val_loss"]) - adamw_final_val))
            opt_matched["picked_steps"][s_key] = {
                "step": int(best["step"]),
                "tokens_seen": int(best["tokens_seen"]),
                "val_loss": float(best["val_loss"]),
            }
            picked_recs.append(best)
        opt_matched["val_loss"] = _mean_sd([float(r["val_loss"]) for r in picked_recs])
        for task in ("induction", "prose"):
            metric_lists = {}
            n_pass = 0
            for r in picked_recs:
                m = _extract_ckpt_metrics(r, task)
                if m is None:
                    continue
                n_pass += 1
                for k, v in m.items():
                    if math.isfinite(v):
                        metric_lists.setdefault(k, []).append(v)
            opt_matched["tasks"][task] = {
                "n_seeds_passed": n_pass,
                "metrics": {k: _mean_sd(vs) for k, vs in metric_lists.items()},
            }
        matched_val_loss["optimizers"][opt_name] = opt_matched

    return {
        "matched_tokens": matched_tokens,
        "matched_val_loss": matched_val_loss,
    }


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    hf_root = enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})")

    data_dir = args.phase2_dir / "data"
    train_tokens = np.memmap(data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    val_probe = torch.load(data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    val_input_ids = val_probe["input_ids"]
    val_targets = val_probe["targets"]

    config = _make_config(args.seq_len)
    checkpoint_steps = [0, 500, 1000, 2500, 5000, 7500, 10000]
    extra_seeds = [int(x.strip()) for x in args.extra_seeds.split(",") if x.strip()]

    # Build the exact same fixed Batch A / Batch B / 10 noise splits used in Phase 2 (seed=20261209)
    tokenizer = AutoTokenizer.from_pretrained(
        "gpt2", use_fast=True, cache_dir=str(hf_root / "hub")
    )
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

    out_summary = args.out_dir / "phase2b_multiseed_summary.json"
    training_records: dict[str, dict[str, Any]] = {}
    seed_censuses: dict[str, dict[str, list[dict[str, Any]]]] = {}
    sgd_pilot_info: dict[str, Any] = {}

    def _run_census_for(opt_name: str, seed: int, ckpt_dir: Path) -> list[dict[str, Any]]:
        census_cache = ckpt_dir / "census_records.json"
        if census_cache.exists():
            cached = json.loads(census_cache.read_text(encoding="utf-8"))
            if len(cached) == len(checkpoint_steps):
                print(
                    f"[Resume] Reusing cached census for {opt_name} seed={seed} -> {census_cache}",
                    flush=True,
                )
                return cached
        recs: list[dict[str, Any]] = []
        for s in checkpoint_steps:
            cp = ckpt_dir / f"step_{s:06d}.pt"
            rec = census_one_checkpoint(
                cp,
                device=device,
                prose_corpus=prose_corpus,
                induction_splits=induction_splits,
                cal_batches=cal_batches,
                seed=20261209,  # Identical search RNG per checkpoint step across all seeds
                search_budget=args.search_budget,
                knockout_budget=args.knockout_budget,
                min_snr=args.min_snr,
                save_archives_dir=None,
            )
            recs.append(rec)
            census_cache.write_text(json.dumps(recs, indent=2), encoding="utf-8")
        return recs

    # 1. Extra independent seeds (102, 103) for AdamW & Muon
    for seed in extra_seeds:
        torch.manual_seed(seed)
        init_model = TinyGPT(config)
        init_sd = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
        del init_model
        stream = SeededMicroBatchStream(
            train_tokens, args.micro_batch_size, args.seq_len, order_seed=seed * 1009 + 17
        )
        s_key = str(seed)
        training_records[s_key] = {}
        seed_censuses[s_key] = {}

        for opt_name in ("adamw", "muon"):
            ckpt_dir = args.out_dir / f"seed_{seed}" / "checkpoints" / opt_name
            t_res = train_run(
                opt_name,
                seed,
                config,
                init_sd,
                stream,
                val_input_ids,
                val_targets,
                device,
                total_steps=args.total_steps,
                grad_accum=args.grad_accum,
                checkpoint_steps=checkpoint_steps,
                ckpt_dir=ckpt_dir,
                args=args,
                sgd_lr=0.3,
            )
            training_records[s_key][opt_name] = t_res
            seed_censuses[s_key][opt_name] = _run_census_for(opt_name, seed, ckpt_dir)

    # 2. Matched SGD + momentum on seed=20261209 (exact Phase 2 init & sequential stream)
    torch.manual_seed(20261209)
    init_model = TinyGPT(config)
    init_sd_p2 = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    del init_model
    p2_stream = DeterministicMicroBatchStream(train_tokens, args.micro_batch_size, args.seq_len)

    if args.sgd_lr > 0.0:
        chosen_sgd_lr = args.sgd_lr
        sgd_pilot_info = {"auto_tuned": False, "chosen_lr": chosen_sgd_lr}
    else:
        chosen_sgd_lr, pilot_recs = _pilot_sgd_lr(
            config,
            init_sd_p2,
            p2_stream,
            val_input_ids,
            val_targets,
            device,
            grad_accum=args.grad_accum,
            sgd_wd=args.sgd_wd,
            sgd_momentum=args.sgd_momentum,
        )
        sgd_pilot_info = {"auto_tuned": True, "chosen_lr": chosen_sgd_lr, "trials": pilot_recs}
    print(
        f"[SGD] Selected LR={chosen_sgd_lr} (momentum={args.sgd_momentum}, nesterov=True)",
        flush=True,
    )

    sgd_ckpt_dir = args.out_dir / "seed_20261209" / "checkpoints" / "sgd"
    sgd_train = train_run(
        "sgd",
        20261209,
        config,
        init_sd_p2,
        p2_stream,
        val_input_ids,
        val_targets,
        device,
        total_steps=args.total_steps,
        grad_accum=args.grad_accum,
        checkpoint_steps=checkpoint_steps,
        ckpt_dir=sgd_ckpt_dir,
        args=args,
        sgd_lr=chosen_sgd_lr,
    )
    training_records.setdefault("20261209", {})["sgd"] = sgd_train
    seed_censuses.setdefault("20261209", {})["sgd"] = _run_census_for("sgd", 20261209, sgd_ckpt_dir)

    # 3. Combine with Phase 2 seed=20261209 census for n=3 mean +/- SD aggregates
    phase2_census = json.loads(
        (args.phase2_dir / "phase2_census_summary.json").read_text(encoding="utf-8")
    )
    aggregates = build_multiseed_aggregates(phase2_census, seed_censuses)

    final_payload = {
        "experiment": "phase2b_45m_multiseed_and_sgd",
        "seeds_adamw_muon": [20261209, *extra_seeds],
        "seed_sgd": 20261209,
        "sgd_pilot": sgd_pilot_info,
        "training_runs": training_records,
        "seed_censuses": seed_censuses,
        "aggregates": aggregates,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_summary.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(
        f"\n[Done] Phase 2b multi-seed + SGD complete in "
        f"{final_payload['elapsed_seconds']/60:.1f} min -> {out_summary}",
        flush=True,
    )


if __name__ == "__main__":
    main()
