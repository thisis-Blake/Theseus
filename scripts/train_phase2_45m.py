"""Phase 2: Matched ~45M GPT training runs (AdamW vs. Muon) on RTX 4090 (<= 5 GB VRAM).

Trains two identical-seed, identical-data-order 46.7M GPT models (8 layers x 8 heads = 64 heads,
d_model=512, d_head=64, mlp_ratio=3, RoPE, tied embeddings) on FineWeb-Edu (cached strictly under
/mnt/backup/models/census-hf and /mnt/backup/models/census-runs/phase2-45m/data/):
  - Run 1: AdamW (cosine LR + linear warmup)
  - Run 2: Muon (5-step Newton-Schulz on 2D attention/MLP weights + aux AdamW on emb/lm_head/norms)

Saves log-spaced checkpoints (e.g., 0%, 5%, 10%, 25%, 50%, 75%, 100% of tokens) under
``/mnt/backup/models/census-runs/phase2-45m/checkpoints/{adamw,muon}/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.tiny_gpt import (  # noqa: E402
    MuonWithAuxAdamW,
    TinyGPT,
    TinyGPTConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train matched 45M AdamW vs Muon models (Phase 2)."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase2-45m"),
        help="Root output directory on /mnt/backup.",
    )
    parser.add_argument("--seed", type=int, default=20261209, help="Master RNG seed.")
    parser.add_argument(
        "--total-tokens",
        type=int,
        default=160_000_000,
        help="Matched token budget per optimizer run.",
    )
    parser.add_argument(
        "--data-tokens",
        type=int,
        default=200_000_000,
        help="Number of FineWeb-Edu train tokens to cache as uint16 memmap.",
    )
    parser.add_argument("--val-tokens", type=int, default=2_000_000, help="Validation token count.")
    parser.add_argument("--seq-len", type=int, default=256, help="Sequence length.")
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=16,
        help="Micro-batch size per forward/backward pass (keeps peak VRAM <= 5 GB).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (effective batch = micro_batch * grad_accum).",
    )
    parser.add_argument("--adamw-lr", type=float, default=1e-3, help="Peak LR for AdamW.")
    parser.add_argument("--adamw-wd", type=float, default=0.1, help="Weight decay for AdamW.")
    parser.add_argument("--muon-lr", type=float, default=2e-2, help="Peak LR for Muon 2D matrices.")
    parser.add_argument(
        "--muon-aux-lr",
        type=float,
        default=1e-3,
        help="Peak LR for Muon's auxiliary AdamW (embeddings/lm_head/norms).",
    )
    parser.add_argument("--muon-wd", type=float, default=0.01, help="Weight decay for Muon.")
    parser.add_argument(
        "--warmup-frac", type=float, default=0.05, help="Fraction of steps for linear warmup."
    )
    parser.add_argument(
        "--min-lr-ratio", type=float, default=0.10, help="Cosine decay floor ratio."
    )
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Global grad norm clip.")
    parser.add_argument(
        "--checkpoint-fracs",
        type=str,
        default="0.0,0.05,0.10,0.25,0.50,0.75,1.0",
        help="Comma-separated training progress fractions to save checkpoints.",
    )
    parser.add_argument(
        "--optimizers",
        type=str,
        default="adamw,muon",
        help="Comma-separated list of optimizers to run (adamw,muon).",
    )
    parser.add_argument("--prepare-data-only", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=120)
    return parser.parse_args()


def prepare_fineweb_tokens(
    data_dir: Path,
    *,
    train_tokens: int,
    val_tokens: int,
    seq_len: int = 256,
    val_probe_seqs: int = 128,
) -> dict[str, Any]:
    """Stream & tokenize FineWeb-Edu (sample-10BT) into uint16 memmap under /mnt/backup."""
    cache_root = enforce_hf_home()
    data_dir.mkdir(parents=True, exist_ok=True)
    train_bin = data_dir / "train_tokens.bin"
    val_bin = data_dir / "val_tokens.bin"
    meta_path = data_dir / "data_meta.json"
    probe_path = data_dir / "val_probe.pt"

    if train_bin.exists() and val_bin.exists() and meta_path.exists() and probe_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("train_tokens", 0)) >= train_tokens:
            print(
                f"[data] Reusing cached dataset: {meta['source']} "
                f"({meta['train_tokens']:,} train + {meta['val_tokens']:,} val tokens)",
                flush=True,
            )
            return meta

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        "gpt2", use_fast=True, cache_dir=str(cache_root / "hub")
    )
    eos_id = int(tokenizer.eos_token_id)
    total_needed = train_tokens + val_tokens
    source_name = ""

    def _stream_texts():
        nonlocal source_name
        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
            cache_dir=str(cache_root / "datasets"),
        )
        source_name = "HuggingFaceFW/fineweb-edu (sample-10BT)"
        for row in ds:
            text = row.get("text", "")
            if text and len(text) > 80:
                yield text

    chunks: list[np.ndarray] = []
    collected = 0
    batch_texts: list[str] = []
    print(
        f"[data] Streaming & GPT-2 tokenizing {total_needed:,} tokens "
        f"({train_tokens:,} train + {val_tokens:,} val) into {data_dir}...",
        flush=True,
    )
    for text in _stream_texts():
        batch_texts.append(text)
        if len(batch_texts) >= 512:
            enc = tokenizer(
                batch_texts,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )["input_ids"]
            flat: list[int] = []
            for ids in enc:
                flat.extend(ids)
                flat.append(eos_id)
            arr = np.asarray(flat, dtype=np.uint16)
            chunks.append(arr)
            collected += arr.size
            batch_texts.clear()
            if collected % 25_000_000 < arr.size:
                print(
                    f"[data]   collected {collected:,} / {total_needed:,} tokens "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
            if collected >= total_needed:
                break

    if batch_texts and collected < total_needed:
        enc = tokenizer(
            batch_texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        flat = []
        for ids in enc:
            flat.extend(ids)
            flat.append(eos_id)
        chunks.append(np.asarray(flat, dtype=np.uint16))
        collected += len(flat)

    if collected < total_needed:
        raise RuntimeError(f"Only collected {collected:,} tokens, needed {total_needed:,}.")

    all_toks = np.concatenate(chunks)[:total_needed]
    val_arr = all_toks[:val_tokens]
    train_arr = all_toks[val_tokens : val_tokens + train_tokens]
    val_arr.tofile(val_bin)
    train_arr.tofile(train_bin)

    stride = seq_len + 1
    probe_slice = (
        val_arr[: val_probe_seqs * stride].astype(np.int64).reshape(val_probe_seqs, stride)
    )
    torch.save(
        {
            "input_ids": torch.from_numpy(probe_slice[:, :-1].copy()),
            "targets": torch.from_numpy(probe_slice[:, 1:].copy()),
        },
        probe_path,
    )

    meta = {
        "source": source_name,
        "tokenizer": "gpt2",
        "vocab_size": int(tokenizer.vocab_size),
        "train_tokens": int(train_arr.size),
        "val_tokens": int(val_arr.size),
        "probe_shape": [int(val_probe_seqs), int(seq_len)],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[data] Cached {total_needed:,} tokens in {meta['elapsed_sec']}s -> {data_dir}", flush=True
    )
    return meta


class DeterministicMicroBatchStream:
    """Identical sequential micro-batch stream for AdamW and Muon."""

    def __init__(self, tokens: np.ndarray, micro_batch_size: int, seq_len: int) -> None:
        self.tokens = tokens
        self.micro_batch_size = int(micro_batch_size)
        self.seq_len = int(seq_len)
        self.stride = self.seq_len + 1
        self.n_seqs = (len(tokens) - 1) // self.stride
        if self.n_seqs < self.micro_batch_size:
            raise ValueError("Token array too small for micro_batch_size and seq_len.")

    def get_micro_batch(
        self, micro_idx: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start_seq = (micro_idx * self.micro_batch_size) % (self.n_seqs - self.micro_batch_size + 1)
        start_tok = start_seq * self.stride
        end_tok = start_tok + self.micro_batch_size * self.stride
        chunk = np.asarray(self.tokens[start_tok:end_tok], dtype=np.int64).reshape(
            self.micro_batch_size, self.stride
        )
        x = torch.from_numpy(chunk[:, :-1].copy()).to(device=device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, non_blocking=True)
        return x, y


def cosine_warmup_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if step <= 0:
        return 0.0
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, float(step - warmup_steps) / float(total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_ratio + (1.0 - min_ratio) * cosine)


@torch.no_grad()
def evaluate_val_loss(
    model: TinyGPT,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    device: torch.device,
    *,
    eval_batch_size: int = 16,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        for i in range(0, val_input_ids.shape[0], eval_batch_size):
            xb = val_input_ids[i : i + eval_batch_size].to(device, non_blocking=True)
            yb = val_targets[i : i + eval_batch_size].to(device, non_blocking=True)
            _, loss = model(xb, targets=yb)
            assert loss is not None
            n = xb.shape[0]
            total_loss += float(loss.item()) * n
            total_count += n
    model.train()
    val_loss = total_loss / max(1, total_count)
    return val_loss, float(math.exp(min(val_loss, 20.0)))


def train_one_optimizer(
    optimizer_name: str,
    config: TinyGPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    stream: DeterministicMicroBatchStream,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    device: torch.device,
    *,
    total_steps: int,
    grad_accum: int,
    checkpoint_steps: set[int],
    ckpt_dir: Path,
    args: argparse.Namespace,
    save_checkpoints: bool = True,
) -> dict[str, Any]:
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    model = TinyGPT(config).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    model.train()

    if optimizer_name == "adamw":
        # Standard decoupled weight decay on 2D weights only (0 WD on 1D norms/biases)
        decay_p = []
        nodecay_p = []
        seen: set[int] = set()
        for _n, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim >= 2:
                decay_p.append(p)
            else:
                nodecay_p.append(p)
        opt: Any = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": args.adamw_wd},
                {"params": nodecay_p, "weight_decay": 0.0},
            ],
            lr=args.adamw_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        base_lr = args.adamw_lr
    elif optimizer_name == "muon":
        muon_p, adamw_p = model.get_muon_and_adamw_param_groups()
        opt = MuonWithAuxAdamW(
            muon_params=muon_p,
            adamw_params=adamw_p,
            lr=args.muon_lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=args.muon_wd,
            adamw_lr=args.muon_aux_lr,
            adamw_betas=(0.9, 0.95),
            adamw_weight_decay=args.muon_wd,
            adamw_eps=1e-8,
        )
        base_lr = args.muon_lr
    else:
        raise ValueError(f"Unknown optimizer {optimizer_name!r}")

    warmup_steps = max(1, int(round(total_steps * args.warmup_frac)))
    tokens_per_step = stream.micro_batch_size * grad_accum * stream.seq_len
    if save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    saved_ckpts: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def _maybe_save_ckpt(
        step: int,
        train_loss: float,
        val_loss: float,
        val_ppl: float,
        lr_val: float,
        cur_model: TinyGPT = model,
    ):
        if not save_checkpoints or step not in checkpoint_steps:
            return
        tokens_seen = step * tokens_per_step
        ckpt_path = ckpt_dir / f"step_{step:06d}.pt"
        payload = {
            "optimizer": optimizer_name,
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
            f"  [ckpt | {optimizer_name:5s}] saved step {step:5d} ({tokens_seen / 1e6:6.2f}M tok, "
            f"val_loss={val_loss:.4f}, ppl={val_ppl:.1f}) -> {ckpt_path.name}",
            flush=True,
        )

    # Step 0 evaluation & optional checkpoint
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
    _maybe_save_ckpt(0, float("nan"), val0, ppl0, 0.0)

    log_every = max(50, total_steps // 20)
    micro_cursor = 0
    win_loss = 0.0
    win_n = 0

    for step in range(1, total_steps + 1):
        lr_scale = cosine_warmup_scale(step, total_steps, warmup_steps, args.min_lr_ratio)
        if optimizer_name == "adamw":
            for pg in opt.param_groups:
                pg["lr"] = base_lr * lr_scale
            cur_lr = base_lr * lr_scale
        else:
            opt.set_lr_scale(lr_scale)
            cur_lr = opt.lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            xb, yb = stream.get_micro_batch(micro_cursor, device)
            micro_cursor += 1
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(xb, targets=yb)
                assert loss is not None
                scaled_loss = loss / float(grad_accum)
            scaled_loss.backward()
            step_loss += float(loss.item()) / float(grad_accum)

        if not math.isfinite(step_loss):
            raise RuntimeError(f"{optimizer_name} diverged at step {step} (loss={step_loss})")

        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        win_loss += step_loss
        win_n += 1

        need_eval = (
            step in checkpoint_steps or step == total_steps or step % log_every == 0 or step == 1
        )
        if need_eval:
            val_loss, val_ppl = evaluate_val_loss(model, val_input_ids, val_targets, device)
            elapsed = time.perf_counter() - t_start
            avg_train = win_loss / max(1, win_n)
            peak_gb = torch.cuda.max_memory_allocated(0) / 1e9
            tok_per_sec = (step * tokens_per_step) / max(elapsed, 1e-6)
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
            if peak_gb > 5.0:
                raise RuntimeError(f"Peak VRAM {peak_gb:.2f} GB exceeded hard 5.0 GB safety cap!")
            print(
                f"[{optimizer_name:5s}] step {step:5d}/{total_steps} "
                f"({step * tokens_per_step / 1e6:6.2f}M tok) | "
                f"train={avg_train:.4f} | val={val_loss:.4f} (ppl={val_ppl:6.1f}) | "
                f"lr={cur_lr:.2e} | {tok_per_sec / 1e3:.1f}k tok/s | "
                f"peakVRAM={peak_gb:.2f}GB | {elapsed:.1f}s",
                flush=True,
            )
            _maybe_save_ckpt(step, avg_train, val_loss, val_ppl, cur_lr)
            win_loss = 0.0
            win_n = 0

    elapsed_total = time.perf_counter() - t_start
    peak_gb_final = torch.cuda.max_memory_allocated(0) / 1e9
    del model, opt
    torch.cuda.empty_cache()

    return {
        "optimizer": optimizer_name,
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


def main() -> None:
    args = parse_args()
    hf_root = enforce_hf_home()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.run_dir / "data"

    data_meta = prepare_fineweb_tokens(
        data_dir,
        train_tokens=max(args.data_tokens, args.total_tokens + 2_000_000),
        val_tokens=args.val_tokens,
        seq_len=args.seq_len,
    )
    if args.prepare_data_only:
        print(f"[Done] Data prepared under {data_dir}")
        return

    device = resolve_4090_device(allow_cpu=False)
    print(f"[Hygiene] HF_HOME={hf_root} | Device={device} ({torch.cuda.get_device_name(0)})")

    train_tokens = np.memmap(data_dir / "train_tokens.bin", dtype=np.uint16, mode="r")
    val_probe = torch.load(data_dir / "val_probe.pt", map_location="cpu", weights_only=True)
    val_input_ids = val_probe["input_ids"]
    val_targets = val_probe["targets"]

    config = TinyGPTConfig(
        vocab_size=50257,
        seq_len=args.seq_len,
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

    torch.manual_seed(args.seed)
    init_model = TinyGPT(config)
    n_total = init_model.count_parameters(non_embedding=False)
    n_non_emb = init_model.count_parameters(non_embedding=True)
    init_state_dict = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    del init_model

    tokens_per_step = args.micro_batch_size * args.grad_accum * args.seq_len
    total_steps = (
        args.benchmark_steps
        if args.benchmark_only
        else max(1, int(round(args.total_tokens / tokens_per_step)))
    )
    fracs = [float(x.strip()) for x in args.checkpoint_fracs.split(",") if x.strip()]
    checkpoint_steps = sorted({int(round(f * total_steps)) for f in fracs})
    checkpoint_step_set = set(checkpoint_steps)

    print(
        f"[Model] TinyGPT: {n_total / 1e6:.2f}M total ({n_non_emb / 1e6:.2f}M non-emb) | "
        f"{config.n_layer}L x {config.n_head}H = {config.n_layer * config.n_head} heads | "
        f"d_model={config.d_model}, d_head={config.d_head}, mlp_ratio={config.mlp_ratio}, RoPE=True"
    )
    print(
        f"[Schedule] tokens/step={tokens_per_step:,} (micro={args.micro_batch_size} x "
        f"accum={args.grad_accum} x seq={args.seq_len}) | total_steps={total_steps:,} "
        f"({total_steps * tokens_per_step / 1e6:.2f}M tok) | ckpt_steps={checkpoint_steps}"
    )

    stream = DeterministicMicroBatchStream(train_tokens, args.micro_batch_size, args.seq_len)
    opts = [o.strip() for o in args.optimizers.split(",") if o.strip()]

    results: dict[str, Any] = {
        "experiment": "phase2_45m_adamw_vs_muon_training",
        "benchmark_only": bool(args.benchmark_only),
        "seed": args.seed,
        "config": config.to_dict(),
        "n_params_total": n_total,
        "n_params_non_emb": n_non_emb,
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "checkpoint_steps": checkpoint_steps,
        "hyperparams": {
            "micro_batch_size": args.micro_batch_size,
            "grad_accum": args.grad_accum,
            "adamw_lr": args.adamw_lr,
            "adamw_wd": args.adamw_wd,
            "muon_lr": args.muon_lr,
            "muon_aux_lr": args.muon_aux_lr,
            "muon_wd": args.muon_wd,
            "warmup_frac": args.warmup_frac,
            "min_lr_ratio": args.min_lr_ratio,
            "grad_clip": args.grad_clip,
        },
        "data_meta": data_meta,
        "runs": {},
    }

    for opt_name in opts:
        print(f"\n=== Training {opt_name.upper()} ({total_steps:,} steps) ===", flush=True)
        res = train_one_optimizer(
            opt_name,
            config,
            init_state_dict,
            stream,
            val_input_ids,
            val_targets,
            device,
            total_steps=total_steps,
            grad_accum=args.grad_accum,
            checkpoint_steps=checkpoint_step_set,
            ckpt_dir=args.run_dir / "checkpoints" / opt_name,
            args=args,
            save_checkpoints=(not args.benchmark_only),
        )
        results["runs"][opt_name] = res
        if not args.benchmark_only:
            out_log = args.run_dir / "training_summary.json"
            out_log.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if args.benchmark_only:
        for opt_name, res in results["runs"].items():
            est_160m_min = (160_000_000 / max(res["tokens_per_sec"], 1.0)) / 60.0
            est_200m_min = (200_000_000 / max(res["tokens_per_sec"], 1.0)) / 60.0
            print(
                f"[Benchmark | {opt_name:5s}] {res['tokens_per_sec'] / 1e3:.1f}k tok/s | "
                f"peakVRAM={res['peak_vram_gb']:.2f} GB | "
                f"est 160M tok = {est_160m_min:.1f} min | est 200M tok = {est_200m_min:.1f} min"
            )
    else:
        print(f"\n[Done] Phase 2 training complete -> {args.run_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
