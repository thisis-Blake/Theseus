"""Track 3B: Expert-Packed Specialist MoE Subagents on OLMoE-1B-7B-0924-Instruct.

Tests across 3 practical subagent domains (``code``, ``math``, ``sql``) whether evicting uniform
per-layer cold off-domain experts (25% = 16/64 and 50% = 32/64 per layer, preserving 100% stock
``llama.cpp`` GGUF uniform 64-expert schema) and repacking those slots with Subcluster-Steered
cloned + fine-tuned domain specialists beats:
  1. Intact zero-shot OLMoE-1B-7B (BF16 & INT4 g=64),
  2. Zero-training 25% uniform off-domain muting,
  3. Matched-compute pure-PyTorch LoRA (attention q/k/v/o r=32 + all-64 experts r=4 + router),
  4. Matched-compute In-Place Hot-Expert SFT (16/layer hot experts + router, no packing).

8 Resumable Arms per Domain:
  1. intact_bf16
  2. intact_int4_g64
  3. muted16_zero_train
  4. lora_matched
  5. inplace_hot16_sft
  6. packed16_sft
  7. packed32_subagent_sft
  8. best_packed_int4_g64

Hard invariants:
  - GPU UUID pinning ONLY (RTX 4090 for code & sql; 3090_A for math in parallel).
  - Never touches forbidden 3090_B; verifies >= 19.0 GB free VRAM before loading weights.
  - Peak GPU VRAM < 17 GB via pure-PyTorch CPU-master SlicedExpertCPUAdamW with
    register_post_accumulate_grad_hook offloading (at most 1 layer grad on GPU).
  - Untrained [64 - K] expert slices and frozen attention/embeddings stay bit-for-bit untouched.
  - Zero data leakage across calibration, SFT training, Phase 3 Batch B, and objective test suites.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from datasets import load_dataset  # noqa: E402
from safetensors.torch import safe_open, save_file  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from transformers import AutoTokenizer, OlmoeForCausalLM  # noqa: E402

from head_census.hygiene import (  # noqa: E402
    FORBIDDEN_3090_B_UUID,
    RTX_3090_A_UUID,
    RTX_4090_UUID,
    enforce_hf_home,
)
from head_census.models.olmoe import OLMoEExpertMasker, OLMoELMEvaluator  # noqa: E402
from head_census.tasks.olmoe_tasks import (  # noqa: E402
    _build_unique_chunks,
    build_olmoe_math_splits,
    build_olmoe_prose_splits,
    build_olmoe_python_code_splits,
)
from head_census.tasks.splits import assert_zero_sequence_overlap  # noqa: E402

# Reuse verified Track 3 helpers cleanly (read-only import, never editing Track 3 script)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_track3_olmoe_killtest import (  # noqa: E402
    MODEL_REPO,
    MODEL_REVISION,
    PHASE3_SUMMARY_PATH,
    QUANT_ALL_SUFFIXES,
    _classify_python_error,
    build_gsm8k_fewshot_prompt,
    build_humaneval_prompt,
    compute_weight_footprint_from_param_shapes,
    evaluate_batch_b_metrics,
    execute_humaneval_solution,
    extract_gsm8k_answer,
    extract_humaneval_code,
    fake_quantize_groupwise_asymmetric_int4,
    generate_greedy_batched,
    gsm8k_answers_match,
    is_quantized_param_name,
)

DEFAULT_OUT_DIR = Path("/mnt/backup/models/census-runs/track3b-packed-moe")
MUTABLE_PARAM_SUFFIXES = QUANT_ALL_SUFFIXES + ("mlp.gate.weight",)

DOMAIN_DEFAULT_GPU: dict[str, str] = {
    "code": "4090",
    "math": "3090_a",
    "sql": "4090",
}

GPU_UUID_BY_NAME: dict[str, tuple[str, str]] = {
    "4090": (RTX_4090_UUID, "4090"),
    "3090_a": (RTX_3090_A_UUID, "3090"),
}

ARM_ORDER: tuple[str, ...] = (
    "intact_bf16",
    "intact_int4_g64",
    "muted16_zero_train",
    "lora_matched",
    "inplace_hot16_sft",
    "packed16_sft",
    "packed32_subagent_sft",
    "best_packed_int4_g64",
)


# =============================================================================
# 1. Hardware & Hygiene Guards (UUID-Pinned Leased GPUs ONLY)
# =============================================================================


def resolve_leased_gpu(target_gpu: str, *, min_free_gb: float = 19.0) -> tuple[torch.device, str]:
    """Verify CUDA is pinned exclusively to an approved leased GPU UUID with >= min_free_gb free."""
    key = target_gpu.strip().lower()
    if key not in GPU_UUID_BY_NAME:
        raise ValueError(f"target_gpu must be one of {sorted(GPU_UUID_BY_NAME)}, got {target_gpu!r}")
    expected_uuid, expected_name_substr = GPU_UUID_BY_NAME[key]

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if FORBIDDEN_3090_B_UUID in visible:
        raise RuntimeError(f"Refusing to touch forbidden GPU 3090_B ({FORBIDDEN_3090_B_UUID}).")
    if visible != expected_uuid:
        raise RuntimeError(
            f"Must pin ONLY {key} by exact UUID ({expected_uuid!r}); got CUDA_VISIBLE_DEVICES={visible!r}."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable with CUDA_VISIBLE_DEVICES={visible!r}.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"Expected exactly 1 visible CUDA device ({key}), saw {torch.cuda.device_count()}."
        )
    dev_name = torch.cuda.get_device_name(0)
    if expected_name_substr not in dev_name:
        raise RuntimeError(
            f"Visible GPU 0 is {dev_name!r}, expected substring {expected_name_substr!r} ({key})."
        )
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / 1e9
    total_gb = total_bytes / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"GPU {key} ({expected_uuid}) has only {free_gb:.2f}/{total_gb:.2f} GB free VRAM "
            f"(required >= {min_free_gb:.1f} GB). Stopping safely."
        )
    return torch.device("cuda:0"), expected_uuid


def is_mutable_param_name(name: str) -> bool:
    return any(name == s or name.endswith("." + s) for s in MUTABLE_PARAM_SUFFIXES)


def save_base_mutable_snapshot(model: nn.Module, path: Path) -> None:
    """Save exact BF16 base mutable weights once to safetensors for zero-RAM-overhead restores."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.safetensors")
    tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_mutable_param_name(name):
                tensors[name] = param.detach().to("cpu", copy=True).contiguous()
    save_file(tensors, str(tmp_path))
    os.replace(tmp_path, path)
    del tensors
    gc.collect()


def restore_base_mutable_snapshot_(model: nn.Module, path: Path) -> None:
    """Stream base BF16 weights tensor-by-tensor from safetensors directly into GPU params."""
    param_map = dict(model.named_parameters())
    with torch.no_grad(), safe_open(str(path), framework="pt", device="cpu") as f:
        for name in f.keys():
            if name in param_map:
                p = param_map[name]
                t = f.get_tensor(name)
                p.data.copy_(t.to(dtype=p.dtype))
                del t
    torch.cuda.empty_cache()


def save_packed_delta_checkpoint(
    model: nn.Module,
    trainable_idx_by_layer: dict[int, list[int]],
    path: Path,
) -> None:
    """Save only the trained expert slices + router weights to disk for resumable INT4 check."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.safetensors")
    tensors: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for layer_idx, idxs in trainable_idx_by_layer.items():
            layer = model.model.layers[layer_idx]
            idx_t = torch.as_tensor(idxs, dtype=torch.long, device=layer.mlp.experts.gate_up_proj.device)
            tensors[f"layer.{layer_idx}.indices"] = torch.as_tensor(idxs, dtype=torch.int64)
            tensors[f"layer.{layer_idx}.gate_weight"] = layer.mlp.gate.weight.detach().to("cpu", copy=True).contiguous()
            tensors[f"layer.{layer_idx}.gate_up_proj"] = (
                layer.mlp.experts.gate_up_proj.detach().index_select(0, idx_t).to("cpu").contiguous()
            )
            tensors[f"layer.{layer_idx}.down_proj"] = (
                layer.mlp.experts.down_proj.detach().index_select(0, idx_t).to("cpu").contiguous()
            )
    save_file(tensors, str(tmp_path))
    os.replace(tmp_path, path)
    del tensors
    gc.collect()


def load_packed_delta_checkpoint_(model: nn.Module, path: Path) -> None:
    """Apply saved packed delta checkpoint onto a clean base-restored model."""
    num_layers = len(model.model.layers)
    with torch.no_grad(), safe_open(str(path), framework="pt", device="cpu") as f:
        for layer_idx in range(num_layers):
            layer = model.model.layers[layer_idx]
            idxs = f.get_tensor(f"layer.{layer_idx}.indices").to(dtype=torch.long)
            gw = f.get_tensor(f"layer.{layer_idx}.gate_weight")
            gu = f.get_tensor(f"layer.{layer_idx}.gate_up_proj")
            dn = f.get_tensor(f"layer.{layer_idx}.down_proj")

            dev = layer.mlp.gate.weight.device
            dt = layer.mlp.gate.weight.dtype
            idx_dev = idxs.to(device=dev)
            layer.mlp.gate.weight.data.copy_(gw.to(device=dev, dtype=dt))
            layer.mlp.experts.gate_up_proj.data.index_copy_(0, idx_dev, gu.to(device=dev, dtype=dt))
            layer.mlp.experts.down_proj.data.index_copy_(0, idx_dev, dn.to(device=dev, dtype=dt))
            del idxs, gw, gu, dn, idx_dev


def apply_int4_g64_inplace_(model: nn.Module, *, group_size: int = 64) -> dict[str, Any]:
    """Apply group-wise asymmetric INT4 (g=64) fake quantization in-place (slice-wise for low VRAM)."""
    sq_err_sum = 0.0
    sq_ref_sum = 0.0
    max_abs_err = 0.0
    quantized_tensors = 0
    quantized_params = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not is_quantized_param_name(name):
                continue
            if param.ndim == 3:
                # Quantize 3D expert tensors one expert slice at a time (~16 MB temp vs ~3.5 GB)
                for e in range(int(param.shape[0])):
                    ref_s = param.data[e]
                    q_s = fake_quantize_groupwise_asymmetric_int4(ref_s, group_size=group_size)
                    diff = q_s.float() - ref_s.float()
                    sq_err_sum += float((diff * diff).sum().item())
                    sq_ref_sum += float((ref_s.float() * ref_s.float()).sum().item())
                    max_abs_err = max(max_abs_err, float(diff.abs().max().item()))
                    param.data[e].copy_(q_s)
                    del q_s, diff
            else:
                ref = param.detach()
                q = fake_quantize_groupwise_asymmetric_int4(ref, group_size=group_size)
                diff = q.float() - ref.float()
                sq_err_sum += float((diff * diff).sum().item())
                sq_ref_sum += float((ref.float() * ref.float()).sum().item())
                max_abs_err = max(max_abs_err, float(diff.abs().max().item()))
                param.data.copy_(q)
                del q, diff
            quantized_tensors += 1
            quantized_params += int(param.numel())

    rel_rmse = math.sqrt(sq_err_sum / max(sq_ref_sum, 1e-12)) if quantized_tensors > 0 else 0.0
    snr_db = (
        10.0 * math.log10(sq_ref_sum / max(sq_err_sum, 1e-18))
        if quantized_tensors > 0 and sq_err_sum > 0.0
        else float("inf")
    )
    return {
        "quant_mode": "int4_g64",
        "group_size": group_size,
        "quantized_tensors": quantized_tensors,
        "quantized_params": quantized_params,
        "relative_rmse": round(rel_rmse, 6),
        "sqnr_db": round(snr_db, 3) if math.isfinite(snr_db) else None,
        "max_abs_err": round(max_abs_err, 6),
    }


@contextmanager
def host_ram_heavy_lock(lock_path: Path):
    """Serialize peak-RAM (~48 GiB) packed32 training across concurrent 2-GPU processes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# =============================================================================
# 2. Pure-PyTorch Sliced-Expert CPU-Master FP32 AdamW (< 17 GB Peak GPU VRAM)
# =============================================================================


@dataclass
class _SlicedParamEntry:
    name: str
    param: nn.Parameter
    trainable_idx_gpu: torch.Tensor | None  # (K,) long on param.device, or None for full param
    lr: float
    weight_decay: float
    master_w: torch.Tensor  # CPU float32
    exp_avg: torch.Tensor  # CPU float32
    exp_avg_sq: torch.Tensor  # CPU float32
    grad_buf: torch.Tensor  # CPU float32
    hook_handle: torch.utils.hooks.RemovableHandle | None = None


class SlicedExpertCPUAdamW:
    """Exact decoupled FP32 AdamW living in CPU RAM for [K, ...] expert slices + router gates.

    Attaches ``register_post_accumulate_grad_hook`` to each tracked GPU parameter so that as soon
    as a layer finishes backward, its trainable slice gradient is extracted to CPU float32 and
    ``param.grad`` is immediately cleared to ``None`` (keeping at most ~1 layer of grad on GPU).
    Untrained [64 - K, ...] expert slices are NEVER written to and remain bit-for-bit identical.
    """

    def __init__(
        self,
        model: OlmoeForCausalLM,
        trainable_idx_by_layer: dict[int, Sequence[int]],
        *,
        lr_experts: float = 1e-4,
        lr_router: float = 2e-4,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.model = model
        self.betas = betas
        self.eps = eps
        self.max_grad_norm = max_grad_norm
        self.step_count = 0
        self.entries: list[_SlicedParamEntry] = []

        # Freeze entire model first
        for p in model.parameters():
            p.requires_grad_(False)

        num_layers = len(model.model.layers)
        for layer_idx in range(num_layers):
            layer = model.model.layers[layer_idx]
            # 1. Router gate.weight (full tensor, small: (64, 2048))
            gate_w = layer.mlp.gate.weight
            gate_w.requires_grad_(True)
            self._register_entry(
                name=f"layers.{layer_idx}.mlp.gate.weight",
                param=gate_w,
                trainable_idx=None,
                lr=lr_router,
                weight_decay=weight_decay,
            )

            # 2. Expert slices [K, ...] for gate_up_proj and down_proj
            idxs = [int(i) for i in trainable_idx_by_layer[layer_idx]]
            if not idxs:
                continue
            gu = layer.mlp.experts.gate_up_proj
            dn = layer.mlp.experts.down_proj
            gu.requires_grad_(True)
            dn.requires_grad_(True)

            self._register_entry(
                name=f"layers.{layer_idx}.mlp.experts.gate_up_proj",
                param=gu,
                trainable_idx=idxs,
                lr=lr_experts,
                weight_decay=weight_decay,
            )
            self._register_entry(
                name=f"layers.{layer_idx}.mlp.experts.down_proj",
                param=dn,
                trainable_idx=idxs,
                lr=lr_experts,
                weight_decay=weight_decay,
            )

    def _register_entry(
        self,
        *,
        name: str,
        param: nn.Parameter,
        trainable_idx: list[int] | None,
        lr: float,
        weight_decay: float,
    ) -> None:
        if trainable_idx is not None:
            idx_gpu = torch.as_tensor(trainable_idx, dtype=torch.long, device=param.device)
            master_w = param.detach().index_select(0, idx_gpu).to(device="cpu", dtype=torch.float32).contiguous()
        else:
            idx_gpu = None
            master_w = param.detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()

        exp_avg = torch.zeros_like(master_w)
        exp_avg_sq = torch.zeros_like(master_w)
        grad_buf = torch.zeros_like(master_w)

        entry = _SlicedParamEntry(
            name=name,
            param=param,
            trainable_idx_gpu=idx_gpu,
            lr=lr,
            weight_decay=weight_decay,
            master_w=master_w,
            exp_avg=exp_avg,
            exp_avg_sq=exp_avg_sq,
            grad_buf=grad_buf,
        )

        def _post_accum_hook(p: torch.Tensor, _entry: _SlicedParamEntry = entry) -> None:
            if p.grad is None:
                return
            if _entry.trainable_idx_gpu is not None:
                g_cpu = (
                    p.grad.detach()
                    .index_select(0, _entry.trainable_idx_gpu)
                    .to(device="cpu", dtype=torch.float32)
                )
            else:
                g_cpu = p.grad.detach().to(device="cpu", dtype=torch.float32)
            _entry.grad_buf.add_(g_cpu)
            del g_cpu
            # Immediately release GPU .grad buffer so at most 1 layer grad resides on GPU
            p.grad = None

        entry.hook_handle = param.register_post_accumulate_grad_hook(_post_accum_hook)
        self.entries.append(entry)

    def zero_grad(self) -> None:
        for e in self.entries:
            e.grad_buf.zero_()
            e.param.grad = None

    def step(self, *, lr_scale: float = 1.0) -> float:
        """Apply global grad-norm clip and decoupled FP32 AdamW update; copy BF16 slices to GPU."""
        self.step_count += 1
        t = self.step_count
        beta1, beta2 = self.betas
        bc1 = 1.0 - (beta1**t)
        bc2_sqrt = math.sqrt(1.0 - (beta2**t))

        # 1. Exact global L2 grad norm across all tracked slices (zero large temporary allocations)
        total_norm_sq = 0.0
        for e in self.entries:
            n = float(torch.linalg.vector_norm(e.grad_buf).item())
            total_norm_sq += n * n
        total_norm = math.sqrt(total_norm_sq)

        clip_coef = 1.0
        if self.max_grad_norm > 0.0 and total_norm > self.max_grad_norm:
            clip_coef = self.max_grad_norm / (total_norm + 1e-6)

        # 2. Layer-by-layer decoupled AdamW in CPU FP32 + slice-only GPU copy-back
        with torch.no_grad():
            for e in self.entries:
                lr = e.lr * lr_scale
                g = e.grad_buf
                if clip_coef < 1.0:
                    g.mul_(clip_coef)

                if e.weight_decay > 0.0 and lr > 0.0:
                    e.master_w.mul_(1.0 - lr * e.weight_decay)

                e.exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                e.exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                denom = e.exp_avg_sq.sqrt()
                denom.div_(bc2_sqrt).add_(self.eps)
                e.master_w.addcdiv_(e.exp_avg, denom, value=-(lr / bc1))
                del denom

                # Copy updated weights back to GPU without touching untrained slices
                if e.trainable_idx_gpu is not None:
                    updated_gpu = e.master_w.to(device=e.param.device, dtype=e.param.dtype)
                    e.param.data.index_copy_(0, e.trainable_idx_gpu, updated_gpu)
                    del updated_gpu
                else:
                    e.param.data.copy_(e.master_w.to(device=e.param.device, dtype=e.param.dtype))

                e.grad_buf.zero_()

        return total_norm

    def close(self) -> None:
        """Remove all post-accumulate hooks and free CPU optimizer buffers."""
        for e in self.entries:
            if e.hook_handle is not None:
                e.hook_handle.remove()
                e.hook_handle = None
            e.param.grad = None
        self.entries.clear()
        gc.collect()


def cosine_warmup_lr_scale(step: int, total_steps: int, *, warmup_frac: float = 0.10) -> float:
    """10% linear warmup followed by cosine decay to 0.0."""
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_switch_load_balancing_loss(
    router_logits: Sequence[torch.Tensor],
    *,
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact per-layer Switch Transformer load-balancing loss averaged across layers."""
    losses: list[torch.Tensor] = []
    flat_mask = (
        attention_mask.reshape(-1).to(dtype=torch.float32) if attention_mask is not None else None
    )
    for logits in router_logits:
        probs = F.softmax(logits.float(), dim=-1)
        _, top_idx = torch.topk(probs, top_k, dim=-1)
        one_hot = F.one_hot(top_idx, num_classes=num_experts).to(dtype=torch.float32)
        if flat_mask is not None:
            m = flat_mask.to(device=logits.device)
            denom = m.sum().clamp_min(1.0)
            f_e = (one_hot.sum(dim=1) * m.unsqueeze(-1)).sum(dim=0) / (denom * float(top_k))
            p_e = (probs * m.unsqueeze(-1)).sum(dim=0) / denom
        else:
            n_tok = float(logits.shape[0])
            f_e = one_hot.sum(dim=(0, 1)) / (n_tok * float(top_k))
            p_e = probs.mean(dim=0)
        losses.append(float(num_experts) * torch.sum(f_e * p_e))
    return torch.stack(losses).mean()


# =============================================================================
# 3. Step-0 Subcluster-Steered Expert Packing (Uniform K/layer, Stock GGUF)
# =============================================================================


def rank_layer_hot_and_cold(
    selection_rates: np.ndarray, k: int
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Uniform per-layer ranking: top-K hottest and bottom-K coldest experts per layer."""
    rates = np.asarray(selection_rates, dtype=np.float64)
    if rates.ndim != 2:
        raise ValueError(f"Expected 2D selection_rates (L, E), got {rates.shape}")
    num_layers, num_experts = rates.shape
    if not (1 <= k <= num_experts // 2):
        raise ValueError(f"k={k} must be in [1, {num_experts // 2}]")

    hot_k: dict[int, list[int]] = {}
    cold_k: dict[int, list[int]] = {}
    for l_idx in range(num_layers):
        row = rates[l_idx]
        # Deterministic descending sort (tie-break by ascending expert id)
        desc = np.lexsort((np.arange(num_experts, dtype=np.int64), -row))
        hot_k[l_idx] = [int(x) for x in desc[:k]]
        # Bottom-K coldest (ordered coldest first)
        cold_k[l_idx] = [int(x) for x in desc[-k:][::-1]]
        assert len(set(hot_k[l_idx]) & set(cold_k[l_idx])) == 0
    return hot_k, cold_k


def build_uniform_muted_mask(
    cold_k: dict[int, list[int]], num_layers: int, num_experts: int
) -> np.ndarray:
    """Binary 1D mask (L*E,) with uniform cold_k[l] set to 0 and all other experts set to 1."""
    grid = np.ones((num_layers, num_experts), dtype=np.int8)
    for l_idx, colds in cold_k.items():
        for c in colds:
            grid[l_idx, c] = 0
    return grid.reshape(-1)


@torch.no_grad()
def _collect_pre_moe_hidden_and_routing(
    model: OlmoeForCausalLM,
    batch_ids: torch.Tensor,
    *,
    micro_batch_size: int = 8,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Collect per-layer pre-MoE hidden states (CPU bf16) and top-k indices (CPU int16)."""
    device = next(model.parameters()).device
    num_layers = len(model.model.layers)
    hidden_chunks: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    index_chunks: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(l_idx: int):
        def hook(_mod, args, output):
            h = args[0]  # (N, D)
            _logits, _scores, top_idx = output
            hidden_chunks[l_idx].append(h.detach().to(device="cpu", dtype=torch.bfloat16))
            index_chunks[l_idx].append(top_idx.detach().to(device="cpu", dtype=torch.int16))

        return hook

    try:
        for l_idx in range(num_layers):
            handles.append(model.model.layers[l_idx].mlp.gate.register_forward_hook(make_hook(l_idx)))
        bsz = int(batch_ids.shape[0])
        for b0 in range(0, bsz, micro_batch_size):
            sub = batch_ids[b0 : b0 + micro_batch_size].to(device)
            _ = model.model(input_ids=sub, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    hidden_per_layer = [torch.cat(chunks, dim=0) for chunks in hidden_chunks]
    index_per_layer = [torch.cat(chunks, dim=0) for chunks in index_chunks]
    return hidden_per_layer, index_per_layer


def _top_principal_direction(
    h_p: torch.Tensor, w_p: torch.Tensor, rng: torch.Generator
) -> torch.Tensor:
    """Compute top unit principal direction v1 of centered H_{l,p}, deterministically oriented."""
    dim = int(w_p.shape[0])
    if h_p.shape[0] < 2:
        # Fallback for tiny synthetic edge case where a hot expert saw < 2 tokens
        rand_v = torch.randn(dim, generator=rng, dtype=torch.float32)
        w_unit = F.normalize(w_p.float(), dim=0, eps=1e-8)
        rand_v = rand_v - torch.dot(rand_v, w_unit) * w_unit
        return F.normalize(rand_v, dim=0, eps=1e-8)

    h_c = h_p.float() - h_p.float().mean(dim=0, keepdim=True)
    if float(h_c.abs().max().item()) < 1e-8:
        rand_v = torch.randn(dim, generator=rng, dtype=torch.float32)
        return F.normalize(rand_v, dim=0, eps=1e-8)

    if min(h_c.shape[0], h_c.shape[1]) <= 128:
        _, _, vh = torch.linalg.svd(h_c, full_matrices=False)
        v1 = vh[0]
    else:
        # Fast GPU/CPU low-rank PCA (exact top right singular vector)
        _, _, v = torch.pca_lowrank(h_c, q=min(4, min(h_c.shape) - 1), center=False, niter=5)
        v1 = v[:, 0]

    v1 = F.normalize(v1.float(), dim=0, eps=1e-8)
    # Deterministic sign orientation: positive dot with w_p (or positive max-abs entry)
    dot = float(torch.dot(v1, w_p.float()).item())
    if abs(dot) > 1e-7:
        if dot < 0.0:
            v1 = -v1
    else:
        max_i = int(v1.abs().argmax().item())
        if float(v1[max_i].item()) < 0.0:
            v1 = -v1
    return v1


@torch.no_grad()
def measure_batch_ce_and_routing_share(
    model: OlmoeForCausalLM,
    batch_ids: torch.Tensor,
    packed_idx_by_layer: dict[int, Sequence[int]],
    *,
    micro_batch_size: int = 8,
) -> dict[str, Any]:
    """Measure exact Batch-A CE loss and % of top-k selections won by tracked slots."""
    device = next(model.parameters()).device
    num_layers = len(model.model.layers)
    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)
    counts = torch.zeros((num_layers, num_experts), dtype=torch.int64)
    total_tokens_routing = 0
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(l_idx: int):
        def hook(_mod, _args, output):
            _logits, _scores, top_idx = output
            flat = top_idx.reshape(-1)
            valid = flat[flat < num_experts]
            counts[l_idx] += torch.bincount(valid, minlength=num_experts).cpu()

        return hook

    total_nll = 0.0
    total_lm_tokens = 0
    try:
        for l_idx in range(num_layers):
            handles.append(model.model.layers[l_idx].mlp.gate.register_forward_hook(make_hook(l_idx)))
        bsz = int(batch_ids.shape[0])
        for b0 in range(0, bsz, micro_batch_size):
            sub = batch_ids[b0 : b0 + micro_batch_size].to(device)
            out = model.model(input_ids=sub, use_cache=False)
            hidden = out.last_hidden_state[:, :-1, :]
            logits = model.lm_head(hidden).float()
            targets = sub[:, 1:].contiguous()
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum"
            )
            total_nll += float(nll.item())
            total_lm_tokens += int(targets.numel())
            total_tokens_routing += int(sub.numel())
            del sub, out, hidden, logits, targets, nll
    finally:
        for h in handles:
            h.remove()

    rates = counts.numpy().astype(np.float64) / float(max(1, total_tokens_routing))
    total_topk_slots = float(max(1, total_tokens_routing) * top_k)

    per_layer_share_pct: list[float] = []
    all_packed_rates: list[float] = []
    zero_hit_slots = 0
    for l_idx in range(num_layers):
        p_idxs = [int(i) for i in packed_idx_by_layer[l_idx]]
        layer_packed_hits = int(counts[l_idx, p_idxs].sum().item()) if p_idxs else 0
        per_layer_share_pct.append(round(100.0 * layer_packed_hits / total_topk_slots, 3))
        for idx in p_idxs:
            r = float(rates[l_idx, idx])
            all_packed_rates.append(r)
            if counts[l_idx, idx].item() == 0:
                zero_hit_slots += 1

    ce_loss = total_nll / float(max(1, total_lm_tokens))
    return {
        "batch_a_ce_loss": round(ce_loss, 5),
        "batch_a_ppl": round(math.exp(min(ce_loss, 30.0)), 4),
        "packed_topk_share_pct": round(float(np.mean(per_layer_share_pct)), 3),
        "packed_topk_share_by_layer_pct": per_layer_share_pct,
        "packed_slot_hit_rate_mean_pct": round(100.0 * float(np.mean(all_packed_rates)), 3)
        if all_packed_rates
        else 0.0,
        "packed_slot_hit_rate_min_pct": round(100.0 * float(np.min(all_packed_rates)), 3)
        if all_packed_rates
        else 0.0,
        "packed_slot_hit_rate_max_pct": round(100.0 * float(np.max(all_packed_rates)), 3)
        if all_packed_rates
        else 0.0,
        "zero_hit_packed_slots": zero_hit_slots,
        "total_tracked_slots": len(all_packed_rates),
    }


@torch.no_grad()
def pack_cold_experts_from_hot_(
    model: OlmoeForCausalLM,
    batch_a_ids: torch.Tensor,
    selection_rates: np.ndarray,
    *,
    k_pack: int,
    noise_scale: float = 0.01,
    down_proj_scale: float = 1.0,
    steer_alpha: float = 0.15,
    target_hit_rate: float | None = None,
    micro_batch_size: int = 8,
    seed: int = 20261220,
) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[str, Any]]:
    """Step-0 Smooth-Blended Expert Packing (in-place, preserving exact 64-expert GGUF shapes).

    For each layer l and pair (p = hot_k[l][j], c = cold_k[l][j]):
      1. Compute top unit principal direction v1 of centered pre-MoE hidden states H_{l,p}.
      2. gate_up_proj[c] = gate_up_proj[p] + 0.01 * std(gate_up_proj[p]) * noise
      3. down_proj[c] = down_proj_scale * down_proj[p]  (default 1.0 = full-strength clone)
      4. Calibrate affine blend alpha_c in [0, 1] along
           w_c(alpha) = (1 - alpha) * w_c_orig + alpha * (||w_p|| * normalize(normalize(w_p) + steer_alpha * v1))
         so slot c enters top-k smoothly at ~target_hit_rate even when top-k router thresholds are
         negative (preventing step-0 top-k flooding and keeping dCE ~+0.05 nats).
    """
    device = next(model.parameters()).device
    num_layers = len(model.model.layers)
    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)

    # Default target hit rate: ~8% per packed slot (~16% total share for K=16 on 64E/top-8),
    # scaled proportionally for synthetic models so all packed slots start alive with tiny dCE.
    if target_hit_rate is None:
        uniform_rate = float(top_k) / float(num_experts)
        target_hit_rate = min(0.35, uniform_rate * (0.64 if k_pack <= num_experts // 4 else 0.56))

    hot_k, cold_k = rank_layer_hot_and_cold(selection_rates, k_pack)

    # Measure intact Batch-A CE before packing
    intact_diag = measure_batch_ce_and_routing_share(
        model, batch_a_ids, cold_k, micro_batch_size=micro_batch_size
    )

    # Single forward pass over Batch A to capture pre-MoE hidden states & intact top-k routing
    hidden_per_layer, index_per_layer = _collect_pre_moe_hidden_and_routing(
        model, batch_a_ids, micro_batch_size=micro_batch_size
    )

    cpu_rng = torch.Generator(device="cpu").manual_seed(seed)
    scale_ratios: list[float] = []
    cal_hit_rates: list[float] = []

    for l_idx in range(num_layers):
        layer = model.model.layers[l_idx]
        gate_w = layer.mlp.gate.weight  # (E, D)
        gu_w = layer.mlp.experts.gate_up_proj  # (E, 2*I, D)
        dn_w = layer.mlp.experts.down_proj  # (E, D, I)

        H_l = hidden_per_layer[l_idx].to(device=device, dtype=torch.float32)  # (T, D)
        idx_l = index_per_layer[l_idx].to(device=device, dtype=torch.long)  # (T, top_k)
        T = int(H_l.shape[0])

        W_orig = gate_w.detach().float().clone()  # (E, D)
        W_new = W_orig.clone()
        orig_norms = W_orig.norm(dim=-1).clamp_min(1e-6)  # (E,)

        # Build steered target vectors & copy full-strength expert weights
        w_target_by_c: dict[int, torch.Tensor] = {}
        p_norm_by_c: dict[int, float] = {}
        cold_list = cold_k[l_idx]
        hot_list = hot_k[l_idx]

        for p, c in zip(hot_list, cold_list, strict=True):
            mask_p = (idx_l == p).any(dim=-1)
            h_p = H_l[mask_p]
            w_p = W_orig[p]
            v1 = _top_principal_direction(h_p, w_p, cpu_rng).to(device=device)

            # Clone gate_up_proj with small symmetry-breaking noise
            gu_p = gu_w.data[p].float()
            gu_std = float(gu_p.std().item())
            noise = torch.randn(gu_p.shape, generator=cpu_rng, dtype=torch.float32).to(device=device)
            gu_w.data[c].copy_((gu_p + noise_scale * gu_std * noise).to(dtype=gu_w.dtype))
            del gu_p, noise

            # Clone down_proj (full strength by default so packed slots do not dilute top-k)
            dn_w.data[c].copy_((down_proj_scale * dn_w.data[p].float()).to(dtype=dn_w.dtype))

            w_p_unit = F.normalize(w_p, dim=0, eps=1e-8)
            u_c = F.normalize(w_p_unit + steer_alpha * v1, dim=0, eps=1e-8)
            p_norm = float(orig_norms[p].item())
            p_norm_by_c[c] = p_norm
            w_target_by_c[c] = p_norm * u_c
            W_new[c] = 0.5 * W_orig[c] + 0.5 * w_target_by_c[c]

        # Calibrate affine blend alpha_c in [0.0, 1.0] against live E-way top-k on Batch A
        W_cold_orig = torch.stack([W_orig[c] for c in cold_list], dim=0)  # (K, D)
        W_cold_targ = torch.stack([w_target_by_c[c] for c in cold_list], dim=0)  # (K, D)
        D_orig = H_l @ W_cold_orig.T  # (T, K)
        D_targ = H_l @ W_cold_targ.T  # (T, K)

        cold_set = set(cold_list)
        surv_idx = [e for e in range(num_experts) if e not in cold_set]
        surv_logits = H_l @ W_orig[surv_idx].T  # (T, E - K)
        surv_topk_thresh = torch.topk(surv_logits, k=min(top_k, len(surv_idx)), dim=-1).values[:, -1]

        alpha_map: dict[int, float] = {}
        for j, c in enumerate(cold_list):
            d0 = D_orig[:, j]
            d1 = D_targ[:, j]
            lo, hi = 0.0, 1.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                hit = float((((1.0 - mid) * d0 + mid * d1) > surv_topk_thresh).float().mean().item())
                if hit < target_hit_rate:
                    lo = mid
                else:
                    hi = mid
            alpha_map[c] = 0.5 * (lo + hi)
            W_new[c] = (1.0 - alpha_map[c]) * W_orig[c] + alpha_map[c] * w_target_by_c[c]

        # Joint refinement passes (accounts for mutual competition among all K packed slots)
        lo_map = {c: 0.0 for c in cold_list}
        hi_map = {c: 1.0 for c in cold_list}
        for _iter in range(14):
            full_logits = H_l @ W_new.T  # (T, E)
            top_idx_now = torch.topk(full_logits, k=top_k, dim=-1).indices  # (T, top_k)
            counts_now = torch.bincount(top_idx_now.reshape(-1), minlength=num_experts)
            for c in cold_list:
                hr = float(counts_now[c].item()) / float(T)
                if hr < target_hit_rate:
                    lo_map[c] = alpha_map[c]
                else:
                    hi_map[c] = alpha_map[c]
                alpha_map[c] = 0.5 * (lo_map[c] + hi_map[c])
                W_new[c] = (1.0 - alpha_map[c]) * W_orig[c] + alpha_map[c] * w_target_by_c[c]

        # Finalize router weights for layer l
        gate_w.data.copy_(W_new.to(dtype=gate_w.dtype))

        # Record layer calibration diagnostics
        final_logits = H_l @ W_new.T
        final_top = torch.topk(final_logits, k=top_k, dim=-1).indices
        final_counts = torch.bincount(final_top.reshape(-1), minlength=num_experts)
        for c in cold_list:
            scale_ratios.append(float(W_new[c].norm().item()) / max(p_norm_by_c[c], 1e-6))
            cal_hit_rates.append(float(final_counts[c].item()) / float(T))

        del H_l, idx_l, W_orig, W_new, W_cold_orig, W_cold_targ, D_orig, D_targ, surv_logits, final_logits

    del hidden_per_layer, index_per_layer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # True end-to-end step-0 Batch-A CE & routing share after packing all layers
    step0_diag = measure_batch_ce_and_routing_share(
        model, batch_a_ids, cold_k, micro_batch_size=micro_batch_size
    )
    step0_diag["intact_batch_a_ce_loss"] = intact_diag["batch_a_ce_loss"]
    step0_diag["step0_ce_delta_nats"] = round(
        step0_diag["batch_a_ce_loss"] - intact_diag["batch_a_ce_loss"], 5
    )
    step0_diag["target_hit_rate_pct"] = round(100.0 * target_hit_rate, 2)
    step0_diag["calibrated_local_hit_rate_mean_pct"] = round(100.0 * float(np.mean(cal_hit_rates)), 2)
    step0_diag["mean_scale_ratio_vs_parent"] = round(float(np.mean(scale_ratios)), 4)

    return hot_k, cold_k, step0_diag


# =============================================================================
# 4. Pure-PyTorch Attention + 3D-Expert LoRA (Matched Compute Baseline)
# =============================================================================


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA wrapper around nn.Linear with exact merge_into_base_()."""

    def __init__(self, base: nn.Linear, *, r: int = 32, alpha: float = 64.0, seed: int = 0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=torch.float32))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.empty((self.r, base.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
        self.lora_A.data.copy_(a_init.to(device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        dt = x.dtype
        delta = F.linear(F.linear(x, self.lora_A.to(dt)), self.lora_B.to(dt)) * self.scaling
        return base_out + delta

    @torch.no_grad()
    def merge_into_base_(self) -> nn.Linear:
        delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base.weight.data.copy_(
            (self.base.weight.data.float() + delta_w).to(self.base.weight.dtype)
        )
        return self.base


class LoRAOlmoeExperts(nn.Module):
    """Pure-PyTorch per-expert LoRA wrapper for fused 3D OlmoeExperts (gate_up_proj + down_proj)."""

    def __init__(self, base_experts: nn.Module, *, r: int = 4, alpha: float = 8.0, seed: int = 0) -> None:
        super().__init__()
        self.base = base_experts
        self.base.gate_up_proj.requires_grad_(False)
        self.base.down_proj.requires_grad_(False)

        self.num_experts = int(base_experts.num_experts)
        self.hidden_dim = int(base_experts.hidden_dim)
        self.intermediate_dim = int(base_experts.intermediate_dim)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)

        dev = base_experts.gate_up_proj.device
        self.gu_lora_A = nn.Parameter(
            torch.empty((self.num_experts, self.r, self.hidden_dim), device=dev, dtype=torch.float32)
        )
        self.gu_lora_B = nn.Parameter(
            torch.zeros((self.num_experts, 2 * self.intermediate_dim, self.r), device=dev, dtype=torch.float32)
        )
        self.dn_lora_A = nn.Parameter(
            torch.empty((self.num_experts, self.r, self.intermediate_dim), device=dev, dtype=torch.float32)
        )
        self.dn_lora_B = nn.Parameter(
            torch.zeros((self.num_experts, self.hidden_dim, self.r), device=dev, dtype=torch.float32)
        )

        gen = torch.Generator(device="cpu").manual_seed(seed)
        gu_init = torch.empty((self.num_experts, self.r, self.hidden_dim), dtype=torch.float32)
        dn_init = torch.empty((self.num_experts, self.r, self.intermediate_dim), dtype=torch.float32)
        for e in range(self.num_experts):
            nn.init.kaiming_uniform_(gu_init[e], a=math.sqrt(5), generator=gen)
            nn.init.kaiming_uniform_(dn_init[e], a=math.sqrt(5), generator=gen)
        self.gu_lora_A.data.copy_(gu_init.to(device=dev))
        self.dn_lora_A.data.copy_(dn_init.to(device=dev))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        dt = hidden_states.dtype
        for expert_idx in expert_hit:
            e = expert_idx[0]
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]

            gu_base = F.linear(current_state, self.base.gate_up_proj[e])
            gu_lora = (
                F.linear(
                    F.linear(current_state, self.gu_lora_A[e].to(dt)),
                    self.gu_lora_B[e].to(dt),
                )
                * self.scaling
            )
            gate, up = (gu_base + gu_lora).chunk(2, dim=-1)
            act = self.base.act_fn(gate) * up

            dn_base = F.linear(act, self.base.down_proj[e])
            dn_lora = (
                F.linear(
                    F.linear(act, self.dn_lora_A[e].to(dt)),
                    self.dn_lora_B[e].to(dt),
                )
                * self.scaling
            )
            out = (dn_base + dn_lora) * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states

    @torch.no_grad()
    def merge_into_base_(self) -> nn.Module:
        for e in range(self.num_experts):
            delta_gu = (self.gu_lora_B[e].float() @ self.gu_lora_A[e].float()) * self.scaling
            self.base.gate_up_proj.data[e].copy_(
                (self.base.gate_up_proj.data[e].float() + delta_gu).to(self.base.gate_up_proj.dtype)
            )
            delta_dn = (self.dn_lora_B[e].float() @ self.dn_lora_A[e].float()) * self.scaling
            self.base.down_proj.data[e].copy_(
                (self.base.down_proj.data[e].float() + delta_dn).to(self.base.down_proj.dtype)
            )
        return self.base


def attach_olmoe_lora_(
    model: OlmoeForCausalLM,
    *,
    attn_r: int = 32,
    attn_alpha: float = 64.0,
    expert_r: int = 4,
    expert_alpha: float = 8.0,
    seed: int = 20261220,
) -> list[nn.Parameter]:
    """Attach LoRA to all layers' q/k/v/o + all experts + unfreeze router gate.weight."""
    for p in model.parameters():
        p.requires_grad_(False)

    trainable: list[nn.Parameter] = []
    for l_idx, layer in enumerate(model.model.layers):
        for p_idx, proj_name in enumerate(("q_proj", "k_proj", "v_proj", "o_proj")):
            orig = getattr(layer.self_attn, proj_name)
            wrapped = LoRALinear(
                orig,
                r=attn_r,
                alpha=attn_alpha,
                seed=seed + l_idx * 100 + p_idx,
            )
            setattr(layer.self_attn, proj_name, wrapped)
            trainable.extend([wrapped.lora_A, wrapped.lora_B])

        exp_wrap = LoRAOlmoeExperts(
            layer.mlp.experts,
            r=expert_r,
            alpha=expert_alpha,
            seed=seed + l_idx * 100 + 50,
        )
        layer.mlp.experts = exp_wrap
        trainable.extend(
            [exp_wrap.gu_lora_A, exp_wrap.gu_lora_B, exp_wrap.dn_lora_A, exp_wrap.dn_lora_B]
        )

        layer.mlp.gate.weight.requires_grad_(True)
        trainable.append(layer.mlp.gate.weight)

    return trainable


@torch.no_grad()
def merge_and_unwrap_olmoe_lora_(model: OlmoeForCausalLM) -> None:
    """Merge all LoRA weights into base tensors and unwrap modules for clean unhooked eval."""
    for layer in model.model.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name)
            if isinstance(mod, LoRALinear):
                setattr(layer.self_attn, proj_name, mod.merge_into_base_())
        if isinstance(layer.mlp.experts, LoRAOlmoeExperts):
            layer.mlp.experts = layer.mlp.experts.merge_into_base_()


# =============================================================================
# 5. Chat-Template SFT Dataset Collation & Matched-Compute Training Loops
# =============================================================================


@dataclass(frozen=True)
class SFTExample:
    input_ids: list[int]
    labels: list[int]


def build_chat_sft_example(
    tokenizer,
    user_msg: str,
    assistant_msg: str,
    *,
    max_seq_len: int = 384,
) -> SFTExample | None:
    """Format (user, assistant) via OLMoE chat template and mask prompt tokens strictly to -100."""
    prompt_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    resp_ids = tokenizer.encode(assistant_msg.strip(), add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        resp_ids = resp_ids + [int(tokenizer.eos_token_id)]

    if not resp_ids or len(prompt_ids) >= max_seq_len - 8:
        return None

    full_ids = (prompt_ids + resp_ids)[:max_seq_len]
    labels = ([-100] * len(prompt_ids) + resp_ids)[:max_seq_len]
    # Ensure at least 4 supervised assistant tokens remain
    if sum(1 for x in labels if x != -100) < 4:
        return None
    return SFTExample(input_ids=full_ids, labels=labels)


def collate_sft_batch(
    examples: Sequence[SFTExample],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ex.input_ids) for ex in examples)
    bsz = len(examples)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, ex in enumerate(examples):
        L = len(ex.input_ids)
        input_ids[i, :L] = torch.as_tensor(ex.input_ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.as_tensor(ex.labels, dtype=torch.long)
    return input_ids.to(device), attention_mask.to(device), labels.to(device)


@contextmanager
def _training_mode_with_ckpt(model: OlmoeForCausalLM):
    """Enable gradient checkpointing (use_reentrant=False), disable cache, ensure input grads."""
    prev_use_cache = bool(getattr(model.config, "use_cache", True))
    prev_aux_coef = float(getattr(model, "router_aux_loss_coef", 0.0))
    model.config.use_cache = False
    model.router_aux_loss_coef = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    def _make_inputs_require_grad(_mod, _inp, output):
        if isinstance(output, torch.Tensor) and not output.requires_grad:
            output.requires_grad_(True)

    emb_handle = model.model.embed_tokens.register_forward_hook(_make_inputs_require_grad)
    try:
        yield
    finally:
        emb_handle.remove()
        model.gradient_checkpointing_disable()
        model.config.use_cache = prev_use_cache
        model.router_aux_loss_coef = prev_aux_coef
        model.eval()


def train_sliced_experts_sft(
    model: OlmoeForCausalLM,
    examples: Sequence[SFTExample],
    trainable_idx_by_layer: dict[int, Sequence[int]],
    *,
    pad_token_id: int,
    num_steps: int = 160,
    micro_batch: int = 2,
    grad_accum: int = 8,
    lr_experts: float = 1e-4,
    lr_router: float = 2e-4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    lb_loss_coef: float = 0.0,
    log_every: int = 20,
) -> dict[str, Any]:
    """Train [K, ...] expert slices + router gates with SlicedExpertCPUAdamW."""
    device = next(model.parameters()).device
    eff_batch = micro_batch * grad_accum
    needed = num_steps * eff_batch
    if len(examples) < needed:
        raise ValueError(f"Need >= {needed} SFT examples, got {len(examples)}.")

    num_experts = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optimizer = SlicedExpertCPUAdamW(
        model,
        trainable_idx_by_layer,
        lr_experts=lr_experts,
        lr_router=lr_router,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
    )

    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    try:
        with _training_mode_with_ckpt(model):
            for step in range(num_steps):
                optimizer.zero_grad()
                step_ce = 0.0
                step_lb = 0.0
                base_idx = step * eff_batch
                for m in range(grad_accum):
                    mb_ex = examples[base_idx + m * micro_batch : base_idx + (m + 1) * micro_batch]
                    input_ids, attention_mask, labels = collate_sft_batch(
                        mb_ex, pad_token_id=pad_token_id, device=device
                    )
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        use_cache=False,
                        output_router_logits=(lb_loss_coef > 0.0),
                    )
                    ce_loss = out.loss
                    total_loss = ce_loss
                    lb_val = 0.0
                    if lb_loss_coef > 0.0 and out.router_logits is not None:
                        lb_loss = compute_switch_load_balancing_loss(
                            out.router_logits,
                            num_experts=num_experts,
                            top_k=top_k,
                            attention_mask=attention_mask,
                        )
                        total_loss = ce_loss + lb_loss_coef * lb_loss
                        lb_val = float(lb_loss.detach().item())

                    step_ce += float(ce_loss.detach().item()) / float(grad_accum)
                    step_lb += lb_val / float(grad_accum)
                    (total_loss / float(grad_accum)).backward()
                    del input_ids, attention_mask, labels, out, ce_loss, total_loss

                lr_scale = cosine_warmup_lr_scale(step, num_steps)
                grad_norm = optimizer.step(lr_scale=lr_scale)

                if (step + 1) == 1 or (step + 1) % log_every == 0 or (step + 1) == num_steps:
                    rec = {
                        "step": step + 1,
                        "ce_loss": round(step_ce, 4),
                        "lb_loss": round(step_lb, 4),
                        "grad_norm": round(grad_norm, 4),
                        "lr_experts": round(lr_experts * lr_scale, 7),
                    }
                    curve.append(rec)
                    print(
                        f"    [Train step {step + 1:3d}/{num_steps}] ce={step_ce:.4f} "
                        f"lb={step_lb:.4f} gnorm={grad_norm:.3f} lr={lr_experts * lr_scale:.2e}",
                        flush=True,
                    )
    finally:
        optimizer.close()
        for p in model.parameters():
            p.requires_grad_(False)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    peak_res_gb = torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else 0.0
    return {
        "num_steps": num_steps,
        "effective_batch": eff_batch,
        "lb_loss_coef": lb_loss_coef,
        "train_seconds": round(elapsed, 2),
        "peak_vram_allocated_gb": round(peak_alloc_gb, 3),
        "peak_vram_reserved_gb": round(peak_res_gb, 3),
        "loss_curve": curve,
    }


def train_lora_matched_sft(
    model: OlmoeForCausalLM,
    examples: Sequence[SFTExample],
    *,
    pad_token_id: int,
    num_steps: int = 160,
    micro_batch: int = 2,
    grad_accum: int = 8,
    attn_r: int = 32,
    attn_alpha: float = 64.0,
    expert_r: int = 4,
    expert_alpha: float = 8.0,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    seed: int = 20261220,
    log_every: int = 20,
) -> dict[str, Any]:
    """Train pure-PyTorch Attention + All-64-Expert LoRA + Router on identical batches, then merge."""
    device = next(model.parameters()).device
    eff_batch = micro_batch * grad_accum
    needed = num_steps * eff_batch
    if len(examples) < needed:
        raise ValueError(f"Need >= {needed} SFT examples, got {len(examples)}.")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    trainable_params = attach_olmoe_lora_(
        model,
        attn_r=attn_r,
        attn_alpha=attn_alpha,
        expert_r=expert_r,
        expert_alpha=expert_alpha,
        seed=seed,
    )
    total_trainable_params = sum(int(p.numel()) for p in trainable_params)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    try:
        with _training_mode_with_ckpt(model):
            for step in range(num_steps):
                optimizer.zero_grad(set_to_none=True)
                step_ce = 0.0
                base_idx = step * eff_batch
                for m in range(grad_accum):
                    mb_ex = examples[base_idx + m * micro_batch : base_idx + (m + 1) * micro_batch]
                    input_ids, attention_mask, labels = collate_sft_batch(
                        mb_ex, pad_token_id=pad_token_id, device=device
                    )
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        use_cache=False,
                        output_router_logits=False,
                    )
                    ce_loss = out.loss
                    step_ce += float(ce_loss.detach().item()) / float(grad_accum)
                    (ce_loss / float(grad_accum)).backward()
                    del input_ids, attention_mask, labels, out, ce_loss

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item()
                )
                lr_scale = cosine_warmup_lr_scale(step, num_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * lr_scale
                optimizer.step()

                if (step + 1) == 1 or (step + 1) % log_every == 0 or (step + 1) == num_steps:
                    rec = {
                        "step": step + 1,
                        "ce_loss": round(step_ce, 4),
                        "grad_norm": round(grad_norm, 4),
                        "lr": round(lr * lr_scale, 7),
                    }
                    curve.append(rec)
                    print(
                        f"    [LoRA step {step + 1:3d}/{num_steps}] ce={step_ce:.4f} "
                        f"gnorm={grad_norm:.3f} lr={lr * lr_scale:.2e}",
                        flush=True,
                    )
    finally:
        del optimizer
        merge_and_unwrap_olmoe_lora_(model)
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    peak_res_gb = torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else 0.0
    return {
        "num_steps": num_steps,
        "effective_batch": eff_batch,
        "total_trainable_params": total_trainable_params,
        "attn_r": attn_r,
        "expert_r": expert_r,
        "train_seconds": round(elapsed, 2),
        "peak_vram_allocated_gb": round(peak_alloc_gb, 3),
        "peak_vram_reserved_gb": round(peak_res_gb, 3),
        "loss_curve": curve,
    }


# =============================================================================
# 6. Domain 1 (Code): MBPP-Sanitized Runner + Leak-Free Alpaca Python Builder
# =============================================================================


def build_mbpp_prompt(
    tokenizer, prompt_text: str, first_test: str, test_imports: Sequence[str]
) -> str:
    imp_block = ("\n".join(test_imports) + "\n") if test_imports else ""
    user_msg = (
        "Write a Python function to solve the following task so that it passes the given test. "
        "Return only the completed Python code inside a ```python``` code block.\n\n"
        f"Task: {prompt_text.strip()}\n\n"
        f"Example test:\n```python\n{imp_block}{first_test.strip()}\n```"
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


def extract_mbpp_code(generation: str) -> str:
    """Extract ```python``` code block (or fallback fenced/raw text) from an MBPP generation."""
    fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", generation, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip("\n") + "\n"
    open_fence = re.search(
        r"```(?:python|py)?\s*\n(.*)", generation, flags=re.DOTALL | re.IGNORECASE
    )
    if open_fence:
        return open_fence.group(1).strip("\n") + "\n"
    return generation.strip("\n") + "\n"


def execute_mbpp_solution(
    solution_code: str,
    test_imports: Sequence[str],
    test_list: Sequence[str],
    *,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Execute one MBPP solution + test_imports + test_list in an isolated 5s subprocess."""
    imports_str = "\n".join(str(x) for x in test_imports) if test_imports else ""
    tests_str = "\n".join(str(x) for x in test_list)
    program = f"{imports_str}\n\n{solution_code}\n\n{tests_str}\n"
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="track3b_mbpp_") as tmpdir:
        script_path = Path(tmpdir) / "run_mbpp.py"
        script_path.write_text(program, encoding="utf-8")

        def _preexec() -> None:
            os.setsid()
            try:
                import resource

                mem_limit = 2 * 1024 * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_limit, mem_limit))
                resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
            except Exception:
                pass

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
        }
        proc = subprocess.Popen(
            [sys.executable, "-I", str(script_path)],
            cwd=tmpdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            preexec_fn=_preexec,
        )
        try:
            _stdout, stderr = proc.communicate(timeout=timeout_sec)
            elapsed = time.perf_counter() - t0
            passed = proc.returncode == 0
            err_type = "passed" if passed else _classify_python_error(stderr)
            return {
                "passed": passed,
                "status": err_type,
                "returncode": int(proc.returncode),
                "elapsed_sec": round(elapsed, 4),
                "stderr_tail": (stderr or "")[-400:].strip(),
            }
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=1.0)
            except Exception:
                proc.kill()
            elapsed = time.perf_counter() - t0
            return {
                "passed": False,
                "status": "timeout",
                "returncode": -9,
                "elapsed_sec": round(elapsed, 4),
                "stderr_tail": f"Timed out after {timeout_sec:.1f}s",
            }


def _extract_def_names(code: str) -> set[str]:
    return {m.group(1) for m in re.finditer(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code, re.MULTILINE)}


def build_code_domain_data(
    tokenizer,
    code_batch_b_ids: torch.Tensor,
    *,
    num_sft_examples: int = 2560,
    cal_chunks: int = 128,
    cal_seq_len: int = 128,
    max_seq_len: int = 384,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Build strictly leak-free Code calibration, SFT train, HumanEval (164), and MBPP (257)."""
    cache_root = enforce_hf_home()
    rng = np.random.default_rng(seed)

    ds_he = load_dataset(
        "openai/openai_humaneval", split="test", cache_dir=str(cache_root / "datasets")
    )
    he_rows = [dict(ds_he[i]) for i in range(len(ds_he))]
    he_prompts = [build_humaneval_prompt(tokenizer, r["prompt"]) for r in he_rows]

    ds_mbpp = load_dataset(
        "google-research-datasets/mbpp",
        "sanitized",
        split="test",
        cache_dir=str(cache_root / "datasets"),
    )
    mbpp_rows = [dict(ds_mbpp[i]) for i in range(len(ds_mbpp))]
    mbpp_prompts = [
        build_mbpp_prompt(tokenizer, r["prompt"], r["test_list"][0], r.get("test_imports") or [])
        for r in mbpp_rows
    ]

    # Collect forbidden function names & prompt strings from HumanEval + MBPP-sanitized test
    forbidden_fn_names: set[str] = set()
    forbidden_prompts_norm: set[str] = set()
    for r in he_rows:
        forbidden_fn_names.add(str(r["entry_point"]).strip())
        forbidden_fn_names.update(_extract_def_names(str(r["prompt"])))
        forbidden_prompts_norm.add(re.sub(r"\s+", " ", str(r["prompt"]).strip().lower()))
    for r in mbpp_rows:
        forbidden_fn_names.update(_extract_def_names(str(r["code"])))
        forbidden_prompts_norm.add(re.sub(r"\s+", " ", str(r["prompt"]).strip().lower()))
    # Exclude overly generic names like 'main' only? No, keep strict filtering to be 100% leak-free!
    forbidden_fn_names.discard("")

    # Decode Batch B snippets to exclude overlapping Alpaca source rows as well
    batch_b_substrings: set[str] = set()
    for row_ids in code_batch_b_ids.tolist():
        decoded = tokenizer.decode(row_ids, skip_special_tokens=True).strip()
        if len(decoded) >= 40:
            batch_b_substrings.add(re.sub(r"\s+", " ", decoded[:100].lower()))

    ds_alpaca = load_dataset(
        "iamtarun/python_code_instructions_18k_alpaca",
        split="train",
        cache_dir=str(cache_root / "datasets"),
    )

    clean_cal_texts: list[str] = []
    clean_sft_rows: list[tuple[str, str]] = []
    filtered_overlap_count = 0

    for row in ds_alpaca:
        instr = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        code = str(row.get("output") or "").strip()
        if len(code) < 50 or not instr:
            continue
        norm_instr = re.sub(r"\s+", " ", instr.lower())
        row_fns = _extract_def_names(code)
        if row_fns & forbidden_fn_names:
            filtered_overlap_count += 1
            continue
        if norm_instr in forbidden_prompts_norm:
            filtered_overlap_count += 1
            continue
        combined_norm = re.sub(r"\s+", " ", f"# {instr}\n{code}".lower())
        if any(sub in combined_norm for sub in batch_b_substrings):
            filtered_overlap_count += 1
            continue

        if len(code) >= 80 and ("def " in code or "class " in code or "import " in code):
            clean_cal_texts.append(f"# {instr}\n{code}")

        if inp:
            user_msg = (
                "Write a Python solution for the following task. Return only the Python code "
                f"inside a ```python``` code block.\n\nTask: {instr}\nInput: {inp}"
            )
        else:
            user_msg = (
                "Write a Python solution for the following task. Return only the Python code "
                f"inside a ```python``` code block.\n\nTask: {instr}"
            )
        assistant_msg = f"```python\n{code}\n```"
        clean_sft_rows.append((user_msg, assistant_msg))

    # Build leak-free calibration Batch A (16,384 tokens = 128 x 128)
    code_b_set = {tuple(int(x) for x in row) for row in code_batch_b_ids.tolist()}
    cal_pool = _build_unique_chunks(
        clean_cal_texts, tokenizer, seq_len=cal_seq_len, max_chunks=cal_chunks * 8
    )
    cal_clean = [c for c in cal_pool if tuple(int(x) for x in c.tolist()) not in code_b_set]
    if len(cal_clean) < cal_chunks:
        raise RuntimeError(f"Only {len(cal_clean)} clean code cal chunks, need {cal_chunks}.")
    cal_pick = rng.choice(len(cal_clean), size=cal_chunks, replace=False)
    batch_a = torch.as_tensor(
        np.stack([cal_clean[int(i)] for i in cal_pick], axis=0), dtype=torch.long
    )
    assert_zero_sequence_overlap({"code_cal_a": batch_a, "code_batch_b": code_batch_b_ids})

    # Sample deterministic SFT examples
    order = rng.permutation(len(clean_sft_rows))
    sft_examples: list[SFTExample] = []
    for idx in order:
        u_msg, a_msg = clean_sft_rows[int(idx)]
        ex = build_chat_sft_example(tokenizer, u_msg, a_msg, max_seq_len=max_seq_len)
        if ex is not None:
            sft_examples.append(ex)
            if len(sft_examples) >= num_sft_examples:
                break
    if len(sft_examples) < num_sft_examples:
        raise RuntimeError(
            f"Only built {len(sft_examples)} code SFT examples, needed {num_sft_examples}."
        )

    return {
        "batch_a": batch_a,
        "sft_examples": sft_examples,
        "he_rows": he_rows,
        "he_prompts": he_prompts,
        "mbpp_rows": mbpp_rows,
        "mbpp_prompts": mbpp_prompts,
        "hygiene": {
            "filtered_overlap_rows": filtered_overlap_count,
            "forbidden_fn_names_count": len(forbidden_fn_names),
            "clean_sft_pool": len(clean_sft_rows),
            "sft_examples": len(sft_examples),
            "cal_tokens": int(batch_a.numel()),
        },
    }


# =============================================================================
# 7. Domain 2 (Math): GSM8K Zero-Shot + 4-Shot Guard + Leak-Free Builder
# =============================================================================


def build_gsm8k_zeroshot_prompt(tokenizer, question: str) -> str:
    user_msg = (
        "Solve the following grade school math problem step by step. "
        "End your response with #### followed by the final numeric answer.\n\n"
        f"Question: {question.strip()}"
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_math_domain_data(
    tokenizer,
    math_batch_b_ids: torch.Tensor,
    *,
    num_sft_examples: int = 2560,
    test_count: int = 300,
    cal_chunks: int = 128,
    cal_seq_len: int = 128,
    max_seq_len: int = 384,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Build strictly leak-free Math calibration, SFT train (train[4:]), and GSM8K test[:300]."""
    cache_root = enforce_hf_home()
    rng = np.random.default_rng(seed)

    ds_test = load_dataset(
        "openai/gsm8k", "main", split="test", cache_dir=str(cache_root / "datasets")
    )
    ds_train = load_dataset(
        "openai/gsm8k", "main", split="train", cache_dir=str(cache_root / "datasets")
    )

    test_questions_all = {str(r["question"]).strip() for r in ds_test}
    test_rows = [dict(ds_test[i]) for i in range(min(test_count, len(ds_test)))]

    fewshot_examples = [
        (str(ds_train[i]["question"]).strip(), str(ds_train[i]["answer"]).strip())
        for i in range(4)
    ]

    prompts_0shot = [build_gsm8k_zeroshot_prompt(tokenizer, r["question"]) for r in test_rows]
    prompts_4shot = [
        build_gsm8k_fewshot_prompt(tokenizer, r["question"], fewshot_examples) for r in test_rows
    ]

    # Train/cal strictly from train[4:], excluding any overlap with test or Batch B
    batch_b_substrings: set[str] = set()
    for row_ids in math_batch_b_ids.tolist():
        dec = tokenizer.decode(row_ids, skip_special_tokens=True).strip()
        if len(dec) >= 40:
            batch_b_substrings.add(re.sub(r"\s+", " ", dec[:100].lower()))

    cal_texts: list[str] = []
    train_pairs: list[tuple[str, str]] = []
    overlap_excluded = 0
    for i in range(4, len(ds_train)):
        q = str(ds_train[i]["question"]).strip()
        a = str(ds_train[i]["answer"]).strip()
        if not q or not a:
            continue
        if q in test_questions_all:
            overlap_excluded += 1
            continue
        norm_qa = re.sub(r"\s+", " ", f"Question: {q}\nSolution:\n{a}".lower())
        if any(sub in norm_qa for sub in batch_b_substrings):
            overlap_excluded += 1
            continue
        cal_texts.append(f"Question: {q}\nSolution:\n{a}")
        user_msg = (
            "Solve the following grade school math problem step by step. "
            "End your response with #### followed by the final numeric answer.\n\n"
            f"Question: {q}"
        )
        train_pairs.append((user_msg, a))

    math_b_set = {tuple(int(x) for x in row) for row in math_batch_b_ids.tolist()}
    cal_pool = _build_unique_chunks(
        cal_texts, tokenizer, seq_len=cal_seq_len, max_chunks=cal_chunks * 8
    )
    cal_clean = [c for c in cal_pool if tuple(int(x) for x in c.tolist()) not in math_b_set]
    if len(cal_clean) < cal_chunks:
        raise RuntimeError(f"Only {len(cal_clean)} clean math cal chunks, need {cal_chunks}.")
    cal_pick = rng.choice(len(cal_clean), size=cal_chunks, replace=False)
    batch_a = torch.as_tensor(
        np.stack([cal_clean[int(i)] for i in cal_pick], axis=0), dtype=torch.long
    )
    assert_zero_sequence_overlap({"math_cal_a": batch_a, "math_batch_b": math_batch_b_ids})

    order = rng.permutation(len(train_pairs))
    sft_examples: list[SFTExample] = []
    for idx in order:
        u_msg, a_msg = train_pairs[int(idx)]
        ex = build_chat_sft_example(tokenizer, u_msg, a_msg, max_seq_len=max_seq_len)
        if ex is not None:
            sft_examples.append(ex)
            if len(sft_examples) >= num_sft_examples:
                break
    if len(sft_examples) < num_sft_examples:
        raise RuntimeError(
            f"Only built {len(sft_examples)} math SFT examples, needed {num_sft_examples}."
        )

    return {
        "batch_a": batch_a,
        "sft_examples": sft_examples,
        "test_rows": test_rows,
        "prompts_0shot": prompts_0shot,
        "prompts_4shot": prompts_4shot,
        "hygiene": {
            "overlap_excluded": overlap_excluded,
            "clean_train_pool": len(train_pairs),
            "sft_examples": len(sft_examples),
            "cal_tokens": int(batch_a.numel()),
            "test_n": len(test_rows),
        },
    }


# =============================================================================
# 8. Domain 3 (SQL): Schema-Disjoint Split + In-Memory SQLite Verifier
# =============================================================================


_CREATE_TABLE_RE = re.compile(
    r"create\s+table\s+(?:if\s+not\s+exists\s+)?[`\"'\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"'\]]?",
    re.IGNORECASE,
)
_QUOTED_LITERAL_RE = re.compile(r"""'([^']*)'|"([^"]*)" """)
_COL_EQ_STR_RE = re.compile(
    r"""([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|!=|<>|LIKE|IN\s*\()\s*(?:'([^']*)'|"([^"]*)")""",
    re.IGNORECASE,
)
_COL_CMP_NUM_RE = re.compile(
    r"""([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|!=|<>|<=|>=|<|>)\s*([-+]?\d+(?:\.\d+)?)""",
    re.IGNORECASE,
)
_NUM_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_])([-+]?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_AGG_COL_RE = re.compile(
    r"\b(?:SUM|AVG|MIN|MAX)\s*\(\s*(?:DISTINCT\s+)?(?:[A-Za-z_][A-Za-z0-9_]*\.)?([A-Za-z_][A-Za-z0-9_]*)\s*\)",
    re.IGNORECASE,
)


def normalize_sql_schema(context: str) -> str:
    return re.sub(r"\s+", " ", context.strip().lower())


def extract_table_names(context: str) -> set[str]:
    return {m.group(1).lower() for m in _CREATE_TABLE_RE.finditer(context)}


def normalize_sql_query(sql: str) -> str:
    """Canonical SQL normalization for Tier-2 exact match (norm_em)."""
    s = sql.strip().rstrip(";").strip()
    # Normalize double-quoted string literals to single quotes
    s = s.replace('"', "'")
    s = re.sub(r"\s+", " ", s)
    # Normalize spacing around operators and punctuation
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    for op in ("<=", ">=", "!=", "<>", "=", "<", ">"):
        s = re.sub(rf"\s*{re.escape(op)}\s*", f" {op} ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def extract_sql_query(generation: str) -> str:
    """Extract a single SQL SELECT query from a model generation."""
    if not generation or not generation.strip():
        return ""
    fence = re.search(r"```(?:sql|sqlite)?\s*\n(.*?)```", generation, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
    else:
        open_fence = re.search(
            r"```(?:sql|sqlite)?\s*\n(.*)", generation, flags=re.DOTALL | re.IGNORECASE
        )
        candidate = open_fence.group(1).strip() if open_fence else generation.strip()

    # Strip leading label like "SQL:" or "Query:"
    candidate = re.sub(r"^(?:sql\s*query|sql|query|answer)\s*:\s*", "", candidate, flags=re.IGNORECASE)
    # Start from SELECT/WITH if preceded by prose
    m_sel = re.search(r"\b(?:SELECT|WITH)\b", candidate, flags=re.IGNORECASE)
    if m_sel:
        candidate = candidate[m_sel.start() :]
    # Take only the first statement if semicolon-terminated
    if ";" in candidate:
        candidate = candidate.split(";", 1)[0]
    return candidate.strip()


def build_sql_prompt(tokenizer, context: str, question: str) -> str:
    user_msg = (
        "Write a single SQLite SQL query to answer the question based on the given table schema. "
        "Return only the SQL query inside a ```sql``` code block.\n\n"
        f"Schema:\n{context.strip()}\n\n"
        f"Question: {question.strip()}"
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _parse_numeric_token(tok: str) -> int | float:
    return float(tok) if "." in tok else int(tok)


def _populate_synthetic_sqlite(
    context: str,
    question: str,
    gold_sql: str,
    *,
    db_seed: int = 0,
    num_rows: int = 12,
) -> sqlite3.Connection:
    """Create an in-memory SQLite DB with deterministic, literal-seeded discriminating rows."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(context)

    cur = conn.cursor()
    tables = [
        r[0]
        for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    if not tables:
        raise ValueError("No tables created by schema.")

    # Deterministic RNG per (context, gold_sql, db_seed)
    digest = hashlib.sha256(f"{context}\n{gold_sql}\n{db_seed}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))

    # Extract column-specific and global literals from gold_sql + question
    col_str_lits: dict[str, list[str]] = defaultdict(list)
    col_num_lits: dict[str, list[int | float]] = defaultdict(list)
    numeric_hint_cols: set[str] = set()

    for m in _COL_EQ_STR_RE.finditer(gold_sql):
        col = m.group(1).lower()
        val = m.group(2) if m.group(2) is not None else m.group(3)
        if val is not None:
            col_str_lits[col].append(val)

    for m in _COL_CMP_NUM_RE.finditer(gold_sql):
        col = m.group(1).lower()
        val = _parse_numeric_token(m.group(2))
        col_num_lits[col].append(val)
        numeric_hint_cols.add(col)

    for m in _AGG_COL_RE.finditer(gold_sql):
        numeric_hint_cols.add(m.group(1).lower())

    all_str_lits: list[str] = []
    for m in re.finditer(r"'([^']*)'|\"([^\"]*)\"", gold_sql):
        s = m.group(1) if m.group(1) is not None else m.group(2)
        if s is not None:
            all_str_lits.append(s)

    all_num_lits: list[int | float] = []
    for text in (gold_sql, question):
        for m in _NUM_LITERAL_RE.finditer(text):
            try:
                all_num_lits.append(_parse_numeric_token(m.group(1)))
            except ValueError:
                pass

    # Detect shared column names across tables for JOIN key coherence
    table_cols: dict[str, list[tuple[str, str]]] = {}
    col_occurrences: Counter[str] = Counter()
    for tbl in tables:
        info = cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()
        cols = [(str(r[1]), str(r[2] or "").upper()) for r in info]
        table_cols[tbl] = cols
        for cname, _ctype in cols:
            col_occurrences[cname.lower()] += 1

    shared_join_cols = {c for c, cnt in col_occurrences.items() if cnt >= 2}
    # Deterministic join key pools (sizes 5..6 so rows repeat for GROUP BY & JOIN!)
    join_pools: dict[str, list[Any]] = {}
    for c in sorted(shared_join_cols):
        join_pools[c] = [1, 2, 3, 4, 5, 6] if db_seed == 0 else [10, 20, 30, 40, 50, 60]

    base_strings = (
        ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        if db_seed == 0
        else ["north", "south", "east", "west", "central", "metro"]
    )
    base_nums = (
        [1, 3, 7, 12, 25, 42, 60, 100, 150]
        if db_seed == 0
        else [2, 5, 9, 18, 33, 55, 78, 120, 210]
    )

    for tbl in tables:
        cols = table_cols[tbl]
        if not cols:
            continue
        col_names = [c[0] for c in cols]
        col_pools: list[list[Any]] = []
        col_target_matches: list[Any | None] = []

        for cname, ctype in cols:
            clow = cname.lower()
            is_num_type = any(k in ctype for k in ("INT", "REAL", "NUM", "DEC", "FLOA", "DOUB"))
            is_id_col = clow == "id" or clow.endswith("_id") or clow in shared_join_cols

            if clow in shared_join_cols:
                pool = list(join_pools[clow])
                if not is_num_type and "CHAR" in ctype or "TEXT" in ctype:
                    # Keep consistent type across joined tables: use stringified ints if VARCHAR
                    # Actually SQLite compares same-type cleanly; check if numeric literals exist
                    if clow not in numeric_hint_cols and not is_num_type:
                        pool = [str(v) for v in pool]
                col_pools.append(pool)
                col_target_matches.append(pool[0])
                continue

            if clow in col_num_lits or is_num_type or clow in numeric_hint_cols:
                seeds = list(col_num_lits.get(clow, [])) or list(all_num_lits[:3])
                pool_num: list[int | float] = []
                for v in seeds:
                    # Include exact value + tight boundary neighbors so <, <=, =, >=, > all separate!
                    if isinstance(v, float):
                        pool_num.extend([round(v - 10.0, 2), round(v - 1.0, 2), v, round(v + 1.0, 2), round(v + 10.0, 2)])
                    else:
                        pool_num.extend([v - 10, v - 1, v, v + 1, v + 10])
                pool_num.extend(base_nums)
                # Deduplicate while preserving order
                dedup_num = list(dict.fromkeys(pool_num))
                col_pools.append(dedup_num)
                col_target_matches.append(seeds[0] if seeds else None)
            elif is_id_col:
                pool_id = [1, 2, 3, 4, 5, 6, 7, 8]
                col_pools.append(pool_id)
                col_target_matches.append(None)
            else:
                seeds_s = list(col_str_lits.get(clow, []))
                pool_s: list[str] = []
                for s in seeds_s:
                    cleaned_s = s.strip("%_") if "%" in s else s
                    if cleaned_s:
                        pool_s.append(cleaned_s)
                        pool_s.append(f"pre_{cleaned_s}_post")
                for s in all_str_lits[:3]:
                    if s and s not in pool_s:
                        pool_s.append(s)
                pool_s.extend(base_strings)
                dedup_s = list(dict.fromkeys(pool_s))
                col_pools.append(dedup_s)
                col_target_matches.append(seeds_s[0].strip("%_") if seeds_s else None)

        # Build rows: rows 0..2 guarantee conjunction satisfaction for WHERE = / > / < clauses,
        # rows 3..num_rows-1 systematically mix boundary & off-target values for sharp discrimination.
        rows_to_insert: list[tuple[Any, ...]] = []
        for r_idx in range(num_rows):
            row_vals: list[Any] = []
            for c_i, pool in enumerate(col_pools):
                target = col_target_matches[c_i]
                if r_idx < 3 and target is not None:
                    # Satisfy equality/boundary predicates on rows 0..2
                    if isinstance(target, (int, float)) and r_idx == 1:
                        row_vals.append(target + 1 if isinstance(target, int) else round(target + 1.0, 2))
                    elif isinstance(target, (int, float)) and r_idx == 2:
                        row_vals.append(target - 1 if isinstance(target, int) else round(target - 1.0, 2))
                    else:
                        row_vals.append(target)
                else:
                    pick = int(rng.integers(0, len(pool))) if r_idx >= 6 else (r_idx % len(pool))
                    row_vals.append(pool[pick])
            rows_to_insert.append(tuple(row_vals))

        placeholders = ", ".join(["?"] * len(col_names))
        quoted_cols = ", ".join(f'"{c}"' for c in col_names)
        cur.executemany(
            f'INSERT INTO "{tbl}" ({quoted_cols}) VALUES ({placeholders})',
            rows_to_insert,
        )

    conn.commit()
    return conn


def _normalize_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            return str(val)
        return round(float(val), 5)
    if isinstance(val, str):
        # Handle numeric strings returned from VARCHAR columns cleanly if comparable
        return val
    return str(val)


def _normalize_result_rows(rows: list[tuple[Any, ...]], *, ordered: bool) -> list[tuple[Any, ...]]:
    norm = [tuple(_normalize_cell(v) for v in row) for row in rows]
    if ordered:
        return norm
    return sorted(norm, key=lambda r: tuple((type(v).__name__, str(v)) for v in r))


def _execute_sqlite_query_safe(
    conn: sqlite3.Connection,
    sql: str,
    *,
    max_ops: int = 100_000,
    timeout_sec: float = 0.5,
) -> tuple[bool, list[tuple[Any, ...]] | None, str]:
    """Run a single read-only SQL query with progress-handler opcode & wall-clock timeout."""
    if not sql or not sql.strip():
        return False, None, "empty_sql"
    # Block destructive/multi-statement DDL/DML
    lead = sql.strip().split(None, 1)[0].upper()
    if lead not in ("SELECT", "WITH"):
        return False, None, f"non_select:{lead}"

    deadline = time.perf_counter() + timeout_sec
    op_counter = 0

    def _progress() -> int:
        nonlocal op_counter
        op_counter += 1000
        if op_counter > max_ops or time.perf_counter() > deadline:
            return 1  # Abort SQLite VM cleanly with OperationalError: interrupted
        return 0

    conn.set_progress_handler(_progress, 1000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(5001)
        if len(rows) > 5000:
            return False, None, "too_many_rows"
        return True, rows, "ok"
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "interrupted" in msg:
            return False, None, "timeout"
        return False, None, f"operational_error:{str(exc)[:120]}"
    except sqlite3.Error as exc:
        return False, None, f"sqlite_error:{str(exc)[:120]}"
    finally:
        conn.set_progress_handler(None, 0)


def verify_sql_execution_equivalence(
    context: str,
    question: str,
    gold_sql: str,
    pred_sql: str,
    *,
    num_dbs: int = 2,
    max_ops: int = 100_000,
    timeout_sec: float = 0.5,
) -> dict[str, Any]:
    """2-tier SQL verifier: live in-memory SQLite execution equivalence + normalized exact match."""
    norm_gold = normalize_sql_query(gold_sql)
    norm_pred = normalize_sql_query(pred_sql)
    norm_em = bool(norm_pred) and (norm_pred == norm_gold)
    ordered = bool(re.search(r"\bORDER\s+BY\b", gold_sql, re.IGNORECASE))

    all_match = True
    any_pred_valid = False
    last_status = "ok"

    for db_seed in range(num_dbs):
        try:
            conn = _populate_synthetic_sqlite(context, question, gold_sql, db_seed=db_seed)
        except Exception as exc:
            return {
                "exec_match": False,
                "pred_valid": False,
                "norm_em": norm_em,
                "status": f"schema_error:{str(exc)[:120]}",
            }
        try:
            g_ok, g_rows, g_st = _execute_sqlite_query_safe(
                conn, gold_sql, max_ops=max_ops, timeout_sec=timeout_sec
            )
            if not g_ok or g_rows is None:
                return {
                    "exec_match": False,
                    "pred_valid": False,
                    "norm_em": norm_em,
                    "status": f"gold_invalid:{g_st}",
                }
            p_ok, p_rows, p_st = _execute_sqlite_query_safe(
                conn, pred_sql, max_ops=max_ops, timeout_sec=timeout_sec
            )
            if not p_ok or p_rows is None:
                all_match = False
                last_status = p_st
                break
            any_pred_valid = True
            if _normalize_result_rows(g_rows, ordered=ordered) != _normalize_result_rows(
                p_rows, ordered=ordered
            ):
                all_match = False
                last_status = "result_mismatch"
                break
        finally:
            conn.close()

    return {
        "exec_match": bool(all_match and any_pred_valid),
        "pred_valid": bool(any_pred_valid),
        "norm_em": norm_em,
        "status": "passed" if (all_match and any_pred_valid) else last_status,
    }


def is_sqlite_test_item_discriminating(context: str, question: str, gold_sql: str) -> bool:
    """Verify gold SQL runs cleanly on 2 synthetic DBs and produces non-empty / non-zero results."""
    for db_seed in range(2):
        try:
            conn = _populate_synthetic_sqlite(context, question, gold_sql, db_seed=db_seed)
        except Exception:
            return False
        try:
            ok, rows, _ = _execute_sqlite_query_safe(conn, gold_sql)
            if not ok or not rows:
                return False
            # Avoid vacuous single-row [0] / [None] aggregations
            if len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] in (0, 0.0, None):
                return False
        finally:
            conn.close()
    return True


def split_sql_rows_schema_disjoint(
    rows: Sequence[dict[str, Any]],
    *,
    test_schema_frac: float = 0.20,
    test_count: int = 300,
    seed: int = 20261223,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Group by normalized schema, hold out 20% schemas for test, enforce 0 schema & table overlap."""
    rng = np.random.default_rng(seed)
    by_schema: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        ctx = str(row["context"]).strip()
        q = str(row["question"]).strip()
        ans = str(row["answer"]).strip()
        if not ctx or not q or not ans:
            continue
        by_schema[normalize_sql_schema(ctx)].append(
            {"context": ctx, "question": q, "answer": ans}
        )

    unique_schemas = sorted(by_schema.keys())
    perm = rng.permutation(len(unique_schemas))
    n_test_schemas = max(1, int(round(len(unique_schemas) * test_schema_frac)))
    test_schema_set = {unique_schemas[int(i)] for i in perm[:n_test_schemas]}
    train_schema_set = {unique_schemas[int(i)] for i in perm[n_test_schemas:]}
    assert len(test_schema_set & train_schema_set) == 0

    # Sample `test_count` SQLite-valid, non-vacuous test items from held-out schemas
    test_candidates: list[dict[str, Any]] = []
    for sch in sorted(test_schema_set):
        test_candidates.extend(by_schema[sch])
    cand_order = rng.permutation(len(test_candidates))

    test_items: list[dict[str, Any]] = []
    seen_test_schemas: set[str] = set()
    test_table_names: set[str] = set()
    # Prefer at most 1 item per held-out schema for maximum schema diversity
    for idx in cand_order:
        item = test_candidates[int(idx)]
        sch = normalize_sql_schema(item["context"])
        if sch in seen_test_schemas:
            continue
        if is_sqlite_test_item_discriminating(item["context"], item["question"], item["answer"]):
            test_items.append(item)
            seen_test_schemas.add(sch)
            test_table_names.update(extract_table_names(item["context"]))
            if len(test_items) >= test_count:
                break

    if len(test_items) < test_count:
        raise RuntimeError(
            f"Only found {len(test_items)} SQLite-valid held-out test items, needed {test_count}."
        )

    # Strictly filter train/cal rows to have ZERO schema overlap AND ZERO table-name overlap with test_items!
    train_items: list[dict[str, Any]] = []
    excluded_table_overlap = 0
    for sch in sorted(train_schema_set):
        sch_rows = by_schema[sch]
        tbls = extract_table_names(sch_rows[0]["context"])
        if tbls & test_table_names:
            excluded_table_overlap += len(sch_rows)
            continue
        train_items.extend(sch_rows)

    # Hard zero-overlap assertions
    final_test_schemas = {normalize_sql_schema(r["context"]) for r in test_items}
    final_train_schemas = {normalize_sql_schema(r["context"]) for r in train_items}
    final_test_tables = set().union(*(extract_table_names(r["context"]) for r in test_items))
    final_train_tables = (
        set().union(*(extract_table_names(r["context"]) for r in train_items))
        if train_items
        else set()
    )
    assert len(final_test_schemas & final_train_schemas) == 0, "SQL schema leakage detected!"
    assert len(final_test_tables & final_train_tables) == 0, "SQL table-name leakage detected!"

    meta = {
        "total_unique_schemas": len(unique_schemas),
        "held_out_test_schemas_pool": len(test_schema_set),
        "sampled_test_items": len(test_items),
        "sampled_test_unique_schemas": len(final_test_schemas),
        "sampled_test_unique_tables": len(final_test_tables),
        "train_items_after_zero_table_overlap": len(train_items),
        "train_unique_schemas": len(final_train_schemas),
        "excluded_train_rows_table_overlap": excluded_table_overlap,
    }
    return train_items, test_items, meta


def build_sql_domain_data(
    tokenizer,
    *,
    num_sft_examples: int = 2560,
    test_count: int = 300,
    cal_chunks: int = 128,
    cal_seq_len: int = 128,
    max_seq_len: int = 384,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Build strictly schema- & table-disjoint SQL calibration, SFT train, and 300-item test set."""
    cache_root = enforce_hf_home()
    rng = np.random.default_rng(seed)

    ds_sql = load_dataset(
        "b-mc2/sql-create-context", split="train", cache_dir=str(cache_root / "datasets")
    )
    raw_rows = [
        {"context": ds_sql[i]["context"], "question": ds_sql[i]["question"], "answer": ds_sql[i]["answer"]}
        for i in range(len(ds_sql))
    ]
    train_items, test_items, split_meta = split_sql_rows_schema_disjoint(
        raw_rows, test_schema_frac=0.20, test_count=test_count, seed=seed
    )

    test_prompts = [build_sql_prompt(tokenizer, r["context"], r["question"]) for r in test_items]

    # Shuffle train_items and partition calibration pool vs SFT pool cleanly
    perm = rng.permutation(len(train_items))
    cal_rows = [train_items[int(i)] for i in perm[:4000]]
    sft_rows = [train_items[int(i)] for i in perm[4000:]]

    cal_texts = [
        f"Schema: {r['context']}\nQuestion: {r['question']}\nSQL: {r['answer']}" for r in cal_rows
    ]
    cal_pool = _build_unique_chunks(
        cal_texts, tokenizer, seq_len=cal_seq_len, max_chunks=cal_chunks * 4
    )
    if len(cal_pool) < cal_chunks:
        raise RuntimeError(f"Only {len(cal_pool)} SQL cal chunks, need {cal_chunks}.")
    cal_pick = rng.choice(len(cal_pool), size=cal_chunks, replace=False)
    batch_a = torch.as_tensor(
        np.stack([cal_pool[int(i)] for i in cal_pick], axis=0), dtype=torch.long
    )

    sft_examples: list[SFTExample] = []
    for r in sft_rows:
        user_msg = (
            "Write a single SQLite SQL query to answer the question based on the given table schema. "
            "Return only the SQL query inside a ```sql``` code block.\n\n"
            f"Schema:\n{r['context'].strip()}\n\n"
            f"Question: {r['question'].strip()}"
        )
        assistant_msg = f"```sql\n{r['answer'].strip()}\n```"
        ex = build_chat_sft_example(tokenizer, user_msg, assistant_msg, max_seq_len=max_seq_len)
        if ex is not None:
            sft_examples.append(ex)
            if len(sft_examples) >= num_sft_examples:
                break
    if len(sft_examples) < num_sft_examples:
        raise RuntimeError(
            f"Only built {len(sft_examples)} SQL SFT examples, needed {num_sft_examples}."
        )

    return {
        "batch_a": batch_a,
        "sft_examples": sft_examples,
        "test_rows": test_items,
        "test_prompts": test_prompts,
        "hygiene": {
            **split_meta,
            "sft_examples": len(sft_examples),
            "cal_tokens": int(batch_a.numel()),
        },
    }


# =============================================================================
# 9. Domain Evaluators & Paired Exact McNemar Tests
# =============================================================================


def exact_mcnemar_test(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test on aligned per-problem pass/fail booleans."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(f"Length mismatch: {len(outcomes_a)} vs {len(outcomes_b)}")
    n = len(outcomes_a)
    a_only = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if a and not b)
    b_only = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if b and not a)
    both_pass = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if a and b)
    discordant = a_only + b_only
    p_val = float(binomtest(min(a_only, b_only), discordant, 0.5).pvalue) if discordant > 0 else 1.0
    rate_a = 100.0 * sum(bool(x) for x in outcomes_a) / max(1, n)
    rate_b = 100.0 * sum(bool(x) for x in outcomes_b) / max(1, n)
    return {
        "n": n,
        "rate_a_pct": round(rate_a, 2),
        "rate_b_pct": round(rate_b, 2),
        "delta_pp": round(rate_a - rate_b, 2),
        "a_only": a_only,
        "b_only": b_only,
        "both_pass": both_pass,
        "p_value": round(p_val, 6),
    }


def evaluate_code_domain(
    model: OlmoeForCausalLM,
    tokenizer,
    masker: OLMoEExpertMasker,
    mask: np.ndarray | None,
    domain_data: dict[str, Any],
    *,
    device: torch.device,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Evaluate HumanEval (164) + MBPP-sanitized test (257) = 421 Python execution problems."""
    masker.set_mask(mask)
    try:
        he_gens, he_toks, he_gen_sec = generate_greedy_batched(
            model,
            tokenizer,
            domain_data["he_prompts"],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
        )
        mbpp_gens, mbpp_toks, mbpp_gen_sec = generate_greedy_batched(
            model,
            tokenizer,
            domain_data["mbpp_prompts"],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
        )
    finally:
        masker.clear_mask()

    # Execute HumanEval
    t_he = time.perf_counter()
    he_passed = 0
    he_statuses: dict[str, int] = {}
    he_outcomes: list[bool] = []
    he_problems: list[dict[str, Any]] = []
    for row, gen, n_tok in zip(domain_data["he_rows"], he_gens, he_toks, strict=True):
        code = extract_humaneval_code(row["prompt"], gen, row["entry_point"])
        res = execute_humaneval_solution(code, row["test"], row["entry_point"], timeout_sec=timeout_sec)
        passed = bool(res["passed"])
        he_passed += int(passed)
        he_outcomes.append(passed)
        he_statuses[res["status"]] = he_statuses.get(res["status"], 0) + 1
        he_problems.append(
            {
                "task_id": row["task_id"],
                "passed": passed,
                "status": res["status"],
                "gen_tokens": n_tok,
                "stderr_tail": res["stderr_tail"],
            }
        )
    he_exec_sec = time.perf_counter() - t_he

    # Execute MBPP-sanitized
    t_mbpp = time.perf_counter()
    mbpp_passed = 0
    mbpp_statuses: dict[str, int] = {}
    mbpp_outcomes: list[bool] = []
    mbpp_problems: list[dict[str, Any]] = []
    for row, gen, n_tok in zip(domain_data["mbpp_rows"], mbpp_gens, mbpp_toks, strict=True):
        code = extract_mbpp_code(gen)
        res = execute_mbpp_solution(
            code, row.get("test_imports") or [], row["test_list"], timeout_sec=timeout_sec
        )
        passed = bool(res["passed"])
        mbpp_passed += int(passed)
        mbpp_outcomes.append(passed)
        mbpp_statuses[res["status"]] = mbpp_statuses.get(res["status"], 0) + 1
        mbpp_problems.append(
            {
                "task_id": row["task_id"],
                "passed": passed,
                "status": res["status"],
                "gen_tokens": n_tok,
                "stderr_tail": res["stderr_tail"],
            }
        )
    mbpp_exec_sec = time.perf_counter() - t_mbpp

    n_he = len(he_outcomes)
    n_mbpp = len(mbpp_outcomes)
    n_comb = n_he + n_mbpp
    comb_passed = he_passed + mbpp_passed
    comb_outcomes = he_outcomes + mbpp_outcomes

    return {
        "primary_score_pct": round(100.0 * comb_passed / max(1, n_comb), 2),
        "primary_outcomes": comb_outcomes,
        "combined_code": {
            "n_total": n_comb,
            "n_passed": comb_passed,
            "pass_at_1_pct": round(100.0 * comb_passed / max(1, n_comb), 2),
        },
        "humaneval": {
            "n_total": n_he,
            "n_passed": he_passed,
            "pass_at_1_pct": round(100.0 * he_passed / max(1, n_he), 2),
            "status_counts": he_statuses,
            "gen_seconds": round(he_gen_sec, 2),
            "exec_seconds": round(he_exec_sec, 2),
            "outcomes": he_outcomes,
        },
        "mbpp": {
            "n_total": n_mbpp,
            "n_passed": mbpp_passed,
            "pass_at_1_pct": round(100.0 * mbpp_passed / max(1, n_mbpp), 2),
            "status_counts": mbpp_statuses,
            "gen_seconds": round(mbpp_gen_sec, 2),
            "exec_seconds": round(mbpp_exec_sec, 2),
            "outcomes": mbpp_outcomes,
        },
        "raw_problems": {"humaneval": he_problems, "mbpp": mbpp_problems},
    }


def _score_gsm8k_generations(
    test_rows: Sequence[dict[str, Any]],
    generations: Sequence[str],
    token_counts: Sequence[int],
    gen_sec: float,
) -> dict[str, Any]:
    outcomes: list[bool] = []
    problems: list[dict[str, Any]] = []
    n_exact = 0
    n_used_hash = 0
    n_parsed = 0
    for idx, (row, gen, n_tok) in enumerate(zip(test_rows, generations, token_counts, strict=True)):
        gold_val, _, gold_raw = extract_gsm8k_answer(row["answer"])
        pred_val, used_hash, pred_raw = extract_gsm8k_answer(gen)
        is_exact = gsm8k_answers_match(pred_val, gold_val)
        n_exact += int(is_exact)
        n_used_hash += int(used_hash)
        n_parsed += int(pred_val is not None)
        outcomes.append(is_exact)
        problems.append(
            {
                "problem_idx": idx,
                "exact_match": is_exact,
                "used_hash": used_hash,
                "gold_raw": gold_raw,
                "pred_raw": pred_raw,
                "gen_tokens": n_tok,
            }
        )
    n_total = len(test_rows)
    return {
        "n_total": n_total,
        "n_exact": n_exact,
        "exact_match_pct": round(100.0 * n_exact / max(1, n_total), 2),
        "hash_format_rate_pct": round(100.0 * n_used_hash / max(1, n_total), 2),
        "parseable_rate_pct": round(100.0 * n_parsed / max(1, n_total), 2),
        "mean_gen_tokens": round(float(np.mean(token_counts)), 2),
        "gen_seconds": round(gen_sec, 2),
        "outcomes": outcomes,
        "problems": problems,
    }


def evaluate_math_domain(
    model: OlmoeForCausalLM,
    tokenizer,
    masker: OLMoEExpertMasker,
    mask: np.ndarray | None,
    domain_data: dict[str, Any],
    *,
    device: torch.device,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    also_eval_4shot: bool = False,
) -> dict[str, Any]:
    """Evaluate GSM8K test[:300] on matched 0-shot chat prompt (and optional 4-shot guard)."""
    masker.set_mask(mask)
    try:
        gens_0, toks_0, sec_0 = generate_greedy_batched(
            model,
            tokenizer,
            domain_data["prompts_0shot"],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
        )
        res_0 = _score_gsm8k_generations(domain_data["test_rows"], gens_0, toks_0, sec_0)
        res_4: dict[str, Any] | None = None
        if also_eval_4shot:
            gens_4, toks_4, sec_4 = generate_greedy_batched(
                model,
                tokenizer,
                domain_data["prompts_4shot"],
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                device=device,
            )
            res_4 = _score_gsm8k_generations(domain_data["test_rows"], gens_4, toks_4, sec_4)
    finally:
        masker.clear_mask()

    payload: dict[str, Any] = {
        "primary_score_pct": res_0["exact_match_pct"],
        "primary_outcomes": res_0["outcomes"],
        "gsm8k": {k: v for k, v in res_0.items() if k != "problems"},
        "raw_problems": {"gsm8k_0shot": res_0["problems"]},
    }
    if res_4 is not None:
        payload["gsm8k_4shot"] = {k: v for k, v in res_4.items() if k != "problems"}
        payload["raw_problems"]["gsm8k_4shot"] = res_4["problems"]
    return payload


def evaluate_sql_domain(
    model: OlmoeForCausalLM,
    tokenizer,
    masker: OLMoEExpertMasker,
    mask: np.ndarray | None,
    domain_data: dict[str, Any],
    *,
    device: torch.device,
    max_new_tokens: int = 128,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate 300 schema-disjoint SQL items via live SQLite execution equivalence + norm_em."""
    masker.set_mask(mask)
    try:
        gens, toks, gen_sec = generate_greedy_batched(
            model,
            tokenizer,
            domain_data["test_prompts"],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
        )
    finally:
        masker.clear_mask()

    t_exec = time.perf_counter()
    exec_outcomes: list[bool] = []
    norm_outcomes: list[bool] = []
    valid_count = 0
    statuses: dict[str, int] = {}
    problems: list[dict[str, Any]] = []

    for idx, (row, gen, n_tok) in enumerate(
        zip(domain_data["test_rows"], gens, toks, strict=True)
    ):
        pred_sql = extract_sql_query(gen)
        ver = verify_sql_execution_equivalence(
            row["context"], row["question"], row["answer"], pred_sql
        )
        exec_outcomes.append(bool(ver["exec_match"]))
        norm_outcomes.append(bool(ver["norm_em"]))
        valid_count += int(ver["pred_valid"])
        statuses[ver["status"]] = statuses.get(ver["status"], 0) + 1
        problems.append(
            {
                "problem_idx": idx,
                "exec_match": bool(ver["exec_match"]),
                "norm_em": bool(ver["norm_em"]),
                "pred_valid": bool(ver["pred_valid"]),
                "status": ver["status"],
                "gold_sql": row["answer"],
                "pred_sql": pred_sql,
                "gen_tokens": n_tok,
            }
        )

    exec_sec = time.perf_counter() - t_exec
    n_total = len(exec_outcomes)
    n_exec = sum(exec_outcomes)
    n_norm = sum(norm_outcomes)

    return {
        "primary_score_pct": round(100.0 * n_exec / max(1, n_total), 2),
        "primary_outcomes": exec_outcomes,
        "sql_eval": {
            "n_total": n_total,
            "n_exec_match": n_exec,
            "exec_acc_pct": round(100.0 * n_exec / max(1, n_total), 2),
            "n_norm_em": n_norm,
            "norm_em_pct": round(100.0 * n_norm / max(1, n_total), 2),
            "syntax_valid_pct": round(100.0 * valid_count / max(1, n_total), 2),
            "status_counts": statuses,
            "mean_gen_tokens": round(float(np.mean(toks)), 2),
            "gen_seconds": round(gen_sec, 2),
            "exec_seconds": round(exec_sec, 2),
            "exec_outcomes": exec_outcomes,
            "norm_outcomes": norm_outcomes,
        },
        "raw_problems": {"sql": problems},
    }


# =============================================================================
# 10. Domain Runner & Summary Aggregator
# =============================================================================


def run_single_domain(args: argparse.Namespace) -> dict[str, Any]:
    domain = str(args.domain).strip().lower()
    if domain not in ("code", "math", "sql"):
        raise ValueError(f"Unsupported domain {domain!r}")

    target_gpu = args.gpu or DOMAIN_DEFAULT_GPU[domain]
    hf_root = enforce_hf_home()
    device, gpu_uuid = resolve_leased_gpu(target_gpu, min_free_gb=args.min_free_gb)

    # Cap CPU threads cleanly so parallel 2-GPU runs never contend on CPU AdamW
    torch.set_num_threads(max(4, int(args.cpu_threads)))

    out_dir: Path = args.out_dir
    domain_dir = out_dir / domain
    arms_dir = domain_dir / "arms"
    ckpt_dir = domain_dir / "checkpoints"
    arms_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"[Track 3B | {domain.upper()}] HF_HOME={hf_root} | GPU={torch.cuda.get_device_name(0)} "
        f"(UUID={gpu_uuid}) | VRAM free={free_b / 1e9:.2f}/{total_b / 1e9:.2f} GB | "
        f"CPU threads={torch.get_num_threads()}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        cache_dir=str(hf_root / "hub"),
        local_files_only=True,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    t_load = time.perf_counter()
    model = OlmoeForCausalLM.from_pretrained(
        MODEL_REPO,
        revision=MODEL_REVISION,
        torch_dtype=torch.bfloat16,
        cache_dir=str(hf_root / "hub"),
        local_files_only=True,
    ).to(device)
    model.eval()
    print(
        f"[Model] Loaded {MODEL_REPO} in {time.perf_counter() - t_load:.1f}s | "
        f"VRAM alloc={torch.cuda.memory_allocated(device) / 1e9:.2f} GB",
        flush=True,
    )

    # Save exact BF16 base snapshot once to disk (zero persistent CPU RAM!)
    base_snap_path = out_dir / f"_base_mutable_bf16_{domain}.safetensors"
    save_base_mutable_snapshot(model, base_snap_path)

    param_shapes = [(name, tuple(int(d) for d in p.shape)) for name, p in model.named_parameters()]
    num_layers = int(model.config.num_hidden_layers)
    num_experts = int(model.config.num_experts)

    # Build exact Phase 3 seed=20261210 Batch B splits (Code, Math, Prose) for cross-domain PPL
    p3 = json.loads(PHASE3_SUMMARY_PATH.read_text(encoding="utf-8"))
    master_rng = np.random.default_rng(int(p3["seed"]))
    split_rngs = master_rng.spawn(3)
    code_splits = build_olmoe_python_code_splits(
        tokenizer,
        split_rngs[0],
        seq_len=int(p3["seq_len"]),
        batch_size=int(p3["batch_size"]),
        num_noise_batches=10,
    )
    math_splits = build_olmoe_math_splits(
        tokenizer,
        split_rngs[1],
        seq_len=int(p3["seq_len"]),
        batch_size=int(p3["batch_size"]),
        num_noise_batches=10,
    )
    prose_splits = build_olmoe_prose_splits(
        tokenizer,
        split_rngs[2],
        seq_len=int(p3["seq_len"]),
        batch_size=int(p3["batch_size"]),
        num_noise_batches=10,
    )

    # Build strictly leak-free domain data
    num_sft_needed = args.num_steps * args.micro_batch * args.grad_accum
    if domain == "code":
        domain_data = build_code_domain_data(
            tokenizer,
            code_splits.batch_b.input_ids,
            num_sft_examples=num_sft_needed,
            cal_chunks=args.cal_chunks,
            max_seq_len=args.max_seq_len,
        )
    elif domain == "math":
        domain_data = build_math_domain_data(
            tokenizer,
            math_splits.batch_b.input_ids,
            num_sft_examples=num_sft_needed,
            test_count=args.test_count,
            cal_chunks=args.cal_chunks,
            max_seq_len=args.max_seq_len,
        )
    else:
        domain_data = build_sql_domain_data(
            tokenizer,
            num_sft_examples=num_sft_needed,
            test_count=args.test_count,
            cal_chunks=args.cal_chunks,
            max_seq_len=args.max_seq_len,
        )
    print(f"[Data | {domain}] Hygiene: {json.dumps(domain_data['hygiene'])}", flush=True)

    # Install Stage A5 post-softmax masker and precompute Intact BF16 Batch B references ONCE
    masker = OLMoEExpertMasker(model, masking_mode="post_softmax")
    ev_code_b = OLMoELMEvaluator(masker, code_splits.batch_b, task_name="python_code", micro_batch_size=8)
    ev_math_b = OLMoELMEvaluator(masker, math_splits.batch_b, task_name="math", micro_batch_size=8)
    ev_prose_b = OLMoELMEvaluator(masker, prose_splits.batch_b, task_name="prose", micro_batch_size=8)

    all_on_mask = np.ones(num_layers * num_experts, dtype=np.int8)
    ref_code_ms = ev_code_b.evaluate(all_on_mask)
    ref_math_ms = ev_math_b.evaluate(all_on_mask)
    ref_prose_ms = ev_prose_b.evaluate(all_on_mask)
    ref_b = {
        "code": (float(ref_code_ms.metrics["ppl"]), float(ref_code_ms.metrics["ce_loss"])),
        "math": (float(ref_math_ms.metrics["ppl"]), float(ref_math_ms.metrics["ce_loss"])),
        "prose": (float(ref_prose_ms.metrics["ppl"]), float(ref_prose_ms.metrics["ce_loss"])),
    }

    # Collect intact leak-free domain Batch-A routing stats
    t_cal = time.perf_counter()
    batch_a = domain_data["batch_a"]
    routing_stats = masker.collect_routing_stats([batch_a], micro_batch_size=8)
    print(
        f"[Calibration | {domain}] Collected {routing_stats.total_tokens} tokens in "
        f"{time.perf_counter() - t_cal:.1f}s",
        flush=True,
    )

    hot_16, cold_16 = rank_layer_hot_and_cold(routing_stats.selection_rates, 16)
    hot_32, cold_32 = rank_layer_hot_and_cold(routing_stats.selection_rates, 32)
    muted16_mask = build_uniform_muted_mask(cold_16, num_layers, num_experts)

    def eval_cross_domain_batch_b(mask_arr: np.ndarray) -> dict[str, Any]:
        return {
            "code": evaluate_batch_b_metrics(ev_code_b, mask_arr, *ref_b["code"]),
            "math": evaluate_batch_b_metrics(ev_math_b, mask_arr, *ref_b["math"]),
            "prose": evaluate_batch_b_metrics(ev_prose_b, mask_arr, *ref_b["prose"]),
        }

    def eval_domain_benchmark(
        mask_arr: np.ndarray | None, *, also_4shot: bool = False
    ) -> dict[str, Any]:
        if domain == "code":
            return evaluate_code_domain(
                model,
                tokenizer,
                masker,
                mask_arr,
                domain_data,
                device=device,
                max_new_tokens=384,
                batch_size=args.eval_batch_size,
                timeout_sec=5.0,
            )
        if domain == "math":
            return evaluate_math_domain(
                model,
                tokenizer,
                masker,
                mask_arr,
                domain_data,
                device=device,
                max_new_tokens=384,
                batch_size=args.eval_batch_size,
                also_eval_4shot=also_4shot,
            )
        return evaluate_sql_domain(
            model,
            tokenizer,
            masker,
            mask_arr,
            domain_data,
            device=device,
            max_new_tokens=128,
            batch_size=args.eval_batch_size,
        )

    arm_records: dict[str, dict[str, Any]] = {}
    ram_lock_path = out_dir / ".packed32_ram.lock"
    pad_id = int(tokenizer.pad_token_id)

    selected_arms = (
        {a.strip() for a in args.arms.split(",") if a.strip()} if args.arms else set(ARM_ORDER)
    )
    for arm_id in ARM_ORDER:
        arm_path = arms_dir / f"{arm_id}.json"
        if args.resume and arm_path.exists():
            saved = json.loads(arm_path.read_text(encoding="utf-8"))
            print(
                f"[Resume | {domain}] Loaded {arm_id}: primary={saved['primary_score_pct']:.2f}%",
                flush=True,
            )
            arm_records[arm_id] = saved
            continue
        if arm_id not in selected_arms:
            print(f"[Skip | {domain}] Skipping {arm_id} (not in --arms)", flush=True)
            continue

        t_arm = time.perf_counter()
        print(f"\n==================== [{domain.upper()} | {arm_id}] ====================", flush=True)

        # Always start every arm from bit-exact intact BF16 base weights
        restore_base_mutable_snapshot_(model, base_snap_path)
        masker.clear_mask()

        quant_mode = "bf16"
        active_experts = num_layers * num_experts
        eval_mask: np.ndarray | None = None
        b_mask = all_on_mask
        train_meta: dict[str, Any] | None = None
        quant_diag: dict[str, Any] | None = None
        routing_telemetry: dict[str, Any] = {}
        extra_meta: dict[str, Any] = {}

        if arm_id == "intact_bf16":
            routing_telemetry["hot16_step0"] = measure_batch_ce_and_routing_share(
                model, batch_a, hot_16
            )
            routing_telemetry["cold16_step0"] = measure_batch_ce_and_routing_share(
                model, batch_a, cold_16
            )

        elif arm_id == "intact_int4_g64":
            quant_mode = "int4_g64"
            quant_diag = apply_int4_g64_inplace_(model, group_size=64)

        elif arm_id == "muted16_zero_train":
            active_experts = num_layers * (num_experts - 16)
            eval_mask = muted16_mask
            b_mask = muted16_mask

        elif arm_id == "lora_matched":
            routing_telemetry["hot16_step0"] = measure_batch_ce_and_routing_share(
                model, batch_a, hot_16
            )
            masker.remove_hooks()
            train_meta = train_lora_matched_sft(
                model,
                domain_data["sft_examples"],
                pad_token_id=pad_id,
                num_steps=args.num_steps,
                micro_batch=args.micro_batch,
                grad_accum=args.grad_accum,
                attn_r=32,
                attn_alpha=64.0,
                expert_r=4,
                expert_alpha=8.0,
                lr=2e-4,
                weight_decay=0.01,
                max_grad_norm=1.0,
                seed=20261220,
            )
            masker._install_hooks()
            routing_telemetry["hot16_step160"] = measure_batch_ce_and_routing_share(
                model, batch_a, hot_16
            )

        elif arm_id == "inplace_hot16_sft":
            routing_telemetry["hot16_step0"] = measure_batch_ce_and_routing_share(
                model, batch_a, hot_16
            )
            masker.remove_hooks()
            train_meta = train_sliced_experts_sft(
                model,
                domain_data["sft_examples"],
                hot_16,
                pad_token_id=pad_id,
                num_steps=args.num_steps,
                micro_batch=args.micro_batch,
                grad_accum=args.grad_accum,
                lr_experts=args.lr_experts,
                lr_router=args.lr_router,
                weight_decay=0.01,
                max_grad_norm=1.0,
                lb_loss_coef=0.0,
            )
            masker._install_hooks()
            routing_telemetry["hot16_step160"] = measure_batch_ce_and_routing_share(
                model, batch_a, hot_16
            )

        elif arm_id == "packed16_sft":
            masker.remove_hooks()
            _h16, c16, step0_diag = pack_cold_experts_from_hot_(
                model,
                batch_a,
                routing_stats.selection_rates,
                k_pack=16,
                noise_scale=0.01,
                down_proj_scale=1.0,
                steer_alpha=0.15,
                seed=20261220,
            )
            routing_telemetry["packed_step0"] = step0_diag
            print(
                f"  [Pack16 Step-0] share={step0_diag['packed_topk_share_pct']:.2f}% | "
                f"slot_hit={step0_diag['packed_slot_hit_rate_mean_pct']:.2f}% "
                f"(min={step0_diag['packed_slot_hit_rate_min_pct']:.2f}%, zero={step0_diag['zero_hit_packed_slots']}) | "
                f"dCE={step0_diag['step0_ce_delta_nats']:+.4f} nats",
                flush=True,
            )
            train_meta = train_sliced_experts_sft(
                model,
                domain_data["sft_examples"],
                c16,
                pad_token_id=pad_id,
                num_steps=args.num_steps,
                micro_batch=args.micro_batch,
                grad_accum=args.grad_accum,
                lr_experts=args.lr_experts,
                lr_router=args.lr_router,
                weight_decay=0.01,
                max_grad_norm=1.0,
                lb_loss_coef=0.002,
            )
            routing_telemetry["packed_step160"] = measure_batch_ce_and_routing_share(
                model, batch_a, c16
            )
            print(
                f"  [Pack16 Step-160] share={routing_telemetry['packed_step160']['packed_topk_share_pct']:.2f}% | "
                f"slot_hit={routing_telemetry['packed_step160']['packed_slot_hit_rate_mean_pct']:.2f}% "
                f"(zero={routing_telemetry['packed_step160']['zero_hit_packed_slots']})",
                flush=True,
            )
            save_packed_delta_checkpoint(model, c16, ckpt_dir / "packed16_sft.safetensors")
            masker._install_hooks()

        elif arm_id == "packed32_subagent_sft":
            masker.remove_hooks()
            _h32, c32, step0_diag = pack_cold_experts_from_hot_(
                model,
                batch_a,
                routing_stats.selection_rates,
                k_pack=32,
                noise_scale=0.01,
                down_proj_scale=1.0,
                steer_alpha=0.15,
                seed=20261220,
            )
            routing_telemetry["packed_step0"] = step0_diag
            print(
                f"  [Pack32 Step-0] share={step0_diag['packed_topk_share_pct']:.2f}% | "
                f"slot_hit={step0_diag['packed_slot_hit_rate_mean_pct']:.2f}% "
                f"(min={step0_diag['packed_slot_hit_rate_min_pct']:.2f}%, zero={step0_diag['zero_hit_packed_slots']}) | "
                f"dCE={step0_diag['step0_ce_delta_nats']:+.4f} nats",
                flush=True,
            )
            with host_ram_heavy_lock(ram_lock_path):
                train_meta = train_sliced_experts_sft(
                    model,
                    domain_data["sft_examples"],
                    c32,
                    pad_token_id=pad_id,
                    num_steps=args.num_steps,
                    micro_batch=args.micro_batch,
                    grad_accum=args.grad_accum,
                    lr_experts=args.lr_experts,
                    lr_router=args.lr_router,
                    weight_decay=0.01,
                    max_grad_norm=1.0,
                    lb_loss_coef=0.002,
                )
            routing_telemetry["packed_step160"] = measure_batch_ce_and_routing_share(
                model, batch_a, c32
            )
            print(
                f"  [Pack32 Step-160] share={routing_telemetry['packed_step160']['packed_topk_share_pct']:.2f}% | "
                f"slot_hit={routing_telemetry['packed_step160']['packed_slot_hit_rate_mean_pct']:.2f}% "
                f"(zero={routing_telemetry['packed_step160']['zero_hit_packed_slots']})",
                flush=True,
            )
            save_packed_delta_checkpoint(model, c32, ckpt_dir / "packed32_subagent_sft.safetensors")
            masker._install_hooks()

        elif arm_id == "best_packed_int4_g64":
            p16_score = float(arm_records["packed16_sft"]["primary_score_pct"])
            p32_score = float(arm_records["packed32_subagent_sft"]["primary_score_pct"])
            winner = "packed32_subagent_sft" if p32_score > p16_score else "packed16_sft"
            extra_meta["source_packed_arm"] = winner
            extra_meta["packed16_score_pct"] = p16_score
            extra_meta["packed32_score_pct"] = p32_score
            winner_ckpt = ckpt_dir / f"{winner}.safetensors"
            if not winner_ckpt.exists():
                raise FileNotFoundError(f"Missing packed checkpoint {winner_ckpt}")
            load_packed_delta_checkpoint_(model, winner_ckpt)
            quant_mode = "int4_g64"
            quant_diag = apply_int4_g64_inplace_(model, group_size=64)
            print(
                f"  [Best Packed INT4] Winner={winner} (p16={p16_score:.2f}%, p32={p32_score:.2f}%) | "
                f"SQNR={quant_diag['sqnr_db']} dB",
                flush=True,
            )

        # Evaluate Cross-Domain Batch B PPL (Code, Math, Prose) + Domain Objective Benchmark
        batch_b_metrics = eval_cross_domain_batch_b(b_mask)
        print(
            f"  [Batch B] Code={batch_b_metrics['code']['ppl']:.2f} ({batch_b_metrics['code']['ppl_ratio_vs_bf16']:.2f}x) | "
            f"Math={batch_b_metrics['math']['ppl']:.2f} ({batch_b_metrics['math']['ppl_ratio_vs_bf16']:.2f}x) | "
            f"Prose={batch_b_metrics['prose']['ppl']:.2f} ({batch_b_metrics['prose']['ppl_ratio_vs_bf16']:.2f}x)",
            flush=True,
        )

        bench_res = eval_domain_benchmark(
            eval_mask, also_4shot=(domain == "math" and arm_id == "intact_bf16")
        )
        print(
            f"  [Eval | {domain.upper()}] primary={bench_res['primary_score_pct']:.2f}%"
            + (
                f" (HE={bench_res['humaneval']['pass_at_1_pct']:.2f}%, MBPP={bench_res['mbpp']['pass_at_1_pct']:.2f}%)"
                if domain == "code"
                else ""
            )
            + (
                f" (4-shot guard={bench_res['gsm8k_4shot']['exact_match_pct']:.2f}%)"
                if "gsm8k_4shot" in bench_res
                else ""
            )
            + (
                f" (valid={bench_res['sql_eval']['syntax_valid_pct']:.1f}%, norm_em={bench_res['sql_eval']['norm_em_pct']:.2f}%)"
                if domain == "sql"
                else ""
            ),
            flush=True,
        )

        footprint = compute_weight_footprint_from_param_shapes(
            param_shapes,
            quant_mode=quant_mode,
            active_experts=active_experts,
            total_experts=num_layers * num_experts,
            group_size=64,
        )

        arm_record = {
            "domain": domain,
            "arm_id": arm_id,
            "gpu_uuid": gpu_uuid,
            "quant_mode": quant_mode,
            "active_experts": active_experts,
            "footprint": footprint.to_dict(),
            "quant_diagnostics": quant_diag,
            "training": train_meta,
            "routing_telemetry": routing_telemetry,
            "batch_b": batch_b_metrics,
            "primary_score_pct": bench_res["primary_score_pct"],
            "primary_outcomes": bench_res["primary_outcomes"],
            "benchmark": {
                k: v
                for k, v in bench_res.items()
                if k not in ("primary_score_pct", "primary_outcomes", "raw_problems")
            },
            "raw_problems": bench_res["raw_problems"],
            "extra": extra_meta,
            "elapsed_sec": round(time.perf_counter() - t_arm, 2),
        }
        arm_path.write_text(json.dumps(arm_record, indent=2), encoding="utf-8")
        arm_records[arm_id] = arm_record
        torch.cuda.empty_cache()

    # Clean up base snapshot for this domain & GPU memory
    masker.remove_hooks()
    del ev_code_b, ev_math_b, ev_prose_b, model
    gc.collect()
    torch.cuda.empty_cache()
    if base_snap_path.exists():
        base_snap_path.unlink()

    # Compute domain summary with paired exact McNemar p-values
    domain_summary = build_domain_summary(domain, arm_records, domain_data["hygiene"])
    (domain_dir / "domain_summary.json").write_text(
        json.dumps(domain_summary, indent=2), encoding="utf-8"
    )
    print(f"[Done | {domain.upper()}] Saved {domain_dir / 'domain_summary.json'}", flush=True)
    return domain_summary


def build_domain_summary(
    domain: str, arm_records: dict[str, dict[str, Any]], hygiene: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Compute paired exact McNemar p-values vs intact_bf16, lora_matched, and inplace_hot16_sft."""
    baselines = ["intact_bf16", "lora_matched", "inplace_hot16_sft"]
    arms_compact: dict[str, Any] = {}
    mcnemar_table: dict[str, dict[str, Any]] = {}

    for arm_id in ARM_ORDER:
        if arm_id not in arm_records:
            continue
        rec = arm_records[arm_id]
        outcomes = [bool(x) for x in rec["primary_outcomes"]]
        mcnemar_table[arm_id] = {}
        for base_id in baselines:
            if base_id in arm_records and base_id != arm_id:
                base_out = [bool(x) for x in arm_records[base_id]["primary_outcomes"]]
                mcnemar_table[arm_id][f"vs_{base_id}"] = exact_mcnemar_test(outcomes, base_out)
        # Math 4-shot guard McNemar comparison
        if (
            domain == "math"
            and "intact_bf16" in arm_records
            and "gsm8k_4shot" in arm_records["intact_bf16"].get("benchmark", {})
        ):
            base_4 = [bool(x) for x in arm_records["intact_bf16"]["benchmark"]["gsm8k_4shot"]["outcomes"]]
            mcnemar_table[arm_id]["vs_intact_bf16_4shot"] = exact_mcnemar_test(outcomes, base_4)

        # Code sub-benchmark McNemar (HumanEval & MBPP separately)
        if domain == "code":
            for sub in ("humaneval", "mbpp"):
                sub_out = [bool(x) for x in rec["benchmark"][sub]["outcomes"]]
                for base_id in baselines:
                    if base_id in arm_records and base_id != arm_id:
                        b_sub = [bool(x) for x in arm_records[base_id]["benchmark"][sub]["outcomes"]]
                        mcnemar_table[arm_id][f"{sub}_vs_{base_id}"] = exact_mcnemar_test(
                            sub_out, b_sub
                        )

        arms_compact[arm_id] = {
            "arm_id": arm_id,
            "quant_mode": rec["quant_mode"],
            "footprint_gb": rec["footprint"]["total_gb"],
            "pct_of_bf16": rec["footprint"]["pct_of_bf16_full"],
            "primary_score_pct": rec["primary_score_pct"],
            "benchmark": {
                k: ({sk: sv for sk, sv in v.items() if sk != "outcomes"} if isinstance(v, dict) else v)
                for k, v in rec["benchmark"].items()
            },
            "batch_b": rec["batch_b"],
            "routing_telemetry": rec["routing_telemetry"],
            "training": rec["training"],
            "quant_diagnostics": rec["quant_diagnostics"],
            "extra": rec.get("extra", {}),
            "elapsed_sec": rec["elapsed_sec"],
            "mcnemar": mcnemar_table[arm_id],
        }

    return {
        "domain": domain,
        "hygiene": hygiene or {},
        "arms": arms_compact,
    }


def aggregate_all_domains(out_dir: Path) -> dict[str, Any]:
    """Load saved per-domain arm JSONs across code, math, sql and write track3b_summary.json."""
    domains_payload: dict[str, Any] = {}
    for domain in ("code", "math", "sql"):
        arms_dir = out_dir / domain / "arms"
        if not arms_dir.exists():
            continue
        arm_records: dict[str, dict[str, Any]] = {}
        for arm_id in ARM_ORDER:
            p = arms_dir / f"{arm_id}.json"
            if p.exists():
                arm_records[arm_id] = json.loads(p.read_text(encoding="utf-8"))
        dom_sum_path = out_dir / domain / "domain_summary.json"
        hygiene = (
            json.loads(dom_sum_path.read_text(encoding="utf-8")).get("hygiene", {})
            if dom_sum_path.exists()
            else {}
        )
        if arm_records:
            domains_payload[domain] = build_domain_summary(domain, arm_records, hygiene)

    summary = {
        "experiment": "track3b_expert_packed_specialist_moe_subagents",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "domains": domains_payload,
    }
    out_path = out_dir / "track3b_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Aggregate] Wrote {out_path}", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 3B: Expert-Packed Specialist MoE Subagents.")
    p.add_argument(
        "--domain",
        choices=("code", "math", "sql", "aggregate"),
        required=True,
        help="Single subagent domain to run, or 'aggregate' to combine completed domains.",
    )
    p.add_argument("--gpu", choices=("4090", "3090_a"), default=None)
    p.add_argument("--min-free-gb", type=float, default=19.0)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--num-steps", type=int, default=160)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--cal-chunks", type=int, default=128)
    p.add_argument("--test-count", type=int, default=300)
    p.add_argument("--cpu-threads", type=int, default=16)
    p.add_argument("--lr-experts", type=float, default=1.5e-5)
    p.add_argument("--lr-router", type=float, default=3.0e-5)
    p.add_argument("--arms", type=str, default=None, help="Optional comma-separated subset of arms to run.")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.domain == "aggregate":
        aggregate_all_domains(args.out_dir)
        return
    run_single_domain(args)


if __name__ == "__main__":
    main()
