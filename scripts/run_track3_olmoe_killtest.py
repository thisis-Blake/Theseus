"""Track 3: Decisive OLMoE-1B-7B Kill Test — Post-Softmax Routing-Frequency Pruning vs. Quantization.

Evaluates real greedy generation (HumanEval 164-problem execution pass@1 and GSM8K test[:200]
exact numeric match) plus held-out Batch B PPL & top-1 agreement across 8 matched-memory arms:
  1. bf16_full_1024                 (~13.84 GB, 100.0%): Intact BF16 upper bound
  2. bf16_pruned25_domain_768       (~10.62 GB,  76.7%): BF16 + 25% domain routing-freq pruning
  3. bf16_pruned50_domain_512       ( ~7.40 GB,  53.4%): BF16 + 50% domain routing-freq pruning
  4. bf16_pruned50_cross_domain_512 ( ~7.40 GB,  53.4%): BF16 + 50% cross-domain control mask
  5. int8_g64_full_1024             ( ~7.34 GB,  53.0%): Full OLMoE INT8 (g=64) [matches 50% BF16]
  6. int4_g64_full_1024             ( ~4.19 GB,  30.3%): Full OLMoE INT4 (g=64)
  7. hybrid_int8_g64_pruned25_768   ( ~5.68 GB,  41.0%): INT8 (g=64) + 25% domain pruning
  8. hybrid_int4_g64_pruned25_768   ( ~3.29 GB,  23.7%): Bonus INT4 (g=64) + 25% domain pruning

Strict invariants:
  - Uses Stage A5 fixed ``OLMoEExpertMasker(model, masking_mode="post_softmax")`` as-is.
  - Pins ONLY ``3090_A`` EVGA by UUID (``GPU-SECONDARY-3090A-UUID``) and verifies
    >= 20 GB free VRAM before loading weights. Never touches RTX 4090 or 3090_B.
  - Zero data leakage: Code routing calibration uses Alpaca Python train (strictly disjoint from
    HumanEval and Phase 3 Batch B); Math routing calibration uses GSM8K train ONLY (strictly
    disjoint from GSM8K test and Phase 3 Batch B).
  - Pure-PyTorch group-wise fake weight quantization (g=64 symmetric INT8 with FP16 scales,
    asymmetric INT4 with FP16 scales + mins) on attention and expert weights only, keeping
    embeddings, lm_head, norms, and router gates in BF16.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer, OlmoeForCausalLM  # noqa: E402

from head_census.core.search import top_k_mask_from_ranking  # noqa: E402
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
    build_olmoe_python_code_splits,
)
from head_census.tasks.splits import assert_zero_sequence_overlap  # noqa: E402

MODEL_REPO = "allenai/OLMoE-1B-7B-0924-Instruct"
MODEL_REVISION = "7f1c97f440f06ce36705e4f2b843edb5925f4498"
DEFAULT_OUT_DIR = Path("/mnt/backup/models/census-runs/track3-olmoe-killtest")
PHASE3_SUMMARY_PATH = Path("/mnt/backup/models/census-runs/phase3-olmoe/phase3_olmoe_summary.json")

# Quantized tensor suffixes inside OlmoeForCausalLM
QUANT_LINEAR_SUFFIXES = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
)
QUANT_EXPERT_SUFFIXES = (
    "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj",
)
QUANT_ALL_SUFFIXES = QUANT_LINEAR_SUFFIXES + QUANT_EXPERT_SUFFIXES


# =============================================================================
# 1. Hardware Safety Guard (3090_A ONLY)
# =============================================================================


def resolve_3090_a_device(*, min_free_gb: float = 20.0) -> torch.device:
    """Verify CUDA is pinned exclusively to ``3090_A`` by UUID with >= ``min_free_gb`` free."""
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable; run with CUDA_VISIBLE_DEVICES={RTX_3090_A_UUID}.")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if FORBIDDEN_3090_B_UUID in visible:
        raise RuntimeError(f"Refusing to touch forbidden GPU 3090_B ({FORBIDDEN_3090_B_UUID}).")
    if RTX_4090_UUID in visible:
        raise RuntimeError(
            f"Refusing to touch RTX 4090 ({RTX_4090_UUID}) — reserved for parallel Track 1."
        )
    if visible != RTX_3090_A_UUID:
        raise RuntimeError(
            f"Track 3 must pin ONLY 3090_A by UUID ({RTX_3090_A_UUID!r}); got {visible!r}."
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"Expected exactly 1 visible CUDA device (3090_A), saw {torch.cuda.device_count()}."
        )
    name = torch.cuda.get_device_name(0)
    if "3090" not in name:
        raise RuntimeError(f"Visible GPU 0 is {name!r}, expected RTX 3090 (3090_A).")

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / 1e9
    total_gb = total_bytes / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"3090_A has only {free_gb:.2f}/{total_gb:.2f} GB free VRAM "
            f"(required >= {min_free_gb:.1f} GB). Stopping safely instead of crowding VRAM."
        )
    return torch.device("cuda:0")


# =============================================================================
# 2. Pure-PyTorch Group-Wise Weight Fake-Quantization & Exact Footprint Accounting
# =============================================================================


def _matches_suffix(name: str, suffixes: tuple[str, ...]) -> bool:
    return any(name == s or name.endswith("." + s) for s in suffixes)


def is_quantized_param_name(name: str) -> bool:
    """Return True iff parameter ``name`` is an attention linear or MoE expert weight."""
    return _matches_suffix(name, QUANT_ALL_SUFFIXES)


def is_expert_param_name(name: str) -> bool:
    """Return True iff parameter ``name`` is a 3D MoE expert weight tensor."""
    return _matches_suffix(name, QUANT_EXPERT_SUFFIXES)


def fake_quantize_groupwise_symmetric_int8(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    fp16_scales: bool = True,
) -> torch.Tensor:
    """Group-wise symmetric INT8 ([-127, 127]) fake weight quantization along the last dim.

    Matches standard GGUF Q8_0 / GPTQ-style symmetric per-group quantization with stored FP16
    scales (8 bits/weight + 16 bits/group_size = 8.25 bpw at g=64).
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if weight.ndim < 2:
        raise ValueError(f"Expected >= 2D weight tensor, got shape {tuple(weight.shape)}")
    in_features = int(weight.shape[-1])
    if in_features % group_size != 0:
        raise ValueError(
            f"Last dim {in_features} is not divisible by group_size={group_size} "
            f"for tensor shape {tuple(weight.shape)}"
        )

    orig_shape = weight.shape
    orig_dtype = weight.dtype
    w = weight.detach().to(torch.float32).reshape(-1, group_size)

    max_abs = w.abs().amax(dim=-1, keepdim=True)
    zero_mask = max_abs == 0.0
    scale = max_abs / 127.0
    if fp16_scales:
        # Preserve FP16 subnormals down to ~1e-7 so small-magnitude weight groups stay accurate
        scale = torch.where(
            zero_mask,
            torch.zeros_like(scale),
            scale.clamp_min(1e-7).to(torch.float16).to(torch.float32),
        )
    safe_scale = torch.where(zero_mask, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(w / safe_scale), -127.0, 127.0)
    w_hat = torch.where(zero_mask, torch.zeros_like(w), q * scale)
    return w_hat.reshape(orig_shape).to(orig_dtype)


def fake_quantize_groupwise_asymmetric_int4(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    fp16_meta: bool = True,
) -> torch.Tensor:
    """Group-wise asymmetric INT4 ([0, 15]) fake weight quantization along the last dim.

    Matches standard GPTQ / AWQ / GGUF Q4_1 affine quantization with stored FP16 scale + FP16 min
    per group (4 bits/weight + 32 bits/group_size = 4.50 bpw at g=64).
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if weight.ndim < 2:
        raise ValueError(f"Expected >= 2D weight tensor, got shape {tuple(weight.shape)}")
    in_features = int(weight.shape[-1])
    if in_features % group_size != 0:
        raise ValueError(
            f"Last dim {in_features} is not divisible by group_size={group_size} "
            f"for tensor shape {tuple(weight.shape)}"
        )

    orig_shape = weight.shape
    orig_dtype = weight.dtype
    w = weight.detach().to(torch.float32).reshape(-1, group_size)

    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    span = w_max - w_min
    const_mask = span == 0.0

    scale = span / 15.0
    if fp16_meta:
        w_min_stored = w_min.to(torch.float16).to(torch.float32)
        scale = torch.where(
            const_mask,
            torch.zeros_like(scale),
            scale.clamp_min(1e-7).to(torch.float16).to(torch.float32),
        )
    else:
        w_min_stored = w_min

    safe_scale = torch.where(const_mask, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round((w - w_min_stored) / safe_scale), 0.0, 15.0)
    w_hat = torch.where(const_mask, w_min_stored.expand_as(w), q * scale + w_min_stored)
    return w_hat.reshape(orig_shape).to(orig_dtype)


def fake_quantize_tensor(
    weight: torch.Tensor,
    quant_mode: str,
    *,
    group_size: int = 64,
) -> torch.Tensor:
    """Dispatch fake quantization for ``bf16``, ``int8_g64``, or ``int4_g64``."""
    if quant_mode == "bf16":
        return weight.clone()
    if quant_mode == "int8_g64":
        return fake_quantize_groupwise_symmetric_int8(weight, group_size=group_size)
    if quant_mode == "int4_g64":
        return fake_quantize_groupwise_asymmetric_int4(weight, group_size=group_size)
    raise ValueError(f"Unsupported quant_mode={quant_mode!r}")


def bits_per_weight_for_mode(quant_mode: str, *, group_size: int = 64) -> float:
    """Exact theoretical storage bits per quantized weight including FP16 group metadata."""
    if quant_mode == "bf16":
        return 16.0
    if quant_mode == "int8_g64":
        # 8-bit signed int + 1 FP16 scale per group
        return 8.0 + 16.0 / float(group_size)
    if quant_mode == "int4_g64":
        # 4-bit unsigned int + 1 FP16 scale + 1 FP16 min per group
        return 4.0 + 32.0 / float(group_size)
    raise ValueError(f"Unsupported quant_mode={quant_mode!r}")


@dataclass(frozen=True)
class WeightFootprint:
    """Exact theoretical model weight storage footprint for an OLMoE configuration."""

    quant_mode: str
    group_size: int
    active_experts: int
    total_experts: int
    total_params_full: int
    active_params: int
    embeddings_and_lm_head_bytes: int
    norms_and_router_gates_bytes: int
    attention_bytes: int
    active_experts_bytes: int
    total_bytes: int
    bf16_full_bytes: int
    total_gb: float
    total_gib: float
    pct_of_bf16_full: float
    effective_bpw_on_active_params: float
    effective_bpw_on_full_params: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_weight_footprint_from_param_shapes(
    param_shapes: Sequence[tuple[str, tuple[int, ...]]],
    *,
    quant_mode: str,
    active_experts: int,
    total_experts: int = 1024,
    group_size: int = 64,
) -> WeightFootprint:
    """Compute exact theoretical byte footprint for BF16/INT8/INT4 + optional expert pruning.

    Keeps ``embed_tokens``, ``lm_head``, all norms, and all router gates in BF16 (16 bpw).
    Router gates remain full-width (all 64 rows per layer) to preserve exact post-softmax
    denominator semantics; their total BF16 footprint across 16 layers is only 4.19 MB.
    """
    if not (0 <= active_experts <= total_experts):
        raise ValueError(f"active_experts={active_experts} out of range [0, {total_experts}]")

    q_bpw = bits_per_weight_for_mode(quant_mode, group_size=group_size)
    q_bytes_per_param = q_bpw / 8.0
    bf16_bytes_per_param = 2.0

    emb_params = 0
    norm_gate_params = 0
    attn_params = 0
    expert_params_full = 0

    for name, shape in param_shapes:
        numel = math.prod(int(d) for d in shape)
        if _matches_suffix(name, QUANT_EXPERT_SUFFIXES):
            expert_params_full += numel
        elif _matches_suffix(name, QUANT_LINEAR_SUFFIXES):
            attn_params += numel
        elif "embed_tokens" in name or "lm_head" in name:
            emb_params += numel
        else:
            # Norms (q_norm, k_norm, input_layernorm, post_attention_layernorm, model.norm)
            # and router gates (mlp.gate.weight)
            norm_gate_params += numel

    if expert_params_full % total_experts != 0:
        raise ValueError(
            f"Total expert params {expert_params_full} not divisible by total_experts={total_experts}"
        )
    params_per_expert = expert_params_full // total_experts
    active_expert_params = params_per_expert * active_experts

    emb_bytes = int(round(emb_params * bf16_bytes_per_param))
    norm_gate_bytes = int(round(norm_gate_params * bf16_bytes_per_param))
    attn_bytes = int(round(attn_params * q_bytes_per_param))
    expert_bytes = int(round(active_expert_params * q_bytes_per_param))

    total_bytes = emb_bytes + norm_gate_bytes + attn_bytes + expert_bytes
    total_params_full = emb_params + norm_gate_params + attn_params + expert_params_full
    active_params = emb_params + norm_gate_params + attn_params + active_expert_params
    bf16_full_bytes = total_params_full * 2

    return WeightFootprint(
        quant_mode=quant_mode,
        group_size=group_size,
        active_experts=active_experts,
        total_experts=total_experts,
        total_params_full=total_params_full,
        active_params=active_params,
        embeddings_and_lm_head_bytes=emb_bytes,
        norms_and_router_gates_bytes=norm_gate_bytes,
        attention_bytes=attn_bytes,
        active_experts_bytes=expert_bytes,
        total_bytes=total_bytes,
        bf16_full_bytes=bf16_full_bytes,
        total_gb=round(total_bytes / 1e9, 4),
        total_gib=round(total_bytes / (1024.0**3), 4),
        pct_of_bf16_full=round(100.0 * total_bytes / bf16_full_bytes, 2),
        effective_bpw_on_active_params=round(8.0 * total_bytes / max(1, active_params), 3),
        effective_bpw_on_full_params=round(8.0 * total_bytes / max(1, total_params_full), 3),
    )


def snapshot_quantizable_weights_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Keep an exact BF16 CPU backup of every quantizable tensor for drift-free switching."""
    snap: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_quantized_param_name(name):
                snap[name] = param.detach().to("cpu", copy=True)
    return snap


def apply_quant_mode_from_snapshot(
    model: torch.nn.Module,
    bf16_snapshot: dict[str, torch.Tensor],
    quant_mode: str,
    *,
    group_size: int = 64,
) -> dict[str, float]:
    """Restore BF16 snapshot and apply fake quantization in place; return quantization diagnostics."""
    sq_err_sum = 0.0
    sq_ref_sum = 0.0
    max_abs_err = 0.0
    quantized_tensors = 0
    quantized_params = 0

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in bf16_snapshot:
                continue
            ref_gpu = bf16_snapshot[name].to(device=param.device, dtype=param.dtype)
            if quant_mode == "bf16":
                param.copy_(ref_gpu)
            else:
                q_gpu = fake_quantize_tensor(ref_gpu, quant_mode, group_size=group_size)
                diff = q_gpu.float() - ref_gpu.float()
                sq_err_sum += float((diff * diff).sum().item())
                sq_ref_sum += float((ref_gpu.float() * ref_gpu.float()).sum().item())
                max_abs_err = max(max_abs_err, float(diff.abs().max().item()))
                param.copy_(q_gpu)
                del q_gpu, diff
                quantized_tensors += 1
                quantized_params += int(param.numel())
            del ref_gpu

    rel_rmse = math.sqrt(sq_err_sum / max(sq_ref_sum, 1e-12)) if quantized_tensors > 0 else 0.0
    snr_db = (
        10.0 * math.log10(sq_ref_sum / max(sq_err_sum, 1e-18))
        if quantized_tensors > 0 and sq_err_sum > 0.0
        else float("inf")
    )
    return {
        "quant_mode": quant_mode,
        "group_size": group_size,
        "quantized_tensors": quantized_tensors,
        "quantized_params": quantized_params,
        "relative_rmse": round(rel_rmse, 6),
        "sqnr_db": round(snr_db, 3) if math.isfinite(snr_db) else None,
        "max_abs_err": round(max_abs_err, 6),
    }


# =============================================================================
# 3. GSM8K Numeric Parser & Prompt Builder (Zero Test Leakage)
# =============================================================================


_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_FRACTION_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*/\s*([-+]?\d+(?:\.\d+)?)\s*$")


def normalize_numeric_string(raw: str) -> Decimal | None:
    """Parse a clean numeric token (int, decimal, comma-formatted, or simple fraction)."""
    s = raw.strip()
    if not s:
        return None
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    s = s.rstrip(".,;:!?")
    frac = _FRACTION_RE.match(s)
    if frac:
        try:
            num = Decimal(frac.group(1))
            den = Decimal(frac.group(2))
            if den == 0:
                return None
            return num / den
        except InvalidOperation:
            return None
    try:
        val = Decimal(s)
        if not val.is_finite():
            return None
        return val
    except InvalidOperation:
        return None


def extract_gsm8k_answer(text: str) -> tuple[Decimal | None, bool, str | None]:
    """Extract final numeric answer from a GSM8K generation.

    Returns ``(parsed_decimal, used_hash_marker, raw_matched_str)``.
    Prioritizes the last ``####`` line (standard GSM8K format), cleaning common formatting
    artifacts like ``$``, commas, units, or ``<number>``. Falls back to the last numeric
    token in the text if ``####`` is absent.
    """
    if not text or not text.strip():
        return None, False, None

    if "####" in text:
        tail = text.split("####")[-1].strip()
        first_line = tail.splitlines()[0].strip() if tail else ""
        # Strip LaTeX \boxed{...} or angle-bracket template echoes if present
        cleaned = re.sub(r"\\boxed\{([^}]*)\}", r"\1", first_line)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned).strip()
        # Check simple fraction first (e.g., "3/4")
        frac = _FRACTION_RE.match(cleaned.replace("$", "").strip().rstrip("."))
        if frac:
            val = normalize_numeric_string(frac.group(0))
            if val is not None:
                return val, True, frac.group(0).strip()
        m = _NUMBER_RE.search(cleaned)
        if m:
            val = normalize_numeric_string(m.group(0))
            if val is not None:
                return val, True, m.group(0)

    # Fallback: check \boxed{...} before generic last number
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        m = _NUMBER_RE.search(boxed[-1])
        if m:
            val = normalize_numeric_string(m.group(0))
            if val is not None:
                return val, False, m.group(0)

    matches = _NUMBER_RE.findall(text)
    if matches:
        raw = matches[-1]
        val = normalize_numeric_string(raw)
        if val is not None:
            return val, False, raw
    return None, False, None


def gsm8k_answers_match(
    pred: Decimal | None, gold: Decimal | None, tol: Decimal = Decimal("1e-6")
) -> bool:
    """Return True iff ``pred`` and ``gold`` are finite and numerically equal within ``tol``."""
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= tol


def build_gsm8k_fewshot_prompt(
    tokenizer,
    question: str,
    fewshot_examples: Sequence[tuple[str, str]],
) -> str:
    """Format a GSM8K test question with fixed train-split 4-shot examples in OLMoE chat format."""
    demo_blocks = "\n\n".join(
        f"Question: {q.strip()}\nAnswer: {a.strip()}" for q, a in fewshot_examples
    )
    user_msg = (
        "Solve the following grade school math problem step by step. "
        "End your response with #### followed by the final numeric answer, matching the examples.\n\n"
        f"{demo_blocks}\n\n"
        f"Question: {question.strip()}\n"
        "Answer:"
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


# =============================================================================
# 4. HumanEval Prompt Builder, Code Extractor, & Sandboxed Execution (5s timeout)
# =============================================================================


def build_humaneval_prompt(tokenizer, problem_prompt: str) -> str:
    """Format a HumanEval problem consistently for OLMoE-1B-7B-0924-Instruct."""
    user_msg = (
        "Complete the following Python function. Return only the completed Python code "
        "inside a ```python``` code block.\n\n"
        f"```python\n{problem_prompt}```"
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


def extract_humaneval_code(problem_prompt: str, generation: str, entry_point: str) -> str:
    """Extract runnable Python solution from an instruct generation and pair with prompt context."""
    # Prefer fenced ```python ... ``` block; fall back to any fenced block; fall back to raw text.
    fence = re.search(
        r"```(?:python|py)?\s*\n(.*?)```", generation, flags=re.DOTALL | re.IGNORECASE
    )
    if fence:
        candidate = fence.group(1)
    else:
        # Handle unclosed ```python fence truncated by max_new_tokens
        open_fence = re.search(
            r"```(?:python|py)?\s*\n(.*)", generation, flags=re.DOTALL | re.IGNORECASE
        )
        candidate = open_fence.group(1) if open_fence else generation

    candidate_stripped = candidate.strip("\n")
    def_pattern = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b", flags=re.MULTILINE)

    if def_pattern.search(candidate_stripped):
        # Preserve any imports or helper functions declared before `def <entry_point>` in prompt
        m_prompt = def_pattern.search(problem_prompt)
        prefix = problem_prompt[: m_prompt.start()].rstrip() if m_prompt else ""
        if prefix:
            return f"{prefix}\n\n{candidate_stripped}\n"
        return f"{candidate_stripped}\n"

    # Otherwise treat as function body completion: truncate stray top-level code after body
    stops = ("\ndef ", "\nclass ", "\nif __name__", "\nassert ", "\nprint(", "\n```")
    cut = len(candidate)
    for marker in stops:
        idx = candidate.find(marker)
        if idx != -1 and idx < cut:
            cut = idx
    body = candidate[:cut]
    # Ensure first non-empty line is indented if model omitted leading spaces
    lines = body.splitlines()
    first_nonempty = next((ln for ln in lines if ln.strip()), "")
    if first_nonempty and not first_nonempty.startswith((" ", "\t")):
        body = "\n".join(("    " + ln if ln.strip() else ln) for ln in lines)
    return f"{problem_prompt}{body}\n"


def execute_humaneval_solution(
    solution_code: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Execute one HumanEval solution in an isolated subprocess with a strict wall-clock timeout.

    Kills the entire subprocess process group on timeout so runaway child processes or infinite
    loops cannot linger.
    """
    program = f"{solution_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="track3_he_") as tmpdir:
        script_path = Path(tmpdir) / "run_eval.py"
        script_path.write_text(program, encoding="utf-8")

        def _preexec() -> None:
            # Start a fresh process group so timeout kills any spawned children cleanly
            os.setsid()
            try:
                import resource

                # 2 GB virtual memory cap & small file size cap to prevent runaway allocations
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


def _classify_python_error(stderr: str) -> str:
    if not stderr:
        return "runtime_error"
    for err in (
        "SyntaxError",
        "IndentationError",
        "AssertionError",
        "NameError",
        "TypeError",
        "ValueError",
        "IndexError",
        "RecursionError",
        "MemoryError",
    ):
        if err in stderr:
            return err
    return "runtime_error"


# =============================================================================
# 5. Strictly Leak-Free Calibration Splits & Routing Frequency Ranking
# =============================================================================


def build_leak_free_calibration_batches(
    tokenizer,
    code_batch_b_ids: torch.Tensor,
    math_batch_b_ids: torch.Tensor,
    gsm8k_test_questions: set[str],
    *,
    num_chunks: int = 128,
    seq_len: int = 128,
    seed: int = 20261220,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, str]]]:
    """Build strictly leak-free Code & Math routing calibration tensors (16,384 tokens each).

    - Code calibration: ``iamtarun/python_code_instructions_18k_alpaca`` train split, excluding
      every token sequence appearing in Phase 3 ``python_code`` Batch B (and inherently disjoint
      from ``openai/openai_humaneval``).
    - Math calibration: ``openai/gsm8k`` ``train`` split ONLY (indices >= 4, excluding the 4
      fixed few-shot examples), verifying zero question overlap with ``gsm8k`` ``test`` AND zero
      chunk overlap with Phase 3 ``math`` Batch B!
    """
    cache_root = enforce_hf_home()
    rng = np.random.default_rng(seed)

    # 1. Code calibration (Alpaca Python train, excluding code_batch_b)
    ds_code = load_dataset(
        "iamtarun/python_code_instructions_18k_alpaca",
        split="train",
        cache_dir=str(cache_root / "datasets"),
    )
    code_texts: list[str] = []
    for row in ds_code:
        code = str(row.get("output") or "").strip()
        instr = str(row.get("instruction") or "").strip()
        if len(code) >= 80 and ("def " in code or "class " in code or "import " in code):
            code_texts.append(f"# {instr}\n{code}")

    code_b_set = {tuple(int(x) for x in row) for row in code_batch_b_ids.tolist()}
    code_pool = _build_unique_chunks(
        code_texts, tokenizer, seq_len=seq_len, max_chunks=num_chunks * 8
    )
    code_clean = [c for c in code_pool if tuple(int(x) for x in c.tolist()) not in code_b_set]
    if len(code_clean) < num_chunks:
        raise RuntimeError(
            f"Only {len(code_clean)} clean code calibration chunks, need {num_chunks}"
        )
    code_pick = rng.choice(len(code_clean), size=num_chunks, replace=False)
    code_cal = torch.as_tensor(
        np.stack([code_clean[int(i)] for i in code_pick], axis=0), dtype=torch.long
    )
    assert_zero_sequence_overlap({"code_cal": code_cal, "code_batch_b": code_batch_b_ids})

    # 2. Math calibration (GSM8K TRAIN ONLY — NEVER test!)
    ds_gsm_train = load_dataset(
        "openai/gsm8k", "main", split="train", cache_dir=str(cache_root / "datasets")
    )
    fewshot_examples = [
        (str(ds_gsm_train[i]["question"]).strip(), str(ds_gsm_train[i]["answer"]).strip())
        for i in range(4)
    ]
    math_texts: list[str] = []
    for i in range(4, len(ds_gsm_train)):
        q = str(ds_gsm_train[i]["question"]).strip()
        a = str(ds_gsm_train[i]["answer"]).strip()
        if q and a and q not in gsm8k_test_questions:
            math_texts.append(f"Question: {q}\nSolution:\n{a}")

    math_b_set = {tuple(int(x) for x in row) for row in math_batch_b_ids.tolist()}
    math_pool = _build_unique_chunks(
        math_texts, tokenizer, seq_len=seq_len, max_chunks=num_chunks * 8
    )
    math_clean = [c for c in math_pool if tuple(int(x) for x in c.tolist()) not in math_b_set]
    if len(math_clean) < num_chunks:
        raise RuntimeError(
            f"Only {len(math_clean)} clean math calibration chunks, need {num_chunks}"
        )
    math_pick = rng.choice(len(math_clean), size=num_chunks, replace=False)
    math_cal = torch.as_tensor(
        np.stack([math_clean[int(i)] for i in math_pick], axis=0), dtype=torch.long
    )
    assert_zero_sequence_overlap({"math_cal": math_cal, "math_batch_b": math_batch_b_ids})

    return code_cal, math_cal, fewshot_examples


def rank_experts_by_routing_frequency(selection_rates: np.ndarray) -> tuple[int, ...]:
    """Deterministic descending ranking of 1,024 experts by intact top-k selection rate."""
    flat = np.asarray(selection_rates, dtype=np.float64).reshape(-1)
    order = np.lexsort((np.arange(flat.size, dtype=np.int64), -flat))
    return tuple(int(u) for u in order)


def summarize_mask_layer_balance(
    mask: np.ndarray, num_layers: int = 16, num_experts: int = 64
) -> dict[str, Any]:
    """Report per-layer active expert counts for a 1,024-unit binary mask."""
    counts = np.asarray(mask, dtype=np.int64).reshape(num_layers, num_experts).sum(axis=1)
    return {
        "total_active": int(counts.sum()),
        "min_per_layer": int(counts.min()),
        "max_per_layer": int(counts.max()),
        "layers_below_top8": int((counts < 8).sum()),
        "per_layer": [int(c) for c in counts.tolist()],
    }


# =============================================================================
# 6. Batched Greedy Generation & Evaluation Runners
# =============================================================================


@torch.no_grad()
def generate_greedy_batched(
    model: OlmoeForCausalLM,
    tokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    device: torch.device,
) -> tuple[list[str], list[int], float]:
    """Run deterministic greedy decoding (``do_sample=False``) across ``prompts`` in batches."""
    t0 = time.perf_counter()
    generations: list[str] = []
    token_counts: list[int] = []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    for start in range(0, len(prompts), batch_size):
        batch_prompts = list(prompts[start : start + batch_size])
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        prompt_width = int(input_ids.shape[1])

        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=int(tokenizer.pad_token_id),
            eos_token_id=int(tokenizer.eos_token_id),
            use_cache=True,
        )
        new_ids = out[:, prompt_width:].detach().cpu()
        for row in new_ids:
            # Count tokens up to first eos/pad
            row_list = row.tolist()
            n_tok = 0
            for tid in row_list:
                if tid in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                    break
                n_tok += 1
            token_counts.append(n_tok)
            text = tokenizer.decode(
                row[:n_tok],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            generations.append(text)
        del enc, input_ids, attention_mask, out, new_ids

    elapsed = time.perf_counter() - t0
    return generations, token_counts, elapsed


def evaluate_humaneval_arm(
    model: OlmoeForCausalLM,
    tokenizer,
    masker: OLMoEExpertMasker,
    mask: np.ndarray | None,
    he_rows: list[dict[str, Any]],
    he_prompts: list[str],
    *,
    device: torch.device,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Generate and sandbox-execute all 164 HumanEval problems for one arm."""
    masker.set_mask(mask)
    try:
        generations, token_counts, gen_sec = generate_greedy_batched(
            model,
            tokenizer,
            he_prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
        )
    finally:
        masker.clear_mask()

    t_exec = time.perf_counter()
    per_problem: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    passed = 0
    for row, gen, n_tok in zip(he_rows, generations, token_counts, strict=True):
        code = extract_humaneval_code(row["prompt"], gen, row["entry_point"])
        exec_res = execute_humaneval_solution(
            code, row["test"], row["entry_point"], timeout_sec=timeout_sec
        )
        passed += int(exec_res["passed"])
        st = exec_res["status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        per_problem.append(
            {
                "task_id": row["task_id"],
                "entry_point": row["entry_point"],
                "passed": exec_res["passed"],
                "status": st,
                "elapsed_sec": exec_res["elapsed_sec"],
                "gen_tokens": n_tok,
                "generation": gen,
                "extracted_code": code,
                "stderr_tail": exec_res["stderr_tail"],
            }
        )
    exec_sec = time.perf_counter() - t_exec
    n_total = len(he_rows)
    return {
        "n_total": n_total,
        "n_passed": passed,
        "pass_at_1": round(passed / max(1, n_total), 5),
        "pass_at_1_pct": round(100.0 * passed / max(1, n_total), 2),
        "status_counts": status_counts,
        "mean_gen_tokens": round(float(np.mean(token_counts)), 2),
        "gen_seconds": round(gen_sec, 2),
        "exec_seconds": round(exec_sec, 2),
        "problems": per_problem,
    }


def evaluate_gsm8k_arm(
    model: OlmoeForCausalLM,
    tokenizer,
    masker: OLMoEExpertMasker,
    mask: np.ndarray | None,
    gsm_rows: list[dict[str, Any]],
    gsm_prompts: list[str],
    *,
    device: torch.device,
    max_new_tokens: int = 384,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Generate and exact-match score GSM8K test[:200] for one arm."""
    masker.set_mask(mask)
    try:
        generations, token_counts, gen_sec = generate_greedy_batched(
            model,
            tokenizer,
            gsm_prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
        )
    finally:
        masker.clear_mask()

    per_problem: list[dict[str, Any]] = []
    n_exact = 0
    n_strict_hash_exact = 0
    n_used_hash = 0
    n_parsed = 0

    for idx, (row, gen, n_tok) in enumerate(zip(gsm_rows, generations, token_counts, strict=True)):
        gold_val, _, gold_raw = extract_gsm8k_answer(row["answer"])
        pred_val, used_hash, pred_raw = extract_gsm8k_answer(gen)
        is_exact = gsm8k_answers_match(pred_val, gold_val)
        n_exact += int(is_exact)
        n_strict_hash_exact += int(is_exact and used_hash)
        n_used_hash += int(used_hash)
        n_parsed += int(pred_val is not None)
        per_problem.append(
            {
                "problem_idx": idx,
                "exact_match": is_exact,
                "used_hash_marker": used_hash,
                "gold_raw": gold_raw,
                "gold_val": str(gold_val) if gold_val is not None else None,
                "pred_raw": pred_raw,
                "pred_val": str(pred_val) if pred_val is not None else None,
                "gen_tokens": n_tok,
                "generation": gen,
            }
        )

    n_total = len(gsm_rows)
    return {
        "n_total": n_total,
        "n_exact": n_exact,
        "exact_match": round(n_exact / max(1, n_total), 5),
        "exact_match_pct": round(100.0 * n_exact / max(1, n_total), 2),
        "strict_hash_exact_pct": round(100.0 * n_strict_hash_exact / max(1, n_total), 2),
        "hash_format_rate_pct": round(100.0 * n_used_hash / max(1, n_total), 2),
        "parseable_rate_pct": round(100.0 * n_parsed / max(1, n_total), 2),
        "mean_gen_tokens": round(float(np.mean(token_counts)), 2),
        "gen_seconds": round(gen_sec, 2),
        "problems": per_problem,
    }


def evaluate_batch_b_metrics(
    ev_b: OLMoELMEvaluator,
    mask: np.ndarray,
    intact_ppl: float,
    intact_ce: float,
) -> dict[str, float]:
    """Evaluate Batch B CE loss, PPL, PPL ratio, KLD, accuracy, and top-1 agreement vs Intact BF16."""
    ms = ev_b.evaluate(mask)
    ce = float(ms.metrics["ce_loss"])
    ppl = float(ms.metrics["ppl"])
    return {
        "ce_loss": round(ce, 5),
        "nats_drop_vs_bf16": round(ce - intact_ce, 5),
        "ppl": round(ppl, 4),
        "ppl_ratio_vs_bf16": round(ppl / max(intact_ppl, 1e-12), 4),
        "kld_vs_bf16": round(float(ms.metrics["kld"]), 5),
        "accuracy": round(float(ms.metrics["accuracy"]), 5),
        "top1_agreement_vs_bf16": round(float(ms.metrics["top1_agreement"]), 5),
    }


# =============================================================================
# 7. Arm Specification & Main Orchestrator
# =============================================================================


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    label: str
    quant_mode: str  # "bf16" | "int8_g64" | "int4_g64"
    active_experts: int  # 1024 | 768 | 512
    code_mask_key: str  # "all_on" | "code_768" | "code_512" | "math_512"
    math_mask_key: str  # "all_on" | "math_768" | "math_512" | "code_512"


ARM_SPECS: tuple[ArmSpec, ...] = (
    # Group 1: BF16 arms (zero re-quantization overhead between them)
    ArmSpec(
        arm_id="bf16_full_1024",
        label="Intact BF16 Full (1024)",
        quant_mode="bf16",
        active_experts=1024,
        code_mask_key="all_on",
        math_mask_key="all_on",
    ),
    ArmSpec(
        arm_id="bf16_pruned25_domain_768",
        label="BF16 Domain Pruned 25% (768)",
        quant_mode="bf16",
        active_experts=768,
        code_mask_key="code_768",
        math_mask_key="math_768",
    ),
    ArmSpec(
        arm_id="bf16_pruned50_domain_512",
        label="BF16 Domain Pruned 50% (512)",
        quant_mode="bf16",
        active_experts=512,
        code_mask_key="code_512",
        math_mask_key="math_512",
    ),
    ArmSpec(
        arm_id="bf16_pruned50_cross_domain_512",
        label="BF16 Cross-Domain Control 50% (512)",
        quant_mode="bf16",
        active_experts=512,
        code_mask_key="math_512",
        math_mask_key="code_512",
    ),
    # Group 2: INT8 g=64 arms
    ArmSpec(
        arm_id="int8_g64_full_1024",
        label="Full OLMoE INT8 g=64 (1024)",
        quant_mode="int8_g64",
        active_experts=1024,
        code_mask_key="all_on",
        math_mask_key="all_on",
    ),
    ArmSpec(
        arm_id="hybrid_int8_g64_pruned25_768",
        label="Hybrid INT8 g=64 + 25% Domain Pruned (768)",
        quant_mode="int8_g64",
        active_experts=768,
        code_mask_key="code_768",
        math_mask_key="math_768",
    ),
    # Group 3: INT4 g=64 arms (including bonus INT4 + 25% pruned)
    ArmSpec(
        arm_id="int4_g64_full_1024",
        label="Full OLMoE INT4 g=64 (1024)",
        quant_mode="int4_g64",
        active_experts=1024,
        code_mask_key="all_on",
        math_mask_key="all_on",
    ),
    ArmSpec(
        arm_id="hybrid_int4_g64_pruned25_768",
        label="Bonus Hybrid INT4 g=64 + 25% Domain Pruned (768)",
        quant_mode="int4_g64",
        active_experts=768,
        code_mask_key="code_768",
        math_mask_key="math_768",
    ),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 3 OLMoE pruning vs. quantization kill test.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--gsm8k-count", type=int, default=200)
    p.add_argument("--humaneval-timeout", type=float, default=5.0)
    p.add_argument("--cal-chunks", type=int, default=128)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument(
        "--resume", action="store_true", help="Reuse completed arm JSON files if present."
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    hf_root = enforce_hf_home()
    device = resolve_3090_a_device(min_free_gb=20.0)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    arms_dir = out_dir / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)

    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"[Track 3 Hygiene] HF_HOME={hf_root} | GPU={torch.cuda.get_device_name(0)} "
        f"(UUID={RTX_3090_A_UUID}) | VRAM free={free_b / 1e9:.2f}/{total_b / 1e9:.2f} GB",
        flush=True,
    )

    # Load model & tokenizer strictly from local cache under /mnt/backup/models/census-hf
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
        f"VRAM allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB",
        flush=True,
    )

    param_shapes = [(name, tuple(int(d) for d in p.shape)) for name, p in model.named_parameters()]

    # Load benchmark datasets (HumanEval all 164, GSM8K test[:200])
    ds_he = load_dataset(
        "openai/openai_humaneval", split="test", cache_dir=str(hf_root / "datasets")
    )
    he_rows = [dict(ds_he[i]) for i in range(len(ds_he))]
    he_prompts = [build_humaneval_prompt(tokenizer, r["prompt"]) for r in he_rows]

    ds_gsm_test = load_dataset(
        "openai/gsm8k", "main", split="test", cache_dir=str(hf_root / "datasets")
    )
    gsm8k_all_test_questions = {str(r["question"]).strip() for r in ds_gsm_test}
    gsm_rows = [dict(ds_gsm_test[i]) for i in range(min(args.gsm8k_count, len(ds_gsm_test)))]

    # Rebuild exact Phase 3 seed=20261210 Batch B splits for PPL/top-1 comparison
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

    # Strictly leak-free calibration splits (16,384 tokens each) + 4 train-only GSM8K few-shot demos
    code_cal, math_cal, gsm_fewshot = build_leak_free_calibration_batches(
        tokenizer,
        code_splits.batch_b.input_ids,
        math_splits.batch_b.input_ids,
        gsm8k_all_test_questions,
        num_chunks=args.cal_chunks,
        seq_len=128,
    )
    gsm_prompts = [
        build_gsm8k_fewshot_prompt(tokenizer, r["question"], gsm_fewshot) for r in gsm_rows
    ]

    # Install Stage A5 fixed post-softmax pre-topk masker (untouched head_census/models/olmoe.py!)
    masker = OLMoEExpertMasker(model, masking_mode="post_softmax")

    # Instantiate Batch B evaluators ONCE on Intact BF16 so all arms compare top-1 & KLD vs BF16!
    print(
        "[Calibration] Precomputing Intact BF16 Batch B references & leak-free routing stats...",
        flush=True,
    )
    ev_code_b = OLMoELMEvaluator(
        masker, code_splits.batch_b, task_name="python_code", micro_batch_size=8
    )
    ev_math_b = OLMoELMEvaluator(masker, math_splits.batch_b, task_name="math", micro_batch_size=8)

    all_on_mask = np.ones(1024, dtype=np.int8)
    intact_code_ms = ev_code_b.evaluate(all_on_mask)
    intact_math_ms = ev_math_b.evaluate(all_on_mask)
    intact_code_ppl = float(intact_code_ms.metrics["ppl"])
    intact_code_ce = float(intact_code_ms.metrics["ce_loss"])
    intact_math_ppl = float(intact_math_ms.metrics["ppl"])
    intact_math_ce = float(intact_math_ms.metrics["ce_loss"])

    # Collect strictly leak-free intact BF16 routing frequencies
    t_cal = time.perf_counter()
    code_stats = masker.collect_routing_stats([code_cal], micro_batch_size=8)
    math_stats = masker.collect_routing_stats([math_cal], micro_batch_size=8)
    print(
        f"[Calibration] Collected {code_stats.total_tokens} Code tokens (Alpaca train) and "
        f"{math_stats.total_tokens} Math tokens (GSM8K train ONLY) in {time.perf_counter() - t_cal:.1f}s",
        flush=True,
    )

    code_rates = code_stats.selection_rates.reshape(-1)
    math_rates = math_stats.selection_rates.reshape(-1)
    code_ranked = rank_experts_by_routing_frequency(code_rates)
    math_ranked = rank_experts_by_routing_frequency(math_rates)

    # Cross-check against Phase 3 saved Batch A stats for transparency
    p3_code_rates = np.asarray(
        p3["tasks"]["python_code"]["routing_stats_a"]["selection_rates_by_unit"], dtype=np.float64
    )
    p3_math_rates = np.asarray(
        p3["tasks"]["math"]["routing_stats_a"]["selection_rates_by_unit"], dtype=np.float64
    )
    r_code_math = float(np.corrcoef(code_rates, math_rates)[0, 1])
    r_code_vs_p3 = float(np.corrcoef(code_rates, p3_code_rates)[0, 1])
    r_math_vs_p3 = float(np.corrcoef(math_rates, p3_math_rates)[0, 1])

    masks: dict[str, np.ndarray] = {
        "all_on": all_on_mask,
        "code_768": top_k_mask_from_ranking(code_ranked, 768, 1024),
        "code_512": top_k_mask_from_ranking(code_ranked, 512, 1024),
        "math_768": top_k_mask_from_ranking(math_ranked, 768, 1024),
        "math_512": top_k_mask_from_ranking(math_ranked, 512, 1024),
    }

    def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
        inter = int(np.logical_and(a == 1, b == 1).sum())
        union = int(np.logical_or(a == 1, b == 1).sum())
        return round(inter / max(1, union), 4)

    calibration_summary = {
        "code_source": "iamtarun/python_code_instructions_18k_alpaca (train, disjoint from HumanEval & Batch B)",
        "math_source": "openai/gsm8k (train[4:] ONLY, disjoint from GSM8K test & Batch B)",
        "code_tokens": int(code_stats.total_tokens),
        "math_tokens": int(math_stats.total_tokens),
        "pearson_r_code_vs_math": round(r_code_math, 4),
        "pearson_r_code_vs_phase3_batch_a": round(r_code_vs_p3, 4),
        "pearson_r_math_train_vs_phase3_batch_a": round(r_math_vs_p3, 4),
        "jaccard_code512_vs_math512": _jaccard(masks["code_512"], masks["math_512"]),
        "jaccard_code768_vs_math768": _jaccard(masks["code_768"], masks["math_768"]),
        "overlap_count_code512_vs_math512": int(
            np.logical_and(masks["code_512"] == 1, masks["math_512"] == 1).sum()
        ),
        "mask_layer_balance": {
            k: summarize_mask_layer_balance(v) for k, v in masks.items() if k != "all_on"
        },
        "code_selection_rates": [round(float(x), 6) for x in code_rates.tolist()],
        "math_selection_rates": [round(float(x), 6) for x in math_rates.tolist()],
    }
    print(
        f"[Calibration] Code-vs-Math routing r={r_code_math:.3f}, "
        f"50%-mask overlap={calibration_summary['overlap_count_code512_vs_math512']}/512 "
        f"(Jaccard={calibration_summary['jaccard_code512_vs_math512']:.3f}) | "
        f"min/layer: code512={calibration_summary['mask_layer_balance']['code_512']['min_per_layer']}, "
        f"math512={calibration_summary['mask_layer_balance']['math_512']['min_per_layer']}",
        flush=True,
    )

    # Snapshot exact BF16 quantizable weights to CPU RAM (~13.4 GB, 105 GB available)
    t_snap = time.perf_counter()
    bf16_snapshot = snapshot_quantizable_weights_cpu(model)
    print(
        f"[Snapshot] Saved {len(bf16_snapshot)} BF16 tensors to CPU RAM in {time.perf_counter() - t_snap:.1f}s",
        flush=True,
    )

    current_quant_mode = "bf16"
    quant_diags_by_mode: dict[str, dict[str, Any]] = {
        "bf16": {
            "quant_mode": "bf16",
            "group_size": args.group_size,
            "relative_rmse": 0.0,
            "sqnr_db": None,
        }
    }
    arm_summaries: list[dict[str, Any]] = []

    for spec in ARM_SPECS:
        arm_raw_path = arms_dir / f"{spec.arm_id}.json"
        footprint = compute_weight_footprint_from_param_shapes(
            param_shapes,
            quant_mode=spec.quant_mode,
            active_experts=spec.active_experts,
            total_experts=1024,
            group_size=args.group_size,
        )

        if args.resume and arm_raw_path.exists():
            saved = json.loads(arm_raw_path.read_text(encoding="utf-8"))
            print(
                f"[Resume] Loaded completed arm {spec.arm_id}: "
                f"HE={saved['humaneval']['pass_at_1_pct']:.2f}% | "
                f"GSM8K={saved['gsm8k']['exact_match_pct']:.2f}%",
                flush=True,
            )
            arm_summaries.append({k: v for k, v in saved.items() if k != "raw_outputs"})
            continue

        t_arm = time.perf_counter()
        print(
            f"\n==================== [{spec.arm_id}] {spec.label} "
            f"({footprint.total_gb:.2f} GB / {footprint.pct_of_bf16_full:.1f}% BF16) ====================",
            flush=True,
        )

        if spec.quant_mode != current_quant_mode:
            t_q = time.perf_counter()
            q_diag = apply_quant_mode_from_snapshot(
                model, bf16_snapshot, spec.quant_mode, group_size=args.group_size
            )
            current_quant_mode = spec.quant_mode
            quant_diags_by_mode[spec.quant_mode] = q_diag
            torch.cuda.empty_cache()
            print(
                f"  [Quant] Applied {spec.quant_mode} in {time.perf_counter() - t_q:.1f}s | "
                f"rel_rmse={q_diag['relative_rmse']:.5f} | SQNR={q_diag['sqnr_db']} dB",
                flush=True,
            )

        code_mask = masks[spec.code_mask_key]
        math_mask = masks[spec.math_mask_key]

        # 1. Batch B PPL & top-1 agreement vs Intact BF16
        code_batch_b_res = evaluate_batch_b_metrics(
            ev_code_b, code_mask, intact_code_ppl, intact_code_ce
        )
        math_batch_b_res = evaluate_batch_b_metrics(
            ev_math_b, math_mask, intact_math_ppl, intact_math_ce
        )
        print(
            f"  [Batch B] Code: PPL={code_batch_b_res['ppl']:.2f} ({code_batch_b_res['ppl_ratio_vs_bf16']:.2f}x), "
            f"top1={100 * code_batch_b_res['top1_agreement_vs_bf16']:.1f}% | "
            f"Math: PPL={math_batch_b_res['ppl']:.2f} ({math_batch_b_res['ppl_ratio_vs_bf16']:.2f}x), "
            f"top1={100 * math_batch_b_res['top1_agreement_vs_bf16']:.1f}%",
            flush=True,
        )

        # 2. HumanEval (all 164 problems, real sandboxed Python execution)
        he_res = evaluate_humaneval_arm(
            model,
            tokenizer,
            masker,
            None if spec.code_mask_key == "all_on" else code_mask,
            he_rows,
            he_prompts,
            device=device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            timeout_sec=args.humaneval_timeout,
        )
        print(
            f"  [HumanEval] {he_res['n_passed']}/{he_res['n_total']} "
            f"({he_res['pass_at_1_pct']:.2f}% pass@1) | "
            f"gen={he_res['gen_seconds']:.1f}s exec={he_res['exec_seconds']:.1f}s | "
            f"statuses={he_res['status_counts']}",
            flush=True,
        )

        # 3. GSM8K test[:200] (exact final numeric answer match)
        gsm_res = evaluate_gsm8k_arm(
            model,
            tokenizer,
            masker,
            None if spec.math_mask_key == "all_on" else math_mask,
            gsm_rows,
            gsm_prompts,
            device=device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
        print(
            f"  [GSM8K] {gsm_res['n_exact']}/{gsm_res['n_total']} "
            f"({gsm_res['exact_match_pct']:.2f}% exact, "
            f"hash_fmt={gsm_res['hash_format_rate_pct']:.1f}%) | "
            f"gen={gsm_res['gen_seconds']:.1f}s",
            flush=True,
        )

        arm_elapsed = round(time.perf_counter() - t_arm, 2)
        arm_summary = {
            "arm_id": spec.arm_id,
            "label": spec.label,
            "quant_mode": spec.quant_mode,
            "active_experts": spec.active_experts,
            "code_mask_key": spec.code_mask_key,
            "math_mask_key": spec.math_mask_key,
            "footprint": footprint.to_dict(),
            "quant_diagnostics": quant_diags_by_mode[spec.quant_mode],
            "batch_b": {
                "python_code": code_batch_b_res,
                "math": math_batch_b_res,
            },
            "humaneval": {k: v for k, v in he_res.items() if k != "problems"},
            "gsm8k": {k: v for k, v in gsm_res.items() if k != "problems"},
            "elapsed_sec": arm_elapsed,
        }
        arm_full_record = {
            **arm_summary,
            "raw_outputs": {
                "humaneval": he_res["problems"],
                "gsm8k": gsm_res["problems"],
            },
        }
        arm_raw_path.write_text(json.dumps(arm_full_record, indent=2), encoding="utf-8")
        arm_summaries.append(arm_summary)
        torch.cuda.empty_cache()

    # Cleanup GPU cleanly
    masker.remove_hooks()
    del bf16_snapshot, ev_code_b, ev_math_b, model
    gc.collect()
    torch.cuda.empty_cache()

    total_elapsed = round(time.perf_counter() - t_start, 2)
    summary_payload = {
        "experiment": "track3_olmoe_pruning_vs_quantization_killtest",
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "gpu_uuid": RTX_3090_A_UUID,
        "masking_mode": "post_softmax",
        "decoding": {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "humaneval_n": len(he_rows),
            "humaneval_timeout_sec": args.humaneval_timeout,
            "gsm8k_n": len(gsm_rows),
            "gsm8k_slice": f"test[:{len(gsm_rows)}]",
            "gsm8k_fewshot_k": len(gsm_fewshot),
        },
        "calibration": calibration_summary,
        "arms": arm_summaries,
        "elapsed_seconds": total_elapsed,
    }
    summary_path = out_dir / "track3_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Print crisp final scoreboard
    print("\n" + "=" * 112)
    print(
        f"{'Arm':34s} | {'Mem GB':>7s} | {'%BF16':>6s} | {'HE pass@1':>10s} | "
        f"{'Code PPL':>11s} | {'Code T1':>7s} | {'GSM8K EM':>10s} | {'Math PPL':>11s} | {'Math T1':>7s}"
    )
    print("-" * 112)
    for a in arm_summaries:
        fp = a["footprint"]
        he = a["humaneval"]
        gs = a["gsm8k"]
        cb = a["batch_b"]["python_code"]
        mb = a["batch_b"]["math"]
        print(
            f"{a['arm_id']:34s} | {fp['total_gb']:7.2f} | {fp['pct_of_bf16_full']:5.1f}% | "
            f"{he['pass_at_1_pct']:6.2f}% ({he['n_passed']:3d}) | "
            f"{cb['ppl']:5.2f} ({cb['ppl_ratio_vs_bf16']:.2f}x) | {100 * cb['top1_agreement_vs_bf16']:6.1f}% | "
            f"{gs['exact_match_pct']:6.2f}% ({gs['n_exact']:3d}) | "
            f"{mb['ppl']:5.2f} ({mb['ppl_ratio_vs_bf16']:.2f}x) | {100 * mb['top1_agreement_vs_bf16']:6.1f}%"
        )
    print("=" * 112)
    print(f"[Done] Track 3 completed in {total_elapsed:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
