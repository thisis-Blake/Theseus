"""Bit-Exact Expanded-Expert OLMoE BF16 GGUF Exporter, LoRA GGUF Converter, and Parity Verifier.

Exports:
  1. Expanded Cartridge BF16 GGUF (64E -> 66E / 68E / 72E): copies EVERY base tensor verbatim
     (0 bits modified on all 64 base experts, all 64 base router rows, attention, norms, embeddings)
     and appends the new cartridge experts/router rows cleanly along the expert axis.
  2. Merged LoRA BF16 GGUF: copies all untouched tensors verbatim and replaces ONLY modified weights.
  3. Runtime PEFT LoRA GGUF: runs unmodified `/app/convert_lora_to_gguf.py` inside llama.cpp docker.
  4. Exact Forward Parity Check: compares PyTorch BF16 log-probs directly against live unmodified
     `llama.cpp` CUDA BF16 `.kld` log-probs on the exact same token IDs!
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .common import (
    BASE_BF16_GGUF,
    GGUF_PY_DIR,
    LLAMA_IMAGE,
    OLMOE_SNAPSHOT,
    log,
    read_llama_kld_chunks,
    run_docker_4090,
    run_llama_kld_base,
)

if str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))

from gguf import (  # type: ignore[import-not-found]  # noqa: E402
    GGMLQuantizationType,
    GGUFReader,
    GGUFValueType,
    GGUFWriter,
)


def _copy_kv_fields_with_overrides(
    reader: GGUFReader,
    writer: GGUFWriter,
    overrides: dict[str, tuple[GGUFValueType, Any]],
) -> None:
    """Copy all non-header GGUF KV fields verbatim from reader to writer, applying exact overrides."""
    skip_keys = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for key, field in reader.fields.items():
        if key in skip_keys:
            continue
        if key in overrides:
            vtype, val = overrides[key]
            _add_typed_kv(writer, key, vtype, val)
            continue
        t0 = field.types[0]
        if t0 == GGUFValueType.ARRAY:
            sub = field.types[1]
            if sub == GGUFValueType.STRING:
                vals = [bytes(field.parts[i]).decode("utf-8") for i in field.data]
                writer.add_array(key, vals)
            elif sub == GGUFValueType.INT32:
                vals = [int(field.parts[i][0]) for i in field.data]
                writer.add_array(key, vals)
            elif sub == GGUFValueType.UINT32:
                vals = [int(field.parts[i][0]) for i in field.data]
                writer.add_array(key, vals)
            elif sub == GGUFValueType.FLOAT32:
                vals = [float(field.parts[i][0]) for i in field.data]
                writer.add_array(key, vals)
            else:
                raise NotImplementedError(f"Unsupported GGUF array subtype {sub} for {key}")
        elif t0 == GGUFValueType.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8")
            writer.add_string(key, val)
        elif t0 == GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[field.data[0]][0]))
        elif t0 == GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[field.data[0]][0]))
        elif t0 == GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[field.data[0]][0]))
        elif t0 == GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[field.data[0]][0]))
        else:
            raise NotImplementedError(f"Unsupported GGUF field type {t0} for {key}")


def _add_typed_kv(writer: GGUFWriter, key: str, vtype: GGUFValueType, val: Any) -> None:
    if vtype == GGUFValueType.UINT32:
        writer.add_uint32(key, int(val))
    elif vtype == GGUFValueType.INT32:
        writer.add_int32(key, int(val))
    elif vtype == GGUFValueType.FLOAT32:
        writer.add_float32(key, float(val))
    elif vtype == GGUFValueType.STRING:
        writer.add_string(key, str(val))
    elif vtype == GGUFValueType.BOOL:
        writer.add_bool(key, bool(val))
    else:
        raise ValueError(f"Unsupported override type {vtype} for {key}")


def _torch_to_bf16_u16(t: torch.Tensor) -> np.ndarray:
    """Convert tensor to C-contiguous uint16 array representing exact IEEE BF16 bits."""
    t_bf16 = t.detach().cpu().to(torch.bfloat16).contiguous()
    return np.ascontiguousarray(t_bf16.view(torch.uint16).numpy(), dtype="<u2")


def _torch_to_f32(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy(), dtype="<f4")


def _raw_tensor_as_typed_array(reader_tensor: Any) -> tuple[np.ndarray, tuple[int, ...], GGMLQuantizationType]:
    """Return raw GGUF tensor view in PyTorch dimension order without lossy dequantization."""
    ttype = reader_tensor.tensor_type
    pt_shape = tuple(int(d) for d in reversed(reader_tensor.shape.tolist()))
    raw_bytes = memoryview(reader_tensor.data)
    if ttype == GGMLQuantizationType.BF16:
        arr = np.frombuffer(raw_bytes, dtype="<u2").reshape(pt_shape)
    elif ttype == GGMLQuantizationType.F32:
        arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(pt_shape)
    elif ttype == GGMLQuantizationType.F16:
        arr = np.frombuffer(raw_bytes, dtype="<f2").reshape(pt_shape)
    else:
        raise ValueError(f"Expected uncompressed BF16/F32/F16 base GGUF tensor, got {ttype.name} for {reader_tensor.name}")
    return arr, pt_shape, ttype


def export_expanded_olmoe_bf16_gguf(
    cartridges: list[dict[str, Any]],
    dst_gguf: Path,
    *,
    base_bf16_gguf: Path = BASE_BF16_GGUF,
    override_cart_routers: dict[int, torch.Tensor] | None = None,
    name_label: str = "olmoe-cartridge",
) -> dict[str, Any]:
    """Stream-export an expanded (64 + sum(e_add)) OLMoE BF16 GGUF with bit-exact base tensors.

    cartridges: list of cartridge dicts from `extract_cartridge_state` (1 for single skill, 2+ for snapped).
    override_cart_routers: optional per-layer FP32 tensor (total_e_add, 2048) replacing concatenated cartridge
      router rows (used after fast flat-router composition calibration, while base 64 rows remain bit-exact!).
    """
    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_gguf = dst_gguf.with_suffix(".gguf.tmp")
    if tmp_gguf.exists():
        tmp_gguf.unlink()

    e_add_total = sum(int(c["e_add"]) for c in cartridges)
    n_base = 64
    n_total = n_base + e_add_total

    t0 = time.perf_counter()
    reader = GGUFReader(str(base_bf16_gguf))
    writer = GGUFWriter(str(tmp_gguf), arch="olmoe")

    _copy_kv_fields_with_overrides(
        reader,
        writer,
        overrides={
            "olmoe.expert_count": (GGUFValueType.UINT32, n_total),
            "general.name": (GGUFValueType.STRING, f"{name_label}-{n_total}E"),
            "general.size_label": (GGUFValueType.STRING, f"{n_total}x577M"),
        },
    )

    # Precompute expanded per-layer appended arrays (lightweight: ~400 MB for +2E, ~800 MB for +4E)
    n_layers = 16
    extra_tensors: dict[str, tuple[np.ndarray, GGMLQuantizationType]] = {}
    for L in range(n_layers):
        # Router: (e_add_total, 2048) F32
        if override_cart_routers is not None and L in override_cart_routers:
            r_cat = override_cart_routers[L].detach().cpu().float()
        else:
            r_cat = torch.cat([c["layers"][L]["router_weight"].float() for c in cartridges], dim=0)
        assert r_cat.shape == (e_add_total, 2048), f"Bad router shape L{L}: {r_cat.shape}"
        extra_tensors[f"blk.{L}.ffn_gate_inp.weight"] = (_torch_to_f32(r_cat), GGMLQuantizationType.F32)

        # gate_up_proj is (e_add, 2*1024, 2048) -> split into gate (e_add, 1024, 2048) and up (e_add, 1024, 2048)
        gu_cat = torch.cat([c["layers"][L]["gate_up_proj"] for c in cartridges], dim=0)
        dn_cat = torch.cat([c["layers"][L]["down_proj"] for c in cartridges], dim=0)
        g_cat, u_cat = gu_cat.chunk(2, dim=1)
        assert g_cat.shape == (e_add_total, 1024, 2048)
        assert u_cat.shape == (e_add_total, 1024, 2048)
        assert dn_cat.shape == (e_add_total, 2048, 1024)

        extra_tensors[f"blk.{L}.ffn_gate_exps.weight"] = (_torch_to_bf16_u16(g_cat), GGMLQuantizationType.BF16)
        extra_tensors[f"blk.{L}.ffn_up_exps.weight"] = (_torch_to_bf16_u16(u_cat), GGMLQuantizationType.BF16)
        extra_tensors[f"blk.{L}.ffn_down_exps.weight"] = (_torch_to_bf16_u16(dn_cat), GGMLQuantizationType.BF16)

    # Register all tensor infos in identical order as base GGUF
    tensor_plan: list[tuple[Any, np.ndarray | None]] = []
    for t in reader.tensors:
        base_arr, base_shape, base_type = _raw_tensor_as_typed_array(t)
        if t.name in extra_tensors:
            ext_arr, ext_type = extra_tensors[t.name]
            assert ext_type == base_type, f"Type mismatch on {t.name}: {ext_type} vs {base_type}"
            assert ext_arr.shape[1:] == base_shape[1:], f"Inner shape mismatch on {t.name}: {ext_arr.shape} vs {base_shape}"
            new_shape = (base_shape[0] + ext_arr.shape[0],) + base_shape[1:]
            new_nbytes = int(np.prod(new_shape)) * base_arr.dtype.itemsize
            writer.add_tensor_info(t.name, new_shape, base_arr.dtype, new_nbytes, raw_dtype=base_type)
            tensor_plan.append((t, ext_arr))
        else:
            writer.add_tensor_info(t.name, base_shape, base_arr.dtype, int(t.n_bytes), raw_dtype=base_type)
            tensor_plan.append((t, None))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    for t, ext_arr in tensor_plan:
        base_arr, _, _ = _raw_tensor_as_typed_array(t)
        if ext_arr is None:
            writer.write_tensor_data(base_arr)
        else:
            combined = np.concatenate([base_arr, ext_arr], axis=0)
            writer.write_tensor_data(combined)
            del combined

    writer.close()
    del reader
    tmp_gguf.replace(dst_gguf)

    elapsed = round(time.perf_counter() - t0, 2)
    log(f"[export] Wrote {dst_gguf.name} ({n_total}E, {dst_gguf.stat().st_size / 1e9:.3f} GB) in {elapsed}s")
    return {
        "gguf_path": str(dst_gguf),
        "n_base": n_base,
        "e_add": e_add_total,
        "n_experts": n_total,
        "file_bytes": dst_gguf.stat().st_size,
        "elapsed_sec": elapsed,
    }


def export_merged_lora_bf16_gguf(
    lora_states: list[dict[str, Any]],
    dst_gguf: Path,
    *,
    scales: list[float] | None = None,
    base_bf16_gguf: Path = BASE_BF16_GGUF,
    name_label: str = "olmoe-merged-lora",
) -> dict[str, Any]:
    """Stream-export a 64E BF16 GGUF with 1 or more LoRA adapters merged additively into base weights."""
    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_gguf = dst_gguf.with_suffix(".gguf.tmp")
    if tmp_gguf.exists():
        tmp_gguf.unlink()

    eff_scales = scales if scales is not None else [1.0] * len(lora_states)
    hf_to_gguf_proj = {
        "q_proj": "attn_q",
        "k_proj": "attn_k",
        "v_proj": "attn_v",
        "o_proj": "attn_output",
    }

    # Accumulate FP32 deltas keyed by GGUF tensor name
    gguf_deltas: dict[str, torch.Tensor] = {}
    for state, s in zip(lora_states, eff_scales):
        for mod_path, v in state["adapters"].items():
            # e.g. model.layers.0.self_attn.q_proj or model.layers.0.mlp.gate
            parts = mod_path.split(".")
            L = int(parts[2])
            if parts[3] == "self_attn":
                gname = f"blk.{L}.{hf_to_gguf_proj[parts[4]]}.weight"
            elif parts[3] == "mlp" and parts[4] == "gate":
                gname = f"blk.{L}.ffn_gate_inp.weight"
            else:
                raise ValueError(f"Unsupported LoRA module for GGUF merge: {mod_path}")
            dW = (v["lora_B"].float() @ v["lora_A"].float()) * (float(v["alpha"]) / float(v["r"])) * float(s)
            gguf_deltas[gname] = gguf_deltas[gname] + dW if gname in gguf_deltas else dW

    t0 = time.perf_counter()
    reader = GGUFReader(str(base_bf16_gguf))
    writer = GGUFWriter(str(tmp_gguf), arch="olmoe")
    _copy_kv_fields_with_overrides(
        reader,
        writer,
        overrides={"general.name": (GGUFValueType.STRING, name_label)},
    )

    for t in reader.tensors:
        base_arr, base_shape, base_type = _raw_tensor_as_typed_array(t)
        writer.add_tensor_info(t.name, base_shape, base_arr.dtype, int(t.n_bytes), raw_dtype=base_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    for t in reader.tensors:
        base_arr, base_shape, base_type = _raw_tensor_as_typed_array(t)
        if t.name not in gguf_deltas:
            writer.write_tensor_data(base_arr)
        else:
            dW = gguf_deltas[t.name]
            if base_type == GGMLQuantizationType.BF16:
                base_t = torch.from_numpy(np.array(base_arr, copy=True)).view(torch.bfloat16).float()
                merged = _torch_to_bf16_u16(base_t + dW)
            elif base_type == GGMLQuantizationType.F32:
                base_t = torch.from_numpy(np.array(base_arr, copy=True)).float()
                merged = _torch_to_f32(base_t + dW)
            else:
                raise ValueError(f"Unexpected tensor type {base_type} for LoRA merge on {t.name}")
            assert merged.shape == base_shape
            writer.write_tensor_data(merged)

    writer.close()
    del reader
    tmp_gguf.replace(dst_gguf)
    elapsed = round(time.perf_counter() - t0, 2)
    log(f"[export] Wrote merged LoRA {dst_gguf.name} ({len(gguf_deltas)} modified tensors) in {elapsed}s")
    return {
        "gguf_path": str(dst_gguf),
        "n_modified_tensors": len(gguf_deltas),
        "file_bytes": dst_gguf.stat().st_size,
        "elapsed_sec": elapsed,
    }


def _ensure_resolved_base_cfg_dir(cache_dir: Path) -> Path:
    """Copy OLMoE config & tokenizer JSONs (resolving HF hub relative symlinks for Docker)."""
    import shutil

    cache_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = OLMOE_SNAPSHOT / fn
        dst = cache_dir / fn
        if src.exists() and not dst.exists():
            shutil.copy2(src.resolve(), dst)
    return cache_dir


def convert_peft_dir_to_lora_gguf(
    peft_dir: Path,
    out_gguf: Path,
    *,
    outtype: str = "bf16",
    log_path: Path | None = None,
) -> Path:
    """Convert a PEFT LoRA directory to a real llama.cpp LoRA GGUF via unmodified convert_lora_to_gguf.py."""
    from .common import RUN_DIR

    base_cfg_dir = _ensure_resolved_base_cfg_dir(RUN_DIR / "base_hf_config")
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_gguf.with_suffix(".gguf.tmp")
    if tmp.exists():
        tmp.unlink()
    args = [
        "-v", f"{base_cfg_dir.resolve()}:/base:ro",
        "-v", f"{peft_dir.resolve()}:/peft:ro",
        "-v", f"{out_gguf.parent.resolve()}:/out",
        "--entrypoint", "python3", LLAMA_IMAGE,
        "/app/convert_lora_to_gguf.py",
        "--base", "/base",
        "--outtype", outtype,
        "--outfile", f"/out/{tmp.name}",
        "/peft",
    ]
    run_docker_4090(args, f"convert_lora_to_gguf {out_gguf.name}", use_gpu=False, log_path=log_path)
    tmp.replace(out_gguf)
    log(f"[export] Wrote LoRA GGUF {out_gguf.name} ({out_gguf.stat().st_size / 1e6:.2f} MB)")
    return out_gguf


@torch.no_grad()
def verify_pytorch_vs_llamacpp_parity(
    model: torch.nn.Module,
    gguf_path: Path,
    probe_txt: Path,
    work_dir: Path,
    *,
    tag: str = "parity",
    ngl: int = 12,
    ctx: int = 512,
) -> dict[str, Any]:
    """Prove exact forward parity between PyTorch BF16 model and live unmodified llama.cpp CUDA BF16 GGUF.

    1. Runs `llama-perplexity --chunks 1 -c 512 --kl-divergence-base <probe.kld>` on RTX 4090.
    2. Reads the exact 512 token IDs and 255 scored tokens' full-vocab log-probs from `<probe.kld>`.
    3. Runs the EXACT same 512 token IDs through the PyTorch BF16 model and computes:
       - Mean KL(llama || pytorch) and Mean KL(pytorch || llama)
       - Max abs log-prob diff on top-10 tokens & mean abs diff
       - Top-1 argmax token agreement (%)
       - Target token NLL & PPL match
    """
    kld_path = work_dir / f"{tag}_chunk1.kld"
    run_llama_kld_base(
        gguf_path,
        probe_txt,
        kld_path,
        chunks=1,
        ctx=ctx,
        ngl=ngl,
        log_path=work_dir / f"{tag}_llamacpp.log",
    )
    tokens_np, llama_lp_np, n_ctx = read_llama_kld_chunks(kld_path, max_chunks=1)
    tok_ids = tokens_np[0]  # (512,)
    llama_lp = llama_lp_np[0]  # (255, 50304)

    device = next(model.parameters()).device
    model.eval()
    x = torch.from_numpy(tok_ids).long().unsqueeze(0).to(device)
    logits = model(input_ids=x, use_cache=False).logits[0].float().cpu()  # (512, 50304)

    start_pos = n_ctx // 2
    n_scored = n_ctx // 2 - 1
    pt_lp = F.log_softmax(logits[start_pos : start_pos + n_scored], dim=-1).numpy()
    targets = tok_ids[start_pos + 1 : start_pos + 1 + n_scored]

    # Normalize u16-decoded llama log-probs cleanly via logsumexp before KL
    lse = np.log(np.sum(np.exp(llama_lp - llama_lp.max(axis=-1, keepdims=True)), axis=-1)) + llama_lp.max(axis=-1)
    llama_lp = llama_lp - lse[:, None]
    p_llama = np.exp(llama_lp)
    p_pt = np.exp(pt_lp)
    kl_llama_pt = float(np.sum(p_llama * (llama_lp - pt_lp), axis=-1).mean())
    kl_pt_llama = float(np.sum(p_pt * (pt_lp - llama_lp), axis=-1).mean())

    top1_llama = np.argmax(llama_lp, axis=-1)
    top1_pt = np.argmax(pt_lp, axis=-1)
    top1_agree = float(np.mean(top1_llama == top1_pt) * 100.0)

    # Target NLL / PPL comparison
    row_idx = np.arange(n_scored)
    nll_llama = float(-llama_lp[row_idx, targets].mean())
    nll_pt = float(-pt_lp[row_idx, targets].mean())
    max_target_lp_diff = float(np.max(np.abs(llama_lp[row_idx, targets] - pt_lp[row_idx, targets])))
    mean_target_lp_diff = float(np.mean(np.abs(llama_lp[row_idx, targets] - pt_lp[row_idx, targets])))

    res = {
        "tag": tag,
        "gguf": gguf_path.name,
        "n_scored_tokens": int(n_scored),
        "kl_llama_to_pt": round(kl_llama_pt, 6),
        "kl_pt_to_llama": round(kl_pt_llama, 6),
        "top1_agreement_pct": round(top1_agree, 3),
        "ppl_llamacpp": round(float(np.exp(nll_llama)), 5),
        "ppl_pytorch": round(float(np.exp(nll_pt)), 5),
        "abs_ppl_diff": round(abs(float(np.exp(nll_llama)) - float(np.exp(nll_pt))), 5),
        "mean_target_logprob_diff": round(mean_target_lp_diff, 6),
        "max_target_logprob_diff": round(max_target_lp_diff, 6),
    }
    log(
        f"[parity] {tag}: KL(llama||pt)={res['kl_llama_to_pt']:.6f} | Top1={res['top1_agreement_pct']:.2f}% | "
        f"PPL llama={res['ppl_llamacpp']:.4f} vs pt={res['ppl_pytorch']:.4f} | max|dlp|={res['max_target_logprob_diff']:.5f}"
    )
    return res
