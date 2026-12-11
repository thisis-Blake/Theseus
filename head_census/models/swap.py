"""Exact single-head and per-layer weight swapping utilities for TinyGPT (Phase 2b swappability)."""

from __future__ import annotations

import copy

import torch

from head_census.models.tiny_gpt import TinyGPT


def swap_single_head_(
    target_model: TinyGPT,
    source_model: TinyGPT,
    layer_idx: int,
    head_idx: int,
    *,
    source_layer_idx: int | None = None,
    source_head_idx: int | None = None,
) -> dict[str, torch.Tensor]:
    """Copy one attention head's Q/K/V/O slices from ``source_model`` into ``target_model``.

    Returns a compact backup dictionary so ``restore_single_head_`` can undo the swap in O(1)
    without cloning the entire 46.7M model.
    """
    src_l = layer_idx if source_layer_idx is None else int(source_layer_idx)
    src_h = head_idx if source_head_idx is None else int(source_head_idx)
    cfg = target_model.config
    if not 0 <= layer_idx < cfg.n_layer or not 0 <= src_l < cfg.n_layer:
        raise IndexError(f"Layer index out of bounds: dst={layer_idx}, src={src_l}")
    if not 0 <= head_idx < cfg.n_head or not 0 <= src_h < cfg.n_head:
        raise IndexError(f"Head index out of bounds: dst={head_idx}, src={src_h}")

    d_head = cfg.d_head
    dst_slice = slice(head_idx * d_head, (head_idx + 1) * d_head)
    src_slice = slice(src_h * d_head, (src_h + 1) * d_head)

    dst_attn = target_model.blocks[layer_idx].attn
    src_attn = source_model.blocks[src_l].attn

    backup: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj"):
            dst_lin = getattr(dst_attn, name)
            src_lin = getattr(src_attn, name)
            backup[f"{name}.weight"] = dst_lin.weight[dst_slice, :].detach().clone()
            dst_lin.weight[dst_slice, :].copy_(
                src_lin.weight[src_slice, :].to(
                    device=dst_lin.weight.device, dtype=dst_lin.weight.dtype
                )
            )
            if dst_lin.bias is not None and src_lin.bias is not None:
                backup[f"{name}.bias"] = dst_lin.bias[dst_slice].detach().clone()
                dst_lin.bias[dst_slice].copy_(
                    src_lin.bias[src_slice].to(
                        device=dst_lin.bias.device, dtype=dst_lin.bias.dtype
                    )
                )

        # o_proj maps concatenated head outputs [d_model] -> residual [d_model]:
        # head h exclusively multiplies COLUMNS [h*d_head : (h+1)*d_head] of o_proj.weight!
        backup["o_proj.weight"] = dst_attn.o_proj.weight[:, dst_slice].detach().clone()
        dst_attn.o_proj.weight[:, dst_slice].copy_(
            src_attn.o_proj.weight[:, src_slice].to(
                device=dst_attn.o_proj.weight.device,
                dtype=dst_attn.o_proj.weight.dtype,
            )
        )
    return backup


def restore_single_head_(
    target_model: TinyGPT,
    layer_idx: int,
    head_idx: int,
    backup: dict[str, torch.Tensor],
) -> None:
    """Restore a single attention head previously overwritten by ``swap_single_head_``."""
    cfg = target_model.config
    d_head = cfg.d_head
    dst_slice = slice(head_idx * d_head, (head_idx + 1) * d_head)
    dst_attn = target_model.blocks[layer_idx].attn
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj"):
            dst_lin = getattr(dst_attn, name)
            dst_lin.weight[dst_slice, :].copy_(backup[f"{name}.weight"])
            if f"{name}.bias" in backup and dst_lin.bias is not None:
                dst_lin.bias[dst_slice].copy_(backup[f"{name}.bias"])
        dst_attn.o_proj.weight[:, dst_slice].copy_(backup["o_proj.weight"])


def swap_layer_attention_(
    target_model: TinyGPT,
    source_model: TinyGPT,
    layer_idx: int,
) -> dict[str, torch.Tensor]:
    """Swap all attention heads (Q/K/V/O) in ``layer_idx`` from ``source_model`` into target."""
    dst_attn = target_model.blocks[layer_idx].attn
    src_attn = source_model.blocks[layer_idx].attn
    backup = {k: v.detach().clone() for k, v in dst_attn.state_dict().items()}
    src_sd = {
        k: v.to(device=dst_attn.q_proj.weight.device, dtype=dst_attn.q_proj.weight.dtype)
        for k, v in src_attn.state_dict().items()
    }
    dst_attn.load_state_dict(src_sd)
    return backup


def restore_layer_attention_(
    target_model: TinyGPT,
    layer_idx: int,
    backup: dict[str, torch.Tensor],
) -> None:
    """Restore a layer's attention state dict backed up by ``swap_layer_attention_``."""
    target_model.blocks[layer_idx].attn.load_state_dict(backup)


def swap_head_subset_(
    target_model: TinyGPT,
    source_model: TinyGPT,
    layer_head_pairs: list[tuple[int, int]],
) -> list[tuple[int, int, dict[str, torch.Tensor]]]:
    """Simultaneously swap a subset of ``(layer_idx, head_idx)`` heads from source into target."""
    backups: list[tuple[int, int, dict[str, torch.Tensor]]] = []
    seen: set[tuple[int, int]] = set()
    for l_idx, h_idx in layer_head_pairs:
        key = (int(l_idx), int(h_idx))
        if key in seen:
            continue
        seen.add(key)
        backups.append((key[0], key[1], swap_single_head_(target_model, source_model, key[0], key[1])))
    return backups


def restore_head_subset_(
    target_model: TinyGPT,
    backups: list[tuple[int, int, dict[str, torch.Tensor]]],
) -> None:
    """Restore all heads previously swapped by ``swap_head_subset_``."""
    for l_idx, h_idx, b in reversed(backups):
        restore_single_head_(target_model, l_idx, h_idx, b)


def swap_all_attention_(
    target_model: TinyGPT,
    source_model: TinyGPT,
) -> list[dict[str, torch.Tensor]]:
    """Simultaneously swap ALL attention layers (all 64 heads at once) from source into target."""
    return [
        swap_layer_attention_(target_model, source_model, layer_idx)
        for layer_idx in range(target_model.config.n_layer)
    ]


def restore_all_attention_(
    target_model: TinyGPT,
    backups: list[dict[str, torch.Tensor]],
) -> None:
    """Restore all attention layers backed up by ``swap_all_attention_``."""
    for layer_idx, backup in enumerate(backups):
        restore_layer_attention_(target_model, layer_idx, backup)


def clone_tiny_gpt(model: TinyGPT) -> TinyGPT:
    """Deep-copy a TinyGPT model onto the same device/dtype."""
    cloned = TinyGPT(copy.deepcopy(model.config)).to(
        device=next(model.parameters()).device,
        dtype=next(model.parameters()).dtype,
    )
    cloned.load_state_dict(copy.deepcopy(model.state_dict()))
    cloned.eval()
    return cloned
