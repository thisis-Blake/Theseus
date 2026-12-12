"""Frozen-Core MoE Cartridge Modules, Pure-PyTorch LoRA, Drift Auditor, and Router Telemetry.

Guarantees literal 0.0 Frobenius drift (and bit-exact SHA-256 identity) on ALL 64 pretrained base
experts, all 64 base router rows, all attention projections, all norms, embeddings, and lm_head.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors


# ---------------------------------------------------------------------------
# Frozen-Core MoE Cartridge Modules (Exact Match to OlmoeTopKRouter / OlmoeExperts)
# ---------------------------------------------------------------------------


class FrozenCoreCartridgeRouter(nn.Module):
    """MoE router with 64 bit-exact frozen base rows + E_add trainable cartridge rows (FP32)."""

    def __init__(
        self,
        base_weight: torch.Tensor,
        e_add: int,
        top_k: int = 8,
        norm_topk_prob: bool = False,
    ) -> None:
        super().__init__()
        self.n_base = int(base_weight.shape[0])
        self.e_add = int(e_add)
        self.num_experts = self.n_base + self.e_add
        self.hidden_dim = int(base_weight.shape[1])
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)

        # Strictly frozen base router rows (zero-copy view of frozen tensor; audited by SHA-256!)
        self.base_weight = nn.Parameter(base_weight.detach(), requires_grad=False)
        # Trainable appended cartridge router rows in FP32 master precision (zero bias -> exact llama.cpp parity!)
        self.cart_weight = nn.Parameter(
            torch.zeros(self.e_add, self.hidden_dim, dtype=torch.float32, device=base_weight.device),
            requires_grad=True,
        )

        # Latest-step lightweight telemetry / aux-loss hooks (not saved in state_dict)
        self.capture_aux: bool = False
        self.last_router_probs: torch.Tensor | None = None
        self.last_top_indices: torch.Tensor | None = None

    @property
    def weight(self) -> torch.Tensor:
        """Full concatenated (64 + E_add, hidden_dim) weight in FP32 (for inspection/export)."""
        return torch.cat([self.base_weight.float(), self.cart_weight.float()], dim=0)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs_flat = hidden_states.reshape(-1, self.hidden_dim)
        hs_f32 = hs_flat.float()
        logits_base = F.linear(hs_f32, self.base_weight.float())
        logits_cart = F.linear(hs_f32, self.cart_weight.float())
        router_logits = torch.cat([logits_base, logits_cart], dim=-1)  # (N, n_base + e_add) fp32

        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        router_scores = router_top_value.to(hidden_states.dtype)

        if self.capture_aux:
            self.last_router_probs = router_probs
            self.last_top_indices = router_indices.detach()
        else:
            self.last_router_probs = None
            self.last_top_indices = None

        return router_logits, router_scores, router_indices


class FrozenCoreCartridgeExperts(nn.Module):
    """MoE expert bank with 64 bit-exact frozen base experts + E_add trainable cartridge experts."""

    def __init__(
        self,
        base_gate_up_proj: torch.Tensor,
        base_down_proj: torch.Tensor,
        e_add: int,
        act_fn: nn.Module,
    ) -> None:
        super().__init__()
        self.n_base = int(base_gate_up_proj.shape[0])
        self.e_add = int(e_add)
        self.num_experts = self.n_base + self.e_add
        self.two_inter = int(base_gate_up_proj.shape[1])
        self.intermediate_dim = self.two_inter // 2
        self.hidden_dim = int(base_gate_up_proj.shape[2])
        self.act_fn = act_fn

        # Frozen base experts in original dtype (BF16, zero-copy view of frozen tensor; audited by SHA-256!)
        self.base_gate_up_proj = nn.Parameter(base_gate_up_proj.detach(), requires_grad=False)
        self.base_down_proj = nn.Parameter(base_down_proj.detach(), requires_grad=False)

        # Trainable appended experts in FP32 master precision (cast to bf16 inside forward)
        dev = base_gate_up_proj.device
        self.cart_gate_up_proj = nn.Parameter(
            torch.empty(self.e_add, self.two_inter, self.hidden_dim, dtype=torch.float32, device=dev),
            requires_grad=True,
        )
        self.cart_down_proj = nn.Parameter(
            torch.empty(self.e_add, self.hidden_dim, self.intermediate_dim, dtype=torch.float32, device=dev),
            requires_grad=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        compute_dtype = hidden_states.dtype

        cart_gu = self.cart_gate_up_proj.to(compute_dtype)
        cart_dn = self.cart_down_proj.to(compute_dtype)

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            eidx = int(expert_idx_t[0].item())
            if eidx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[eidx])
            current_state = hidden_states[token_idx]
            if eidx < self.n_base:
                w_gu = self.base_gate_up_proj[eidx]
                w_dn = self.base_down_proj[eidx]
            else:
                cidx = eidx - self.n_base
                w_gu = cart_gu[cidx]
                w_dn = cart_dn[cidx]
            gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            out = F.linear(act, w_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(out.dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


def freeze_all_parameters(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def capture_base_modules(model: nn.Module) -> dict[str, Any]:
    """Capture references to untouched base attention & MoE submodules for instant zero-copy reset."""
    layers_ref = []
    for layer in model.model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        layers_ref.append(
            {
                "q_proj": attn.q_proj,
                "k_proj": attn.k_proj,
                "v_proj": attn.v_proj,
                "o_proj": attn.o_proj,
                "gate": mlp.gate,
                "experts": mlp.experts,
            }
        )
    return {
        "n_base": int(model.config.num_experts),
        "layers": layers_ref,
    }


def restore_base_modules(model: nn.Module, saved: dict[str, Any]) -> None:
    """Restore untouched base attention & MoE submodules cleanly (detaching any Cartridge/LoRA wrappers)."""
    for layer, ref in zip(model.model.layers, saved["layers"]):
        layer.self_attn.q_proj = ref["q_proj"]
        layer.self_attn.k_proj = ref["k_proj"]
        layer.self_attn.v_proj = ref["v_proj"]
        layer.self_attn.o_proj = ref["o_proj"]
        layer.mlp.gate = ref["gate"]
        layer.mlp.experts = ref["experts"]
    n_base = int(saved["n_base"])
    model.config.num_experts = n_base
    if hasattr(model.config, "num_local_experts"):
        model.config.num_local_experts = n_base
    freeze_all_parameters(model)


@torch.no_grad()
def collect_domain_top_experts(
    model: nn.Module,
    probe_ids: torch.Tensor,
    top_n: int,
    *,
    batch_size: int = 4,
) -> list[list[int]]:
    """Find the top_n most frequently selected base experts per layer on a small domain probe."""
    device = next(model.parameters()).device
    n_layers = int(model.config.num_hidden_layers)
    n_base = int(model.config.num_experts)
    counts = [torch.zeros(n_base, dtype=torch.float64) for _ in range(n_layers)]
    handles = []

    def _make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            _, probs_topk, indices = out
            flat_idx = indices.reshape(-1).detach().cpu()
            flat_w = probs_topk.reshape(-1).detach().float().cpu().double()
            counts[layer_idx].scatter_add_(0, flat_idx, flat_w)
        return _hook

    for L in range(n_layers):
        handles.append(model.model.layers[L].mlp.gate.register_forward_hook(_make_hook(L)))

    model.eval()
    try:
        for i in range(0, probe_ids.shape[0], batch_size):
            batch = probe_ids[i : i + batch_size].to(device)
            _ = model(input_ids=batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    top_by_layer: list[list[int]] = []
    for L in range(n_layers):
        _, idxs = torch.topk(counts[L], k=min(top_n, n_base))
        top_by_layer.append([int(x) for x in idxs.tolist()])
    return top_by_layer


def attach_cartridge_slots(
    model: nn.Module,
    e_add: int,
    *,
    init_mode: str = "warm_clone_noise",
    seed: int = 42,
    clone_expert_indices: list[list[int]] | None = None,
    noise_scale: float = 0.02,
    router_scale: float = 0.95,
    down_scale: float = 0.1,
) -> dict[str, Any]:
    """Freeze the entire base OLMoE model and append E_add trainable cartridge slots per layer.

    init_mode options:
      - 'small_rand_zero_down': Orthogonal/Kaiming gate_up, down=0 (Track 8 zero-shock), router rows
        initialized as mean(top base rows) or random norm-matched to base router so slots enter top-8.
      - 'small_rand_nonzero_down': Small random gate_up (std=0.02) & down (std=0.005), router rows
        norm-matched to base router * router_scale.
      - 'warm_clone_noise': Clone domain-top base experts + Gaussian noise (down optionally scaled by
        down_scale, router rows cloned * router_scale + tiny noise) so slots immediately route on target
        domain without dead-expert starvation!
      - 'zero_placeholder': Exact zeros (for snapping saved cartridges cleanly).
    """
    freeze_all_parameters(model)
    n_layers = int(model.config.num_hidden_layers)
    n_base = int(model.config.num_experts)
    top_k = int(model.config.num_experts_per_tok)
    norm_topk = bool(getattr(model.config, "norm_topk_prob", False))

    gen = torch.Generator(device="cpu").manual_seed(seed)

    for L in range(n_layers):
        mlp = model.model.layers[L].mlp
        orig_gate = mlp.gate
        orig_exp = mlp.experts

        new_gate = FrozenCoreCartridgeRouter(
            base_weight=orig_gate.weight.data,
            e_add=e_add,
            top_k=top_k,
            norm_topk_prob=norm_topk,
        )
        new_exp = FrozenCoreCartridgeExperts(
            base_gate_up_proj=orig_exp.gate_up_proj.data,
            base_down_proj=orig_exp.down_proj.data,
            e_add=e_add,
            act_fn=orig_exp.act_fn,
        )

        dev = orig_gate.weight.device
        base_r = orig_gate.weight.data.detach().cpu().float()  # (64, H)
        base_r_norm = float(base_r.norm(dim=-1).median().item())

        with torch.no_grad():
            if init_mode == "zero_placeholder":
                new_gate.cart_weight.zero_()
                new_exp.cart_gate_up_proj.zero_()
                new_exp.cart_down_proj.zero_()
            elif init_mode in ("small_rand_zero_down", "centroid_rand_zero_down"):
                # Kaiming gate_up, EXACT zero down_proj, centroid-centered router so logits match
                # OLMoE's native negative-mean router geometry instead of hijacking English at z=0!
                gu = torch.empty(e_add, new_exp.two_inter, new_exp.hidden_dim, dtype=torch.float32)
                for e in range(e_add):
                    nn.init.kaiming_uniform_(gu[e], a=math.sqrt(5), generator=gen)
                new_exp.cart_gate_up_proj.copy_(gu.to(dev))
                new_exp.cart_down_proj.zero_()

                base_mean = base_r.mean(dim=0, keepdim=True)  # (1, H)
                base_dev = base_r - base_mean
                dev_norm = float(base_dev.norm(dim=-1).median().item())
                if clone_expert_indices is not None and init_mode == "small_rand_zero_down":
                    idxs = clone_expert_indices[L][:e_add]
                    r_init = base_r[idxs].clone() * router_scale
                    r_noise = torch.randn(r_init.shape, generator=gen) * (0.05 * dev_norm / math.sqrt(new_gate.hidden_dim))
                    r_init = r_init + r_noise
                else:
                    # Centered on base_mean with isotropic deviation matched to router_scale * dev_norm
                    r_dir = torch.randn(e_add, new_gate.hidden_dim, generator=gen)
                    r_dir = r_dir / r_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    r_init = base_mean + r_dir * (dev_norm * router_scale)
                new_gate.cart_weight.copy_(r_init.to(dev))
            elif init_mode in ("small_rand_nonzero_down", "centroid_rand_nonzero_down"):
                gu = torch.randn(e_add, new_exp.two_inter, new_exp.hidden_dim, generator=gen) * 0.02
                dn = torch.randn(e_add, new_exp.hidden_dim, new_exp.intermediate_dim, generator=gen) * 0.005
                new_exp.cart_gate_up_proj.copy_(gu.to(dev))
                new_exp.cart_down_proj.copy_(dn.to(dev))

                base_mean = base_r.mean(dim=0, keepdim=True)
                base_dev = base_r - base_mean
                dev_norm = float(base_dev.norm(dim=-1).median().item())
                if clone_expert_indices is not None and init_mode == "small_rand_nonzero_down":
                    idxs = clone_expert_indices[L][:e_add]
                    r_init = base_r[idxs].clone() * router_scale
                    r_noise = torch.randn(r_init.shape, generator=gen) * (0.05 * dev_norm / math.sqrt(new_gate.hidden_dim))
                    r_init = r_init + r_noise
                else:
                    r_dir = torch.randn(e_add, new_gate.hidden_dim, generator=gen)
                    r_dir = r_dir / r_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    r_init = base_mean + r_dir * (dev_norm * router_scale)
                new_gate.cart_weight.copy_(r_init.to(dev))
            elif init_mode == "warm_clone_noise":
                if clone_expert_indices is not None:
                    idxs = clone_expert_indices[L][:e_add]
                else:
                    idxs = list(range(e_add))
                src_gu = orig_exp.gate_up_proj.data[idxs].detach().cpu().float()
                src_dn = orig_exp.down_proj.data[idxs].detach().cpu().float()
                src_r = base_r[idxs].clone()

                gu_std = float(src_gu.std().item())
                dn_std = float(src_dn.std().item())
                gu_init = src_gu + torch.randn(src_gu.shape, generator=gen) * (noise_scale * gu_std)
                dn_init = src_dn * down_scale + torch.randn(src_dn.shape, generator=gen) * (noise_scale * dn_std * max(down_scale, 0.2))
                r_init = src_r * router_scale + torch.randn(src_r.shape, generator=gen) * (0.05 * base_r_norm / math.sqrt(new_gate.hidden_dim))

                new_exp.cart_gate_up_proj.copy_(gu_init.to(dev))
                new_exp.cart_down_proj.copy_(dn_init.to(dev))
                new_gate.cart_weight.copy_(r_init.to(dev))
            else:
                raise ValueError(f"Unknown init_mode: {init_mode!r}")

        mlp.gate = new_gate
        mlp.experts = new_exp

    # Update config expert count to reflect active topology
    model.config.num_experts = n_base + e_add
    if hasattr(model.config, "num_local_experts"):
        model.config.num_local_experts = n_base + e_add

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        "n_base": n_base,
        "e_add": e_add,
        "total_experts": n_base + e_add,
        "init_mode": init_mode,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
    }


def extract_cartridge_state(model: nn.Module, *, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract ONLY the appended cartridge weights + router rows into a compact CPU dict."""
    n_layers = int(model.config.num_hidden_layers)
    layers: dict[int, dict[str, torch.Tensor]] = {}
    e_add = None
    for L in range(n_layers):
        mlp = model.model.layers[L].mlp
        assert isinstance(mlp.gate, FrozenCoreCartridgeRouter)
        assert isinstance(mlp.experts, FrozenCoreCartridgeExperts)
        e_add = mlp.gate.e_add
        layers[L] = {
            "router_weight": mlp.gate.cart_weight.detach().cpu().float().clone(),  # (e_add, H) fp32
            "gate_up_proj": mlp.experts.cart_gate_up_proj.detach().cpu().to(torch.bfloat16).clone(),  # (e_add, 2*I, H) bf16
            "down_proj": mlp.experts.cart_down_proj.detach().cpu().to(torch.bfloat16).clone(),  # (e_add, H, I) bf16
        }
    return {
        "format": "theseus_olmoe_cartridge_v1",
        "n_layers": n_layers,
        "e_add": int(e_add or 0),
        "meta": meta or {},
        "layers": layers,
    }


def load_cartridges_into_model(
    model: nn.Module,
    cartridges: list[dict[str, Any]],
    *,
    trainable_experts: bool = False,
    trainable_router: bool = True,
) -> dict[str, Any]:
    """Snap 1 or more independently trained cartridges onto a fresh base OlmoeForCausalLM."""
    total_add = sum(int(c["e_add"]) for c in cartridges)
    info = attach_cartridge_slots(model, e_add=total_add, init_mode="zero_placeholder")
    n_layers = int(model.config.num_hidden_layers)

    with torch.no_grad():
        for L in range(n_layers):
            mlp = model.model.layers[L].mlp
            r_cat = torch.cat([c["layers"][L]["router_weight"].float() for c in cartridges], dim=0)
            gu_cat = torch.cat([c["layers"][L]["gate_up_proj"].float() for c in cartridges], dim=0)
            dn_cat = torch.cat([c["layers"][L]["down_proj"].float() for c in cartridges], dim=0)
            dev = mlp.gate.cart_weight.device
            mlp.gate.cart_weight.copy_(r_cat.to(dev))
            mlp.experts.cart_gate_up_proj.copy_(gu_cat.to(dev))
            mlp.experts.cart_down_proj.copy_(dn_cat.to(dev))

            mlp.gate.cart_weight.requires_grad = trainable_router
            mlp.experts.cart_gate_up_proj.requires_grad = trainable_experts
            mlp.experts.cart_down_proj.requires_grad = trainable_experts

    info["n_snapped_cartridges"] = len(cartridges)
    info["slice_sizes"] = [int(c["e_add"]) for c in cartridges]
    info["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return info


def set_capture_aux(model: nn.Module, enabled: bool) -> None:
    for layer in model.model.layers:
        if isinstance(layer.mlp.gate, FrozenCoreCartridgeRouter):
            layer.mlp.gate.capture_aux = enabled


def compute_cartridge_aux_loss(
    model: nn.Module,
    *,
    target_prob_floor: float = 0.08,
    balance_weight: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One-sided floor hinge + within-cartridge load-balance aux loss over captured router_probs.

    Prevents dead-slot starvation early in training and drops smoothly to 0 once cartridge slots
    naturally attract >= target_prob_floor probability mass on target-domain tokens.
    """
    floor_losses = []
    bal_losses = []
    mean_cart_probs = []
    mean_cart_slots = []

    for layer in model.model.layers:
        gate = layer.mlp.gate
        if not isinstance(gate, FrozenCoreCartridgeRouter) or gate.last_router_probs is None:
            continue
        probs = gate.last_router_probs  # (N, n_base + e_add) fp32
        cart_probs = probs[:, gate.n_base :]  # (N, e_add)
        cart_mass_per_tok = cart_probs.sum(dim=-1)  # (N,)
        mean_mass = cart_mass_per_tok.mean()
        mean_cart_probs.append(float(mean_mass.detach().item()))

        # One-sided hinge: push up ONLY if below floor (zero penalty once active!)
        floor_losses.append(F.relu(target_prob_floor - mean_mass).pow(2))

        # Within-cartridge balance: encourage all e_add slots to participate rather than 1 collapsing
        if gate.e_add > 1:
            per_slot = cart_probs.mean(dim=0)  # (e_add,)
            slot_share = per_slot / per_slot.sum().clamp_min(1e-6)
            uniform = 1.0 / gate.e_add
            bal_losses.append(((slot_share - uniform).pow(2)).mean())

        if gate.last_top_indices is not None:
            in_cart = (gate.last_top_indices >= gate.n_base).float().mean()
            mean_cart_slots.append(float(in_cart.item()))

    if not floor_losses:
        zero = next(model.parameters()).new_zeros((), dtype=torch.float32)
        return zero, {"cart_prob_mass": 0.0, "cart_slot_frac": 0.0}

    loss = torch.stack(floor_losses).mean()
    if bal_losses:
        loss = loss + balance_weight * torch.stack(bal_losses).mean()
    stats = {
        "cart_prob_mass": float(np.mean(mean_cart_probs)),
        "cart_slot_frac": float(np.mean(mean_cart_slots)) if mean_cart_slots else 0.0,
    }
    return loss, stats


@torch.no_grad()
def measure_routing_telemetry(
    model: nn.Module,
    token_ids: torch.Tensor,
    slice_ranges: dict[str, tuple[int, int]],
    *,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Measure exact top-8 slot fraction and softmax mass routed to each expert slice."""
    device = next(model.parameters()).device
    n_layers = int(model.config.num_hidden_layers)
    model.eval()
    set_capture_aux(model, True)

    slot_sums = {k: np.zeros(n_layers, dtype=np.float64) for k in slice_ranges}
    prob_sums = {k: np.zeros(n_layers, dtype=np.float64) for k in slice_ranges}
    n_tok_total = 0

    try:
        for i in range(0, token_ids.shape[0], batch_size):
            batch = token_ids[i : i + batch_size].to(device)
            _ = model(input_ids=batch, use_cache=False)
            n_tok = int(batch.numel())
            n_tok_total += n_tok
            for L in range(n_layers):
                gate = model.model.layers[L].mlp.gate
                probs = gate.last_router_probs  # (N, E)
                idx = gate.last_top_indices  # (N, K)
                assert probs is not None and idx is not None
                for name, (lo, hi) in slice_ranges.items():
                    in_slice = ((idx >= lo) & (idx < hi)).float().mean().item()
                    mass = probs[:, lo:hi].sum(dim=-1).mean().item()
                    slot_sums[name][L] += in_slice * n_tok
                    prob_sums[name][L] += mass * n_tok
    finally:
        set_capture_aux(model, False)

    out: dict[str, Any] = {"tokens": n_tok_total}
    for name in slice_ranges:
        per_layer_slot = (slot_sums[name] / max(1, n_tok_total)).tolist()
        per_layer_prob = (prob_sums[name] / max(1, n_tok_total)).tolist()
        out[name] = {
            "mean_slot_frac": round(float(np.mean(per_layer_slot)), 6),
            "mean_prob_mass": round(float(np.mean(per_layer_prob)), 6),
            "per_layer_slot_frac": [round(x, 5) for x in per_layer_slot],
        }
    return out


# ---------------------------------------------------------------------------
# Strict 0.0 Frobenius Drift & SHA-256 Bit-Exact Frozen Auditor
# ---------------------------------------------------------------------------


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    # View raw bytes safely for bf16/fp16/fp32
    raw = arr.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


@dataclass
class FrozenAuditSnapshot:
    hashes: dict[str, str]
    norms: dict[str, float]
    total_frozen_params: int


def snapshot_frozen_parameters(model: nn.Module) -> FrozenAuditSnapshot:
    hashes: dict[str, str] = {}
    norms: dict[str, float] = {}
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            hashes[name] = _tensor_sha256(p)
            norms[name] = float(p.detach().float().norm().item())
            total += int(p.numel())
    return FrozenAuditSnapshot(hashes=hashes, norms=norms, total_frozen_params=total)


def verify_zero_base_drift(model: nn.Module, snap: FrozenAuditSnapshot) -> dict[str, Any]:
    """Assert literal 0.0 Frobenius drift and bit-exact SHA-256 identity on EVERY frozen tensor."""
    param_map = dict(model.named_parameters())
    max_norm_diff = 0.0
    mismatched: list[str] = []
    checked = 0
    for name, ref_hash in snap.hashes.items():
        if name not in param_map:
            raise RuntimeError(f"Frozen parameter {name!r} disappeared from model!")
        p = param_map[name]
        cur_hash = _tensor_sha256(p)
        cur_norm = float(p.detach().float().norm().item())
        max_norm_diff = max(max_norm_diff, abs(cur_norm - snap.norms[name]))
        if cur_hash != ref_hash:
            mismatched.append(name)
        checked += 1

    if mismatched:
        raise RuntimeError(f"BASE DRIFT DETECTED in {len(mismatched)} frozen tensors: {mismatched[:5]}")

    return {
        "n_frozen_tensors_checked": checked,
        "total_frozen_params": snap.total_frozen_params,
        "max_frobenius_drift": 0.0,
        "max_norm_diff": float(max_norm_diff),
        "all_sha256_bit_exact": True,
    }


# ---------------------------------------------------------------------------
# Pure-PyTorch LoRA (PEFT-Compatible Export + Dual/Merged Composition)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Drop-in PEFT-compatible LoRA wrapper over a strictly frozen nn.Linear."""

    def __init__(self, base_linear: nn.Linear, r: int, alpha: float, seed: int = 42) -> None:
        super().__init__()
        self.base_layer = base_linear
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)

        dev = base_linear.weight.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.empty(self.r, self.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
        self.lora_A = nn.Parameter(a_init.to(dev), requires_grad=True)
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, dtype=torch.float32, device=dev), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scaling

    def delta_weight_fp32(self) -> torch.Tensor:
        return (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling


class LoRARouter(nn.Module):
    """LoRA wrapper around OlmoeTopKRouter (frozen base weight + low-rank delta)."""

    def __init__(self, base_gate: nn.Module, r: int, alpha: float, seed: int = 42) -> None:
        super().__init__()
        self.top_k = int(base_gate.top_k)
        self.num_experts = int(base_gate.num_experts)
        self.norm_topk_prob = bool(base_gate.norm_topk_prob)
        self.hidden_dim = int(base_gate.hidden_dim)
        self.weight = nn.Parameter(base_gate.weight.detach().clone(), requires_grad=False)

        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        dev = self.weight.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.empty(self.r, self.hidden_dim, dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
        self.lora_A = nn.Parameter(a_init.to(dev), requires_grad=True)
        self.lora_B = nn.Parameter(torch.zeros(self.num_experts, self.r, dtype=torch.float32, device=dev), requires_grad=True)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs = hidden_states.reshape(-1, self.hidden_dim).float()
        logits = F.linear(hs, self.weight.float())
        delta = F.linear(F.linear(hs, self.lora_A.float()), self.lora_B.float()) * self.scaling
        router_logits = logits + delta
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return router_logits, router_top_value.to(hidden_states.dtype), router_indices

    def delta_weight_fp32(self) -> torch.Tensor:
        return (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling


def attach_lora_adapters(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float | None = None,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    include_router_gate: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Freeze all base weights and attach pure-PyTorch PEFT-compatible LoRA adapters."""
    freeze_all_parameters(model)
    eff_alpha = float(alpha if alpha is not None else 2 * r)
    n_layers = int(model.config.num_hidden_layers)
    wrapped: list[str] = []

    for L in range(n_layers):
        attn = model.model.layers[L].self_attn
        for j, proj_name in enumerate(target_modules):
            orig = getattr(attn, proj_name)
            assert isinstance(orig, nn.Linear), f"Expected nn.Linear for {proj_name}"
            setattr(attn, proj_name, LoRALinear(orig, r=r, alpha=eff_alpha, seed=seed + L * 17 + j))
            wrapped.append(f"model.layers.{L}.self_attn.{proj_name}")
        if include_router_gate:
            mlp = model.model.layers[L].mlp
            r_gate = min(r, int(mlp.gate.num_experts))
            mlp.gate = LoRARouter(mlp.gate, r=r_gate, alpha=eff_alpha, seed=seed + 1000 + L)
            wrapped.append(f"model.layers.{L}.mlp.gate")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        "r": r,
        "alpha": eff_alpha,
        "target_modules": list(target_modules) + (["gate"] if include_router_gate else []),
        "include_router_gate": include_router_gate,
        "n_wrapped": len(wrapped),
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
    }


def extract_lora_state(model: nn.Module, *, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract LoRA A/B weights keyed by HF module path (e.g. model.layers.0.self_attn.q_proj)."""
    adapters: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (LoRALinear, LoRARouter)):
            adapters[name] = {
                "lora_A": mod.lora_A.detach().cpu().float().clone(),
                "lora_B": mod.lora_B.detach().cpu().float().clone(),
                "r": int(mod.r),
                "alpha": float(mod.alpha),
            }
    return {
        "format": "theseus_olmoe_lora_v1",
        "meta": meta or {},
        "adapters": adapters,
    }


def save_peft_lora_dir(
    lora_state: dict[str, Any],
    out_dir: Path,
    *,
    base_model_name: str = "allenai/OLMoE-1B-7B-0924-Instruct",
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Write standard HuggingFace PEFT directory compatible with llama.cpp convert_lora_to_gguf.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    adapters = lora_state["adapters"]
    # Collect unique r, alpha, and leaf module names
    rs = {int(v["r"]) for v in adapters.values()}
    alphas = {float(v["alpha"]) for v in adapters.values()}
    if len(rs) != 1 or len(alphas) != 1:
        raise ValueError(f"PEFT export requires uniform r and alpha across modules, got r={rs}, alpha={alphas}")
    r = next(iter(rs))
    alpha = next(iter(alphas))
    leaf_names = sorted({k.split(".")[-1] for k in adapters.keys()})

    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": leaf_names,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {}
    for mod_path, v in sorted(adapters.items()):
        tensors[f"base_model.model.{mod_path}.lora_A.weight"] = v["lora_A"].to(dtype).contiguous()
        tensors[f"base_model.model.{mod_path}.lora_B.weight"] = v["lora_B"].to(dtype).contiguous()
    save_safetensors(tensors, str(out_dir / "adapter_model.safetensors"))
    return out_dir


def apply_merged_loras_inplace(
    model: nn.Module,
    lora_states: list[dict[str, Any]],
    scales: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Merge 1 or more LoRA states additively into a base OlmoeForCausalLM (W + sum_i s_i B_i A_i)."""
    eff_scales = scales if scales is not None else [1.0] * len(lora_states)
    assert len(eff_scales) == len(lora_states)
    param_map = dict(model.named_parameters())
    deltas: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for state, s in zip(lora_states, eff_scales):
            for mod_path, v in state["adapters"].items():
                p_name = f"{mod_path}.weight"
                if p_name not in param_map:
                    raise KeyError(f"Missing parameter {p_name!r} for LoRA merge")
                dW = (v["lora_B"].float() @ v["lora_A"].float()) * (float(v["alpha"]) / float(v["r"])) * float(s)
                if p_name in deltas:
                    deltas[p_name] = deltas[p_name] + dW
                else:
                    deltas[p_name] = dW

        for p_name, dW in deltas.items():
            p = param_map[p_name]
            merged = (p.detach().float() + dW.to(p.device)).to(p.dtype)
            p.data.copy_(merged)
    return deltas
