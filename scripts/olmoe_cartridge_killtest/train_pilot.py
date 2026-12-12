"""Step 2 Pilot: Quick 5-min comparison of Cartridge init, size (+2E vs +4E), and LoRA on Skill A (SQL).

Evaluates every arm on:
  - Held-out SQL val completion NLL/PPL + 100-query greedy Normalized Exact Match & Token F1
  - Held-out English WikiText-2 PPL, Mean KLD vs Base 64E, and Top-1 agreement
  - Routing selectivity: fraction of top-8 slots & softmax mass going to cartridge on SQL vs WikiText-2
  - Exact 0.0 Frobenius drift & SHA-256 verification on ALL frozen base tensors + peak VRAM & wall time
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

REPO_ROOT = Path(".")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, OlmoeForCausalLM

from scripts.olmoe_cartridge_killtest.cartridge_moe import (
    FrozenCoreCartridgeRouter,
    attach_cartridge_slots,
    attach_lora_adapters,
    capture_base_modules,
    collect_domain_top_experts,
    compute_cartridge_aux_loss,
    measure_routing_telemetry,
    restore_base_modules,
    set_capture_aux,
    snapshot_frozen_parameters,
    verify_zero_base_drift,
)
from scripts.olmoe_cartridge_killtest.common import (
    OLMOE_SNAPSHOT,
    RUN_DIR,
    cosine_warmup_lr,
    init_hf_env,
    log,
    resolve_device,
)
from scripts.olmoe_cartridge_killtest.metrics import (
    cache_base_logprobs_cpu,
    eval_completion_nll,
    eval_pytorch_ppl_and_kld,
    eval_sql_generation,
)


def train_sft_loop(
    model: torch.nn.Module,
    train_ids: torch.Tensor,
    train_labels: torch.Tensor,
    *,
    steps: int,
    micro_bs: int,
    grad_accum: int,
    lr_main: float,
    lr_router: float | None,
    weight_decay: float,
    aux_coef: float,
    aux_floor: float,
    seed: int = 42,
    is_cartridge: bool = True,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    router_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "cart_weight" in name:
            router_params.append(p)
        else:
            other_params.append(p)

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": lr_main, "base_lr": lr_main, "weight_decay": weight_decay})
    if router_params:
        eff_r_lr = lr_router if lr_router is not None else lr_main
        param_groups.append(
            {"params": router_params, "lr": eff_r_lr, "base_lr": eff_r_lr, "weight_decay": 0.05}
        )

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    rng = np.random.default_rng(seed)
    n_seqs = int(train_ids.shape[0])
    warmup = max(5, steps // 10)
    loss_hist = []
    aux_hist = []
    cart_slot_hist = []

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    for step in range(steps):
        lr_scale = cosine_warmup_lr(step, steps, warmup, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_scale

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_aux = 0.0
        step_slots = 0.0

        for _ in range(grad_accum):
            idxs = rng.integers(0, n_seqs, size=micro_bs)
            x = train_ids[idxs].to(device, non_blocking=True)
            y = train_labels[idxs].to(device, non_blocking=True)

            if is_cartridge and aux_coef > 0.0:
                set_capture_aux(model, True)
            out = model(input_ids=x, use_cache=False)
            logits = out.logits[:, :-1].float()
            shift_y = y[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), shift_y.reshape(-1), ignore_index=-100)

            loss = ce
            if is_cartridge and aux_coef > 0.0:
                aux_l, aux_st = compute_cartridge_aux_loss(model, target_prob_floor=aux_floor)
                set_capture_aux(model, False)
                loss = loss + aux_coef * aux_l
                step_aux += float(aux_l.detach().item()) / grad_accum
                step_slots += float(aux_st["cart_slot_frac"]) / grad_accum

            (loss / grad_accum).backward()
            step_ce += float(ce.detach().item()) / grad_accum

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        loss_hist.append(step_ce)
        aux_hist.append(step_aux)
        cart_slot_hist.append(step_slots)

        if (step + 1) % 20 == 0 or step == 0 or (step + 1) == steps:
            log(
                f"  step {step+1:3d}/{steps} | ce={step_ce:.4f} | aux={step_aux:.5f} | "
                f"cart_slot={step_slots:.3f} | lr={opt.param_groups[0]['lr']:.2e} | {time.perf_counter()-t0:.1f}s"
            )

    torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t0, 2)
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    del opt
    model.gradient_checkpointing_disable()
    model.eval()
    set_capture_aux(model, False)

    return {
        "steps": steps,
        "tokens_seen": int(steps * micro_bs * grad_accum * train_ids.shape[1]),
        "final_ce": round(float(np.mean(loss_hist[-5:])), 5),
        "init_ce": round(float(loss_hist[0]), 5),
        "peak_vram_gb": peak_gb,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    init_hf_env()
    device = resolve_device("3090_a")
    data_dir = RUN_DIR / "data"
    pilot_dir = RUN_DIR / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(OLMOE_SNAPSHOT))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    sql_sp = torch.load(data_dir / "sql_splits.pt", map_location="cpu", weights_only=False)
    en_sp = torch.load(data_dir / "english_splits.pt", map_location="cpu", weights_only=False)

    train_ids = sql_sp["train_ids"]
    train_labels = sql_sp["train_labels"]
    val_ex_nll = sql_sp["val_examples"][:300]
    val_ex_gen = sql_sp["val_examples"][:100]
    wiki_probe = en_sp["wiki_probe_ids"]  # (32, 512)
    sql_probe = sql_sp["cal_ids"][:16]  # (16, 512)

    log("Loading OLMoE-1B-7B-0924-Instruct BF16 onto 3090_A once for all pilot arms...")
    model = OlmoeForCausalLM.from_pretrained(str(OLMOE_SNAPSHOT), torch_dtype=torch.bfloat16).to(device)
    model.eval()
    base_refs = capture_base_modules(model)
    base_snap = snapshot_frozen_parameters(model)

    # Cache base WikiText-2 logprobs + measure base SQL val scores
    log("Caching base WikiText-2 logprobs and measuring base SQL val...")
    base_wiki_cache = cache_base_logprobs_cpu(model, wiki_probe, batch_size=4)
    base_sql_nll = eval_completion_nll(model, tok, val_ex_nll, batch_size=8)
    base_sql_gen = eval_sql_generation(model, tok, val_ex_gen, batch_size=16)
    top4_sql_experts = collect_domain_top_experts(model, sql_probe, top_n=4, batch_size=4)
    log(f"Base SQL val: NLL={base_sql_nll['completion_nll']} PPL={base_sql_nll['completion_ppl']} NormEM={base_sql_gen['norm_exact_pct']}% | Base Wiki PPL={base_wiki_cache['base_ppl']}")

    pilot_results: dict[str, Any] = {
        "base": {
            "sql_val_nll": base_sql_nll,
            "sql_val_gen_100": {k: v for k, v in base_sql_gen.items() if k != "samples"},
            "wiki_ppl": base_wiki_cache["base_ppl"],
            "wiki_mean_kld": 0.0,
        },
        "arms": {},
    }

    # Pilot arms (60 steps x 4096 tok/step = 245,760 tokens each!)
    arms_cfg = [
        {
            "name": "p1_2e_centroid_rand_zero_down",
            "kind": "cartridge",
            "e_add": 2,
            "init_mode": "centroid_rand_zero_down",
            "router_scale": 0.85,
            "down_scale": 0.0,
            "lr_main": 3e-4,
            "lr_router": 2e-3,
            "aux_coef": 0.10,
            "aux_floor": 0.08,
        },
        {
            "name": "p2_2e_warm_clone_d01",
            "kind": "cartridge",
            "e_add": 2,
            "init_mode": "warm_clone_noise",
            "router_scale": 0.95,
            "down_scale": 0.1,
            "lr_main": 3e-4,
            "lr_router": 2e-3,
            "aux_coef": 0.10,
            "aux_floor": 0.08,
        },
        {
            "name": "p3_2e_warm_clone_d10_pureCE",
            "kind": "cartridge",
            "e_add": 2,
            "init_mode": "warm_clone_noise",
            "router_scale": 0.95,
            "down_scale": 1.0,
            "lr_main": 2e-4,
            "lr_router": 1e-3,
            "aux_coef": 0.0,
            "aux_floor": 0.0,
        },
        {
            "name": "p4_4e_centroid_rand_zero_down",
            "kind": "cartridge",
            "e_add": 4,
            "init_mode": "centroid_rand_zero_down",
            "router_scale": 0.85,
            "down_scale": 0.0,
            "lr_main": 3e-4,
            "lr_router": 2e-3,
            "aux_coef": 0.10,
            "aux_floor": 0.12,
        },
        {
            "name": "p5_lora_r16",
            "kind": "lora",
            "r": 16,
            "alpha": 32.0,
            "lr_main": 3e-4,
        },
    ]

    for cfg in arms_cfg:
        name = cfg["name"]
        log(f"\n=== PILOT ARM: {name} ===")
        restore_base_modules(model, base_refs)
        gc.collect()
        torch.cuda.empty_cache()

        if cfg["kind"] == "cartridge":
            attach_info = attach_cartridge_slots(
                model,
                e_add=cfg["e_add"],
                init_mode=cfg["init_mode"],
                seed=42,
                clone_expert_indices=top4_sql_experts if "warm_clone" in cfg["init_mode"] else None,
                router_scale=cfg["router_scale"],
                down_scale=cfg["down_scale"],
            )
            snap = snapshot_frozen_parameters(model)
            train_info = train_sft_loop(
                model,
                train_ids,
                train_labels,
                steps=60,
                micro_bs=2,
                grad_accum=4,
                lr_main=cfg["lr_main"],
                lr_router=cfg["lr_router"],
                weight_decay=0.01,
                aux_coef=cfg["aux_coef"],
                aux_floor=cfg["aux_floor"],
                seed=42,
                is_cartridge=True,
            )
            drift = verify_zero_base_drift(model, snap)
            # Telemetry on SQL vs English WikiText-2
            e_tot = 64 + cfg["e_add"]
            tele_sql = measure_routing_telemetry(model, sql_probe, {"base": (0, 64), "cart": (64, e_tot)}, batch_size=4)
            tele_wiki = measure_routing_telemetry(model, wiki_probe[:16], {"base": (0, 64), "cart": (64, e_tot)}, batch_size=4)
            # Router norm ratio check
            norm_ratios = []
            for layer in model.model.layers:
                g = layer.mlp.gate
                assert isinstance(g, FrozenCoreCartridgeRouter)
                bn = float(g.base_weight.float().norm(dim=-1).median().item())
                cn = float(g.cart_weight.float().norm(dim=-1).mean().item())
                norm_ratios.append(cn / max(1e-8, bn))
            tele_summary = {
                "sql_cart_slot_frac": tele_sql["cart"]["mean_slot_frac"],
                "sql_cart_prob_mass": tele_sql["cart"]["mean_prob_mass"],
                "wiki_cart_slot_frac": tele_wiki["cart"]["mean_slot_frac"],
                "wiki_cart_prob_mass": tele_wiki["cart"]["mean_prob_mass"],
                "selectivity_ratio_slot": round(
                    tele_sql["cart"]["mean_slot_frac"] / max(1e-6, tele_wiki["cart"]["mean_slot_frac"]), 2
                ),
                "mean_router_norm_ratio": round(float(np.mean(norm_ratios)), 3),
            }
        else:
            attach_info = attach_lora_adapters(model, r=cfg["r"], alpha=cfg["alpha"], seed=42)
            snap = snapshot_frozen_parameters(model)
            train_info = train_sft_loop(
                model,
                train_ids,
                train_labels,
                steps=60,
                micro_bs=2,
                grad_accum=4,
                lr_main=cfg["lr_main"],
                lr_router=None,
                weight_decay=0.01,
                aux_coef=0.0,
                aux_floor=0.0,
                seed=42,
                is_cartridge=False,
            )
            drift = verify_zero_base_drift(model, snap)
            tele_summary = None

        sql_nll = eval_completion_nll(model, tok, val_ex_nll, batch_size=8)
        sql_gen = eval_sql_generation(model, tok, val_ex_gen, batch_size=16)
        wiki_res = eval_pytorch_ppl_and_kld(model, wiki_probe, base_wiki_cache, batch_size=4)

        arm_rec = {
            "config": cfg,
            "attach": attach_info,
            "train": train_info,
            "drift": drift,
            "sql_val_nll": sql_nll,
            "sql_val_gen_100": {k: v for k, v in sql_gen.items() if k != "samples"},
            "wiki_eval": wiki_res,
            "routing": tele_summary,
        }
        pilot_results["arms"][name] = arm_rec
        log(
            f"[RESULT {name}] SQL PPL={sql_nll['completion_ppl']:.4f} NormEM={sql_gen['norm_exact_pct']:.1f}% "
            f"F1={sql_gen['token_f1_pct']:.1f}% | Wiki PPL={wiki_res['ppl']:.3f} KLD={wiki_res['mean_kld']:.5f} "
            f"| VRAM={train_info['peak_vram_gb']}GB ({train_info['elapsed_sec']}s) | routing={tele_summary}"
        )

    # Final verification that untouched base matches original snapshot bit-exact!
    restore_base_modules(model, base_refs)
    final_base_drift = verify_zero_base_drift(model, base_snap)
    pilot_results["final_base_restore_drift"] = final_base_drift

    out_path = pilot_dir / "pilot_results.json"
    out_path.write_text(json.dumps(pilot_results, indent=2), encoding="utf-8")
    log(f"=== PILOT COMPLETE -> {out_path} ===")


if __name__ == "__main__":
    main()
