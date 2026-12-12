"""Step 3: Full Single-Skill Training of Cartridges (A, B) & LoRA Baselines (A r=16, B r=16, A r=64+gate).

Strict scientific invariants:
  - Exact matched token budget across ALL 5 arms: 240 steps x 8 x 512 = 983,040 tokens (AdamW).
  - Pure target-domain SFT tokens (answer-masked loss; zero English replay in single-skill training).
  - Literal 0.0 Frobenius drift and bit-exact SHA-256 identity verified on EVERY frozen base tensor
    before and after every single arm.
  - Resumable: skips any arm whose checkpoint + eval JSON already exist.
  - Evaluates Base + all 5 arms on held-out SQL (1000-q NLL + 200-q greedy EM/F1), held-out Spanish
    (800-q NLL + 200-q greedy chrF/BLEU-4), WikiText-2 PyTorch PPL/KLD, and GSM8K 100-q greedy accuracy.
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
from transformers import AutoTokenizer, OlmoeForCausalLM

from scripts.olmoe_cartridge_killtest.cartridge_moe import (
    FrozenCoreCartridgeRouter,
    attach_cartridge_slots,
    attach_lora_adapters,
    capture_base_modules,
    collect_domain_top_experts,
    extract_cartridge_state,
    extract_lora_state,
    measure_routing_telemetry,
    restore_base_modules,
    save_peft_lora_dir,
    snapshot_frozen_parameters,
    verify_zero_base_drift,
)
from scripts.olmoe_cartridge_killtest.common import (
    OLMOE_SNAPSHOT,
    RUN_DIR,
    init_hf_env,
    log,
    resolve_device,
)
from scripts.olmoe_cartridge_killtest.metrics import (
    cache_base_logprobs_cpu,
    eval_completion_nll,
    eval_gsm8k_generation,
    eval_pytorch_ppl_and_kld,
    eval_spanish_generation,
    eval_sql_generation,
)
from scripts.olmoe_cartridge_killtest.train_pilot import train_sft_loop

FULL_STEPS = 240
MICRO_BS = 2
GRAD_ACCUM = 4
# 240 * 2 * 4 * 512 = 983,040 tokens per arm!


def eval_full_suite(
    model: torch.nn.Module,
    tok: Any,
    *,
    sql_test: list[dict[str, str]],
    es_test: list[dict[str, str]],
    gsm100: list[dict[str, str]],
    wiki_probe: torch.Tensor,
    base_wiki_cache: dict[str, Any],
    sql_probe: torch.Tensor,
    es_probe: torch.Tensor,
    e_total: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sql_nll = eval_completion_nll(model, tok, sql_test[:1000], batch_size=8)
    sql_gen = eval_sql_generation(model, tok, sql_test[:200], batch_size=16)
    es_nll = eval_completion_nll(model, tok, es_test[:800], batch_size=8)
    es_gen = eval_spanish_generation(model, tok, es_test[:200], batch_size=16)
    wiki_res = eval_pytorch_ppl_and_kld(model, wiki_probe, base_wiki_cache, batch_size=4)
    gsm_res = eval_gsm8k_generation(model, tok, gsm100, batch_size=16)

    routing = None
    if e_total is not None and e_total > 64:
        slices = {"base": (0, 64), "cart": (64, e_total)}
        t_sql = measure_routing_telemetry(model, sql_probe, slices, batch_size=4)
        t_es = measure_routing_telemetry(model, es_probe, slices, batch_size=4)
        t_wk = measure_routing_telemetry(model, wiki_probe[:16], slices, batch_size=4)
        norm_ratios = []
        for layer in model.model.layers:
            g = layer.mlp.gate
            if isinstance(g, FrozenCoreCartridgeRouter):
                bn = float(g.base_weight.float().norm(dim=-1).median().item())
                cn = float(g.cart_weight.float().norm(dim=-1).mean().item())
                norm_ratios.append(cn / max(1e-8, bn))
        routing = {
            "sql_cart_slot_frac": t_sql["cart"]["mean_slot_frac"],
            "sql_cart_prob_mass": t_sql["cart"]["mean_prob_mass"],
            "es_cart_slot_frac": t_es["cart"]["mean_slot_frac"],
            "es_cart_prob_mass": t_es["cart"]["mean_prob_mass"],
            "wiki_cart_slot_frac": t_wk["cart"]["mean_slot_frac"],
            "wiki_cart_prob_mass": t_wk["cart"]["mean_prob_mass"],
            "mean_router_norm_ratio": round(float(np.mean(norm_ratios)), 3) if norm_ratios else None,
        }

    return {
        "sql_test_nll": sql_nll,
        "sql_test_gen_200": sql_gen,
        "es_test_nll": es_nll,
        "es_test_gen_200": es_gen,
        "wiki_probe": wiki_res,
        "gsm8k_100": gsm_res,
        "routing": routing,
        "eval_elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    init_hf_env()
    device = resolve_device("3090_a")
    data_dir = RUN_DIR / "data"
    ckpt_dir = RUN_DIR / "checkpoints"
    eval_dir = RUN_DIR / "eval"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(OLMOE_SNAPSHOT))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    sql_sp = torch.load(data_dir / "sql_splits.pt", map_location="cpu", weights_only=False)
    es_sp = torch.load(data_dir / "es_splits.pt", map_location="cpu", weights_only=False)
    en_sp = torch.load(data_dir / "english_splits.pt", map_location="cpu", weights_only=False)

    sql_test = sql_sp["test_examples"]
    es_test = es_sp["test_examples"]
    gsm100 = en_sp["gsm8k_100"]
    wiki_probe = en_sp["wiki_probe_ids"]
    sql_probe = sql_sp["cal_ids"][:16]
    es_probe = es_sp["cal_ids"][:16]

    log("Loading OLMoE-1B-7B-0924-Instruct BF16 onto 3090_A once for all Step 3 arms...")
    model = OlmoeForCausalLM.from_pretrained(str(OLMOE_SNAPSHOT), torch_dtype=torch.bfloat16).to(device)
    model.eval()
    base_refs = capture_base_modules(model)
    base_snap = snapshot_frozen_parameters(model)

    log("Caching base WikiText-2 logprobs & collecting domain top-4 base experts...")
    base_wiki_cache = cache_base_logprobs_cpu(model, wiki_probe, batch_size=4)
    torch.save(base_wiki_cache, data_dir / "base_wiki_probe_cache.pt")
    top_sql_experts = collect_domain_top_experts(model, sql_probe, top_n=4, batch_size=4)
    top_es_experts = collect_domain_top_experts(model, es_probe, top_n=4, batch_size=4)

    # 0. Base 64E full PyTorch eval
    base_eval_path = eval_dir / "pt_base_64e.json"
    if not base_eval_path.exists():
        log("=== Evaluating Base 64E on full held-out suite (SQL, Spanish, Wiki, GSM8K-100) ===")
        base_ev = eval_full_suite(
            model,
            tok,
            sql_test=sql_test,
            es_test=es_test,
            gsm100=gsm100,
            wiki_probe=wiki_probe,
            base_wiki_cache=base_wiki_cache,
            sql_probe=sql_probe,
            es_probe=es_probe,
            e_total=64,
        )
        base_eval_path.write_text(json.dumps({"arm": "base_64e", "eval": base_ev}, indent=2), encoding="utf-8")
        log(
            f"[BASE 64E] SQL NormEM={base_ev['sql_test_gen_200']['norm_exact_pct']}% (PPL {base_ev['sql_test_nll']['completion_ppl']}) | "
            f"ES chrF={base_ev['es_test_gen_200']['chrf']} (PPL {base_ev['es_test_nll']['completion_ppl']}) | "
            f"Wiki PPL={base_ev['wiki_probe']['ppl']} | GSM8K={base_ev['gsm8k_100']['acc_pct']}%"
        )
    else:
        log("[skip] Base 64E eval exists")

    # 5 Single-Skill Arms (strictly matched 240 steps = 983,040 tokens each!)
    arms: list[dict[str, Any]] = [
        {
            "name": "cart_a_sql",
            "kind": "cartridge",
            "skill": "sql",
            "e_add": 2,
            "init_mode": "warm_clone_noise",
            "router_scale": 0.95,
            "down_scale": 0.1,
            "lr_main": 3e-4,
            "lr_router": 1.5e-3,
            "aux_coef": 0.10,
            "aux_floor": 0.08,
            "seed": 101,
        },
        {
            "name": "cart_b_es",
            "kind": "cartridge",
            "skill": "es",
            "e_add": 2,
            "init_mode": "warm_clone_noise",
            "router_scale": 0.95,
            "down_scale": 0.1,
            "lr_main": 3e-4,
            "lr_router": 1.5e-3,
            "aux_coef": 0.10,
            "aux_floor": 0.08,
            "seed": 202,
        },
        {
            "name": "lora_a_r16",
            "kind": "lora",
            "skill": "sql",
            "r": 16,
            "alpha": 32.0,
            "include_router_gate": False,
            "lr_main": 3e-4,
            "seed": 101,
        },
        {
            "name": "lora_b_r16",
            "kind": "lora",
            "skill": "es",
            "r": 16,
            "alpha": 32.0,
            "include_router_gate": False,
            "lr_main": 3e-4,
            "seed": 202,
        },
        {
            "name": "lora_a_r64_gate",
            "kind": "lora",
            "skill": "sql",
            "r": 64,
            "alpha": 128.0,
            "include_router_gate": True,
            "lr_main": 2e-4,
            "seed": 101,
        },
    ]

    summary: dict[str, Any] = {}
    for cfg in arms:
        name = cfg["name"]
        ckpt_path = ckpt_dir / f"{name}.pt"
        ev_path = eval_dir / f"pt_{name}.json"
        if ckpt_path.exists() and ev_path.exists():
            log(f"[skip] Arm {name} already trained and evaluated")
            summary[name] = json.loads(ev_path.read_text(encoding="utf-8"))
            continue

        log(f"\n================ TRAINING ARM: {name} ================")
        restore_base_modules(model, base_refs)
        gc.collect()
        torch.cuda.empty_cache()

        tr_ids = sql_sp["train_ids"] if cfg["skill"] == "sql" else es_sp["train_ids"]
        tr_lbl = sql_sp["train_labels"] if cfg["skill"] == "sql" else es_sp["train_labels"]

        if cfg["kind"] == "cartridge":
            top_exps = top_sql_experts if cfg["skill"] == "sql" else top_es_experts
            attach_info = attach_cartridge_slots(
                model,
                e_add=cfg["e_add"],
                init_mode=cfg["init_mode"],
                seed=cfg["seed"],
                clone_expert_indices=top_exps,
                router_scale=cfg["router_scale"],
                down_scale=cfg["down_scale"],
            )
            snap = snapshot_frozen_parameters(model)
            train_info = train_sft_loop(
                model,
                tr_ids,
                tr_lbl,
                steps=FULL_STEPS,
                micro_bs=MICRO_BS,
                grad_accum=GRAD_ACCUM,
                lr_main=cfg["lr_main"],
                lr_router=cfg["lr_router"],
                weight_decay=0.01,
                aux_coef=cfg["aux_coef"],
                aux_floor=cfg["aux_floor"],
                seed=cfg["seed"],
                is_cartridge=True,
            )
            drift = verify_zero_base_drift(model, snap)
            state = extract_cartridge_state(model, meta={"config": cfg, "attach": attach_info, "train": train_info, "drift": drift})
            torch.save(state, ckpt_path)
            log(f"Saved cartridge checkpoint {ckpt_path.name} ({ckpt_path.stat().st_size / 1e6:.1f} MB) | drift={drift['max_frobenius_drift']}")
            e_tot = 64 + cfg["e_add"]
        else:
            attach_info = attach_lora_adapters(
                model,
                r=cfg["r"],
                alpha=cfg["alpha"],
                include_router_gate=cfg["include_router_gate"],
                seed=cfg["seed"],
            )
            snap = snapshot_frozen_parameters(model)
            train_info = train_sft_loop(
                model,
                tr_ids,
                tr_lbl,
                steps=FULL_STEPS,
                micro_bs=MICRO_BS,
                grad_accum=GRAD_ACCUM,
                lr_main=cfg["lr_main"],
                lr_router=None,
                weight_decay=0.01,
                aux_coef=0.0,
                aux_floor=0.0,
                seed=cfg["seed"],
                is_cartridge=False,
            )
            drift = verify_zero_base_drift(model, snap)
            state = extract_lora_state(model, meta={"config": cfg, "attach": attach_info, "train": train_info, "drift": drift})
            torch.save(state, ckpt_path)
            peft_dir = ckpt_dir / f"peft_{name}"
            save_peft_lora_dir(state, peft_dir)
            log(f"Saved LoRA checkpoint {ckpt_path.name} + PEFT dir {peft_dir.name} | drift={drift['max_frobenius_drift']}")
            e_tot = 64

        ev = eval_full_suite(
            model,
            tok,
            sql_test=sql_test,
            es_test=es_test,
            gsm100=gsm100,
            wiki_probe=wiki_probe,
            base_wiki_cache=base_wiki_cache,
            sql_probe=sql_probe,
            es_probe=es_probe,
            e_total=e_tot,
        )
        rec = {
            "arm": name,
            "config": cfg,
            "attach": attach_info,
            "train": train_info,
            "drift": drift,
            "eval": ev,
        }
        ev_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        summary[name] = rec
        log(
            f"[DONE {name}] SQL NormEM={ev['sql_test_gen_200']['norm_exact_pct']}% (PPL {ev['sql_test_nll']['completion_ppl']}) | "
            f"ES chrF={ev['es_test_gen_200']['chrf']} BLEU={ev['es_test_gen_200']['bleu4']} (PPL {ev['es_test_nll']['completion_ppl']}) | "
            f"Wiki PPL={ev['wiki_probe']['ppl']} KLD={ev['wiki_probe']['mean_kld']:.5f} | "
            f"GSM8K={ev['gsm8k_100']['acc_pct']}% | VRAM={train_info['peak_vram_gb']}GB ({train_info['elapsed_sec']}s)"
        )

    restore_base_modules(model, base_refs)
    final_drift = verify_zero_base_drift(model, base_snap)
    log(f"Final base model restore audit: {final_drift}")
    (eval_dir / "step3_single_skill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("=== STEP 3 SINGLE-SKILL TRAINING COMPLETE ===")


if __name__ == "__main__":
    main()
