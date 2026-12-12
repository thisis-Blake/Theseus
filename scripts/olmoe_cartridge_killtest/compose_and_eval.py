"""Step 4: 2-Skill Composition (Cartridge Snap + <=60s Flat-Router Calibration vs. Additive/Scaled LoRA).

Tests all 2-skill composition strategies on the exact same held-out test suite (SQL 200-q EM/F1 + 1000-q NLL,
Spanish 200-q chrF/BLEU + 800-q NLL, WikiText-2 PPL/KLD, GSM8K 100-q greedy) + full 3x3 routing matrix:
  1. `cart_ab_zeroshot` (68E): Zero-training snap of independently trained Cart-A + Cart-B.
  2. `cart_ab_cal_0en` (68E): <=60s flat-router calibration of ONLY the 4 appended cartridge router rows
     (131,072 params; ALL 68 experts + 64 base router rows 100% frozen 0.0 drift!) on 50% SQL + 50% ES (0% En).
  3. `cart_ab_cal_10en` (68E): Same <=60s flat-router calibration on 45% SQL + 45% ES + 10% disjoint English replay.
  4. `lora_ab_merged_1.0` (64E): Additive LoRA composition W + ΔW_A + ΔW_B (scale 1.0 + 1.0).
  5. `lora_ab_merged_0.5` (64E): Half-scaled additive LoRA W + 0.5 ΔW_A + 0.5 ΔW_B (interference control).
"""

from __future__ import annotations

import copy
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
    apply_merged_loras_inplace,
    capture_base_modules,
    freeze_all_parameters,
    load_cartridges_into_model,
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
    eval_completion_nll,
    eval_gsm8k_generation,
    eval_pytorch_ppl_and_kld,
    eval_spanish_generation,
    eval_sql_generation,
)


def calibrate_composed_cartridge_routers(
    model: torch.nn.Module,
    sql_cal_ids: torch.Tensor,
    sql_cal_lbl: torch.Tensor,
    es_cal_ids: torch.Tensor,
    es_cal_lbl: torch.Tensor,
    en_replay_ids: torch.Tensor,
    en_replay_lbl: torch.Tensor,
    *,
    en_frac: float,
    en_quiet_coef: float = 0.0,
    max_seconds: float = 55.0,
    max_steps: int = 40,
    lr: float = 2e-3,
    weight_decay: float = 0.05,
    seed: int = 303,
) -> dict[str, Any]:
    """Fast (<=60s) flat-router calibration: tunes ONLY the 4 appended cartridge router rows/layer (131K params).

    ALL 68 experts (64 base + 2 Cart-A + 2 Cart-B), all 64 base router rows, attention, norms,
    embeddings, and lm_head remain 100% frozen (verified 0.0 Frobenius drift!).
    When `en_quiet_coef > 0`, penalizes cartridge softmax mass on the disjoint English replay microbatch
    so general English routes cleanly to the 64 frozen base experts without needing a teacher model.
    """
    device = next(model.parameters()).device
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    assert n_train == 16 * 4 * 2048, f"Expected exact 131,072 router params, got {n_train}"

    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    rng = np.random.default_rng(seed)
    warmup = max(3, max_steps // 8)
    losses = []

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    steps_done = 0

    for step in range(max_steps):
        if step > 0 and (time.perf_counter() - t0) >= max_seconds:
            log(f"  Hit time budget ({max_seconds}s) cleanly at step {step}/{max_steps}")
            break
        lr_scale = cosine_warmup_lr(step, max_steps, warmup, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr * lr_scale

        opt.zero_grad(set_to_none=True)
        # 5 microbatches of 2 seqs = 10 seqs/step (5,120 tokens):
        #   - 0% EN: 5 SQL + 5 ES
        #   - 10% EN: 4/5 SQL + 5/4 ES + 1 EN (put EN in its own 1-seq or 2-seq microbatch cleanly!)
        # Even cleaner: keep exact 10% EN via 1 EN sequence in microbatch 4 (1 EN + 1 SQL/ES) with token mask!
        if en_frac > 0.0:
            n_en = 1
            if step % 2 == 0:
                n_sql, n_es = 5, 4
            else:
                n_sql, n_es = 4, 5
        else:
            n_en, n_sql, n_es = 0, 5, 5

        seq_x_list = []
        seq_y_list = []
        seq_is_en = []
        if n_sql > 0:
            i_sql = rng.integers(0, sql_cal_ids.shape[0], size=n_sql)
            seq_x_list.append(sql_cal_ids[i_sql])
            seq_y_list.append(sql_cal_lbl[i_sql])
            seq_is_en.extend([False] * n_sql)
        if n_es > 0:
            i_es = rng.integers(0, es_cal_ids.shape[0], size=n_es)
            seq_x_list.append(es_cal_ids[i_es])
            seq_y_list.append(es_cal_lbl[i_es])
            seq_is_en.extend([False] * n_es)
        if n_en > 0:
            i_en = rng.integers(0, en_replay_ids.shape[0], size=n_en)
            seq_x_list.append(en_replay_ids[i_en])
            seq_y_list.append(en_replay_lbl[i_en])
            seq_is_en.extend([True] * n_en)

        bx = torch.cat(seq_x_list, dim=0)  # (10, 512)
        by = torch.cat(seq_y_list, dim=0)
        is_en_t = torch.tensor(seq_is_en, dtype=torch.bool)

        step_loss = 0.0
        for mb in range(0, bx.shape[0], 2):
            x = bx[mb : mb + 2].to(device, non_blocking=True)
            y = by[mb : mb + 2].to(device, non_blocking=True)
            mb_en = is_en_t[mb : mb + 2]
            need_quiet = bool(en_quiet_coef > 0.0 and mb_en.any())
            if need_quiet:
                set_capture_aux(model, True)
            logits = model(input_ids=x, use_cache=False).logits[:, :-1].float()
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1), ignore_index=-100)
            loss = ce
            if need_quiet:
                # Penalize cartridge softmax mass strictly on English replay tokens
                en_tok_mask = mb_en.unsqueeze(1).expand(x.shape[0], x.shape[1]).reshape(-1).to(device)
                q_terms = []
                for layer in model.model.layers:
                    g = layer.mlp.gate
                    if isinstance(g, FrozenCoreCartridgeRouter) and g.last_router_probs is not None:
                        cart_mass = g.last_router_probs[en_tok_mask, g.n_base :].sum(dim=-1)
                        q_terms.append(cart_mass.mean())
                set_capture_aux(model, False)
                if q_terms:
                    loss = loss + en_quiet_coef * torch.stack(q_terms).mean()
            (loss / 5.0).backward()
            step_loss += float(ce.detach().item()) / 5.0

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(step_loss)
        steps_done += 1

        if steps_done == 1 or steps_done % 10 == 0 or steps_done == max_steps:
            log(
                f"  [cal en={int(en_frac*100)}% q={en_quiet_coef}] step {steps_done:2d}/{max_steps} | "
                f"ce={step_loss:.4f} | {time.perf_counter()-t0:.1f}s"
            )

    torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t0, 2)
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    del opt
    model.gradient_checkpointing_disable()
    model.eval()
    set_capture_aux(model, False)

    return {
        "en_replay_frac": en_frac,
        "en_quiet_coef": en_quiet_coef,
        "trainable_params": n_train,
        "steps_done": steps_done,
        "tokens_seen": int(steps_done * 10 * 512),
        "init_ce": round(float(losses[0]), 5) if losses else None,
        "final_ce": round(float(np.mean(losses[-3:])), 5) if losses else None,
        "peak_vram_gb": peak_gb,
        "elapsed_sec": elapsed,
    }


def extract_cart_routers(model: torch.nn.Module) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    for L, layer in enumerate(model.model.layers):
        g = layer.mlp.gate
        assert isinstance(g, FrozenCoreCartridgeRouter)
        out[L] = g.cart_weight.detach().cpu().float().clone()
    return out


def eval_composed_suite(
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
    is_68e_cartridge: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sql_nll = eval_completion_nll(model, tok, sql_test[:1000], batch_size=8)
    sql_gen = eval_sql_generation(model, tok, sql_test[:200], batch_size=16)
    es_nll = eval_completion_nll(model, tok, es_test[:800], batch_size=8)
    es_gen = eval_spanish_generation(model, tok, es_test[:200], batch_size=16)
    wiki_res = eval_pytorch_ppl_and_kld(model, wiki_probe, base_wiki_cache, batch_size=4)
    gsm_res = eval_gsm8k_generation(model, tok, gsm100, batch_size=16)

    routing_matrix = None
    if is_68e_cartridge:
        slices = {"base_64": (0, 64), "cart_a_sql": (64, 66), "cart_b_es": (66, 68)}
        r_sql = measure_routing_telemetry(model, sql_probe, slices, batch_size=4)
        r_es = measure_routing_telemetry(model, es_probe, slices, batch_size=4)
        r_wk = measure_routing_telemetry(model, wiki_probe[:16], slices, batch_size=4)
        routing_matrix = {
            "on_sql": {k: {"slot_frac": r_sql[k]["mean_slot_frac"], "prob_mass": r_sql[k]["mean_prob_mass"]} for k in slices},
            "on_es": {k: {"slot_frac": r_es[k]["mean_slot_frac"], "prob_mass": r_es[k]["mean_prob_mass"]} for k in slices},
            "on_wiki_en": {k: {"slot_frac": r_wk[k]["mean_slot_frac"], "prob_mass": r_wk[k]["mean_prob_mass"]} for k in slices},
        }

    return {
        "sql_test_nll": sql_nll,
        "sql_test_gen_200": sql_gen,
        "es_test_nll": es_nll,
        "es_test_gen_200": es_gen,
        "wiki_probe": wiki_res,
        "gsm8k_100": gsm_res,
        "routing_matrix": routing_matrix,
        "eval_elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    init_hf_env()
    device = resolve_device("3090_a")
    data_dir = RUN_DIR / "data"
    ckpt_dir = RUN_DIR / "checkpoints"
    eval_dir = RUN_DIR / "eval"

    tok = AutoTokenizer.from_pretrained(str(OLMOE_SNAPSHOT))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    sql_sp = torch.load(data_dir / "sql_splits.pt", map_location="cpu", weights_only=False)
    es_sp = torch.load(data_dir / "es_splits.pt", map_location="cpu", weights_only=False)
    en_sp = torch.load(data_dir / "english_splits.pt", map_location="cpu", weights_only=False)
    base_wiki_cache = torch.load(data_dir / "base_wiki_probe_cache.pt", map_location="cpu", weights_only=True)

    cart_a = torch.load(ckpt_dir / "cart_a_sql.pt", map_location="cpu", weights_only=False)
    cart_b = torch.load(ckpt_dir / "cart_b_es.pt", map_location="cpu", weights_only=False)
    lora_a = torch.load(ckpt_dir / "lora_a_r16.pt", map_location="cpu", weights_only=False)
    lora_b = torch.load(ckpt_dir / "lora_b_r16.pt", map_location="cpu", weights_only=False)

    sql_test = sql_sp["test_examples"]
    es_test = es_sp["test_examples"]
    gsm100 = en_sp["gsm8k_100"]
    wiki_probe = en_sp["wiki_probe_ids"]
    sql_probe = sql_sp["cal_ids"][:16]
    es_probe = es_sp["cal_ids"][:16]

    log("Loading OLMoE-1B-7B-0924-Instruct BF16 onto 3090_A for Step 4 composition...")
    model = OlmoeForCausalLM.from_pretrained(str(OLMOE_SNAPSHOT), torch_dtype=torch.bfloat16).to(device)
    model.eval()
    freeze_all_parameters(model)
    base_refs = capture_base_modules(model)
    base_snap = snapshot_frozen_parameters(model)

    summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Cartridge AB Zero-Shot Snap (68E, ZERO training)
    # ------------------------------------------------------------------
    log("\n=== 1. Cartridge-AB Zero-Shot Snap (64 + 2 + 2 = 68E) ===")
    load_cartridges_into_model(model, [cart_a, cart_b], trainable_experts=False, trainable_router=False)
    snap_zs = snapshot_frozen_parameters(model)
    ev_zs = eval_composed_suite(
        model, tok, sql_test=sql_test, es_test=es_test, gsm100=gsm100,
        wiki_probe=wiki_probe, base_wiki_cache=base_wiki_cache,
        sql_probe=sql_probe, es_probe=es_probe, is_68e_cartridge=True,
    )
    drift_zs = verify_zero_base_drift(model, snap_zs)
    rec_zs = {"arm": "cart_ab_zeroshot", "drift": drift_zs, "eval": ev_zs}
    (eval_dir / "pt_cart_ab_zeroshot.json").write_text(json.dumps(rec_zs, indent=2), encoding="utf-8")
    summary["cart_ab_zeroshot"] = rec_zs
    log(
        f"[cart_ab_zeroshot] SQL NormEM={ev_zs['sql_test_gen_200']['norm_exact_pct']}% (PPL {ev_zs['sql_test_nll']['completion_ppl']}) | "
        f"ES chrF={ev_zs['es_test_gen_200']['chrf']} (PPL {ev_zs['es_test_nll']['completion_ppl']}) | "
        f"Wiki PPL={ev_zs['wiki_probe']['ppl']} KLD={ev_zs['wiki_probe']['mean_kld']:.5f} | GSM8K={ev_zs['gsm8k_100']['acc_pct']}%"
    )

    # ------------------------------------------------------------------
    # 2, 3, 4. Cartridge AB Flat-Router Calibration (0% En, 10% En CE, 10% En + Quiet Reg, <=60s each)
    # ------------------------------------------------------------------
    cal_configs = [
        ("cart_ab_cal_0en", 0.0, 0.0),
        ("cart_ab_cal_10en", 0.10, 0.0),
        ("cart_ab_cal_10en_quiet", 0.10, 4.0),
    ]
    for arm_name, en_frac, en_quiet_coef in cal_configs:
        log(f"\n=== Cartridge-AB <=60s Flat-Router Calibration ({arm_name}, en_frac={en_frac}, quiet={en_quiet_coef}) ===")
        restore_base_modules(model, base_refs)
        gc.collect()
        torch.cuda.empty_cache()
        load_cartridges_into_model(model, [cart_a, cart_b], trainable_experts=False, trainable_router=True)
        snap_cal = snapshot_frozen_parameters(model)  # includes ALL 68 experts + 64 base router rows!

        cal_info = calibrate_composed_cartridge_routers(
            model,
            sql_sp["cal_ids"],
            sql_sp["cal_labels"],
            es_sp["cal_ids"],
            es_sp["cal_labels"],
            en_sp["en_replay_ids"],
            en_sp["en_replay_labels"],
            en_frac=en_frac,
            en_quiet_coef=en_quiet_coef,
            max_seconds=55.0,
            max_steps=40,
            lr=2e-3,
            weight_decay=0.05,
            seed=303,
        )
        drift_cal = verify_zero_base_drift(model, snap_cal)
        routers_out = extract_cart_routers(model)
        torch.save(
            {"arm": arm_name, "cal_info": cal_info, "drift": drift_cal, "routers": routers_out},
            ckpt_dir / f"{arm_name}_routers.pt",
        )
        ev_cal = eval_composed_suite(
            model, tok, sql_test=sql_test, es_test=es_test, gsm100=gsm100,
            wiki_probe=wiki_probe, base_wiki_cache=base_wiki_cache,
            sql_probe=sql_probe, es_probe=es_probe, is_68e_cartridge=True,
        )
        rec_cal = {"arm": arm_name, "cal_info": cal_info, "drift": drift_cal, "eval": ev_cal}
        (eval_dir / f"pt_{arm_name}.json").write_text(json.dumps(rec_cal, indent=2), encoding="utf-8")
        summary[arm_name] = rec_cal
        log(
            f"[{arm_name}] ({cal_info['elapsed_sec']}s, {cal_info['steps_done']} steps, 0.0 expert drift) "
            f"SQL NormEM={ev_cal['sql_test_gen_200']['norm_exact_pct']}% (PPL {ev_cal['sql_test_nll']['completion_ppl']}) | "
            f"ES chrF={ev_cal['es_test_gen_200']['chrf']} (PPL {ev_cal['es_test_nll']['completion_ppl']}) | "
            f"Wiki PPL={ev_cal['wiki_probe']['ppl']} KLD={ev_cal['wiki_probe']['mean_kld']:.5f} | GSM8K={ev_cal['gsm8k_100']['acc_pct']}%"
        )

    # ------------------------------------------------------------------
    # 4 & 5. LoRA-AB Additive Composition Controls (1.0 + 1.0 and 0.5 + 0.5)
    # ------------------------------------------------------------------
    restore_base_modules(model, base_refs)
    verify_zero_base_drift(model, base_snap)

    # Keep CPU backup of untouched base attention weights so we can cleanly test both 1.0 and 0.5 merges
    orig_attn_weights = {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if any(f".self_attn.{k}.weight" in name for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
    }

    for arm_name, scales in [("lora_ab_merged_1.0", [1.0, 1.0]), ("lora_ab_merged_0.5", [0.5, 0.5])]:
        log(f"\n=== LoRA-AB Additive Composition ({arm_name}, scales={scales}) ===")
        with torch.no_grad():
            pmap = dict(model.named_parameters())
            for k, w in orig_attn_weights.items():
                pmap[k].data.copy_(w.to(device))
        apply_merged_loras_inplace(model, [lora_a, lora_b], scales=scales)
        ev_l = eval_composed_suite(
            model, tok, sql_test=sql_test, es_test=es_test, gsm100=gsm100,
            wiki_probe=wiki_probe, base_wiki_cache=base_wiki_cache,
            sql_probe=sql_probe, es_probe=es_probe, is_68e_cartridge=False,
        )
        rec_l = {"arm": arm_name, "scales": scales, "eval": ev_l}
        (eval_dir / f"pt_{arm_name}.json").write_text(json.dumps(rec_l, indent=2), encoding="utf-8")
        summary[arm_name] = rec_l
        log(
            f"[{arm_name}] SQL NormEM={ev_l['sql_test_gen_200']['norm_exact_pct']}% (PPL {ev_l['sql_test_nll']['completion_ppl']}) | "
            f"ES chrF={ev_l['es_test_gen_200']['chrf']} (PPL {ev_l['es_test_nll']['completion_ppl']}) | "
            f"Wiki PPL={ev_l['wiki_probe']['ppl']} KLD={ev_l['wiki_probe']['mean_kld']:.5f} | GSM8K={ev_l['gsm8k_100']['acc_pct']}%"
        )

    (eval_dir / "step4_composition_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("=== STEP 4 2-SKILL COMPOSITION COMPLETE ===")


if __name__ == "__main__":
    main()
