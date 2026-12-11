# Theseus: Dissecting Attention Heads & MoE Experts on a Home Rig

*Hardware: 1× RTX 4090 + 1× RTX 3090 (local home rig). Models: 45M TinyGPT (`8L/8H`), ~185M TinyMoE (`8L/16E top-2`), GPT-2 small (`124M`), Qwen2.5-1.5B-Instruct, and OLMoE-1B-7B-0924-Instruct.*

---

## TL;DR

I started with a simple question: **when you map which attention heads and MoE experts are `essential`, `backup groups`, or `unused`, can you use that map to build modular, plug-and-play models on consumer GPUs?**

Every phase went through blind multi-model critiques, bug audits (including a pre-softmax masking bug in OLMoE and an over-hot full-SFT learning rate), and pre-registered kill tests. Here is the honest split between what died and what survived:

**3 ideas that died cleanly:**
1. **Whole-head "surgical abliteration" (`Qwen2.5-1.5B`):** Refusal lives mostly in MLPs (`9×` stronger than attention). Standard 1D Rank-1 orthogonalization crushed 32-head pruning (`38×` lower KLD, `70%` vs `4%` GSM8K).
2. **Standalone MoE expert pruning vs. quantization (`OLMoE-1B-7B`):** Full INT4 (`4.19 GB`) beat BF16 50%-pruned (`7.40 GB`) on GSM8K (`32.0%` vs `24.5%`). Only `INT4 + 25%` cold-expert muting (`3.29 GB`, `0%` drop) survived as a narrow VRAM-cliff trick.
3. **Post-training Expert Packing vs. LoRA on a skill the model *already knows* (`OLMoE-1B-7B`):** Repacking cloned hot experts slightly trailed LoRA on Code (`37.77%` vs `38.48%`) and lost on Math (`34.00%` vs `38.33%` intact / `40.67%` muted-only).

**5 findings that held up (see the [Claim Ledger](#claim-ledger) below for exact status & caveats):**
1. **Circuits lock in inside the first `<2.5%` of training — *before* the skill exists, and *not* due to LR warmup (`45M TinyGPT`):** Induction accuracy is `0.0%` through step `1,000`, yet head slots lock by step `250`. Extending LR warmup `4×` (`500 → 2,000`) does *not* reopen Layer 0's critical window.
2. **Splitting MoE experts *early* (`500` & `1,500`) yields `13×–19×` more expert specialization than splitting *late* (`5,000` & `6,500`) — and builds 25% free eviction headroom (`TinyMoE`, 2 seeds):** Early-split daughters diverge cleanly (`cos_dist = 0.86 / 0.63` vs `0.066 / 0.033` late clones) and survive 25% cold-expert eviction at **`1.019×` PPL vs `1.245×` for cold-start**.
3. **Strict core-freezing is necessary for plug-and-play MoE skill cartridges (`Track 8`, 185M `seed=501`):**
   - Freezing the entire English core bit-for-bit (`0.0` Frobenius drift on `wte`, `attn`, `ln`, `12` core experts/router) and training `4` blank-slate `W_down = 0` experts (`37.77M`) outperformed `r=88` FFN LoRA (`37.55M`, same LR schedule) on **Spanish (`18.49` vs `21.16`, `-12.6%`)** and edged it on **Python (`8.43` vs `8.74`, `-3.5%`, single-seed)** while training `18%–22%` faster.
   - Snapping independently trained Spanish + Python cartridges into one `20E` appended MoE (`12 En + 4 Es + 4 Py`, constant `top-2` MoE FFN FLOPs) achieved **zero-shot `EN 62.29 / ES 18.85 / PY 9.09`** (and **`EN 61.48 / ES 19.26 / PY 8.73`** with 3 global scalar biases), whereas naive additive LoRA weight averaging collapsed (`82–177` Spanish, `23–32` Python) and a random-cartridge control blew up (`WT-2 314.7`, `ES 665.9`, `PY 146.2`).
   - Unfreezing the core even gently (`0.2×` LR) leaked `77%–91%` of the skill into the core and broke cross-twin transplanting even after layerwise orthogonal Procrustes.
4. **Router-Gated Parallel Attention Cartridges (`[4 MoE Experts + 2 Router-Gated Attention Heads]`) prove a `2×2` causal division of labor — and show head gating prevents multi-skill head collision (`Track 9`, 185M `seed=501`):**
   - Track 8 exposed an algorithmic-copying wall of FFN-only cartridges: they lagged `r=32` attention LoRA on synthetic Induction (`31.90%` vs `44.14%`).
   - Adding `+2` zero-shock (`W_O = 0`) parallel attention heads (`+2.10M` params; note: dense `O(M)` attention FLOPs & KV-cache, not top-k sparse) lifted Python Induction to `34.44%` (coupled) / `37.89%` (unrouted) and proved a **`2×2` causal split**: muting ONLY the `4` experts wiped Python PPL (`8.26 → 120.27`) while leaving Induction intact (`34.4% → 33.5%`), whereas muting ONLY the `2` heads wiped `77%` of the Induction gain (`34.4% → 27.2%`).
   - **Composition finding:** Always-on (`unrouted`) heads collided badly when stacking Spanish + Python (`Python 8.33 → 12.41`, **`+49%` degradation**), whereas **router-gated heads** (`g_cart = sum p_moe(cart)`) avoided the collision (`20E + 12H` zero-shot: **EN `61.49`, WT-2 `251.4`, ES `18.78`, PY `9.04`** — beating Track 8's *zero-shot* `20E` FFN hybrid `62.29 / 255.1 / 18.85 / 9.09` across all four domains).
5. **Sibling skills (`Spanish` + `French`) collide zero-shot — and a `25–42s`, `8K–16K`-param 2-Level Hierarchical Switchboard separates them without touching any expert or local router (`Track 10`, 185M `seed=501`):**
   - Dropping French (`19.14`) next to Spanish (`18.49`) in a flat `24E` router caused `31.0% / 26.2%` mutual Romance cross-talk (`ES 39.09`, `FR 32.48`) that 4 global scalar biases could not separate (`ES 28.0 / FR 40.65`), and zero-grad cosine-centroid routers failed catastrophically (`562–1005` PPL).
   - Giving each `4`-expert cartridge a **private local 4-way router** + a tiny top-level **Switchboard** (`8,208`–`16,384` params = `0.004%–0.009%` of weights, ALL experts & local routers bit-exact frozen `0.0` drift) cut zero-shot English leakage nearly in half (`15.2% → 8.4%`), and a **`25s` `8.2K`-param Switchboard polish** snapped native `En + Es + Fr` from **`37.91 / 31.33` → `22.39 / 22.67`** (and cut `4`-skill `24E` Romance cross-talk `3.2×–4.3×` in `42s`). *(Note: param-matched flat-router gradient calibration is an open control — see Honest Caveats.)*

---

## Claim Ledger

| Finding | Primary Evidence / Effect Size | Replicates (`n`) | Honest Status |
|---|---|---:|---|
| Whole-head abliteration loses to Rank-1 (`Qwen2.5-1.5B`) | `0.685` vs `0.0181` KLD (`38×`), `4%` vs `70%` GSM8K | 4 CV folds | **Falsified cleanly** |
| Standalone MoE pruning loses to INT4/INT8 (`OLMoE-1B-7B`) | INT4 `32.0%` vs BF16-50% `24.5%` GSM8K (`p = 0.040`) | 200 GSM8K / 164 HE | **Falsified cleanly** |
| Post-training Expert Packing vs LoRA on known skills (`OLMoE`) | Code `37.77%` vs `38.48%`; Math `34.0%` vs `37.7%` | 421 Code / 300 Math | **Falsified cleanly** |
| `<2.5%` circuit lock-in independent of LR warmup (`45M`) | `w=2000` keeps `L0H1` (`r=+0.863`); `0–250` flips (`r=-0.234`) | `n = 3` (1C-bis) + 2×2 | **Replicated / Solid** |
| Early MoE splitting gives `13×–19×` divergence & 25% eviction headroom | `cos_dist 0.86/0.63` vs `0.066/0.033`; `1.019×` vs `1.245×` mute | `n = 2` seeds | **Replicated / Solid** |
| Core freezing is required for MoE cartridge transplanting (`185M`) | `30.65×/14.24×` mute vs `2.25×/1.40×`; `co_adapt` swap fails (`410–438`) | `n = 1` (`seed=501`) | **Strong causal mechanism** |
| Unrouted parallel heads collide on stacking (`+49%` Python PPL) | `12.41` unrouted vs `9.04` router-gated (`20E+12H`) | `n = 1` (`seed=501`) | **Large effect (185M)** |
| Track 9 `2×2` expert-PPL vs head-Induction causal split | MuteExp: `8.26→120.3`, Ind `34.4→33.5%`; MuteHds: Ind `→27.2%` | `n = 1` (`seed=501`) | **Strong causal mechanism** |
| Sibling Romance collision (`Es↔Fr`) & `25–42s` Switchboard fix | `39.1/32.5 → 24.1/27.8` (`24E`); `37.9/31.3 → 22.4/22.7` (`20E`) | `n = 1` (`seed=501`) | **Large effect (needs flat-grad ctrl)** |
| `frozen_core_packing` vs param-matched `r=88` LoRA (`185M`) | Spanish `-12.6%` (`18.49` vs `21.16`); Python `-3.5%` (`8.43` vs `8.74`) | `n = 1` (`seed=501`) | **Single-seed (no `r=88` LR sweep)** |

---

## Visual Overview

![Track 8 Pareto Frontier & Multi-Skill Routing Heatmaps](reports/figures/track8_fig1_pareto_and_routing_heatmaps.png)

![Track 8 Zero-Training Hybrid MoE vs. Additive LoRA Merge & 4-Skill Scaling](reports/figures/track8_fig2_multiskill_composition_and_scaling.png)

![Track 9 Unified Cartridges & 2x2 Causal Dissection](reports/figures/track9_fig1_unified_cartridges_and_dissection.png)

![Track 10 Flat vs. 2-Level Hierarchical Cartridge Routing](reports/figures/track10_hierarchical_routing_comparison.png)

---

## Part 1: Three Clean Negative Results (What Didn't Work)

1. **Whole-Head Surgical Abliteration vs. Rank-1 (`Qwen2.5-1.5B-Instruct`):** Refusal is `~9×` stronger in `L10–L23` MLPs than attention (`rank1_mlp_only` `6.7%` vs `rank1_attn_only` `98.1%`). Standard Rank-1 swept `8/8` of the held-out Pareto front (`0.0%` refusal, `0.0181` KLD, `70.0%` GSM8K) vs best 32-head ablation (`4.8%` refusal, `0.685` KLD, `4.0%` GSM8K). Full report: [reports/track2-surgical-abliteration.md](reports/track2-surgical-abliteration.md).
2. **Standalone MoE Expert Pruning vs. Quantization (`OLMoE-1B-7B`):** After fixing a pre-softmax masking bug (`43%–80%` nats drop), Full INT4 (`4.19 GB`, `32.0%` GSM8K) and Full INT8 (`7.3 GB`, `36.0%`) still beat BF16 50%-pruned (`7.40 GB`, `24.5%`). Only `INT4 + 25%` cold muting (`3.29 GB`, `0.0%` drop) survived as a narrow VRAM-cliff trick. Full report: [reports/track3-olmoe-vs-quant.md](reports/track3-olmoe-vs-quant.md).
3. **Post-Training Expert Packing on Already-Known Skills (`OLMoE-1B-7B`):** On Code (`421` items), `lora_matched` (`38.48%`) slightly edged `packed16_sft` (`37.77%`, `p = 0.784`); on Math (`300` GSM8K), `muted16_zero_train` (`40.67%`) beat intact (`38.33%`), LoRA (`37.67%`), and `packed16_sft` (`34.00%`). *(Hypothesis-generating contrast vs. Track 8: OLMoE already knew Python/Math, though scale, token budget, and training protocol also differ.)* Full report: [reports/track3b-expert-packed-moes.md](reports/track3b-expert-packed-moes.md).

---

## Part 2: Developmental Lock-In & Early MoE Splitting (`Tracks 1 & 7`)

- **Early Slot Lock-In (`45M TinyGPT`):** Induction head slots commit by **step `250` (`2.5%`)** (`J = 0.67–0.88`) while Induction accuracy is still `0.0%` through step `1,000` and linear barriers are still positive (`+0.78 / +3.03` nats). A clean `2×2` warmup separation (`seed=301`) proved Layer 0's `<2.5%` Prose window is **not** an LR warmup artifact (`warmup=2,000` keeps `L0H1` at `r = +0.863`; only step-0 Code shock `0–250` flips `L0H1 → L0H3`, `r = -0.234`), while multi-layer Induction breaks Procrustes alignment under *any* `0–250` perturbation. Reports: [track1-lockin-and-critical-period.md](reports/track1-lockin-and-critical-period.md), [track1-procrustes-and-barriers.md](reports/track1-procrustes-and-barriers.md), [track1-warmup-vs-early-data.md](reports/track1-warmup-vs-early-data.md).
- **Early Expert Splitting (`TinyMoE 185M`, 2 seeds):** Splitting `4→8→16` inside the early plastic window (`500` & `1,500`) produces **`13×–19×` greater daughter weight divergence** (`0.86 / 0.63`) than late splitting (`5,000` & `6,500`, `0.066 / 0.033`), matches cold-start `16E` within `<0.5%` Val PPL (`34.06` vs `33.92`), beats cold-start on Code (`5.84` vs `5.87`) and WT-2 (`200.8` vs `206.7`), and builds **25% free cold-expert eviction headroom** (`1.019×` vs `1.245×` cold-start). Report: [reports/track7-early-expert-splitting.md](reports/track7-early-expert-splitting.md).

---

## Part 3: Plug-and-Play Skill Cartridges (`Tracks 8, 9 & 10`)

### A. Single-Skill Performance (`seed=501`, `100% English` Base `step_5000`, `50/50` English + Target)

| Method (Track) | Trainable Params | Core Drift | **Spanish PPL (`BPB`)** | **Python PPL (`BPB`)** | **Python Induction** | Wall Time |
|---|---:|---|---:|---:|---:|---:|
| *Base `step_5000` (100% English)* | — | — | *`533.67` (`3.051`)* | *`115.52` (`2.972`)* | *`25.98%`* | — |
| `static_16` (Full continual) | `185.20M` | Unfrozen | `11.23` (`1.175`) | `5.54` (`1.071`) | `37.24%` | `908–953s` |
| `co_adaptive_neurogenesis` (`0.2×` core) | `185.20M` | Unfrozen | `12.82` (`1.239`) | `6.16` (`1.137`) | `35.74%` | `945–986s` |
| `lora_matched` (`r=32` attn + `r=8` 16E) | `4.52M` | `wte=0`, `core≠0` | `28.20` (`1.622`) | `9.73` (`1.423`) | **`44.14%`** | `1146s` |
| `lora_param_matched` (`r=88` 16E FFN) | `37.55M` | `wte=0`, `core≠0` | `21.16` (`1.483`) | `8.74` (`1.356`) | `34.64%` | `1033–1036s` |
| **`frozen_core_packing` (`4` MoE experts, T8)** | `37.77M` | **`0.0` exact** | **`18.49` (`1.417`)** | **`8.43` (`1.334`)** | `31.90%` | **`803–847s`** |
| **`unified_coupled` (`4E + 2` gated heads, T9)** | `39.86M` | **`0.0` exact** | **`18.28` (`1.412`)** | **`8.26` (`1.321`)** | `34.44%` | `941–943s` |
| **`unified_unrouted` (`4E + 2` always-on heads, T9)** | `39.86M` | **`0.0` exact** | **`18.07` (`1.406`)** | `8.33` (`1.326`) | **`37.89%`** | `880–882s` |

*(Note: Track 8's single-seed `late_mitosis_fixed` `11.04 / 5.51` vs `static_16` `11.23 / 5.54` is within single-seed noise with `cos_dist = 0.12–0.13` and is treated as no detectable difference.)*

### B. Multi-Skill Composition: Hybrid MoE Cartridges vs. Controls

| Multi-Skill Model | Active Compute | Extra Calibration | English PPL | WT-2 PPL | **Spanish PPL** | **Python PPL** | **French PPL** |
|---|---|---|---:|---:|---:|---:|---:|
| *Base `step_5000` (`16E`, 100% English)* | `top-2` MoE, `8H` | — | *`64.99`* | *`265.9`* | *`533.67`* | *`115.52`* | *`454.93`* |
| Random-Cartridge Hybrid Control (`16E`) | `top-2` MoE, `8H` | `0` | `78.48` | **`314.7`** | `665.93` | `146.19` | — |
| Merged `lora_matched` (`0.5/0.5` / `1.0/1.0`) | `top-2` MoE, `8H` | `0` | `59.7` / `77.0` | `235` / `321` | `177.1` / `81.7` | `26.6` / `31.8` | — |
| Merged `lora_param_matched` (`0.5/0.5` / `1.0/1.0`) | `top-2` MoE, `8H` | `0` | `57.0` / `88.3` | `225` / `339` | `120.5` / `82.7` | `22.7` / `28.5` | — |
| T8 `20E` FFN Hybrid (**zero-shot**) | `top-2` MoE, `8H` | `0` | `62.29` | `255.1` | `18.85` | `9.09` | — |
| **T8 `20E` FFN Hybrid (+ 3-scalar bias)** | `top-2` MoE, `8H` | `3` scalars (`0` grad) | **`61.48`** | **`248.4`** | `19.26` | **`8.73`** | — |
| **T9 `20E+12H` `unified_coupled` (zero-shot)** | `top-2` MoE, **`12H`** *(+50% attn)* | `0` | **`61.49`** | `251.4` | **`18.78`** | `9.04` | — |
| T9 `20E+12H` `unified_unrouted` *(control)* | `top-2` MoE, **`12H`** | `0` | `63.73` | `254.8` | `20.00` | **`12.41`** *(collision)* | — |
| T8 Flat `24E` 4-Skill (`En+Es+Py+Fr`, zero-shot) | `top-2` MoE, `8H` | `0` | `63.84` | `263.7` | `39.09` *(Es↔Fr)* | `9.54` | `32.48` *(Es↔Fr)* |
| **T10 `24E` 2-Level Switchboard** (`sw_fit_joint`) | `top-2` MoE, `8H` | `16.4K` (`250` st, `42s`) | `65.15` | `264.3` | **`24.08`** | **`8.96`** | **`27.83`** |
| **T10 Native `20E` Hierarchical** (`En+Es+Fr`) | `top-2` MoE, `8H` | `8.2K` (`150` st, `25s`) | `63.58` | `258.6` | **`22.39`** | — | **`22.67`** |

- **Full reports:**
  - [reports/track8-unseen-skill-packing-and-twin-experts.md](reports/track8-unseen-skill-packing-and-twin-experts.md)
  - [reports/track9-unified-attention-expert-cartridges.md](reports/track9-unified-attention-expert-cartridges.md)
  - [reports/track10-hierarchical-cartridge-routing.md](reports/track10-hierarchical-cartridge-routing.md)

---

## Prior Work & Honest Positioning

This project was built independently from first principles on a home rig, and several of its modular MoE mechanisms converge with active 2023–2025 literature that should be credited directly:
- **Frozen-core modular MoE experts (Track 8):** Closely related to **FlexOlmo** (Shi et al., AI2, Jul 2025 — independently trained domain experts composed on a frozen anchor MoE up to 37B with domain-informed routing), **Branch-Train-MiX / BTX** (Sukhbaatar et al., COLM 2024), **DEMix** (Gururangan et al., NAACL 2022), and **Lifelong-MoE** (Chen et al., ICML 2023).
- **Routed attention heads (Track 9):** Related to **SwitchHead** (Csordás et al., NeurIPS 2024 — which solves the KV-cache scaling problem by routing V/O projections while sharing Q/K), **MoA** (Zhang et al., 2022), and **MoH** (Jin et al., 2024).
- **Multi-skill LoRA & hierarchical routing (Tracks 8 & 10):** Modern multi-skill LoRA composition uses token-routed adapter libraries such as **MoLE** (Wu et al., ICLR 2024), **PHATGOOSE** (Muqeeth et al., 2024), and **Arrow** (Ostapenko et al., 2024) rather than naive additive LoRA averaging.

What is most useful and distinctive in this repository is the **controlled mechanistic dissection** (showing *why* `0.2×` co-adaptation breaks transplants, the `2×2` expert-vs-head causal split exposing the algorithmic-copying wall of FFN-only cartridges, the `+49%` unrouted head-stacking collision, and the `Spanish ↔ French` sibling-domain collision + cosine-centroid failure) alongside the three clean negative results in Tracks 2, 3, and 3B.

---

## Honest Caveats & Open Controls

1. **Toy scale & undertraining regime (`185M`, `82M` Phase-1 tokens):** Tracks 8–10 run on a single seed (`seed=501`) of an undertrained `185M` MoE (`WT-2 = 265.9`, `seq_len = 256`) with `50%` English replay during Phase 2. Because the base is undertrained, appended cartridges absorb generic English capacity (`EN 64.99 → 61.48`); on a converged trillion-token MoE, `16%–24%` English leakage into domain experts could cause regression rather than a free English bonus.
2. **Track 9 attention compute & KV-cache cost:** Track 9's router-gated parallel attention executes every cartridge's `Q/K/V/O` on 100% of tokens and multiplies outputs by `g_cart`, so attention FLOPs and KV-cache scale linearly as `8 + 2M` (`+50%` attention FLOPs in `20E + 12H`, unlike constant `top-2` MoE FFN compute). A SwitchHead-style V/O-only cartridge sharing frozen Q/K would eliminate the extra KV-cache cost.
3. **Open baseline controls:**
   - **Track 10 flat-router gradient control:** Part 10A-c trained a `16.4K`-param Switchboard (`250` steps on disjoint training splits) against a 0-grad 4-scalar bias, without yet running a param-matched flat `24E` router-only gradient fit for the same 250 steps.
   - **Track 8 LoRA tuning & routed LoRA:** `lora_param_matched` (`r=88`) reused the same LR schedule without an `rsLoRA` (`alpha/√r`) LR sweep, and multi-skill comparison tested naive additive LoRA averaging rather than token-routed LoRA (`MoLE`/`PHATGOOSE`).
   - **No generative downstream evals at `185M`:** Tracks 8–10 measure PPL/BPB and synthetic `[BOS+A+A]` Induction (`1,536` predicted tokens), not real translation BLEU/chrF or coding Pass@1.

---

## Repository Structure

- `head_census/` — Masking hooks (`GPT-2`, `TinyGPT`, `OLMoE`), evolutionary search, verifier, Procrustes analytics, and task evaluators.
- `scripts/` — End-to-end experiment runners for Phases 1–3 and Tracks 1–10.
- `tests/` — Full unit test suite (`131` passing tests) verifying masking math, Procrustes invariance, zero-shock rebirth, frozen-core `0.0` drift, router-gated attention heads, and 2-level probability conservation.
- `reports/` — Full markdown reports and publication figures (`reports/figures/`).

### Running Unit Tests

```bash
uv sync --dev
uv run pytest
```
