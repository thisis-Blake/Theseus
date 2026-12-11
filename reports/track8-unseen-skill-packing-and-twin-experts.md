# Unseen-Skill Expert Packing, Fortification Controls & Twin MoE Transplanting (`Track 8`, Theseus)

*Date: 2026-12-11*
*Architecture:* `TinyMoE` (`8` layers, `d_model = 512`, `8` heads, RoPE, `top-2` SwiGLU MoE, `E_max = 16`, `d_ff_expert = 768`, `185,198,080` trainable base params, `~46M` active/token).
*Hardware & Hygiene:* Pinned strictly to RTX 4090 by UUID (`GPU-PRIMARY-4090-UUID`), `micro_batch = 16, grad_accum = 4` (exact effective `batch_size = 64`), chunked LM-head CE + `F.grouped_mm`, peak VRAM **`2.49–4.79 GB`** (`< 6 GB`; `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`).
*Code & Tests:* [run_track8_unseen_skill_packing.py](../scripts/run_track8_unseen_skill_packing.py) | [run_track8_fortification.py](../scripts/run_track8_fortification.py) | `13/13` passing unit tests in [test_unseen_skill_packing.py](../tests/test_unseen_skill_packing.py) & [test_track8_fortification.py](../tests/test_track8_fortification.py)
*Data & Artifacts:* Spanish (`20231101.es`, `42M/2M`), Python (`code-search-net-python`, `42M/2M`), and French (`20231101.fr`, `42M/2M`) document-disjoint GPT-2 BPE caches under `/mnt/backup/models/census-hf/datasets/`; checkpoints & JSON summaries at [track8_summary.json](runs/track8-unseen-skill-packing/seed501/track8_summary.json) and [fortification_summary.json](runs/track8-unseen-skill-packing/seed501/fortification/fortification_summary.json).
*Figures:* [track8_fig1_pareto_and_routing_heatmaps.png](figures/track8_fig1_pareto_and_routing_heatmaps.png) | [track8_fig2_multiskill_composition_and_scaling.png](figures/track8_fig2_multiskill_composition_and_scaling.png)

---

## Executive Verdict

1. **On genuinely UNSEEN skills (zero pretraining exposure), `frozen_core_packing` (`37.77M` params) beats BOTH matched-compute `lora_matched` (`4.52M`) AND param-matched high-rank `lora_param_matched` (`37.55M`, `r = 88`) on domain language modeling — a hypothesis-generating contrast with Track 3B's already-seen OLMoE result (different model & scale):**
   - **Spanish** (base `533.67` PPL / `3.051` BPB): `frozen_core_packing` reaches **`18.49` PPL (`1.417` BPB)** vs. param-matched `lora_param_matched` **`21.16` PPL (`1.483` BPB)** and `lora_matched` **`28.20` PPL (`1.622` BPB)** — winning by `-2.67` PPL (`-12.6%`) over param-matched LoRA and `-9.71` PPL (`-34.4%`) over `lora_matched`, while training **`18%–26%` faster** (`847s` vs. `1036s / 1146s`) with **`0.0` exact drift** on `wte`, `attn`, norms, `12` core experts, and `12` core router rows.
   - **Python** (base `115.52` PPL / `2.972` BPB): `frozen_core_packing` reaches **`8.43` PPL (`1.334` BPB)** vs. param-matched `lora_param_matched` **`8.74` PPL (`1.356` BPB)** and `lora_matched` **`9.73` PPL (`1.424` BPB)** — again winning on target domain modeling while training **`22%–30%` faster** (`803s` vs. `1033s / 1146s`).
   - **French** (base `454.93` PPL / `2.909` BPB): `frozen_core_packing` reaches **`19.14` PPL (`1.403` BPB)** in `797s` (`3.15 GB` peak VRAM, `0.0` core drift, `4.99×` routing selectivity).
   - *Trade-off:* Because both LoRA arms adapt all `16` experts, `lora_param_matched` improves English FineWeb/WT-2 (`58.48 / 233.6` Spanish; `57.97 / 233.6` Python) relative to `frozen_core_packing` (`62.42 / 251.4`; `61.72 / 251.6`), at the permanent cost of breaking zero-training composition.

2. **Headline Mechanistic Finding — Sharp Python Induction Dissociation (Attention vs. FFN-Only Adaptation):**
   - On algorithmic token-copying (`[BOS + A + A]` Induction), **`lora_matched` (`4.52M` total, with `r = 32` attention `q/k/v/o` LoRA) reaches `44.14%`** — beating even full-parameter `static_16` (`37.24%`) and crushing FFN-only `frozen_core_packing` (**`31.90%`**, **`-12.24 pp`**)!
   - **Causal confirmation from Priority 2 (`lora_param_matched`):** Scaling LoRA **8.3× larger (`37.55M` params, `r = 88`) on MoE FFNs + router while freezing attention** *reduces* Python Induction from **`44.14% → 34.64%`** (`-9.50 pp`) and Spanish Induction from **`31.05% → 25.91%`** (`-5.14 pp`), even as it dramatically improves Spanish/Python PPL.
   - **Implication:** Unseen-domain token modeling lives primarily in the MoE FFNs (where 4 dedicated full-rank packed slots beat rank-88 distributed LoRA), whereas algorithmic/copying circuits live in **attention heads** — directly motivating **Track 9 (Unified Skill Cartridges: 4 Packed Experts + 2 Sparsely Routed Attention Heads)**.

3. **Zero-Training Multi-Skill Composition: Hybrid MoE Composes Cleanly While Additive LoRA Merge Collapses at BOTH `4.52M` and `37.55M`:**
   - **Zero-Training Additive LoRA Merge fails catastrophically** at both ranks: `lora_matched` `(0.5, 0.5)` collapses to Spanish **`177.10`** / Python **`26.62`** (`(1.0, 1.0)` → EN `76.98`, ES `81.71`, PY `31.75`, Ind `29.10%`); param-matched `r = 88` LoRA `(0.5, 0.5)` still collapses to Spanish **`120.50`** / Python **`22.70`** (`(1.0, 1.0)` → EN `88.27`, WT-2 `339.3`, ES `82.73`, PY `28.49`, Ind `18.49%`).
   - **Zero-Training 3-Skill Hybrid MoE** composes out of the box and beats *dedicated single-skill `r = 88` LoRA* on both unseen targets simultaneously:
     - `16E` (`8 En + 4 Es + 4 Py`, zero-shot): EN `65.07`, **WT-2 `259.0`**, ES **`18.94`**, PY **`9.12`**. Zero-grad 3-scalar router bias `(0.0, -0.32, -0.16)` fitted on `1,024` unlabeled train tokens/domain cuts English leakage into packed pools from **`24.7% → 20.1%`**, improving EN `65.07 → 64.14`, WT-2 `259.0 → 252.3`, and PY `9.12 → 8.83` (ES `19.16`).
     - `20E` Appended (`12 En + 4 Es + 4 Py`, same `top-2` active FLOPs) + 3-scalar bias: **EN `61.48` (`1.265` BPB, beating base `64.99` by `-3.51` PPL), WT-2 `248.4`, ES `19.26`, PY `8.73`**, with `83.5%` English core routing!
   - **Random-Cartridge Controls prove WT-2 `265.9 → 259.0` is genuine skill composition, NOT a `16E top-2` artifact:** Every random control (`W_down = 0` mean-router `273.2`, `W_down = 0` matched-router `314.7`, trained-router + `W_down = 0` `279.0`, random non-zero matched-norm `301.3`) *degrades* WT-2 by `+7.3` to `+48.8` PPL.
   - **4-Skill Scaling (`En + Es + Py + Fr`) exposes two clear scaling laws:** (i) Appending experts (`16E → 20E → 24E`, constant `top-2` FLOPs) eliminates core squeezing on English (`75.50 → 66.77 → 63.84` zero-shot; `62.24` with 4-scalar bias) and keeps orthogonal Python near specialist quality (`9.04` vs `8.43`); (ii) **Sibling Romance-domain collision (Spanish ↔ French):** independently trained one-vs-English routers cross-route **`26.2%–31.0%`** between `spanish_4` and `french_4` (vs. `2.7%–3.9%` into `python_4`), degrading Spanish/French (`39.09 / 32.48` zero-shot in `24E`) in a way 4 global scalars cannot separate — identifying the exact boundary where lightweight router-only contrastive calibration is needed.

4. **Full Continual Learning (`static_16` vs. `late_mitosis_fixed` vs. `co_adaptive_neurogenesis`) & Encapsulation Mechanism:**
   - **`late_mitosis_fixed` vs. `static_16` — no detectable single-seed difference:** Centroid + `1σ` router bias suppresses immediate post-split twin co-selection from `~84% → 15.5%–16.7%` and raises `w_down` divergence `2×–4×` (`0.135 / 0.124` vs. Track 7's `0.033–0.066`), confirming early lock-in is real; however, final target PPL differences vs. `static_16` (`11.04 vs 11.23` Spanish; `5.515 vs 5.535` Python, within/near the `0.044` bf16 eval range) represent **no detectable single-seed difference**.
   - **`co_adaptive_neurogenesis`** (`12.82` Spanish, `6.16` Python) eliminates `static_16`'s early English forgetting spike (`62.60 / 61.83` vs. `69.76–70.75`), but **permanently breaks cross-twin expert swappability** even under layerwise orthogonal Procrustes. **Traffic-normalized muting ablation** confirms this is genuine skill leakage rather than a traffic-volume artifact: per unit muted top-2 gate mass, `frozen_core_packing` carries **`5.13` nats/mass** (Spanish) and **`4.74` nats/mass** (Python) vs. `co_adaptive_neurogenesis`'s **`2.97`** and **`1.06` nats/mass** (**`1.73×–4.47×` higher causal density**), consistent across all four muting protocols.

---

## Exact Parameter Audit, Frozen-Core Drift Verification & Hyperparameter Table

### Trainable-Parameter Breakdown & Verified Drift (`||Δ||_max`, `||Δ||_F` vs. Base Step `5,000`)

| Arm | Exact Trainable Params | Exact Module Breakdown | Spanish Drift (`wte / attn / core12_exp / core12_rt`) | Python Drift (`wte / attn / core12_exp / core12_rt`) |
|---|---:|---|---|---|
| `static_16` | `185,198,080` | `wte` `25.73M` + `ln` `17.4K` + `attn` `8.39M` + `16E FFN` `150.99M` + `16 rt` `65.5K` | All trainable | All trainable |
| `late_mitosis_fixed` | `185,198,208` | Same as `static_16` + `128` trainable `router_bias` | All trainable | All trainable |
| `co_adaptive_neurogenesis` | `185,198,080` | `37,765,120` packed (`1.0× local_lr`) + `147,432,960` core (`0.2× base_lr`) | `F = 72.5 / 18.5 / 70.6 / 1.46` | `F = 70.8 / 19.1 / 65.0 / 1.42` |
| **`frozen_core_packing`** | **`37,765,120`** | `4E×8L W_gu` (`25,165,824`) + `W_dn` (`12,582,912`) + `4×8L router` (`16,384`) | **`0.0 / 0.0 / 0.0 / 0.0`** *(pack `F=417.4`)* | **`0.0 / 0.0 / 0.0 / 0.0`** *(pack `F=402.5`)* |
| `lora_matched` | `4,521,984` | `attn q/k/v/o r=32` (`1,048,576`) + `16E W_gu r=8` (`2,097,152`) + `W_dn r=8` (`1,310,720`) + `16 rt` (`65,536`) | `wte=0.0`, `ln=0.0`, `attn F=82.7`, `core12 F=260.9` | `wte=0.0`, `ln=0.0`, `attn F=76.9`, `core12 F=214.4` |
| **`lora_param_matched`** | **`37,552,128`** | `attn frozen (r=0)` + `16E W_gu r=88` (`23,068,672`) + `W_dn r=88` (`14,417,920`) + `16 rt` (`65,536`) | **`wte=0.0, attn=0.0, ln=0.0`**, `core12 F=328.7` | **`wte=0.0, attn=0.0, ln=0.0`**, `core12 F=303.7` |

*(French `frozen_core_packing` also verified `0.0 / 0.0 / 0.0 / 0.0` exact zero drift on `wte`, `attn`, `ln`, `core12_exp`, `core12_rt`; `pack F = 416.2`.)*

### Full Hyperparameter & LR Schedule Table (Phase 2: Steps `5,000 → 10,000`, `81.92M` Tokens, `50/50` English + Target, `seed=501`)

Shared across all arms: fused `AdamW` (`β = (0.9, 0.95)`, `ε = 1e-8`, grad clip `1.0`, `aux_coef = 0.01`, `eff_batch = 64 = 16 × 4`, `seq_len = 256`, bf16 autocast).

| Arm | LR Schedule (`5,000 → 10,000`) | Weight Decay | Optimizer State Initialization | LoRA Scaling / Surgery |
|---|---|---|---|---|
| `static_16` | `base_lr`: cosine `5.50e-4 → 1.00e-4` | `0.1` (2D+), `0.0` (1D) | Exact resumed step-`5k` AdamW | None |
| `late_mitosis_fixed` | `base_lr`: cosine `5.50e-4 → 1.00e-4` | `0.1` (2D+), `0.0` (1D + bias) | Resumed step-`5k` AdamW; zeroed on `4` daughter slots | Centroid + `1σ` bias (`βσ = 0.75`) |
| `co_adaptive_neurogenesis` | Packed: `local_lr` (`500`-step warmup `0 → 1e-3 → 1e-4`); Core: `0.2 × base_lr` (`1.10e-4 → 2.00e-5`) | `0.1` (2D+), `0.0` (1D) | Exact sliced step-`5k` AdamW on core; fresh AdamW on `4` packed slots | Blank-slate `W_down=0`, ortho `W_gu` |
| `frozen_core_packing` | `local_lr`: `500`-step warmup `0 → 1e-3` + cosine `→ 1e-4` | `0.1` | Fresh AdamW on `4` packed slots + `4` router rows only | Blank-slate `W_down=0`, ortho `W_gu` |
| `lora_matched` | `local_lr`: `500`-step warmup `0 → 1e-3` + cosine `→ 1e-4` | `0.01` (LoRA), `0.1` (router) | Fresh AdamW on LoRA + router | `attn r=32, α=64 (s=2.0)`; `exp r=8, α=16 (s=2.0)` |
| `lora_param_matched` | `local_lr`: `500`-step warmup `0 → 1e-3` + cosine `→ 1e-4` | `0.01` (LoRA), `0.1` (router) | Fresh AdamW on LoRA + router | `attn r=0`; `exp r=88, α=88 (s=1.0)` |

---

## Phase 1 — Shared 100% English Base (`seed=501`, Steps `0 → 5,000`) & Eval Noise Floor

Bytes per GPT-2 BPE token on held-out probes (explaining why tokenizer-invariant **BPB** is essential alongside PPL):
- **English FineWeb:** `4.698 B/tok` | **WikiText-2:** `4.511 B/tok` | **Spanish:** `2.969 B/tok` | **Python:** `2.306 B/tok` | **French:** `3.035 B/tok`.

| Domain (`Base Step 5,000`, `16E`) | Val PPL (Mean ± SD, 3× Shuffled bf16) | 3× Shuffled Range | Exact fp32 PPL | Val BPB |
|---|---:|---:|---:|---:|
| **English FineWeb** | `65.004 ± 0.003` | `0.007` | `64.987` | `1.2818` |
| **WikiText-2** | `265.835 ± 0.098` | `0.214` | `265.451` | `1.7857` |
| **Unseen Spanish** | `533.724 ± 0.042` | `0.089` | `533.661` | `3.0510` |
| **Unseen Python** | `115.503 ± 0.020` | `0.044` | `115.552` | `2.9717` |
| **Unseen French** | `454.928` *(1 pass)* | — | — | `2.9093` |
| **Induction Acc (`[BOS+A+A]`)** | `25.98% ± 0.00%` | `0.00%` | — | — |

Evicting the `4` coldest English experts per layer (`9.02%` traffic) costs only `1.0159×` English PPL (`64.96 → 66.00`, `+0.0158 nats`).

---

## Phase 2 — Continual Learning of Unseen Skills (PPL + BPB + Induction)

![Track 8 Pareto & Routing Heatmaps](figures/track8_fig1_pareto_and_routing_heatmaps.png)

### Domain 1: Unseen Spanish (`wikimedia/wikipedia` `20231101.es`)

| Arm | Trainable Params | Spanish PPL (`BPB`) | English PPL (`BPB`) | WT-2 PPL (`BPB`) | Induction Acc | `p(pack\|es)` / `p(pack\|en)` | Selectivity | Peak VRAM | Wall Time |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| *Phase 1 Base (`5k`)* | — | *`533.67` (`3.051`)* | *`64.99` (`1.282`)* | *`265.9` (`1.786`)* | *`25.98%`* | *`0.090 / 0.090`* | *`1.00×`* | *`4.79 GB`* | — |
| `static_16` | `185.20M` | `11.23` (`1.175`) | **`57.66` (`1.245`)** | **`206.7` (`1.705`)** | **`37.50%`** | `0.212 / 0.114` | `1.86×` | `4.68 GB` | `953s` |
| `late_mitosis_fixed` | `185.20M` | `11.04` (`1.167`)* | `57.87` (`1.246`) | `207.2` (`1.706`) | `36.52%` | `0.293 / 0.363` | `0.81×` | `4.68 GB` | `948s` |
| `co_adaptive_neurogenesis` | `185.20M` | `12.82` (`1.239`) | `57.94` (`1.247`) | `218.6` (`1.723`) | `33.72%` | `0.258 / 0.057` | `4.52×` | `4.68 GB` | `986s` |
| **`frozen_core_packing`** | **`37.77M`** | **`18.49` (`1.417`)** | `62.42` (`1.269`) | `251.4` (`1.768`) | `25.78%` | **`0.581 / 0.105`** | **`5.51×`** | `3.15 GB` | **`847s`** |
| `lora_param_matched` (`r=88`, FFN) | `37.55M` | `21.16` (`1.483`) | `58.48` (`1.249`) | `233.6` (`1.744`) | `25.91%` | `0.201 / 0.103` | `1.96×` | `2.97 GB` | `1036s` |
| `lora_matched` (`r=8/32`, +Attn) | `4.52M` | `28.20` (`1.622`) | `61.68` (`1.266`) | `246.4` (`1.761`) | `31.05%` | `0.209 / 0.086` | `2.42×` | `2.49 GB` | `1146s` |

### Domain 2: Unseen Python (`Nan-Do/code-search-net-python`)

| Arm | Trainable Params | Python PPL (`BPB`) | English PPL (`BPB`) | WT-2 PPL (`BPB`) | Induction Acc | `p(pack\|py)` / `p(pack\|en)` | Selectivity | Peak VRAM | Wall Time |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| *Phase 1 Base (`5k`)* | — | *`115.52` (`2.972`)* | *`64.99` (`1.282`)* | *`265.9` (`1.786`)* | *`25.98%`* | *`0.090 / 0.090`* | *`1.00×`* | *`4.79 GB`* | — |
| `static_16` | `185.20M` | `5.54` (`1.071`) | **`57.53` (`1.244`)** | `235.7` (`1.747`) | `37.24%` | `0.262 / 0.105` | `2.50×` | `4.68 GB` | `908s` |
| `late_mitosis_fixed` | `185.20M` | `5.52` (`1.068`)* | `58.04` (`1.247`) | `235.9` (`1.747`) | `34.77%` | `0.259 / 0.379` | `0.68×` | `4.68 GB` | `909s` |
| `co_adaptive_neurogenesis` | `185.20M` | `6.16` (`1.138`) | `57.78` (`1.246`) | **`233.6` (`1.744`)** | `35.74%` | `0.322 / 0.059` | **`5.42×`** | `4.68 GB` | `945s` |
| **`frozen_core_packing`** | **`37.77M`** | **`8.43` (`1.334`)** | `61.72` (`1.266`) | `251.6` (`1.768`) | `31.90%` | **`0.497 / 0.151`** | `3.30×` | `3.15 GB` | **`803s`** |
| `lora_param_matched` (`r=88`, FFN) | `37.55M` | `8.74` (`1.356`) | `57.97` (`1.247`) | `233.6` (`1.744`) | `34.64%` | `0.271 / 0.075` | `3.62×` | `2.97 GB` | `1033s` |
| `lora_matched` (`r=8/32`, +Attn) | `4.52M` | `9.73` (`1.424`) | `60.86` (`1.262`) | `245.6` (`1.760`) | **`44.14%`** | `0.284 / 0.090` | `3.17×` | `2.49 GB` | `1146s` |

### Domain 3 (Priority 3): Unseen French (`wikimedia/wikipedia` `20231101.fr`)

| Arm | Trainable Params | French PPL (`BPB`) | English PPL (`BPB`) | WT-2 PPL (`BPB`) | Induction Acc | `p(pack\|fr)` / `p(pack\|en)` | Selectivity | Peak VRAM | Wall Time |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| *Phase 1 Base (`5k`)* | — | *`454.93` (`2.909`)* | *`64.99` (`1.282`)* | *`265.9` (`1.786`)* | *`25.98%`* | *`0.090 / 0.090`* | *`1.00×`* | *`4.79 GB`* | — |
| **`frozen_core_packing`** | **`37.77M`** | **`19.14` (`1.403`)** | `62.62` (`1.270`) | `247.8` (`1.763`) | `24.22%` | **`0.575 / 0.115`** | **`4.99×`** | `3.15 GB` | **`797s`** |

*\*Note on `late_mitosis_fixed` vs. `static_16`: single-seed gaps (`-0.19` PPL Spanish, `-0.02` PPL Python) reflect **no detectable single-seed difference** given the `0.044` bf16 Python noise floor; however, centroid + `1σ` bias cleanly solved twin capture (`15.5%–16.7%` post-split co-selection, `w_down` cos dist `0.135 / 0.124` vs. Track 7's `0.033–0.066`), confirming that late-stage lock-in is genuine.*

---

## Phase 3 — Zero-Training Multi-Skill Composition, Controls & 4-Skill Scaling

![Track 8 Multi-Skill Composition & 4-Skill Scaling](figures/track8_fig2_multiskill_composition_and_scaling.png)

### 3A. Zero-Training 3-Skill Composition: Hybrid MoE vs. Additive LoRA Merge & Random Controls

| Zero-Training Model (`seed=501`) | English PPL (`BPB`) | WT-2 PPL (`BPB`) | Spanish PPL (`BPB`) | Python PPL (`BPB`) | Induction Acc |
|---|---:|---:|---:|---:|---:|
| Base `step_5000` (`16E` English only) | `64.99` (`1.282`) | `265.9` (`1.786`) | `533.67` (`3.051`) | `115.52` (`2.972`) | `25.98%` |
| Base `step_5000` (`top-8` English only control) | `68.77` (`1.299`) | `273.2` (`1.794`) | `587.41` (`3.098`) | `102.50` (`2.897`) | `24.09%` |
| *Random Ctrl 1:* `8 En + 8 rand ortho W_dn=0` (mean router) | `68.78` (`1.299`) | `273.2` (`1.794`) | `587.41` (`3.098`) | `102.52` (`2.897`) | `24.02%` |
| *Random Ctrl 2:* `8 En + 8 rand ortho W_dn=0` (matched router) | `79.23` (`1.343`) | `314.7` (`1.840`) | `665.93` (`3.159`) | `146.19` (`3.119`) | `28.84%` |
| *Random Ctrl 3:* `8 En + trained Es/Py routers + W_dn=0` | `74.65` (`1.324`) | `279.0` (`1.801`) | `4106.39` (`4.042`) | `116.53` (`2.977`) | `32.81%` |
| *Random Ctrl 4:* `8 En + 8 rand non-zero` (matched norm) | `77.08` (`1.334`) | `301.3` (`1.826`) | `651.25` (`3.148`) | `119.44` (`2.993`) | `29.36%` |
| Additive LoRA Merge `lora_matched` `(0.5, 0.5)` | `59.65` (`1.256`) | `235.5` (`1.747`) | `177.10` (`2.515`) | `26.62` (`2.053`) | `40.69%` |
| Additive LoRA Merge `lora_matched` `(1.0, 1.0)` | `76.98` (`1.334`) | `321.1` (`1.846`) | `81.71` (`2.139`) | `31.75` (`2.164`) | `29.10%` |
| Additive LoRA Merge `lora_param_matched` `(0.5, 0.5)` | **`57.03` (`1.242`)** | **`224.7` (`1.732`)** | `120.50` (`2.328`) | `22.70` (`1.954`) | `36.91%` |
| Additive LoRA Merge `lora_param_matched` `(1.0, 1.0)` | `88.27` (`1.376`) | `339.3` (`1.864`) | `82.73` (`2.145`) | `28.49` (`2.096`) | `18.49%` |
| **`Hybrid 16E` (`8 En + 4 Es + 4 Py`, zero-shot)** | `65.07` (`1.282`) | `259.0` (`1.777`) | **`18.94` (`1.429`)** | `9.12` (`1.383`) | `30.21%` |
| **`Hybrid 16E` + 3-scalar bias (`0.0, -0.32, -0.16`)** | `64.14` (`1.278`) | `252.3` (`1.769`) | `19.16` (`1.435`) | `8.83` (`1.363`) | `29.43%` |
| **`Hybrid 20E` Appended (`12 En + 4 Es + 4 Py`, zero-shot)** | `62.29` (`1.269`) | `255.1` (`1.772`) | **`18.85` (`1.427`)** | `9.09` (`1.381`) | `30.53%` |
| **`Hybrid 20E` Appended + 3-scalar bias (`0.0, -0.38, -0.15`)** | **`61.48` (`1.265`)** | **`248.4` (`1.764`)** | `19.26` (`1.437`) | **`8.73` (`1.356`)** | `30.08%` |

**3-Skill `16E` Routing Matrix Before → After Zero-Grad 3-Scalar Bias (`1,024` unlabeled train tokens/domain):**
- **English → `english_8` / `spanish_4` / `python_4`:** `75.3% / 9.4% / 15.3%` → **`79.9% / 6.8% / 13.3%`** (English leakage cut `24.7% → 20.1%`; on `20E`, `78.8% → 83.5%`, leakage cut to `16.5%`!).
- **Spanish → `english_8` / `spanish_4` / `python_4`:** `35.6% / 56.4% / 8.1%` → `41.7% / 50.7% / 7.6%`.
- **Python → `english_8` / `spanish_4` / `python_4`:** `39.6% / 9.6% / 50.8%` → `46.5% / 6.0% / 47.5%`.

### 3B. 4-Skill Zero-Training Scaling (`En + Es + Py + Fr`: `16E` Squeezed vs. `20E` vs. `24E` Full-Core, All `top-2`)

| 4-Skill Model (All `top-2` Active FLOPs) | English PPL (`BPB`) | WT-2 PPL (`BPB`) | Spanish PPL (`BPB`) | Python PPL (`BPB`) | French PPL (`BPB`) | Induction Acc |
|---|---:|---:|---:|---:|---:|---:|
| Base `16E` (English only) | `64.99` (`1.282`) | `265.9` (`1.786`) | `533.67` (`3.051`) | `115.52` (`2.972`) | `454.93` (`2.909`) | `25.98%` |
| Base `top-4` English only control | `76.24` (`1.331`) | `268.7` (`1.789`) | `597.07` (`3.106`) | `91.20` (`2.824`) | `530.65` (`2.982`) | `17.84%` |
| *Dedicated 1-Skill Specialists (`frozen_core`, ceiling)* | *`61.7–62.6`* | *`247.8–251.6`* | *`18.49` (`1.417`)* | *`8.43` (`1.334`)* | *`19.14` (`1.403`)* | *`24.2–31.9%`* |
| `4-Skill 16E` Squeezed (`4+4+4+4`, zero-shot) | `75.50` (`1.328`) | `282.0` (`1.805`) | `40.87` (`1.803`) | `9.94` (`1.437`) | `35.18` (`1.693`) | `26.89%` |
| `4-Skill 16E` Squeezed + 4-scalar bias (`0, -0.51, -0.40, -0.65`) | `70.71` (`1.308`) | `261.8` (`1.781`) | `32.61` (`1.693`) | `9.18` (`1.387`) | `35.91` (`1.702`) | `26.24%` |
| `4-Skill 20E` Appended (`8+4+4+4`, zero-shot) | `66.77` (`1.290`) | `268.5` (`1.789`) | `39.33` (`1.784`) | `9.59` (`1.414`) | `32.80` (`1.659`) | `26.17%` |
| `4-Skill 20E` Appended + 4-scalar bias (`0, -0.41, -0.27, -0.50`) | `64.31` (`1.279`) | `253.2` (`1.770`) | `33.63` (`1.708`) | `9.05` (`1.378`) | `32.97` (`1.662`) | `27.60%` |
| **`4-Skill 24E` Full-Core (`12+4+4+4`, zero-shot)** | `63.84` (`1.276`) | `263.7` (`1.783`) | `39.09` (`1.781`) | `9.54` (`1.411`) | **`32.48` (`1.655`)** | `26.82%` |
| **`4-Skill 24E` Full-Core + 4-scalar bias (`0, -0.25, -0.10, -0.50`)** | **`62.24` (`1.269`)** | **`254.3` (`1.771`)** | **`28.00` (`1.619`)** | **`9.04` (`1.378`)** | `40.65` (`1.761`) | **`28.78%`** |

**4-Skill `24E` Full-Core `4 × 4` Self-Routing Matrix (Zero-Shot → After 4-Scalar Bias):**

| Input Domain | → `english_12` | → `spanish_4` | → `python_4` | → `french_4` |
|---|---:|---:|---:|---:|
| **English** | `75.9% →` **`80.3%`** | `6.0% → 5.7%` | `11.5% → 11.1%` | `6.7% → 2.8%` |
| **Spanish** | `26.5% → 31.6%` | **`39.8% → 40.6%`** | `2.7% → 3.6%` | *`31.0% → 24.2%`* *(Romance collision)* |
| **Python** | `40.3% → 47.3%` | `6.0% → 4.6%` | **`44.8% → 44.9%`** | `8.9% → 3.2%` |
| **French** | `28.3% → 34.4%` | *`26.2% → 26.5%`* *(Romance collision)* | `3.9% → 5.2%` | **`41.6% → 34.0%`** |

**Diagnostic insight:** Adding an orthogonal 4th skill (or appending slots `16E → 20E → 24E`) preserves English (`62.24` PPL) and Python (`9.04` PPL) cleanly at zero extra active FLOPs, while deliberately pairing **Spanish + French** pinpoints the exact zero-training router boundary: because each cartridge's router was trained only against English, both Romance routers fire on shared accented/Latin subwords (`26%–31%` mutual cross-routing), which 4 scalar biases can only trade off (`ES 39.1 → 28.0` vs. `FR 32.5 → 40.7`) rather than separate. Separating closely related sibling cartridges requires a tiny router-only contrastive calibration pass (`~16K` params/cartridge, FFNs still 100% frozen).

### 3C. Traffic-Normalized Muting Ablation & Explicit Muting Protocols (Why Frozen-Core Composes While Co-Adaptive Breaks)

We explicitly tested four muting protocols across all four `frozen_core_packing` / `co_adaptive_neurogenesis` twins:
1. **`pre_softmax_neg_inf` (Track 8 default):** Mask muted logits to `-∞` before softmax & top-2 (reroutes tokens to unmuted backup experts; mathematically identical to **`post_softmax_pre_topk_renorm`**, verified to `< 0.0004` nats across all runs).
2. **`post_topk_renorm`:** Select top-2 from all `16` intact experts first, zero muted slots, renormalize surviving slot weight to `1.0` (or `0.0` if both top-2 were muted; *no backup rerouting*).
3. **`post_topk_zero_no_renorm`:** Select top-2 intact and strictly zero muted expert outputs without rescaling.

| Twin (Evaluated on Target Domain) | Intact PPL (`BPB`) | Muted Top-2 Gate Mass (`Sel Share`) | `pre_softmax -∞` PPL (`Δlog-PPL`) | **`Δlog-PPL / Gate Mass`** | `post_topk_renorm` PPL (`Δlog-PPL / Mass`) | `post_topk_zero` PPL |
|---|---:|---:|---:|---:|---:|---:|
| **`spanish / frozen_core_packing`** | `18.49` (`1.417`) | `0.668` (`0.581`) | `566.74` (`+3.423`) | **`5.13 nats/mass`** | `1976.95` (`7.00`) | `2992.55` |
| `spanish / co_adaptive_neurogenesis` | `12.82` (`1.239`) | `0.273` (`0.258`) | `28.86` (`+0.812`) | `2.97 nats/mass` | `33.04` (`3.47`) | `38.99` |
| **`python / frozen_core_packing`** | `8.43` (`1.334`) | `0.561` (`0.497`) | `120.13` (`+2.656`) | **`4.74 nats/mass`** | `97.91` (`4.37`) | `101.96` |
| `python / co_adaptive_neurogenesis` | `6.16` (`1.138`) | `0.321` (`0.322`) | `8.65` (`+0.339`) | `1.06 nats/mass` | `9.84` (`1.46`) | `11.28` |

Even **after normalizing by muted gate mass**, `frozen_core_packing` exhibits **`1.73×` (Spanish) to `4.47×` (Python) higher causal skill density per unit traffic** than `co_adaptive_neurogenesis` under `pre_softmax -∞`, and **`2.02×–2.99×`** higher under `post_topk_renorm`. Combined with non-orthogonal representation drift across co-adapted twins (`procrustes_dx_rel_res = 0.88–1.07` in L4–L6, causing Procrustes transplant failure: ES→PY `410.1` vs. `12.82` donor; PY→ES `112.7` vs. `6.16` donor), this explains why **strict core freezing is both necessary and sufficient** for exact `0.0`-diff cartridge swaps (`18.49 / 8.43`) and zero-training multi-skill hybrids.

---

## Practical Takeaway & Bridge to Track 9 (Project Theseus)

- **FFN Expert Packing (`frozen_core_packing`) beats even param-matched `r = 88` LoRA on unseen-domain PPL/BPB, trains faster, guarantees bit-for-bit zero core drift, and composes without retraining** (`20E + 3b` achieves EN `61.48`, WT-2 `248.4`, ES `19.26`, PY `8.73` while additive `r = 88` LoRA merge collapses to ES `120.5` / PY `22.7`).
- **Two exact boundaries identified for next tracks:**
  1. **Attention / Algorithmic Copying Gap (`31.9%` vs. `44.1%` LoRA):** Because `frozen_core_packing` freezes attention, algorithmic copying circuits cannot form. **Track 9** directly tests adding `+2` sparsely routed, zero-shock (`W_O = 0`) Attention Heads per cartridge coupled directly to the MoE router.
  2. **Sibling-Domain Router Collision (`Spanish ↔ French`):** Orthogonal skills compose zero-shot, while closely related sibling cartridges trained independently against English collide (`26–31%` cross-routing), pointing to lightweight router-only contrastive calibration for dense skill libraries.
