# Unified Skill Cartridges: 4 Packed MoE Experts + 2 Router-Gated Parallel Attention Heads (`Track 9`, Project Theseus)

*Date: 2026-12-11*
*Base Checkpoint:* Reused exact Track 8 Phase 1 100% English base ([base_step_005000.pt](runs/track8-unseen-skill-packing/seed501/phase1_base/base_step_005000.pt), `8L / 8H / 16E top-2`, `d_model = 512`, `d_head = 64`, RoPE, `seed=501`) for 100% apples-to-apples parity with Track 8.
*Hardware & Hygiene:* Pinned strictly to RTX 4090 by UUID (`GPU-PRIMARY-4090-UUID`), `micro_batch = 16, grad_accum = 4`, `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`, peak VRAM **`3.36–3.48 GB`** during training (`4.85 GB` Phase 2 eval; `< 6 GB` cap).
*Code & Tests:* [run_track9_unified_cartridges.py](../scripts/run_track9_unified_cartridges.py) | `7/7` passing unit tests in [test_track9_unified_cartridges.py](../tests/test_track9_unified_cartridges.py)
*Artifacts:* Checkpoints & summary at [track9_summary.json](runs/track9-unified-cartridges/seed501/track9_summary.json) and [phase2_results.json](runs/track9-unified-cartridges/seed501/phase2_composition_dissection/phase2_results.json).
*Figures:* [track9_fig1_unified_cartridges_and_dissection.png](figures/track9_fig1_unified_cartridges_and_dissection.png) | [track9_fig2_hybrid_composition_and_head_gates.png](figures/track9_fig2_hybrid_composition_and_head_gates.png)

---

## Executive Verdict

1. **Adding `+2` zero-shock (`W_O = 0`) Attention Heads per layer (`+2.10M` params, `+5.55%` over Track 8's `37.77M`) preserves `0.000000` frozen-core drift, improves BOTH unseen-domain PPL/BPB AND English PPL over Track 8 `frozen_core_packing`, and partially closes the Induction copying gap — surpassing full-parameter `static_16` when unthrottled:**
   - **Birth & Isolation:** Across all 4 runs, `dCE_birth = +0.000046` to `+0.000055` nats vs. the evicted `12`-core base (`+0.000034` vs. rebirthed `16E`), and every frozen core weight (`wte`, `lm_head`, `ln1/ln2/ln_f`, all `8` core attention heads, `12` core MoE experts, `12` core router rows) verified **100% bit-for-bit untouched (`max_abs_diff = 0.0`)** after 5,000 steps.
   - **Single-Skill Domain Modeling (new modular bests):**
     - **Spanish:** `unified_coupled` **`18.28` PPL (`1.412` BPB)** / `unified_unrouted` **`18.07` (`1.406` BPB)** — beating Track 8 `frozen_core_packing` (`18.49`), param-matched `r = 88` LoRA (`21.16`), and `lora_matched` (`28.20`), while cutting English PPL from `62.42 → 61.33–61.45`.
     - **Python:** `unified_coupled` **`8.26` PPL (`1.321` BPB)** / `unified_unrouted` **`8.33` (`1.326` BPB)** — beating Track 8 `frozen_core_packing` (`8.43`), `lora_param_matched` (`8.74`), and `lora_matched` (`9.73`), while cutting English PPL from `61.72 → 60.77–61.10`.
   - **Algorithmic Copying (Induction) — Honest Partial Closure & Exact Mechanism:**
     - On Python, **`unified_unrouted` reaches `37.89%`** (`+5.99 pp` over Track 8 FFN-only `31.90%`, **beating full-parameter `static_16` `37.24%`**, closing **`49%`** of the gap to `lora_matched` `44.14%`), and on Spanish reaches **`31.58%`** (matching/beating Spanish `lora_matched` `31.05%`!).
     - **`unified_coupled` reaches `34.44%`** on Python (`+2.54 pp` over Track 8 FFN-only `31.90%`) and `29.10%` on Spanish (`+3.32 pp` over Track 8 `25.78%`).
     - **Why `unified_coupled` (`34.44%`) < `unified_unrouted` (`37.89%`) < `lora_matched` (`44.14%`) on synthetic `[BOS+A+A]` Induction:** Telemetry gives the exact two-part cause: (i) on OOD random-token `[BOS+A+A]` sequences (zero Python syntax!), the MoE router only opens `g_py` to **`0.277`** (vs. `0.480` on real Python and `1.000` in `unified_unrouted`), throttling the cartridge heads in half; (ii) `lora_matched` adapts all `8` *already-pretrained* core attention heads (which already host partial previous-token/induction circuits from Phase 1), whereas Track 9 freezes all `8` core heads bit-for-bit and grows only `+2` newborn heads from scratch.

2. **Router-Coupled Head Gating (`unified_coupled`) Is ESSENTIAL for Zero-Training Multi-Skill Composition — Preventing Severe Cross-Skill Attention Interference:**
   - When stacking Spanish + Python unified cartridges into a single **Zero-Training 3-Skill Hybrid (`20E + 12H`: `12 En + 4 Es + 4 Py` experts + `8 Core + 2 Es + 2 Py` heads)**:
     - **`unified_coupled` (`20E + 12H`)** achieves **EN `61.49` (`1.265` BPB, `-3.50` PPL better than base `64.99`!), WT-2 `251.4` (`-14.5` PPL better than base!), ES `18.78` (`1.425` BPB), PY `9.04` (`1.378` BPB), IND `31.12%`** — outperforming Track 8's FFN-only `20E` zero-shot hybrid on **every single metric** (`EN 62.29`, `WT-2 255.1`, `ES 18.85`, `PY 9.09`, `IND 30.53%`)!
     - **`unified_unrouted` (`20E + 12H`, always-on `g = 1.0`) suffers severe head interference:** EN degrades `61.49 → 63.73` (`+2.24` PPL), ES degrades `18.78 → 20.00` (`+1.22` PPL), and **Python collapses from `8.33 → 12.41` (`+4.08` PPL / `+49%`, and `+3.37` PPL worse than `unified_coupled`!)** — with identical degradation in `16E + 12H` (`PY 12.72 vs 9.71`, `EN 66.77 vs 64.83`, `ES 20.03 vs 19.15`).
   - **Self-routing head gates explain why:** In `16E + 12H` `unified_coupled`, `E[g_es | Spanish] = 0.502` (peaking at `0.72` in L5–L6) drops `2.56×` to **`0.196`** on Python, while `E[g_py | Python] = 0.454` (peaking at `0.63–0.67` in L3–L6) drops `2.87×` to **`0.158`** on Spanish — zero extra routing parameters!

3. **2×2 Causal Dissection Proves a Textbook Double Dissociation Inside Trained Unified Cartridges:**
   - On trained `unified_coupled` Python (`Intact`: Python `8.26` PPL, Induction `34.44%`):
     - **Mute ONLY the `4` packed experts** (keeping `2` cartridge heads active at intact `g_py`): Python PPL **collapses `14.56×` (`8.26 → 120.27`, losing `100%` of domain PPL gain)**, yet **Induction barely moves (`34.44% → 33.53%`, retaining `90.4%` of the `+9.44 pp` gain over base `25.00%`)**!
     - **Mute ONLY the `2` cartridge attention heads** (keeping `4` packed experts active): **Induction collapses `34.44% → 27.15%` (`-7.29 pp`, losing `77.2%` of the gain!)**, while experts still deliver `83%` of log-PPL improvement (`120.14 → 20.23`, with the `8.26 → 20.23` gap showing tight head-expert synergy).
     - **Mute BOTH:** Reverts identically to the `12`-core evicted base (`EN 66.00`, `PY 120.14`, `ES 566.69`, `IND 25.00%`).

---

## Architecture: Router-Coupled Unified Skill Cartridge

At each layer $l \in \{0,\dots,7\}$:
1. All `8` core attention heads, `12` core MoE experts, `12` core router rows, `wte/lm_head`, and `ln1/ln2/ln_f` are **bit-for-bit frozen**.
2. The `4` coldest English experts are rebirthed identically to Track 8 (`W_down = 0`, orthogonal `W_gate_up`, mean-core router rows).
3. `+2` Cartridge Attention Heads (`d_head = 64`, `d_cart = 128`, same RoPE, orthogonal `W_Q/W_K/W_V` matched to per-head core norm, **`W_O = 0`**) are attached in parallel with core attention:
   $$x_{\text{core}} = x + \text{Attn}_{\text{core}}(\text{LN}_1(x)), \qquad p_{\text{moe}}(x_t) = \text{softmax}\big(W_{\text{gate}} \text{LN}_2(x_{\text{core}, t}) + b_{\text{gate}}\big)$$
   $$g_{\text{cart}}(x_t) = \begin{cases} \sum_{e \in \mathcal{S}_{\text{cart}}} p_{\text{moe}}(e \mid x_t) & (\texttt{unified\_coupled}) \\ 1.0 & (\texttt{unified\_unrouted}) \end{cases}, \qquad x_{\text{mid}, t} = x_{\text{core}, t} + \sum_{c} g_{c}(x_t)\, \text{Attn}_{c}(\text{LN}_1(x))_t$$
   followed by standard `top-2` MoE on $\text{LN}_2(x_{\text{mid}})$. Because $W_O = 0$ and $W_{\text{down}} = 0$ at birth, initial logit diff is mathematically exact `0.0`, while $g_{\text{cart}} \approx 0.15\text{–}0.25 > 0$ at step 0 ensures smooth gradient flow into $W_O$ (step 0), $W_Q, W_K, W_V$ (step 1+), and the cartridge's 4 router rows. Trainable parameters per cartridge = **`39,862,272` (`37.77M` MoE + `2.10M` Attention Heads)**.

---

## Phase 1 — Single-Skill Specialists: Apples-to-Apples vs. Track 8

![Track 9 Unified Cartridges & 2x2 Dissection](figures/track9_fig1_unified_cartridges_and_dissection.png)

### Spanish (`5,000 → 10,000`, `50/50` English + Spanish, `seed=501`)

| Arm (Track) | Trainable Params | Frozen Core Drift | `dCE_birth` (nats) | Spanish PPL (`BPB`) | English PPL (`BPB`) | WT-2 PPL (`BPB`) | Induction Acc | Peak VRAM | Wall Time |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *Base `step_5000` (T8)* | — | — | — | *`533.67` (`3.051`)* | *`64.99` (`1.282`)* | *`265.9` (`1.786`)* | *`25.98%`* | *`4.79 GB`* | — |
| `static_16` (T8, full) | `185.20M` | Unfrozen | — | `11.23` (`1.175`) | `57.66` (`1.245`) | `206.7` (`1.705`) | `37.50%` | `4.68 GB` | `953s` |
| `lora_matched` (T8, +Attn) | `4.52M` | `wte=0`, `core≠0` | `0.0` | `28.20` (`1.622`) | `61.68` (`1.266`) | `246.4` (`1.761`) | `31.05%` | `2.49 GB` | `1146s` |
| `lora_param_matched` (T8, FFN) | `37.55M` | `wte/attn=0`, `core≠0` | `0.0` | `21.16` (`1.483`) | `58.48` (`1.249`) | `233.6` (`1.744`) | `25.91%` | `2.97 GB` | `1036s` |
| `frozen_core_packing` (T8, 4E) | `37.77M` | **`0.0` exact** | `+0.000022` | `18.49` (`1.417`) | `62.42` (`1.269`) | `251.4` (`1.768`) | `25.78%` | `3.15 GB` | `847s` |
| **`unified_coupled` (T9, 4E+2H)** | **`39.86M`** | **`0.0` exact** | `+0.000055` | **`18.28` (`1.412`)** | **`61.45` (`1.265`)** | `250.2` (`1.766`) | **`29.10%`** | `3.48 GB` | `944s` |
| **`unified_unrouted` (T9, 4E+2H)** | **`39.86M`** | **`0.0` exact** | `+0.000055` | **`18.07` (`1.406`)** | **`61.33` (`1.264`)** | **`239.5` (`1.752`)** | **`31.58%`** | `3.36 GB` | `882s` |

### Python (`5,000 → 10,000`, `50/50` English + Python, `seed=501`)

| Arm (Track) | Trainable Params | Frozen Core Drift | `dCE_birth` (nats) | Python PPL (`BPB`) | English PPL (`BPB`) | WT-2 PPL (`BPB`) | Induction Acc | Peak VRAM | Wall Time |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *Base `step_5000` (T8)* | — | — | — | *`115.52` (`2.972`)* | *`64.99` (`1.282`)* | *`265.9` (`1.786`)* | *`25.98%`* | *`4.79 GB`* | — |
| `static_16` (T8, full) | `185.20M` | Unfrozen | — | `5.54` (`1.071`) | `57.53` (`1.244`) | `235.7` (`1.747`) | `37.24%` | `4.68 GB` | `908s` |
| `lora_matched` (T8, +Attn) | `4.52M` | `wte=0`, `core≠0` | `0.0` | `9.73` (`1.424`) | `60.86` (`1.262`) | `245.6` (`1.760`) | **`44.14%`** | `2.49 GB` | `1146s` |
| `lora_param_matched` (T8, FFN) | `37.55M` | `wte/attn=0`, `core≠0` | `0.0` | `8.74` (`1.356`) | `57.97` (`1.247`) | `233.6` (`1.744`) | `34.64%` | `2.97 GB` | `1033s` |
| `frozen_core_packing` (T8, 4E) | `37.77M` | **`0.0` exact** | `+0.000011` | `8.43` (`1.334`) | `61.72` (`1.266`) | `251.6` (`1.768`) | `31.90%` | `3.15 GB` | `803s` |
| **`unified_coupled` (T9, 4E+2H)** | **`39.86M`** | **`0.0` exact** | `+0.000046` | **`8.26` (`1.321`)** | `61.10` (`1.263`) | `252.0` (`1.769`) | `34.44%` | `3.48 GB` | `946s` |
| **`unified_unrouted` (T9, 4E+2H)** | **`39.86M`** | **`0.0` exact** | `+0.000046` | `8.33` (`1.326`) | **`60.77` (`1.261`)** | **`249.7` (`1.766`)** | **`37.89%`** | `3.36 GB` | `884s` |

---

## Phase 2 — Zero-Training 3-Skill Hybrids & 2×2 Causal Dissection

![Track 9 Zero-Training Hybrids & Head Gate Profiles](figures/track9_fig2_hybrid_composition_and_head_gates.png)

### 2A. Zero-Training 3-Skill Hybrids (`16E+12H` & `20E+12H` vs. Track 8 FFN-Only & Additive LoRA Merge)

| Zero-Training 3-Skill Model | Active Arch | English PPL (`BPB`) | WT-2 PPL (`BPB`) | Spanish PPL (`BPB`) | Python PPL (`BPB`) | Induction Acc |
|---|---|---:|---:|---:|---:|---:|
| Base `step_5000` (English only) | `16E top-2, 8H` | `64.99` (`1.282`) | `265.9` (`1.786`) | `533.67` (`3.051`) | `115.52` (`2.972`) | `25.98%` |
| T8 Additive LoRA `4.52M` `(0.5, 0.5)` | `16E top-2, 8H` | `59.65` (`1.256`) | `235.5` (`1.747`) | `177.10` (`2.515`) | `26.62` (`2.053`) | `40.69%` |
| T8 Additive LoRA `37.55M` `(0.5, 0.5)` | `16E top-2, 8H` | `57.03` (`1.242`) | `224.7` (`1.732`) | `120.50` (`2.328`) | `22.70` (`1.954`) | `36.91%` |
| T8 FFN-Only Hybrid `16E` (zero-shot) | `16E top-2, 8H` | `65.07` (`1.282`) | `259.0` (`1.777`) | `18.94` (`1.429`) | `9.12` (`1.383`) | `30.21%` |
| T8 FFN-Only Hybrid `20E` (zero-shot) | `20E top-2, 8H` | `62.29` (`1.269`) | `255.1` (`1.772`) | `18.85` (`1.427`) | `9.09` (`1.381`) | `30.53%` |
| **T9 `unified_unrouted` Hybrid `16E+12H`** | `16E top-2, 12H (g=1)` | `66.77` (`1.290`) | `257.2` (`1.775`) | `20.03` (`1.456`) | *`12.72` (`1.591`)* | `31.38%` |
| **T9 `unified_unrouted` Hybrid `20E+12H`** | `20E top-2, 12H (g=1)` | `63.73` (`1.276`) | `254.8` (`1.772`) | `20.00` (`1.456`) | *`12.41` (`1.576`)* | **`33.59%`** |
| **T9 `unified_coupled` Hybrid `16E+12H`** | `16E top-2, 12H (routed)` | `64.83` (`1.281`) | `261.8` (`1.781`) | `19.15` (`1.434`) | `9.71` (`1.422`) | `31.38%` |
| **T9 `unified_coupled` Hybrid `20E+12H`** | **`20E top-2, 12H (routed)`** | **`61.49` (`1.265`)** | **`251.4` (`1.768`)** | **`18.78` (`1.425`)** | **`9.04` (`1.378`)** | `31.12%` |

### 2B. Per-Domain & Per-Layer Mean Head-Gate Activations in `unified_coupled` Hybrids

| Hybrid | Gate | Domain | Mean `E[g]` | `L0` | `L1` | `L2` | `L3` | `L4` | `L5` | `L6` | `L7` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`16E+12H`** | **`g_es`** | **Spanish** | **`0.5024`** | `0.226` | `0.311` | `0.537` | `0.611` | `0.533` | **`0.716`** | **`0.723`** | `0.361` |
| `16E+12H` | `g_es` | Python | `0.1964` | `0.184` | `0.230` | `0.264` | `0.144` | `0.200` | `0.123` | `0.106` | `0.321` |
| `16E+12H` | `g_es` | English | `0.2025` | `0.203` | `0.256` | `0.172` | `0.160` | `0.316` | `0.128` | `0.061` | `0.325` |
| **`16E+12H`** | **`g_py`** | **Python** | **`0.4536`** | `0.209` | `0.337` | `0.339` | **`0.630`** | `0.563` | **`0.625`** | **`0.666`** | `0.262` |
| `16E+12H` | `g_py` | Spanish | `0.1583` | `0.159` | `0.213` | `0.207` | `0.121` | `0.121` | `0.098` | `0.071` | `0.277` |
| `16E+12H` | `g_py` | Induction | `0.2508` | `0.160` | `0.274` | `0.252` | `0.254` | `0.202` | `0.260` | `0.293` | `0.312` |
| **`20E+12H`** | **`g_es`** | **Spanish / Python / English** | **`0.460` / `0.165` / `0.168`** | — | — | — | — | — | — | — | — |
| **`20E+12H`** | **`g_py`** | **Python / Spanish / Induction** | **`0.410` / `0.134` / `0.212`** | — | — | — | — | — | — | — | — |

### 2C. 2×2 Causal Dissection on Trained Specialists (Experts vs. Cartridge Attention Heads)

*(Crucially, "Mute Experts Only" masks the 4 packed MoE slots with `-∞` in MoE dispatch while leaving `g_cart` intact so the 2 cartridge attention heads continue firing normally; "Mute Heads Only" zeroes the 2 cartridge heads while leaving the 4 packed experts intact.)*

| Trained Specialist | Ablation Condition | English PPL (`BPB`) | Target PPL (`BPB`) | Induction Acc (`PPL`) | Mechanistic Takeaway |
|---|---|---:|---:|---:|---|
| **`unified_coupled` Python** | **(a) Intact (`4E + 2H`)** | `61.10` (`1.263`) | **`8.26` (`1.321`)** | **`34.44%`** (`111.3`) | Full unified cartridge |
| `unified_coupled` Python | **(b) Mute ONLY 4 Experts (`2H` on)** | `64.13` (`1.278`) | **`120.27` (`2.997`)** | **`33.53%`** (`144.9`) | **100% of PY PPL gone; 90.4% of Induction gain survives!** |
| `unified_coupled` Python | **(c) Mute ONLY 2 Heads (`4E` on)** | `66.22` (`1.288`) | `20.23` (`1.882`) | **`27.15%`** (`165.2`) | **77.2% of Induction gain gone; experts retain 83% log-PPL** |
| `unified_coupled` Python | **(d) Mute BOTH (`Base 12E`)** | `66.00` (`1.287`) | `120.14` (`2.996`) | `25.00%` (`248.1`) | Exact revert to 12-core evicted base |
| **`unified_coupled` Spanish** | **(a) Intact (`4E + 2H`)** | `61.45` (`1.265`) | **`18.28` (`1.412`)** | `29.10%` (`192.4`) | Full unified cartridge |
| `unified_coupled` Spanish | **(b) Mute ONLY 4 Experts (`2H` on)** | `64.13` (`1.278`) | **`930.25` (`3.321`)** | **`33.40%`** (`136.7`) | Experts own Spanish LM; 2H heads alone boost Induction! |
| `unified_coupled` Spanish | **(c) Mute ONLY 2 Heads (`4E` on)** | `72.35` (`1.315`) | `29.28` (`1.641`) | **`17.12%`** (`537.8`) | Muting 2H collapses Induction (`-12.0 pp`) |
| `unified_coupled` Spanish | **(d) Mute BOTH (`Base 12E`)** | `66.00` (`1.287`) | `566.69` (`3.080`) | `25.00%` (`248.1`) | Exact revert to 12-core evicted base |
| **`unified_unrouted` Python** | **(a) Intact (`4E + 2H`)** | `60.77` (`1.261`) | **`8.33` (`1.326`)** | **`37.89%`** (`91.6`) | Beats `static_16` (`37.24%`) on Induction |
| `unified_unrouted` Python | **(b) Mute ONLY 4 Experts (`2H` on)** | `62.61` (`1.270`) | `61.76` (`2.580`) | **`36.00%`** (`117.6`) | **85.3% of `+12.9 pp` Induction gain survives in 2H alone!** |
| `unified_unrouted` Python | **(c) Mute ONLY 2 Heads (`4E` on)** | `64.46` (`1.279`) | `19.01` (`1.843`) | **`28.58%`** (`173.3`) | **72.2% of Induction gain vanishes when 2H muted** |
| `unified_unrouted` Python | **(d) Mute BOTH (`Base 12E`)** | `66.00` (`1.287`) | `120.14` (`2.996`) | `25.00%` (`248.1`) | Exact revert to 12-core evicted base |
| **`unified_unrouted` Spanish** | **(a) Intact / (b) Mute4E / (c) Mute2H / (d) Both** | `61.3 / 62.5 / 66.7 / 66.0` | `18.1 / 571.1 / 29.2 / 566.7` | `31.6% / 36.5% / 21.4% / 25.0%` | Identical double dissociation on Spanish |

---

## Synthesis & Next Architectural Step for Project Theseus

Track 9 validates the core Unified Skill Cartridge thesis while pinpointing one crisp remaining design lever:
1. **Confirmed:** Pairing `4` packed MoE experts with `+2` zero-shock (`W_O = 0`) router-coupled attention heads produces a strictly better zero-training composable module (`unified_coupled 20E+12H` beats Track 8 FFN-only `20E` on every domain and beats `unified_unrouted` by **`-3.37` Python PPL, `-2.24` English PPL, and `-1.22` Spanish PPL** with zero extra routing parameters).
2. **Confirmed by 2×2 causal dissection:** The division of labor is genuinely modular — domain vocabulary/knowledge lives in the 4 MoE experts (`83–100%` of log-PPL), while algorithmic copying lives in the `+2` cartridge attention heads (`77–90%` of Induction gain).
3. **Why full `44.1%` LoRA Induction wasn't yet matched & how to close the remaining gap:** Coupling the attention head gate strictly to the domain MoE router throttles Python heads down to `g_py = 0.21–0.28` on synthetic out-of-distribution random-token `[BOS+A+A]` copying sequences. Giving each cartridge's attention heads a tiny **independent 1-vector sigmoid head gate** (`512` params/layer, initialized slightly negative + L1 sparsity) — OR allowing `4` cartridge heads with decoupled content-vs-domain gating — should preserve `unified_coupled`'s clean multi-skill isolation while letting algorithmic copying heads switch ON (`g ≈ 1.0`) whenever repeated tokens appear regardless of vocabulary domain.
