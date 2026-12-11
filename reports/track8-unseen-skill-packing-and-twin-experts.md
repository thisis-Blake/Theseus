# Unseen-Skill Expert Packing & Twin MoE Expert Transplanting (`Track 8`, Theseus)

*Date: 2026-12-11*
*Architecture:* `TinyMoE` (`8` layers, `d_model = 512`, `8` heads, RoPE, `top-2` SwiGLU MoE, `E_max = 16`, `d_ff_expert = 768`, `185.20M` total params, `~46M` active/token).
*Hardware & Hygiene:* Pinned strictly to RTX 4090 by UUID (`GPU-PRIMARY-4090-UUID`), `micro_batch = 16, grad_accum = 4` (exact effective `batch_size = 64`), chunked LM-head CE + `F.grouped_mm`, peak VRAM **`2.49–4.79 GB`** (`< 6 GB`; note: under the live host's NVML minor-version mismatch, PyTorch 2.15's `expandable_segments:True` triggers `nvmlInit_v2_()` inside `PeerToPeerAccess.cpp:83`, so runs used `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`).
*Code & Tests:* [run_track8_unseen_skill_packing.py](../scripts/run_track8_unseen_skill_packing.py) | `7/7` passing unit tests in [test_unseen_skill_packing.py](../tests/test_unseen_skill_packing.py)
*Data & Artifacts:* Spanish Wikipedia cache (`42M` train + `2M` val, document-disjoint, GPT-2 BPE) at `/mnt/backup/models/census-hf/datasets/track8_spanish_tokens/`; checkpoints & unified JSON summary at `track8_summary.json`.

---

## Executive Verdict

1. **On genuinely UNSEEN skills (zero pretraining exposure), `frozen_core_packing` decisively beats matched-compute `lora_matched` (`2/2` domains) — reversing Track 3B's *already-seen* OLMoE result:**
   - **Spanish** (base `533.66` PPL): `frozen_core_packing` reaches **`18.49`** vs. `lora_matched` **`28.20`** (**`-9.71` PPL / `-34.4%`**), faster (`847s` vs. `1146s`), with `58.1%` of Spanish routing traffic self-organized into the `4` packed slots (`5.51×` domain selectivity) and all `12` core experts + `12` core router rows + attention + embeddings verified **100% bit-for-bit untouched (`0.0` max abs diff)**.
   - **Python** (base `115.48` PPL): `frozen_core_packing` reaches **`8.43`** vs. `lora_matched` **`9.73`** (**`-1.30` PPL / `-13.4%`**), faster (`803s` vs. `1146s`), with `49.7%` of Python routing traffic in the `4` packed slots (`3.30×` selectivity) and `0.0` drift on the frozen core.
   - *Honest caveat:* `lora_matched` retains a slight edge on English FineWeb/WikiText-2 (`61.68 / 246.4` vs. `62.42 / 251.4` on Spanish; `60.86 / 245.6` vs. `61.72 / 251.6` on Python) and achieves the highest Python Induction accuracy (**`44.14%`** vs. `31.90%` frozen-core / `37.24%` `static_16`), likely because its `r = 32` adapters directly update attention `q/k/v/o` for verbatim code copying.

2. **Full continual training (`static_16`) and fixed late mitosis (`late_mitosis_fixed`) still win raw target-domain PPL over `co_adaptive_neurogenesis`, while `late_mitosis_fixed` beats `static_16` on *both* unseen domains:**
   - **Centroid + `1σ` router bias (`late_mitosis_fixed`)** drops post-split top-2 twin co-selection from `~84%` to **`15.5%–16.7%`**, increases final daughter `w_down` cosine distance by **`2×–4×`** over Track 7's unfixed `late_mitosis` (`0.135 / 0.124` vs. Track 7's `0.033–0.066`), and beats `static_16` on both Spanish (**`11.04`** vs. `11.23`) and Python (**`5.51`** vs. `5.54`). However, `0.12–0.13` weight divergence remains far below Track 7's early plastic-window splitting (`0.86`), confirming that early lock-in is real and not purely a twin-capture artifact.
   - **`co_adaptive_neurogenesis`** (`12.82` Spanish, `6.16` Python) closes `73%–79%` of the gap between `frozen_core_packing` and `static_16`, matches `static_16` on English (`57.94 vs 57.66` Spanish; `57.78 vs 57.53` Python — and beats `static_16` on Python WikiText-2 `233.6 vs 235.7`), **completely eliminates `static_16`'s early English forgetting spike** (`64.96 → 62.60 / 61.83` at step `5,250` vs. `static_16`'s spike to `69.76 / 69.24` and `70.75 / 69.95` at step `5,500`), and achieves `4.52×–5.42×` routing selectivity with `0/128` dead experts.

3. **Phase 3 Twin MoE Expert Transplant Finale — Sharp Modularity Boundary:**
   - **Zero-alignment Cartridge Swap (`frozen_core_packing`):** Exact **`0.0`** weight diff and **`100.00%` exact swap fidelity** in both directions (`py_host + es_cartridge` = `18.49` Spanish; `es_host + py_cartridge` = `8.43` Python).
   - **Zero-training 3-Skill Hybrid MoE (`16E`: `8` English + `4` Spanish + `4` Python):** Plugging both frozen-core cartridges into one `16E` model with **zero retraining** yields **`English 65.07`** (`+0.11` vs. `16E` base `64.96`, **WT-2 `259.0` beating base `265.8`**), **`Spanish 18.94`** (`+0.45` vs. dedicated Spanish specialist `18.49`, still `-9.26` better than Spanish-only LoRA!), **`Python 9.12`** (`+0.69` vs. dedicated Python specialist `8.43`, still `-0.61` better than Python-only LoRA!), and **`30.21%` Induction** (`+4.23 pp` over base). The three pools self-route cleanly without joint training (`75.3%` English → `english_8`, `56.4%` Spanish → `spanish_4`, `50.8%` Python → `python_4`).
   - **Co-Adaptive Twin Transplant (`co_adaptive_neurogenesis`) FAILS even under layerwise orthogonal Procrustes:** Transplanting the `4` Spanish experts into the Python co-adaptive twin only moves Spanish from `499.25 → 420.12` raw / `410.13` single-Procrustes / `438.84` interface-Procrustes (vs. `12.82` donor), and the reverse Python→Spanish swap degrades Python from `42.45 → 56.54` raw / `112.69` Procrustes (vs. `6.16` donor). Causal 4-slot ablation proves why: even at `0.2×` LR, most of the unseen skill leaked into the co-adapted core (`wte/lm_head` + attention + `12` core experts) — muting the `4` packed slots shifts `co_adaptive_neurogenesis` by only `2.25×` Spanish / `1.40×` Python (vs. **`30.65×` / `14.24×`** in `frozen_core_packing`) — and twin activations diverged non-orthogonally (`procrustes_dx_rel_res = 0.88–1.07` in layers `4–6`).

---

## Phase 1 — Shared 100% English Base (`seed=501`, Steps `0 → 5,000`, `81.92M` Tokens)

Trained strictly on FineWeb-Edu English Prose (zero Spanish, zero Python) using `early_uniform_upcycle` (`4 → 8` at step `500`, `dCE = +0.0451 nats`; `8 → 16` at step `1,500`, `dCE = +0.0509 nats`, peak VRAM `4.79 GB`, `1827s`):

| Metric | Step `5,000` Base (`16E`) | Muting `4/16` Coldest English Slots (`12E`) |
|---|---:|---:|
| English FineWeb Val PPL | `64.96` | `66.00` (**`1.0159×`**, `+0.0158 nats`) |
| WikiText-2 Val PPL | `265.84` | — |
| Unseen Spanish Val PPL | `533.66` | — |
| Unseen Python Val PPL | `115.48` | — |
| Induction Accuracy (PPL) | `25.98%` (`234.6`) | — |
| Traffic in `4` Cold Slots (`p(cold\|en)`) | `9.02%` (`3/32` unused/dead) | `0.0%` |

The `4` coldest English experts per layer carry only `9.02%` of English traffic (`1.7%` in L0, `4.4%` in L7) and act as an `unused`/low-load backup group whose eviction costs only `1.016×` English PPL — replicating Track 7's `1.02×` resilience.

---

## Phase 2 — Continual Learning of Unseen Skills (Steps `5,000 → 10,000`, `81.92M` Tokens, `50/50` English + Target)

At step `5,000`, `W_down = 0` + fresh orthogonal `W_gate_up` rebirth on the `4` evicted cold slots produced exact near-zero rebirth shock (`dCE_rebirth = +0.000022 nats` Spanish, `+0.000011 nats` Python on top of the `12`-core base; `+0.0169 nats` eviction cost from `16E → 12E`). All `32/32` rebirthed slots woke up with **`0/32` dead packed experts** in every arm.

### Domain 1: Unseen Spanish (`wikimedia/wikipedia` `20231101.es`)

| Arm | Trainable Params | Spanish PPL | English PPL (`5250 / 5500 → 10k`) | WT-2 PPL | Induction Acc | `p(pack\|es)` / `p(pack\|en)` | Packed Selectivity | Dead Experts (`all / pack`) | Peak VRAM | Wall Time |
|---|---:|---:|---|---:|---:|---|---:|---|---:|---:|
| *Phase 1 Base (`5k`)* | — | *`533.66`* | *`64.96`* | *`265.8`* | *`25.98%`* | *`0.090 / 0.090`* | *`1.00×`* | *`3/128` (`3/32`)* | *`4.79 GB`* | — |
| `static_16` | `185.20M` | `11.23` | `69.76 / 70.75 → ` **`57.66`** | **`206.7`** | **`37.50%`** | `0.212 / 0.114` | `1.86×` | `0/128` (`0/32`) | `4.68 GB` | `953s` |
| **`late_mitosis_fixed`** | `185.20M` | **`11.04`** | `70.85 / 71.52 → 57.87` | `207.2` | `36.52%` | `0.293 / 0.363` | `0.81×` | `3/128` (`0/32`) | `4.68 GB` | `948s` |
| **`co_adaptive_neurogenesis`** | `185.20M` | `12.82` | **`62.60 / 61.85 → 57.94`** | `218.6` | `33.72%` | `0.258 / 0.057` | `4.52×` | `0/128` (`0/32`) | `4.68 GB` | `986s` |
| **`frozen_core_packing`** | `37.77M` | **`18.49`** | `66.95 / 66.31 → 62.42` | `251.4` | `25.78%` | **`0.581 / 0.105`** | **`5.51×`** | `1/128` (`0/32`) | `3.15 GB` | `847s` |
| `lora_matched` | `4.52M` | `28.20` | `64.99 / 64.80 → 61.68` | `246.4` | `31.05%` | `0.209 / 0.086` | `2.42×` | `0/128` (`0/32`) | `2.49 GB` | `1146s` |

### Domain 2: Unseen Python (`Nan-Do/code-search-net-python`)

| Arm | Trainable Params | Python PPL | English PPL (`5250 / 5500 → 10k`) | WT-2 PPL | Induction Acc | `p(pack\|py)` / `p(pack\|en)` | Packed Selectivity | Dead Experts (`all / pack`) | Peak VRAM | Wall Time |
|---|---:|---:|---|---:|---:|---|---:|---|---:|---:|
| *Phase 1 Base (`5k`)* | — | *`115.48`* | *`64.96`* | *`265.8`* | *`25.98%`* | *`0.090 / 0.090`* | *`1.00×`* | *`3/128` (`3/32`)* | *`4.79 GB`* | — |
| `static_16` | `185.20M` | `5.54` | `69.24 / 69.95 → ` **`57.53`** | `235.7` | `37.24%` | `0.262 / 0.105` | `2.50×` | `0/128` (`0/32`) | `4.68 GB` | `908s` |
| **`late_mitosis_fixed`** | `185.20M` | **`5.51`** | `70.23 / 71.05 → 58.03` | `235.9` | `34.77%` | `0.259 / 0.379` | `0.68×` | `0/128` (`0/32`) | `4.68 GB` | `909s` |
| **`co_adaptive_neurogenesis`** | `185.20M` | `6.16` | **`61.83 / 61.11 → 57.78`** | **`233.6`** | `35.74%` | `0.322 / 0.059` | **`5.42×`** | `0/128` (`0/32`) | `4.68 GB` | `945s` |
| **`frozen_core_packing`** | `37.77M` | **`8.43`** | `66.18 / 65.66 → 61.72` | `251.6` | `31.90%` | **`0.497 / 0.151`** | `3.30×` | `3/128` (`0/32`) | `3.15 GB` | `803s` |
| `lora_matched` | `4.52M` | `9.73` | `64.30 / 63.95 → 60.86` | `245.6` | **`44.14%`** | `0.284 / 0.090` | `3.17×` | `0/128` (`0/32`) | `2.49 GB` | `1146s` |

### `late_mitosis_fixed` Centroid + `1σ` Bias Telemetry

| Domain | Split `dCE` (`5k`) | Post-Split Twin Co-Select (`5k`) | Final Twin Co-Select (`10k`) | Final `w_down` Cos Dist | Final `w_gate_up` Cos Dist | Final Router Cos Dist |
|---|---:|---:|---:|---:|---:|---:|
| Spanish | `+0.0836 nats` | `16.68%` | `33.11%` | **`0.1346`** *(vs Track 7 `0.033–0.066`)* | `0.1131` | `0.3155` |
| Python | `+0.1132 nats` | `15.49%` | `37.37%` | **`0.1237`** *(vs Track 7 `0.033–0.066`)* | `0.1084` | `0.2640` |

Note why `p(pack|en)` is high (`0.36–0.38`) for `late_mitosis_fixed`: the `4` culled slots received clones of the `4` *hottest English* experts, so they serve as an English backup group/split pair while freeing capacity across the remaining experts to beat `static_16` on the unseen target domain (`11.04` vs. `11.23` Spanish; `5.51` vs. `5.54` Python).

---

## Phase 3 — Twin MoE Expert Transplant Finale (Zero Training)

### 3A. Frozen-Core Cartridge Swap (`frozen_core_packing`)

| Model | Max Weight Diff vs. Intact Target | English PPL | WT-2 PPL | Spanish PPL | Python PPL | Induction Acc |
|---|---:|---:|---:|---:|---:|---:|
| Intact `spanish_frozen` | — | `62.42` | `251.4` | **`18.49`** | `46.79` | `25.78%` |
| `py_frozen` + Spanish `4` experts/router | **`0.0`** | `62.42` | `251.4` | **`18.49`** | `46.79` | `25.78%` |
| Intact `python_frozen` | — | `61.72` | `251.6` | `501.17` | **`8.43`** | `31.90%` |
| `es_frozen` + Python `4` experts/router | **`0.0`** | `61.72` | `251.6` | `501.17` | **`8.43`** | `31.90%` |

### 3B. Zero-Training 3-Skill Hybrid MoE (`16E`: Top-`8` English Core + `4` Spanish Packed + `4` Python Packed)

| Model (`16E`, Zero Retraining) | English PPL | WT-2 PPL | Spanish PPL | Python PPL | Induction Acc |
|---|---:|---:|---:|---:|---:|
| Base `step_5000` (`16E` English only) | `64.99` | `265.9` | `533.67` | `115.52` | `25.98%` |
| Base `step_5000` (`top-8` English only control) | `68.77` | `273.2` | `587.41` | `102.50` | `24.09%` |
| **`Hybrid 16E` (`frozen_core_packing` cartridges)** | **`65.07`** | **`259.0`** | **`18.94`** | **`9.12`** | **`30.21%`** |
| *Dedicated Spanish-only `lora_matched` (ref)* | *`61.68`* | *`246.4`* | *`28.20`* | — | *`31.05%`* |
| *Dedicated Python-only `lora_matched` (ref)* | *`60.86`* | *`245.6`* | — | *`9.73`* | *`44.14%`* |
| Bonus: `Hybrid 16E` (`co_adaptive` raw) | `70.02` | `279.0` | `473.16` | `166.21` | `25.65%` |
| Bonus: `Hybrid 16E` (`co_adaptive` Procrustes) | `69.03` | `276.4` | `510.43` | `259.80` | `27.02%` |

**Zero-Training `3 × 3` Routing Matrix of `Hybrid 16E` (`frozen_core_packing`):**

| Input Domain | Route to `english_8` | Route to `spanish_4` | Route to `python_4` |
|---|---:|---:|---:|
| **English** | **`75.31%`** | `9.41%` | `15.28%` |
| **Spanish** | `35.57%` | **`56.38%`** | `8.05%` |
| **Python** | `39.62%` | `9.56%` | **`50.82%`** |

### 3C. Co-Adaptive Twin Transplant (`co_adaptive_neurogenesis`): Raw vs. Layerwise Orthogonal Procrustes

| Direction / Variant | English PPL | WT-2 PPL | Spanish PPL | Python PPL | Transplanted `4`-Slot Share (Target) |
|---|---:|---:|---:|---:|---:|
| **Spanish → Python Host (`py_coadapt` intact)** | `57.78` | `233.6` | `499.25` | `6.16` | `6.6%` *(Python slots)* |
| `raw_swap` (`4` Spanish experts + router) | `58.27` | `238.8` | `420.12` | `9.19` | **`39.1%`** |
| `procrustes_single_ortho` ($R_{\text{in}}, R_{\text{in}}^T$) | `57.98` | `234.9` | `410.13` | `9.03` | `38.7%` |
| `procrustes_interface_ortho` ($R_{\text{in}}$ on `U`, $R_{\text{out}}$ on `DX`) | `57.94` | `235.0` | `438.84` | `8.87` | `39.9%` |
| *Donor `es_coadapt` intact (upper bound)* | *`57.94`* | *`218.6`* | *`12.82`* | *`42.45`* | *`25.8%`* |
| **Python → Spanish Host (`es_coadapt` intact)** | `57.94` | `218.6` | `12.82` | `42.45` | `8.6%` *(Spanish slots)* |
| `raw_swap` (`4` Python experts + router) | `58.34` | `224.8` | `29.72` | `56.54` | **`42.6%`** |
| `procrustes_single_ortho` ($R_{\text{in}}, R_{\text{in}}^T$) | `58.36` | `226.6` | `30.40` | `112.69` | `42.3%` |
| `procrustes_interface_ortho` ($R_{\text{in}}$ on `U`, $R_{\text{out}}$ on `DX`) | `58.35` | `227.1` | `30.19` | `101.22` | `45.6%` |
| *Donor `py_coadapt` intact (upper bound)* | *`57.78`* | *`233.6`* | *`499.25`* | *`6.16`* | *`32.2%`* |

### Causal Mechanism Check: Why Frozen-Core Composes While Co-Adaptive Breaks

1. **Encapsulation vs. Leakage (Muting the `4` Packed Slots):**

| Twin | Target PPL (`intact → muted4`) | Target Ratio | English PPL (`intact → muted4`) | English Ratio |
|---|---:|---:|---:|---:|
| `spanish / frozen_core_packing` | `18.49 → 566.74` | **`30.65×`** *(essential)* | `62.42 → 66.00` | `1.057×` |
| `spanish / co_adaptive_neurogenesis` | `12.82 → 28.86` | `2.25×` | `57.94 → 58.01` | `1.001×` |
| `python / frozen_core_packing` | `8.43 → 120.13` | **`14.24×`** *(essential)* | `61.72 → 66.00` | `1.069×` |
| `python / co_adaptive_neurogenesis` | `6.16 → 8.64` | `1.40×` | `57.78 → 57.85` | `1.001×` |

In `co_adaptive_neurogenesis`, muting the `4` packed slots still leaves Spanish at `28.86` and Python at `8.64` — meaning `77%–91%` of the log-PPL gain leaked into the `0.2×`-LR `wte/lm_head`, attention, and `12` core experts. In `frozen_core_packing`, `100%` of the unseen skill is forced into the `4` packed slots (`30.65×` / `14.24×` essential).

2. **Non-Orthogonal Representation Drift Across Co-Adapted Twins:**
   Even though the transplanted router rows fired reliably (`39%–46%` target traffic), the co-adapted twins' hidden representations diverged sharply with depth (`raw_u_rel_res`: `0.309` L0 → `0.794` L6; `procrustes_u_rel_res`: `0.232` L0 → `0.705` L6; `procrustes_dx_rel_res`: `0.444` L0 → **`0.968–1.071`** in L4–L6). Because the drift is heavily non-orthogonal and `wte/lm_head` co-adapted separately for each unseen vocabulary distribution, orthogonal Procrustes cannot recover cross-twin expert swappability once the core is unfrozen.

---

## Practical Takeaway for Theseus

- **When to use `frozen_core_packing`:** Adding genuinely unseen skills to a pretrained MoE when you want **zero core forgetting**, **better sample/compute efficiency than LoRA (`-13%` to `-34%` lower PPL, `26%–30%` faster)**, and **zero-training hot-swappable or multi-skill composable expert cartridges** (`8 En + 4 Es + 4 Py` worked out of the box in one `16E` model, beating dedicated single-skill LoRA on *both* unseen skills simultaneously).
- **When to use `co_adaptive_neurogenesis` vs. `late_mitosis_fixed`:** If single-model target PPL matters more than modularity, `late_mitosis_fixed` (with centroid + `1σ` router bias) slightly outperforms `static_16` on unseen target domains (`2/2` domains), while `co_adaptive_neurogenesis` completely eliminates `static_16`'s early English forgetting spike at a modest final target PPL cost — **at the permanent price of breaking cross-twin expert swappability**.
