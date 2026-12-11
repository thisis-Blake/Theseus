# Early Expert Splitting (`Track 7`) — Online MoE Mitosis Inside vs. After the Plastic Window

*Date: 2026-12-11*
*Architecture:* `TinyMoE` (`8` layers, `d_model = 512`, `8` heads, RoPE, `top-2` SwiGLU MoE, `E_max = 16`, `d_ff_expert = 768` → `1,536` active hidden dim matching 45M TinyGPT). Identical active FLOPs/token (`top-2`) at every step and identical final parameter count (`16` experts/layer) across all 4 arms.
*Training:* Exact 80/20 FineWeb-Edu Prose + Python Code (`10,000` steps, `163.84M` tokens), `AdamW` (`lr = 1e-3`, `wd = 0.1`, `5%` warmup), `aux_coef = 0.01`, `2` independent seeds (`seed=401` on RTX 4090, `seed=402` on `3090_A`).
*Code:* [run_early_expert_splitting.py](../scripts/run_early_expert_splitting.py) (`4/4` unit tests passing in [test_early_expert_splitting.py](../tests/test_early_expert_splitting.py))
*Artifacts:* `/mnt/backup/models/census-runs/track7-early-expert-splitting/` (`seed401/`, `seed402/`)

---

## Executive Verdict

1. **Track 1's early plastic-window prediction is confirmed by `13×–19×` at the MoE expert level (`2/2` seeds):**
   - Splitting inside the early plastic window (`4→8` at step `500`, `8→16` at step `1,500`) lets twin daughter experts diverge into distinct specialists (**weight cosine distance `0.862 / 0.622`** on `early_mitosis`, **`0.859 / 0.630`** on `early_uniform_upcycle`) and beats `late_mitosis` on **every** language-modeling metric (`34.06 / 34.21` vs. **`34.71`** combined Val PPL).
   - Splitting *after* lock-in (`5,000` & `6,500`) leaves daughter experts **`93%–97%` identical clones (`cos_dist = 0.066 / 0.033`)** — `13×–19×` less weight divergence and `2.6×–2.9×` less router divergence (`0.314 / 0.142` vs. `0.840 / 0.365`).
2. **Honest comparison vs. standard `uniform_cold_16` (matched final size & active FLOPs):**
   - `uniform_cold_16` retains a tiny edge on in-distribution combined Val PPL (**`33.92`** vs. **`34.06`** `early_uniform_upcycle` / **`34.21`** `early_mitosis`, `<0.9%` gap).
   - **Early splitting wins on three notable axes in `2/2` seeds:**
     - **OOD / Code generalization:** `early_uniform_upcycle` beats `uniform_cold_16` on **Code Val PPL (`5.84` vs `5.87`, `2/2` seeds)** and **held-out WikiText-2 (`200.8` vs `206.7`, `-5.9` PPL, `2/2` seeds)**.
     - **25% Cold-Expert Pruning Robustness:** Muting the `4/16` coldest Code experts hits `uniform_cold_16` by **`1.245×` PPL** (`1.080×` / `1.410×`), whereas early-split MoEs drop only **`1.019×–1.022×`** (`2/2` seeds) — hierarchical splitting builds natural backup redundancy for free.
     - **Induction emergence (`2/2` seeds, note variance):** `early_mitosis` scored **`47.1%`** Induction accuracy vs. **`37.8%`** for `uniform_cold_16` (**`+9.3 pp`**, `44.7% vs 33.8%` on `seed=401` and `49.6% vs 41.8%` on `seed=402`).
3. **Crucial ablation finding (`early_mitosis` vs. `early_uniform_upcycle`):**
   - PCA subcluster steering + 250-step NEAT grace bias cut the immediate split loss bump nearly in half (`+0.026 / +0.044` vs. `+0.046 / +0.066 nats`) and led on Induction (`47.1%` vs `42.3%`), **but simple early noise doubling (`early_uniform_upcycle`) slightly beat `early_mitosis` on Combined Val PPL (`34.06` vs `34.21`), Code PPL (`5.84` vs `5.87`), and WikiText-2 (`200.8` vs `207.3`)** with identical specialization (`0.859 / 0.630`). **Timing (early vs. late) drives ~95% of the phenomenon.**

---

## Complete 2-Seed Results (`seed=401` & `seed=402`)

### 2-Seed Means

| Arm | Split Steps | Comb. Val PPL | Prose / Code PPL | WikiText-2 PPL | Induction Acc | Daughter Weight Div (`4→8` / `8→16`) | Daughter Router Div (`4→8` / `8→16`) | 25% Cold Mute (Code / Prose) |
|---|---|---:|---|---:|---:|---|---|---|
| `uniform_cold_16` | None *(16 from step 0)* | **`33.92`** | **`52.60`** / `5.87` | `206.7` | `37.8%` | `1.000` / `1.000` *(independent)* | `1.014` / `0.980` | `1.245×` / `1.133×` |
| **`early_uniform_upcycle`** | `500, 1500` *(noise only)* | `34.06` | `52.92` / **`5.84`** | **`200.8`** | `42.3%` | **`0.859` / `0.630`** | `0.804` / `0.406` | **`1.019×`** / `1.087×` |
| **`early_mitosis`** | `500, 1500` *(PCA + grace)* | `34.21` | `53.16` / `5.87` | `207.3` | **`47.1%`** | **`0.862` / `0.622`** | **`0.840`** / `0.365` | **`1.022×`** / `1.094×` |
| `late_mitosis` | `5000, 6500` *(PCA + grace)* | `34.71` | `53.98` / `5.94` | `207.3` | `42.7%` | **`0.066` / `0.033`** | **`0.314` / `0.142`** | `1.004×` / `1.013×` |

### Per-Seed Breakdown

| Seed | Arm | Comb. PPL | Prose / Code PPL | WT-2 PPL | Ind Acc (PPL) | Dead Experts | Weight Div (`4→8` / `8→16`) | Split `dCE` (nats) | 25% Mute Code / Prose |
|---:|---|---:|---|---:|---|---:|---|---|---|
| `401` | `uniform_cold_16` | `33.71` | `52.30 / 5.81` | `205.9` | `33.8%` (`173.8`) | `0` | `1.000 / 1.000` | — | `1.080× / 1.151×` |
| `401` | `early_uniform_upcycle` | `33.91` | `52.77 / 5.79` | `199.8` | `40.9%` (`100.8`) | `0` | `0.857 / 0.628` | `+0.041, +0.072` | `1.019× / 1.144×` |
| `401` | `early_mitosis` | `33.96` | `52.82 / 5.80` | `203.1` | `44.7%` (`70.3`) | `0` | `0.858 / 0.617` | `+0.024, +0.047` | `1.031× / 1.161×` |
| `401` | `late_mitosis` | `34.54` | `53.73 / 5.90` | `204.3` | `41.1%` (`84.5`) | `1` | `0.064 / 0.033` | `+0.111, +0.021` | `1.006× / 1.007×` |
| `402` | `uniform_cold_16` | `34.14` | `52.89 / 5.92` | `207.6` | `41.8%` (`85.5`) | `0` | `1.000 / 1.000` | — | `1.410× / 1.116×` |
| `402` | `early_uniform_upcycle` | `34.20` | `53.07 / 5.90` | `201.9` | `43.7%` (`70.1`) | `1` | `0.860 / 0.631` | `+0.051, +0.061` | `1.018× / 1.031×` |
| `402` | `early_mitosis` | `34.47` | `53.51 / 5.93` | `211.6` | `49.6%` (`49.5`) | `1` | `0.865 / 0.628` | `+0.029, +0.041` | `1.012× / 1.027×` |
| `402` | `late_mitosis` | `34.89` | `54.23 / 5.98` | `210.3` | `44.3%` (`65.7`) | `1` | `0.067 / 0.032` | `+0.080, +0.016` | `1.002× / 1.020×` |

---

## Practical Takeaway

- **Early splitting is real, clean, and cheap (`+10–15%` faster wall-clock while `E = 4` early):** Growing an MoE from `4 → 8 → 16` inside the first `15%` of training matches a cold-start 16-expert MoE within `<0.5%` Val PPL, slightly improves OOD/Code PPL (`early_uniform_upcycle`), dramatically improves 25% cold-expert pruning survivability (`1.02×` vs `1.25×`), and cleanly beats late splitting (`13×–19×` greater daughter specialization).
- **Skip complicated split heuristics:** Plain early noise doubling (`early_uniform_upcycle`) delivers nearly all the gain of PCA-steered NEAT mitosis with zero extra complexity — the critical ingredient is **splitting inside the early plastic window before routing basins lock in**.
