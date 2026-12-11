# Phase 2b — `45M` 3-Seed AdamW vs. Muon + SGD & Module Swappability

*Date: 2026-12-10 | Repo: `theseus` | Model: `TinyGPT` (`46.72M` total / `20.99M` non-embedding, `8` layers × `8` heads = `64` heads, `d_model = 512`, `mlp_ratio = 3`, RoPE, tied embeddings) | Budget: `163.84M` tokens (`10,000` steps × `16,384` tok/step), checkpoints `0, 500, 1000, 2500, 5000, 7500, 10000` | Hardware: physical GPU 1 (`NVIDIA GeForce RTX 4090`, `CUDA_VISIBLE_DEVICES=1`, peak VRAM **`3.74–3.93 GB`**, strictly `<= 5 GB` on local RTX 4090) | Artifacts: `/mnt/backup/models/census-runs/phase2b-45m/{phase2b_multiseed_summary.json,swappability/phase2b_swappability_summary.json}`.*

---

## Direct Answer to the Core Question

> **Question:** *Does the task or the optimizer determine whether a circuit lands in the **essential** (single point of failure) vs. **backup-group** (redundant group) regime — and when in training do individual heads lock in their roles and become interchangeable?*

1. **The *task* — not the optimizer — determines the broad regime across all 3 seeds and all 3 optimizers (`AdamW`, `Muon`, `SGD + momentum`):**
   - **General Prose (`WikiText-2`):** Lands in a **`0`-essential, backup-group + distributed** regime across **`3/3` AdamW seeds (`0.00 ± 0.00`)**, **`2/3` Muon seeds (`0.33 ± 0.58`, at most 1 head in `seed=103`)**, and **`SGD + momentum` (`0` essential, `1` backup group of `2` members at `val_loss = 4.773`)**.
   - **Induction (`[BOS + A + A]`):** Consistently lands in a **hybrid essential + backup-group** regime for every passing run — **`2.33 ± 0.58`** essential heads and **`2.00 ± 1.00`** backup groups (`6.00 ± 3.61` members) in AdamW; **`3.67 ± 0.58`** essential heads and **`2.00 ± 1.00`** backup groups (`7.33 ± 4.04` members) in Muon. First-order `SGD + momentum` (`val_loss = 4.773`) did not yet clear the Step 0 `SNR >= 10` gate on Induction within `163.84M` tokens.
2. **The *optimizer* systematically shapes backup-group scale, crystallization speed, and layer placement across seeds:**
   - **Muon builds `~2.4×` larger Prose backup groups at matched validation loss (`> 6 SD` gap across `n = 3` seeds):** At matched FineWeb validation loss (`val ~ 4.02–4.08`), Muon wires **`6.33 ± 0.58`** heads into verified Prose backup groups vs. AdamW's **`2.67 ± 0.58`**, while minimal Prose skeleton size stays virtually tied (`38.3 ± 2.9` vs. `37.0 ± 1.7`).
   - **Muon emerges `2×` earlier (`3/3` seeds pass Prose `SNR >= 10` at step `500`, `2/3` pass Induction at step `500`, vs. `0/3` AdamW seeds at step `500`)** and consistently anchors **`11 / 11` (`100%`)** of its final Induction essential heads across all 3 seeds inside early layers **`L0–L3`**, whereas AdamW scatters them across `L1–L6`.
   - **Multi-seed confirmation of `MAP-Elites` over Greedy LOO on Induction:** Across `n = 3` AdamW seeds, `MAP-Elites` `m*` holds **`94.8%–96.7%`** on unseen Batch B at steps `5,000–10,000`, outperforming Greedy single-head LOO (`17.3%–41.9%`) by **`+54.8` to `+78.4 pp`**.
3. **Individual heads lock into interchangeable functional roles remarkably early (`k = 1,000–2,500`, i.e., `10%–25%` of training):**
   - Forking twin branches from Phase 2 (`seed = 20261209`) at `k = 500, 1000, 2500, 5000` with an independent shuffled batch order and training to step `10,000` shows sharp role lock-in right around the `SNR >= 10` emergence window (`step 1,000`):
     - Swapping an **essential Induction head** from the twin into the parent retains **`93.3%`** (`AdamW`) / **`90.8%`** (`Muon`) at `k = 1,000`, **`98.5%`** / **`97.6%`** at `k = 2,500`, and **`99.4%`** / **`99.5%`** at `k = 5,000` — compared to **`67.5%`** (`AdamW`) / **`54.2%`** (`Muon`) under mean ablation and **`75%–89%`** under random same-layer head swaps.
     - Even swapping an **entire 8-head attention layer** between twins retains **`92.3%` (`AdamW`) / `91.8%` (`Muon`)** on Induction and **`97.4%` / `95.9%`** on Prose by `k = 2,500` (`96.8%–99.1%` by `k = 5,000`).

---

## 1. Multi-Seed (`n = 3`) + `SGD + Momentum` Training & Regime Census

We matched Phase 2's exact architecture (`TinyGPT`, `46.72M`), token budget (`163.84M` tokens), cosine schedule (`5%` warmup, `10%` floor), and `Theseus` census (`search_budget = 1600`, `knockout_budget = 48`, `min_snr = 10.0`, shared fixed Batch A / Batch B / `10` noise splits):
- **Additional seeds (`seed = 102`, `seed = 103`):** Independent weight initialization and shuffled `FineWeb-Edu` sequence order shared identically between AdamW and Muon within each seed (`peak VRAM = 3.93 GB` AdamW, `3.85 GB` Muon). Combining with Phase 2's `seed = 20261209` yields `n = 3` seeds per optimizer.
- **3rd optimizer (`SGD + momentum`, `seed = 20261209`):** Identical initialization and sequential batch stream as Phase 2 (`momentum = 0.9`, `nesterov = True`, `wd = 1e-4` on 2D weights, `peak VRAM = 3.74 GB`). A 120-step pilot over `{0.1, 0.3, 0.8}` selected `lr = 0.1` (`val_loss@120 = 7.62`, lowest and non-divergent), converging to final `val_loss = 4.7732` (`PPL = 118.3`).

![Phase 2b Multi-Seed Trajectories Over Tokens](figures/phase2b_fig1_multiseed_trajectories.png)

![Phase 2b Matched-Token vs Matched-Validation-Loss Comparison](figures/phase2b_fig2_matched_loss_comparison.png)

### A. Matched Tokens (`163.84M` Tokens, Step `10,000`, Mean ± SD)

| Optimizer | Seeds (`n`) | FineWeb Val Loss | Task | Passing Seeds | Verified Essential | Verified Backup Groups (Members) | Minimal Skeleton $|m^*|$ ($R_B$) | Greedy LOO at $k^*$ ($R_B$) | Verified Unused |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **AdamW** | `3` | `4.028 ± 0.095` | **Induction** | `3/3` | **`2.33 ± 0.58`** | `2.00 ± 1.00` (**`6.00 ± 3.61`**) | `13.3 ± 3.1` (`96.7%`) | `41.9%` | `48.0 ± 4.0` |
| **Muon** | `3` | `3.960 ± 0.064` | **Induction** | `3/3` | **`3.67 ± 0.58`** | `2.00 ± 1.00` (**`7.33 ± 4.04`**) | `14.7 ± 1.2` (`95.1%`) | `92.4%` | `47.7 ± 2.3` |
| **SGD+mom** | `1` | `4.773` | **Induction** | `0/1` | *Skipped (`SNR = -9.5×`)* | — | — | — | — |
| **AdamW** | `3` | `4.028 ± 0.095` | **Prose** | `3/3` | **`0.00 ± 0.00`** | `1.00 ± 0.00` (**`3.00 ± 1.00`**) | `37.7 ± 2.5` (`94.3%`) | `93.4%` | `26.3 ± 2.5` |
| **Muon** | `3` | `3.960 ± 0.064` | **Prose** | `3/3` | **`0.33 ± 0.58`** | `1.33 ± 0.58` (**`5.00 ± 2.00`**) | `38.3 ± 2.9` (`93.6%`) | `93.3%` | `25.7 ± 2.9` |
| **SGD+mom** | `1` | `4.773` | **Prose** | `1/1` | **`0`** | `1` (**`2`**) | `7` (`95.5%`) | `95.0%` | `57` |

### B. Matched Validation Loss (Closest Checkpoint per Seed to AdamW Mean Final `4.028`, Mean ± SD)

| Optimizer | Picked Checkpoints (by Seed) | Matched Val Loss | Task | Verified Essential | Backup-Group Members | Minimal $|m^*|$ |
|---|---|---:|---|---:|---:|---:|
| **AdamW (`n=3`)** | `102`: `7500`, `103`: `7500`, `20261209`: `10000` | `4.081 ± 0.049` | **Induction** | `3.00 ± 1.00` | `5.67 ± 3.21` | `12.3 ± 2.1` |
| **Muon (`n=3`)** | `102`: `7500`, `103`: `7500`, `20261209`: `10000` | `4.019 ± 0.013` | **Induction** | `3.33 ± 0.58` | `4.67 ± 2.89` | `14.7 ± 1.2` |
| **AdamW (`n=3`)** | `102`: `7500`, `103`: `7500`, `20261209`: `10000` | `4.081 ± 0.049` | **Prose** | **`0.00 ± 0.00`** | **`2.67 ± 0.58`** | `37.0 ± 1.7` |
| **Muon (`n=3`)** | `102`: `7500`, `103`: `7500`, `20261209`: `10000` | `4.019 ± 0.013` | **Prose** | **`0.33 ± 0.58`** | **`6.33 ± 0.58`** | `38.3 ± 2.9` |
| **SGD+mom (`n=1`)** | `20261209`: `10000` (matches AdamW `step 2500` `val=4.765`) | `4.773` | **Prose** | **`0`** | **`2`** | `7` |

### C. Per-Seed Final-Checkpoint Head Identities (Step `10,000`)

- **AdamW Induction essential heads:** `seed=20261209`: `{L2H4, L6H0, L6H4}` | `seed=102`: `{L1H3, L1H6}` | `seed=103`: `{L3H6, L4H0}`.
- **Muon Induction essential heads:** `seed=20261209`: `{L1H5, L2H3, L3H0, L3H2}` | `seed=102`: `{L0H4, L1H2, L2H6, L3H1}` | `seed=103`: `{L0H2, L1H6, L3H3}` (**`11/11` in `L0–L3`**!).
- **Prose backup groups (final):** AdamW always forms a single Layer-0 backup group (`k = 2, 4, 3`), whereas Muon consistently spans `L0–L2` (`k = 7` in `20261209`, `k = 3` in `102`, `k = 3 + 2` across `L0` & `L1` in `103`), and SGD forms a single Layer-0 pair (`{L0H3, L0H6}`).

---

## 2. Module Swappability (Head-Level Mode Connectivity)

From Phase 2's `seed = 20261209` checkpoints at `k = 500, 1000, 2500, 5000`, we forked independent twin branches (fresh optimizer state + permuted batch stream) and trained each twin to step `10,000` for both AdamW (`twin val = 3.999–4.057` vs. parent `4.137`) and Muon (`twin val = 3.921–3.964` vs. parent `4.034`). We then swapped individual heads (exact Q/K/V row slices and O column slices, unit-tested in `tests/test_swap_and_sgd.py`) and full 8-head attention layers from each twin into the parent on unseen **Batch B**, directly comparing against mean ablation and 20× random mismatched-head swap controls:

![Phase 2b Module Swappability vs Fork Step](figures/phase2b_fig3_swappability.png)

### Complete Held-Out Batch B Swappability Table

| Opt & Task | Fork Step $k$ | All 64 Heads Swap | Active Heads Swap (vs. Ablate) | Essential Heads Swap (vs. Ablate) | Backup-Group Heads Swap (vs. Ablate) | Full Layer Swap Mean / Min (vs. Ablate) | Random Same-Layer Control | Random Any-Head Control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AdamW — Induction** | `500` | `98.3%` | `92.3%` (`87.0%`) | `83.6%` (`67.5%`) | `93.9%` (`86.2%`) | `79.4%` / `19.0%` (`67.2%`) | `86.4%` | `79.0%` |
| **AdamW — Induction** | `1000` | `99.0%` | `95.5%` (`87.0%`) | **`93.3%`** (`67.5%`) | `97.2%` (`86.2%`) | `86.7%` / `28.7%` (`67.2%`) | `83.3%` | `76.6%` |
| **AdamW — Induction** | `2500` | `99.6%` | `98.1%` (`87.0%`) | **`98.5%`** (`67.5%`) | `98.9%` (`86.2%`) | **`92.3%`** / `47.9%` (`67.2%`) | `89.6%` | `81.3%` |
| **AdamW — Induction** | `5000` | `99.9%` | `99.3%` (`87.0%`) | **`99.4%`** (`67.5%`) | `99.4%` (`86.2%`) | **`96.8%`** / `78.0%` (`67.2%`) | `84.7%` | `77.8%` |
| **Muon — Induction** | `500` | `95.9%` | `86.5%` (`81.8%`) | `73.2%` (`54.2%`) | `94.1%` (`91.7%`) | `63.7%` / `12.3%` (`54.1%`) | `68.1%` | `54.9%` |
| **Muon — Induction** | `1000` | `97.7%` | `92.5%` (`81.8%`) | **`90.8%`** (`54.2%`) | `97.1%` (`91.7%`) | `81.8%` / `28.7%` (`54.1%`) | `81.2%` | `64.3%` |
| **Muon — Induction** | `2500` | `99.0%` | `97.0%` (`81.8%`) | **`97.6%`** (`54.2%`) | `99.5%` (`91.7%`) | **`91.8%`** / `54.6%` (`54.1%`) | `75.3%` | `51.9%` |
| **Muon — Induction** | `5000` | `99.8%` | `99.6%` (`81.8%`) | **`99.5%`** (`54.2%`) | `100.1%` (`91.7%`) | **`97.5%`** / `87.0%` (`54.1%`) | `78.9%` | `58.1%` |
| **AdamW — Prose** | `500` | `99.6%` | `99.4%` (`98.9%`) | — (`0` ess) | `97.5%` (`88.5%`) | `93.6%` / `62.3%` (`87.0%`) | `99.1%` | `99.0%` |
| **AdamW — Prose** | `1000` | `99.8%` | `99.6%` (`98.9%`) | — (`0` ess) | `97.8%` (`88.5%`) | `95.4%` / `68.9%` (`87.0%`) | `98.0%` | `96.3%` |
| **AdamW — Prose** | `2500` | `99.9%` | `99.8%` (`98.9%`) | — (`0` ess) | `98.9%` (`88.5%`) | **`97.4%`** / `80.5%` (`87.0%`) | `99.0%` | `98.6%` |
| **AdamW — Prose** | `5000` | `100.0%` | `99.9%` (`98.9%`) | — (`0` ess) | `99.5%` (`88.5%`) | **`99.1%`** / `93.6%` (`87.0%`) | `98.5%` | `98.0%` |
| **Muon — Prose** | `500` | `98.7%` | `98.2%` (`98.3%`) | — (`0` ess) | `94.4%` (`94.1%`) | `84.3%` / `17.5%` (`73.4%`) | `97.3%` | `95.6%` |
| **Muon — Prose** | `1000` | `99.2%` | `98.8%` (`98.3%`) | — (`0` ess) | `95.9%` (`94.1%`) | `90.8%` / `44.9%` (`73.4%`) | `97.2%` | `92.6%` |
| **Muon — Prose** | `2500` | `99.7%` | `99.5%` (`98.3%`) | — (`0` ess) | `98.4%` (`94.1%`) | **`95.9%`** / `74.3%` (`73.4%`) | `97.0%` | `95.7%` |
| **Muon — Prose** | `5000` | `99.9%` | `99.9%` (`98.3%`) | — (`0` ess) | `99.6%` (`94.1%`) | **`99.1%`** / `95.0%` (`73.4%`) | `97.9%` | `96.6%` |

### Key Swappability Findings
1. **Sharp lock-in right at `k = 1,000` (`10%` of training):** Between `k = 500` and `k = 1,000` — the exact window where Induction crosses `SNR >= 10` — essential-head swap retention jumps `+9.7 pp` in AdamW (`83.6% -> 93.3%`) and `+17.6 pp` in Muon (`73.2% -> 90.8%`), cleanly separating from both mean ablation (`67.5%` / `54.2%`) and random same-layer swaps (`83.3%` / `81.2%`).
2. **Higher early plasticity in Muon, identical late lock-in:** At `k = 500`, Muon's orthogonalized updates remain noticeably more plastic (`73.2%` essential head swap, `63.7%` Induction layer swap, `84.3%` Prose layer swap vs. AdamW's `83.6%`, `79.4%`, `93.6%`), yet by `k = 5,000` Muon matches or slightly edges out AdamW (`99.5%` vs. `99.4%` essential head swap; `97.5%` vs. `96.8%` Induction layer swap; `95.0%` vs. `93.6%` worst-layer Prose swap).
3. **Practical implication for modular grafting:** Any two specialist branches diverged after early pretraining (`>= 25%` of pretraining tokens) sit in the same head-aligned basin and can hot-swap individual essential heads (`>= 97.6%`) or entire attention layers (`>= 91.8%` Induction / `>= 95.9%` Prose) with zero retraining.

---

## 3. Honest Caveats

1. **Data-order nuance between `seed = 20261209` and `seed = 102, 103`:** Phase 2's `seed = 20261209` read `FineWeb-Edu` sequentially (`val = 4.137` AdamW / `4.034` Muon), whereas `seed = 102, 103` and the twin forks used permuted `FineWeb-Edu` sequences (`val = 3.973` AdamW / `3.923` Muon), which slightly improves validation loss by breaking document correlation. Within every seed, AdamW and Muon still share identical initialization and identical batch order, and the matched-loss comparison (`seed 102/103` step `7,500` + `seed 20261209` step `10,000`) controls for loss directly.
2. **Fresh optimizer state on twin forks:** Phase 2 checkpoints saved model weights only (not optimizer moments), so twins re-initialized momentum/second-moment buffers at `k` while resuming the exact `step / 10,000` cosine LR schedule; this slightly increases post-fork divergence relative to a saved-optimizer fork, making the high observed swap retentions (`93%–99.5%`) a conservative lower bound on head-level mode connectivity.
3. **SGD convergence ceiling:** First-order `SGD + momentum` (`lr = 0.1`, `val = 4.773`) converges significantly slower on Transformers than AdamW/Muon, so its `0`-essential Prose finding is matched to early AdamW (`step 2,500`, `val = 4.765`), while its Induction regime at matched `val ~ 4.0` remains untested without a longer token budget.
