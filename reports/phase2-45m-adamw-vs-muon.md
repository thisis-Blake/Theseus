# Phase 2 — When Do Keystones & Backup Guilds Crystallize? `45M` AdamW vs. Muon Over Training

*Date: 2026-12-09 | Repo: `theseus` | Model: `TinyGPT` (`46.72M` total / `20.99M` non-embedding, `8` layers × `8` heads = `64` heads, `d_model = 512`, `d_head = 64`, `mlp_ratio = 3`, RoPE, tied `wte`/`lm_head`, zero biases) | Data: `FineWeb-Edu` (`sample-10BT`), identical init (`seed = 20261209`) & identical micro-batch order (`163.84M` tokens = `10,000` steps × `16,384` tok/step) | Hardware: physical GPU 1 (`NVIDIA GeForce RTX 4090`, `CUDA_VISIBLE_DEVICES=1`, peak VRAM `3.93 GB` AdamW / `3.85 GB` Muon) | Artifacts: `/mnt/backup/models/census-runs/phase2-45m/{training_summary.json,phase2_census_summary.json}`.*

---

## Pre-Registered Question & Direct Answer

> **Pre-registered question:** *Does the task or the optimizer (AdamW vs. Muon) determine whether a circuit lands in the keystone regime vs. the backup-guild regime — and when during training do keystones and backup guilds crystallize?*

**Short, plain-English answer:**

1. **The *task* — not the optimizer — decides the broad ecological regime:**
   - **General Prose (`WikiText-2`) lands in a pure `0`-Keystone, Backup-Guild + Distributed regime for *both* optimizers at every single passing checkpoint** (`0/5` passing checkpoints have any Keystone in AdamW; `0/6` in Muon).
   - **Induction (`[BOS + A + A]`) lands in a hybrid Keystone + Backup-Guild regime for *both* optimizers** across `16.4M–163.8M` tokens (`2–5` verified Keystones in AdamW; `4–7` in Muon), with **both** showing a mid-training Keystone surge followed by partial de-keystoning (`5 → 3` in AdamW; `7 → 4` in Muon) as backup heads mature.
2. **The *optimizer* strongly shapes *when* circuits crystallize, *which layers* they occupy, and *how large* the Prose backup guild grows — even at exact matched validation loss:**
   - **Faster crystallization under Muon:** Muon clears the Step 0 `SNR >= 10` Prose gate `2×` earlier (`8.19M` tokens, `val = 5.57` vs. AdamW `16.38M` tokens, `val = 5.38`), reaches `1.4×` higher final Induction accuracy (`67.8%` vs. `48.2%` at `163.84M` tokens), and hits lower final FineWeb validation loss (`4.034` vs. `4.137`).
   - **Exact matched-loss tie on Prose sparsity, `3×` gap on Prose guild scale:** Comparing **Muon at step `7,500` (`122.9M` tok, `val_loss = 4.1384`)** directly against **AdamW at step `10,000` (`163.8M` tok, `val_loss = 4.1373`)**, both models need the **exact same `35 / 64` minimal Prose heads** and leave the **exact same `29 / 64` heads simultaneously unused**. Yet **Muon weaves `6` heads into a single cross-layer Prose backup guild** (`L0H3, L0H4, L0H5, L0H6, L1H5, L2H3`, `-233.9 pp` joint drop, `+220.5 pp` conditional synergy, `20/20` wins; growing to `k = 7` at `163.8M` tokens), whereas **AdamW keeps a compact 2-head Layer-0 guild** (`L0H0, L0H5`, `-38.6 pp` joint drop, `+16.9 pp` conditional synergy, `20/20` wins).
   - **Zero Keystone identity overlap despite identical initialization & data order:** Starting from the exact same weights and seeing the exact same batches in the exact same order, AdamW locks its final Induction Keystones into **deep layers** (`L2H4, L6H0, L6H4`), whereas Muon locks its final Induction Keystones into **early-to-mid layers** (`L1H5, L2H3, L3H0, L3H2`) — **`0 / 7` shared Keystones**.
   - **Where AdamW and Muon tie:** Final Prose minimal skeleton size (`35` vs. `35`), final Prose unused head count (`29` vs. `29`), Prose Keystone count (`0` vs. `0` throughout), Induction verified guild count at step `10,000` (`1` vs. `1`), and cross-task Induction–Prose active overlap (`Jaccard = 0.343` vs. `0.351`) are virtually tied.

---

## 1. Matched Training Setup & Step 0 `SNR >= 10` Emergence Thresholds

Both runs initialized from the exact same `TinyGPT` weights (`46.72M` params, `8L × 8H = 64` heads, RoPE) and read identical `FineWeb-Edu` micro-batches (`micro_batch = 16`, `grad_accum = 4`, `seq_len = 256` $\to$ `16,384` tokens/step, `10,000` steps = `163.84M` tokens) with `5%` linear warmup and cosine decay to `10%` peak LR:

- **AdamW:** `lr = 1e-3`, `betas = (0.9, 0.95)`, `wd = 0.1` (2D weights only), `15.4 min`, `177.8k tok/s`, peak VRAM **`3.93 GB`**, final FineWeb val loss **`4.1373`** (`PPL 62.6`).
- **Muon:** `lr = 2e-2` (5-step Newton-Schulz, Nesterov `0.95`, `wd = 0.01` on all 48 2D block weight matrices) + aux `AdamW` (`lr = 1e-3`, `wd = 0.01` on embeddings/lm_head/LayerNorms), `16.8 min`, `162.9k tok/s`, peak VRAM **`3.85 GB`**, final FineWeb val loss **`4.0336`** (`PPL 56.5`).

Checkpoints were saved at 7 log-spaced fractions (`0%, 5%, 10%, 25%, 50%, 75%, 100%` $\to$ steps `0, 500, 1000, 2500, 5000, 7500, 10000`). At every checkpoint we calibrated per-head mean activations on disjoint WikiText-2 `train` chunks and enforced the strict **Step 0 `SNR >= 10` Noise-Floor Gate** across 10 disjoint batches before running Stage 1/2:

| Optimizer | Task | Skipped Checkpoints (`SNR < 10`) | First Passing Checkpoint (`SNR >= 10`) | Final Checkpoint (`163.84M` tok) |
|---|---|---|---|---|
| **AdamW** | **Induction** | Step `0` (`-0.2×`), Step `500` (`2.6×`) | **Step `1,000` (`16.38M` tok, `val = 5.382`)** — `SNR = 35.9×` (`0.0%` acc; log-prob shift only) | `SNR = 148.2×`, **`48.2%`** acc (`-4.00` nats) |
| **AdamW** | **Prose** | Step `0` (`1.8×`), Step `500` (`7.5×`) | **Step `1,000` (`16.38M` tok, `val = 5.382`)** — `SNR = 19.1×` (`CE = 6.99`) | `SNR = 58.4×`, `CE = 5.55` (`PPL 257.0`) |
| **Muon** | **Induction** | Step `0` (`-0.2×`), Step `500` (`8.6×`) | **Step `1,000` (`16.38M` tok, `val = 5.028`)** — `SNR = 60.1×` (`6.8%` acc) | `SNR = 211.6×`, **`67.8%`** acc (`-2.71` nats) |
| **Muon** | **Prose** | Step `0` (`1.8×`) | **Step `500` (`8.19M` tok, `val = 5.572`)** — `SNR = 15.1×` (`CE = 7.01`) | `SNR = 34.3×`, `CE = 5.37` (`PPL 214.4`) |

---

## 2. Redundancy & Crystallization Over Training (Tokens & Matched Validation Loss)

![Redundancy Over Training Tokens: AdamW vs. Muon](figures/phase2_fig1_redundancy_vs_tokens.png)

![Redundancy Over Matched Validation Loss: AdamW vs. Muon](figures/phase2_fig1b_redundancy_vs_valloss.png)

### Complete Checkpoint-by-Checkpoint Census Table (Verified Held-Out Batch B)

#### A. Induction (`[BOS + A + A]`, `64` Total Heads)

| Opt | Step (`M` tok) | FineWeb Val | Intact Acc / SNR | Minimal $|m^*|$ (Batch B $R_B$) | Greedy LOO at $k^*$ ($R_B$ / `>=95%` $k$) | Random at $k^*$ ($R_B$ / `>=95%` $k$) | Verified Keystones (Batch B) | Verified Guilds (Members / Sizes) | Verified Unused ($R_B$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AdamW** | `1000` (`16.4M`) | `5.382` | `0.0%` / `35.9×` | `6` (`92.2%`) | `20.0%` / `k=52` | `59.2%` / `k=22` | **2** (`L6H0, L6H4`) | **0** (`0`) | `58` (`92.2%`) |
| **AdamW** | `2500` (`41.0M`) | `4.765` | `8.5%` / `66.7×` | `5` (`98.5%`) | `98.5%` / `k=5` | `4.8%` / `k=21` | **3** (`L0H5, L6H0, L6H4`) | **1** (`3`: `{3}`) | `58` (`102.0%`) |
| **AdamW** | `5000` (`81.9M`) | `4.419` | `33.0%` / `108.5×` | `8` (`94.9%`) | `38.5%` / `k=38` | `3.9%` / `k=29` | **5** (`L0H5, L2H4, L2H7, L6H0, L6H4`) | **2** (`7`: `{2, 5}`) | `52` (`115.7%`) |
| **AdamW** | `7500` (`122.9M`) | `4.239` | `41.1%` / `152.4×` | `10` (`95.2%`) | `27.9%` / `k=25` | `3.1%` / `k=37` | **3** (`L2H4, L6H0, L6H4`) | **2** (`7`: `{2, 5}`) | `52` (`102.7%`) |
| **AdamW** | `10000` (`163.8M`) | **`4.137`** | `48.2%` / `148.2×` | **`10`** (`95.5%`) | `60.7%` / `k=16` | `22.4%` / `k=35` | **3** (`L2H4, L6H0, L6H4`) | **1** (`2`: `{2}`) | `52` (`96.9%`) |
| **Muon** | `1000` (`16.4M`) | `5.028` | `6.8%` / `60.1×` | `8` (`98.5%`) | `45.1%` / `k=9` | `26.5%` / `k=27` | **6** (`L1H5, L2H3, L3H0, L3H2, L4H3, L4H7`) | **1** (`4`: `{4}`) | `54` (`123.4%`) |
| **Muon** | `2500` (`41.0M`) | `4.610` | `39.6%` / `136.3×` | `13` (`94.6%`) | `104.6%` / `k=12` | `12.2%` / `k=34` | **7** (`+L5H0`) | **1** (`3`: `{3}`) | `50` (`103.9%`) |
| **Muon** | `5000` (`81.9M`) | `4.324` | `52.5%` / `193.0×` | `13` (`98.2%`) | `96.7%` / `k=13` | `11.9%` / `k=46` | **5** (`L1H5, L2H3, L3H0, L3H2, L4H3`) | **1** (`4`: `{4}`) | `51` (`98.2%`) |
| **Muon** | `7500` (`122.9M`) | **`4.138`** | `58.7%` / `231.8×` | **`13`** (`93.5%`) | `91.6%` / `k=14` | `6.2%` / `k=42` | **5** (`L1H5, L2H3, L3H0, L3H2, L4H3`) | **1** (`4`: `{4}`) | `51` (`93.5%`) |
| **Muon** | `10000` (`163.8M`) | `4.034` | `67.8%` / `211.6×` | **`14`** (`95.1%`) | `86.5%` / `k=18` | `6.3%` / `k=44` | **4** (`L1H5, L2H3, L3H0, L3H2`) | **1** (`3`: `{3}`) | `49` (`96.5%`) |

#### B. General Prose (`WikiText-2`, `64` Total Heads) & Cross-Task Overlap

| Opt | Step (`M` tok) | FineWeb Val | WikiText CE / SNR | Minimal $|m^*|$ (Batch B $R_B$) | Greedy LOO at $k^*$ ($R_B$ / `>=95%` $k$) | Random at $k^*$ ($R_B$ / `>=95%` $k$) | Verified Keystones | Verified Guilds (Members / Sizes) | Verified Unused ($R_B$) | Ind∩Pro Active (Jaccard) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AdamW** | `1000` (`16.4M`) | `5.382` | `6.99` / `19.1×` | `28` (`95.8%`) | `95.5%` / `k=27` | `90.2%` / `k=38` | **0** | **1** (`4`: `{4}`) | `34` (`96.8%`) | `5` (`0.161`) |
| **AdamW** | `2500` (`41.0M`) | `4.765` | `6.22` / `28.9×` | `25` (`93.9%`) | `92.1%` / `k=29` | `79.4%` / `k=40` | **0** | **1** (`2`: `{2}`) | `39` (`93.9%`) | `6` (`0.240`) |
| **AdamW** | `5000` (`81.9M`) | `4.419` | `5.82` / `47.4×` | `27` (`94.5%`) | `94.0%` / `k=32` | `82.5%` / `k=38` | **0** | **1** (`3`: `{3}`) | `37` (`94.5%`) | `11` (`0.393`) |
| **AdamW** | `7500` (`122.9M`) | `4.239` | `5.63` / `47.8×` | `31` (`94.0%`) | `90.4%` / `k=40` | `83.3%` / `k=44` | **0** | **1** (`2`: `{2}`) | `33` (`94.0%`) | `11` (`0.344`) |
| **AdamW** | `10000` (`163.8M`) | **`4.137`** | `5.55` / `58.4×` | **`35`** (`94.8%`) | `93.4%` / `k=37` | `90.5%` / `k=45` | **0** | **1** (`2`: `{2}`) | **`29`** (`94.8%`) | `12` (`0.343`) |
| **Muon** | `500` (`8.2M`) | `5.572` | `7.01` / `15.1×` | `15` (`96.5%`) | `96.0%` / `k=18` | `76.0%` / `k=35` | **0** | **0** (`0`) | `49` (`96.5%`) | *— (Ind skipped)* |
| **Muon** | `1000` (`16.4M`) | `5.028` | `6.48` / `19.9×` | `20` (`92.5%`) | `96.7%` / `k=18` | `68.2%` / `k=43` | **0** | **2** (`7`: `{2, 5}`) | `41` (`95.0%`) | `10` (`0.435`) |
| **Muon** | `2500` (`41.0M`) | `4.610` | `6.02` / `25.9×` | `34` (`94.4%`) | `95.0%` / `k=32` | `80.6%` / `k=42` | **0** | **2** (`6`: `{2, 4}`) | `29` (`94.9%`) | `12` (`0.324`) |
| **Muon** | `5000` (`81.9M`) | `4.324` | `5.71` / `36.8×` | `36` (`94.3%`) | `95.7%` / `k=33` | `83.1%` / `k=47` | **0** | **2** (`5`: `{2, 3}`) | `28` (`94.3%`) | `11` (`0.289`) |
| **Muon** | `7500` (`122.9M`) | **`4.138`** | `5.47` / `34.5×` | **`35`** (`93.8%`) | `94.3%` / `k=34` | `84.2%` / `k=47` | **0** | **1** (`6`: `{6}`) | **`29`** (`93.8%`) | `13` (`0.371`) |
| **Muon** | `10000` (`163.8M`) | `4.034` | `5.37` / `34.3×` | **`35`** (`93.8%`) | `94.1%` / `k=36` | `71.5%` / `k=47` | **0** | **1** (`7`: `{7}`) | **`29`** (`93.8%`) | `13` (`0.351`) |

### Three Key Developmental Patterns Observed Across Training

1. **Keystone-to-Backup-Guild transitions happen directly inside individual heads:**
   - In **AdamW Induction**, `L0H5` starts as a high-impact **Keystone** at steps `2,500` (`-48.9 pp`) and `5,000` (`-28.2 pp`), then **de-keystones** by step `7,500` as it merges into a 5-head Layer-0 backup guild (`L0H2, L0H3, L0H5, L0H6, L0H7`, `-115.2 pp` joint drop, `+83.0 pp` conditional synergy, `20/20` wins).
   - In **Muon Induction**, `L4H3` (`-16.3 pp`) and `L5H0` (`-9.0 pp`) begin as **Keystones** at step `2,500`, then by step `10,000` both **de-keystone** and join `L5H2` to form a verified 3-head backup guild (`{L4H3, L5H0, L5H2}`, `-33.6 pp` joint drop, `+22.8 pp` conditional synergy, `20/20` wins).
   - This explains how small, mid-training models (`46.7M`, `48%–68%` induction accuracy) still exhibit `3–4` Induction Keystones, whereas fully mature larger models (`GPT-2 small`, `124M`, `98%` induction accuracy) have de-keystoned Induction all the way down to `0` Keystones and a 7-head backup guild.
2. **Muon fuses early and mid-layer Prose backup guilds into a single cross-layer backbone:**
   - Between `16.4M` and `81.9M` tokens, Muon maintains **two** distinct Prose backup guilds: a Layer-0 cluster (`L0H3, L0H4, L0H5, ...`, `k = 3–5`) and a deeper cross-layer pair (`{L1H5, L2H3}`, the exact two heads that serve as Muon's primary Induction Keystones).
   - By `122.9M` and `163.8M` tokens, those two guilds merge into a **`k = 6–7` cross-layer Prose guild** (`{L0H0, L0H3, L0H4, L0H5, L0H6, L1H5, L2H3}` at step `10,000`) whose joint knockout causes a massive **`-253.2 pp` collapse** (worse than all-heads-off mean ablation) even though no single member loses more than `9.6 pp` alone!
3. **Every Induction active head is shared with Prose (`IndOnly = 0–2`):**
   - Across both optimizers, `10–13` of the `12–15` non-unused Induction heads are simultaneously load-bearing on General Prose (`Jaccard = 0.343` AdamW vs. `0.351` Muon at step `10,000`), mirroring `GPT-2 small`'s shared core of universal sequence-processing heads.

---

## 3. Complete Held-Out Batch B Verification of All Keystones & Backup Guilds (Final & Matched-Loss Checkpoints)

Every verified Backup Guild below passed all three pre-registered Batch B tests (solo survival $\ge 70\%$, joint break + `20/20` unconditional random-$k$ wins, keep-1 recovery) **and** beat **`20/20`** conditional controls holding the guild's strongest anchor head fixed OFF:

| Checkpoint & Task | Role & Member Heads | Anchor Solo Drop | Full Drop $\Delta R_B$ | Super-Additive Synergy | 20× Random-$k$ ($\mu \pm \text{SD}$, Wins) | Conditional Control: Anchor + $(k-1)$ Rand ($\mu \pm \text{SD}$) | Pure Backup Extra / Cond. Synergy (Wins) | Keep-1 Mean Recovery |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **AdamW `163.8M` (`val 4.137`) — Induction** | **3 Keystones:** `L2H4 (-34.4 pp)`, `L6H0 (-19.9 pp)`, `L6H4 (-43.1 pp)` | — | `19.9–43.1 pp` | — | **20/20** each | — | — | — |
| **AdamW `163.8M` (`val 4.137`) — Induction** | **Guild `G1` (`k=2`):** `L4H5, L5H3` | `17.1 pp` (`L5H3`) | **`48.3 pp`** | `+20.7 pp` | `0.2 ± 1.1 pp` (**20/20**) | `16.9 ± 1.4 pp` | **`+31.3 pp`** / **`+31.4 pp`** (**20/20**) | **`+34.5 pp`** |
| **AdamW `163.8M` (`val 4.137`) — Prose** | **Guild `G1` (`k=2`):** `L0H0, L0H5` | `21.0 pp` (`L0H5`) | **`38.6 pp`** | `+15.7 pp` | `0.6 ± 0.6 pp` (**20/20**) | `21.6 ± 1.8 pp` | **`+17.5 pp`** / **`+16.9 pp`** (**20/20**) | **`+27.1 pp`** |
| **Muon `122.9M` (`val 4.138`, matched loss) — Induction** | **5 Keystones:** `L1H5 (-39.5 pp)`, `L2H3 (-76.9 pp)`, `L3H0 (-34.8 pp)`, `L3H2 (-39.9 pp)`, `L4H3 (-11.4 pp)` | — | `11.4–76.9 pp` | — | **20/20** each | — | — | — |
| **Muon `122.9M` (`val 4.138`, matched loss) — Induction** | **Guild `G1` (`k=4`):** `L0H3, L0H4, L0H5, L0H6` | `21.2 pp` (`L0H4`) | **`91.0 pp`** | `+40.1 pp` | `0.9 ± 3.5 pp` (**20/20**) | `22.4 ± 3.4 pp` | **`+69.8 pp`** / **`+68.6 pp`** (**20/20**) | **`+20.8 pp`** |
| **Muon `122.9M` (`val 4.138`, matched loss) — Prose** | **Guild `G1` (`k=6`):** `L0H3, L0H4, L0H5, L0H6, L1H5, L2H3` | `8.8 pp` (`L0H5`) | **`233.9 pp`** | `+201.0 pp` | `2.0 ± 1.1 pp` (**20/20**) | `13.4 ± 4.8 pp` | **`+225.1 pp`** / **`+220.5 pp`** (**20/20**) | **`+86.9 pp`** |
| **Muon `163.8M` (`val 4.034`) — Induction** | **4 Keystones:** `L1H5 (-37.7 pp)`, `L2H3 (-80.2 pp)`, `L3H0 (-30.7 pp)`, `L3H2 (-34.7 pp)` | — | `30.7–80.2 pp` | — | **20/20** each | — | — | — |
| **Muon `163.8M` (`val 4.034`) — Induction** | **Guild `G1` (`k=3`):** `L4H3, L5H0, L5H2` | `9.8 pp` (`L4H3`) | **`33.6 pp`** | `+8.6 pp` | `0.0 ± 2.2 pp` (**20/20**) | `10.8 ± 2.4 pp` | **`+23.7 pp`** / **`+22.8 pp`** (**20/20**) | **`+14.1 pp`** |
| **Muon `163.8M` (`val 4.034`) — Prose** | **Guild `G1` (`k=7`):** `L0H0, L0H3, L0H4, L0H5, L0H6, L1H5, L2H3` | `9.6 pp` (`L0H5`) | **`253.2 pp`** | `+212.2 pp` | `2.9 ± 1.5 pp` (**20/20**) | `13.3 ± 2.7 pp` | **`+243.5 pp`** / **`+239.9 pp`** (**20/20**) | **`+54.8 pp`** |

*Note:* Every single verified guild across **all 14 checkpoints** (100% of verified guilds in both AdamW and Muon) also won **`20/20`** conditional random draws on Batch B.

---

## 4. Final-Checkpoint Head Ecology Maps Side-by-Side (AdamW vs. Muon)

![Final-Checkpoint 8x8 Head Ecology Maps Side-by-Side: AdamW vs. Muon](figures/phase2_fig2_final_ecology_maps.png)

Looking side-by-side at `163.84M` tokens highlights the structural divergence despite identical initial weights and identical training tokens:
- **Induction (top row):** Both runs leave `~77%–81%` of heads simultaneously unused (`52/64` in AdamW, `R_B = 96.9%`; `49/64` in Muon, `R_B = 96.5%`), yet AdamW places its Induction Keystones deep at `L2` and `L6` (`L2H4, L6H0, L6H4`), while Muon builds an earlier `L1–L3` Keystone cascade (`L1H5, L2H3, L3H0, L3H2`) backed by an `L4–L5` guild (`L4H3, L5H0, L5H2`).
- **General Prose (bottom row):** Both runs leave exactly `29/64` (`45.3%`) heads simultaneously unused (`R_B = 94.8%` AdamW, `93.8%` Muon) with `0` Keystones, yet AdamW's Prose redundancy concentrates into a small `L0` pair (`L0H0, L0H5`), while Muon's orthogonalized updates organize `L0` + `L1H5` + `L2H3` into a tightly coupled 7-head backup guild.

---

## 5. Sparsity Comparison: `MAP-Elites` vs. Greedy Single-Head LOO vs. Random Search

![Phase 2 Sparsity Comparison at Final Checkpoint: MAP-Elites vs. Greedy LOO vs. Random](figures/phase2_fig3_sparsity_comparison.png)

Comparing `MAP-Elites` ($m^*$), **Greedy single-head LOO** (ranked on Batch A), and **Stratified Random Search** on unseen Batch B at the final checkpoint (`163.84M` tokens) reveals an instructive split between tasks and optimizers:

| Model & Task | Matched $k^*$ | **`MAP-Elites` $m^*$ ($R_B$)** | **Greedy LOO Top-$k^*$ ($R_B$)** | **Random Best $\le k^*$ ($R_B$)** | Min $k$ for $\ge 95\%$ on Batch A (`m*` / Greedy LOO / Random) |
|---|---:|---:|---:|---:|---:|
| **AdamW — Induction** | `10` | **`95.5%`** | `60.7%` (`-34.8 pp`) | `22.4%` | **`10`** vs. `16` vs. `35` |
| **Muon — Induction** | `14` | **`95.1%`** | `86.5%` (`-8.6 pp`) | `6.3%` | **`14`** vs. `18` vs. `44` |
| **AdamW — Prose** | `35` | **`94.8%`** | `93.4%` (`-1.4 pp`) | `90.5%` | **`35`** vs. `37` vs. `45` |
| **Muon — Prose** | `35` | `93.8%` | **`94.1%`** (`+0.3 pp`) | `71.5%` | **`35`** vs. `36` vs. `47` |

- **On Induction:** `MAP-Elites` clearly outperforms Greedy LOO on **both** optimizers — dramatically in AdamW (**`+34.8 pp`** on Batch B at `k* = 10`, and `+56` to `+67 pp` at steps `5,000–7,500`) and solidly in Muon (**`+8.6 pp`** at `k* = 14`), while crushing Random Search (`+73` to `+89 pp`). Notably, Greedy LOO performs *better* on Muon Induction (`86.5%`) than on AdamW Induction (`60.7%`), consistent with Muon's Induction circuit concentrating more load into separable single-head Keystones (`L1H5, L2H3, L3H0, L3H2`) whose solo drops rank cleanly.
- **On 45M Prose (`64` heads):** `MAP-Elites` and Greedy LOO essentially **tie** at `k* = 35` (`94.8%` vs. `93.4%` for AdamW; `93.8%` vs. `94.1%` for Muon), both beating Random Search (`90.5%` / `71.5%`). Why? At `64` heads (`46.7M`, `PPL ~214–257`), Prose uses over half the network (`35/64`) with smoothly distributed additive contributions where solo drops already track relevance well — unlike `GPT-2 small` (`144` heads, `PPL ~51`), where deep multi-layer interactions caused Greedy LOO to trail `MAP-Elites` by `25.0 pp`.

---

## 6. Caveats & Honest Boundaries

1. **Single training seed per optimizer:** Both runs share an exact initial weight matrix and data order (`seed = 20261209`), eliminating init/data confounds for this pair, but multi-seed training replicates would be needed to confirm whether Muon's larger Prose backup guild (`k = 6–7` vs. `2`) and shallower Induction Keystone placement (`L1–L3` vs. `L2/L6`) hold across arbitrary random seeds.
2. **Methods scope on `"0 Keystones"`:** As in Phase 1, `"0 Keystones"` means zero verified single-head failures under intact solo mean ablation (`ALL_ON \ {h}`) and our explored `MAP-Elites` + clamped-knockout masks — not an exhaustive search over all $2^{64}$ subnetworks.
3. **Hyperparameter sensitivity:** Each optimizer used a standard tuned cosine recipe (`AdamW lr=1e-3, wd=0.1`; `Muon lr=2e-2, aux_lr=1e-3, wd=0.01`). Matching validation loss directly (`Muon step 7,500 val = 4.1384` vs. `AdamW step 10,000 val = 4.1373`) controls for overall convergence speed, isolating genuine structural differences (`k = 6` cross-layer Prose guild vs. `k = 2` Layer-0 guild at identical `|m*| = 35`).
