# Phase 1 — Attention Head Ecology Census on `GPT-2 small`

*Date: 2026-12-09 | Repo: `theseus` | Model: `gpt2` (`124M`, 12 layers × 12 heads = 144 heads, `fp32`) | Hardware: physical GPU 1 (`NVIDIA GeForce RTX 4090`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) | Cache & Run Artifacts: `/mnt/backup/models/census-hf`, `/mnt/backup/models/census-runs/phase1-gpt2-small/phase1_summary.json`, `/mnt/backup/models/census-runs/phase1-gpt2-small/phase1_polish_controls.json` | Seed: `20261209` (Fresh IOI control seed: `20261210`).*

---

## Executive Summary

Most pruning and circuit-discovery studies ask a static single-head question: *"What happens if we drop head $h$ while leaving the other 143 heads intact?"* In a network with parallel redundancy, single-head ablation systematically misclassifies backup heads as dead — dropping one backup engine on a twin-engine aircraft barely changes altitude, yet dropping both crashes the plane.

Using our standalone evolutionary search + out-of-sample verification microscope (`head-census`), we mapped every attention head in `GPT-2 small` into four mutually exclusive ecological roles per skill (**discovered strictly on Batch A**, **verified one-shot on unseen held-out Batch B**):

1. **Keystone (`K`):** Irreplaceable single point of failure (dropping it alone on Batch B causes a large capability drop well above the 10-batch noise floor and beats 20 random single-head ablations, with no backup recovery).
2. **Backup Guild (`G1, G2, ...`, $k \ge 2$):** Redundant group of heads passing a strict 3-way test on Batch B: (a) dropping every member *alone* leaves the skill surviving ($\ge 70\%$), (b) dropping the *entire group* collapses capability with strong super-additive synergy ($\Delta(G) > \sum_{g \in G} \Delta(\{g\})$) and beats both **20 matched-size random-$k$ non-guild draws** and **20 conditional draws holding the strongest member fixed OFF**, and (c) keeping *any single member* while dropping the other $k - 1$ recovers capability.
3. **Supporting / Distributed (`S`):** Active inside the minimal working circuit $m^*$ (collectively load-bearing), but neither single-head failure points nor low-$k$ backup guilds.
4. **Unused / Dead (`·`):** Simultaneously dispensable — ablating **every unused head at the exact same time** on unseen Batch B leaves the skill intact ($\ge 90\%$ capability retention).

### Lead Findings (Verified Out-of-Sample on Held-Out Batch B)

1. **Hidden Backup Guilds Exist Even in General Prose (`L0H1, L1H10, L1H11`, Conditional Control Verified `20/20`):**
   On WikiText-2 prose, dropping `L1H10` alone (`0.00 pp` loss) or `L1H11` alone (`0.55 pp` loss) looks completely harmless, while dropping universal head `L0H1` alone causes a `19.81 pp` loss (`R_B = 80.19%`). Dropping all three together produces a **`36.05 pp` capability drop** (`R_B = 63.95%`) — an extra **`+16.24 pp` pure backup collapse** from `L1H10 + L1H11` beyond `L0H1` alone. Against **20 conditional control draws of `L0H1 + 2 random non-guild, non-universal heads`** (which average `19.65 ± 2.60 pp`, i.e., `-0.15 pp` beyond `L0H1`), the prose guild yields **`+16.39 pp` conditional synergy** and wins **`20/20`** draws.
2. **Zero-Supervision Calibration Against Published `GPT-2 small` Circuits:**
   Without any prior circuit knowledge, the census recovers **`7/10` published Induction heads** (`p = 2.46 × 10^{-3}`) inside a 36-head active set — including a 7-head Induction backup guild (`L0H8, L0H9, L0H10, L4H11, L5H1, L5H5, L6H9`) that suffers a **`90.70 pp` joint collapse** (`+79.53 pp` conditional synergy, **`20/20`** draws) despite `< 9.3 pp` solo loss for any single member — and recovers **`12/24` positive Wang et al. (2022) IOI heads** (`p = 6.25 × 10^{-4}`), placing `3/4` S-Inhibition heads as Keystones, `L0H10` and `{L3H0, L5H5, L6H9}` into Backup Guilds, and both inhibitory Negative Name Movers (`L10H7`, `L11H10`) into `Unused`.
3. **Why Evolutionary Mask Search Beats Single-Head Pruning (`+25` to `+98 pp` on Batch B):**
   At the exact minimal skeleton sizes discovered by `MAP-Elites` (`k* = 29, 24, 85`), ranking heads greedily by single-head LOO drop on Batch A collapses on held-out Batch B (`47.5%`, `-5.8%`, `67.0%` vs. `95.4%`, `92.4%`, `92.0%` for `MAP-Elites`), because single-head importance is blind to backup guilds and multi-head synergy.

### Headline Verified Results Table (Held-Out Batch B)

| Task | Step 0 Noise Gate (`10` Batches) | Minimal Skeleton $m^*$ vs. Greedy LOO & Random (Batch B $R_B$ at $k^*$) | Verified Keystones (Batch B) | Verified Backup Guilds (Batch B: Raw Drop, Wins, Conditional Synergy) | Simultaneously Safe Unused Heads (Batch B) |
|---|---:|---|---|---|---:|
| **Induction** (`[BOS + A + A]`) | **PASS** (`SNR = 613.5×`) | **`k* = 29`**: `95.4%` (`MAP-Elites`) vs. `47.5%` (Greedy LOO) vs. `12.0%` (Random) | **0** | **1 guild (`k = 7`)**: **`-90.7 pp`** joint drop, **`20/20`** wins, **`+79.5 pp`** cond. synergy | **108 / 144 (`75.0%`)** (`R_B = 95.3%`, `86.5%` acc) |
| **IOI** (`50/50` ABBA/BABA) | **PASS** (`SNR = 24.0×`) | **`k* = 24`**: `92.4%` (`MAP-Elites`) vs. `-5.8%` (Greedy LOO) vs. `22.5%` (Random) | **6 / 6** (`L8H6, L8H10, L7H9, L5H9, L2H6, L1H3`) | **2 guilds (`k = 3, 3`)**: **`-38.1 pp`** & **`-66.7 pp`** drops, **`20/20`** wins each, **`+23.4 pp`** & **`+45.5 pp`** cond. synergy | **113 / 144 (`78.5%`)** (`R_B = 130.6%` incl. NNM removal; `89.6%` with NNMs ON) |
| **General Prose** (WikiText-2) | **PASS** (`SNR = 54.1×`) | **`k* = 85`**: `92.0%` (`MAP-Elites`) vs. `67.0%` (Greedy LOO) vs. `85.5%` (Random) | **0** | **1 guild (`k = 3`)**: **`-36.1 pp`** joint drop, **`20/20`** wins, **`+16.4 pp`** cond. synergy | **57 / 144 (`39.6%`)** (`R_B = 92.5%`, `KLD = 0.264`) |

- **Sharp algorithmic circuits vs. polygenic prose:** Narrow algorithmic tasks (**Induction** and **IOI**) run on **24–29 heads**, leaving **75.0%–78.5%** of `GPT-2 small`'s attention heads simultaneously dispensable on unseen data. **General Prose** is genuinely polygenic: **85 heads** carry distributed syntactic/lexical load, yet **57 heads (`39.6%`)** are still simultaneously safe to drop.
- **Cross-task structure:** **37 heads (`25.7%`)** are verified `Unused` across all three tasks, while **10 universal infrastructure heads** (`L0H1, L0H3, L0H9, L0H10, L1H5, L2H11, L4H11, L6H3, L6H7, L6H9`) are load-bearing on every task.

---

## Highlighted Architectural Contrast: `0` Keystones in Induction & Prose vs. `6` Keystones in Compositional IOI

One of the sharpest empirical asymmetries revealed by the census is **where single points of failure actually live**:

- **Induction (`0` verified Keystones):** Every single head in `GPT-2 small`'s induction circuit is buffered by parallel redundancy — the worst single-head ablation on Batch B (`L5H1`) loses only **`9.26 pp`** (`R_B = 90.74%`). Instead of a single fragile bottleneck, induction relies on a deep **7-head backup guild** (`L0H8, L0H9, L0H10, L4H11, L5H1, L5H5, L6H9`) where any single head can fail with minimal damage, yet knocking out all 7 destroys **`90.70 pp`** of capability.
- **General Prose (`0` verified Keystones):** Next-token prediction over natural text spreads load broadly across 85 heads; even the single highest-impact head in the entire network (`L0H1`, `-19.81 pp` solo) is cushioned by a local-context backup guild (`{L1H10, L1H11}`).
- **Compositional IOI (`6 / 6` verified Keystones, `100%` Batch A $\to$ Batch B replication):** Unlike single-mechanism Induction or polygenic Prose, **IOI chains multiple sequential symbolic sub-operations** (duplicate-token detection $\to$ subject identification $\to$ S-Inhibition $\to$ Name Moving). While early token copying (`IOI G1`, `IOI G2`) and late Name Moving (`L9H9`, `L10H0` + 8 backups) are heavily redundant, the **intermediate S-Inhibition bottleneck (`L7H9, L8H6, L8H10`) and subject-pointer routing (`L5H9, L2H6, L1H3`) lack spare backup copies**. Knocking out *any single one* of the three S-Inhibition heads immediately drops IOI capability by **`25.4–29.8 pp`** (`-0.79` to `-0.93` logits), even with all other 143 heads intact.

| Verified IOI Keystone | Functional Role (Wang et al., 2022) | Solo Retention $R_B$ | Solo Capability Drop | Raw LogitDiff Drop | Wins vs. 20× Random-1 | $z$ vs. Noise / Random-1 *(secondary)* |
|---|---|---:|---:|---:|---:|---:|
| **`L8H6`** | S-Inhibition Head | `70.17%` | **`-29.83 pp`** | `-0.926` logits | **20 / 20** | `7.7σ` / `5.3σ` |
| **`L8H10`** | S-Inhibition Head | `73.78%` | **`-26.22 pp`** | `-0.813` logits | **20 / 20** | `6.8σ` / `4.7σ` |
| **`L7H9`** | S-Inhibition Head | `74.58%` | **`-25.42 pp`** | `-0.789` logits | **20 / 20** | `6.6σ` / `4.6σ` |
| **`L5H9`** | Fuzzy Induction / S-Pointer | `80.08%` | **`-19.92 pp`** | `-0.618` logits | **20 / 20** | `5.2σ` / `3.6σ` |
| **`L2H6`** | Early Context / Position Router | `85.14%` | **`-14.86 pp`** | `-0.461` logits | **20 / 20** | `3.8σ` / `2.8σ` |
| **`L1H3`** | Early Token / Subject Router | `85.97%` | **`-14.03 pp`** | `-0.435` logits | **20 / 20** | `3.6σ` / `2.6σ` |

**Takeaway:** High-frequency, single-stage primitives (local prose context, exact token copying) appear to evolve dense parallel backup guilds during pretraining, whereas rarer compositional bottlenecks (specifically the S-Inhibition bridge inside IOI) crystallize into unbuffered single-head Keystones.

### 144-Head Solo-Ablation Distributions on Held-Out Batch B

To verify that our Keystone / Backup Guild / Unused classifications reflect genuine distributional structure rather than arbitrary cutoffs, we evaluated single-head mean ablation (`ALL_ON \ {h}`) across **all 144 heads** on held-out Batch B for all three tasks:

![144-Head Batch B Single-Head Ablation Histograms by Verified Role](figures/fig5_solo_ablation_histograms.png)

- **Induction (`min = 90.74%`, `p05 = 99.15%`, `median = 99.90%`, `max = 101.30%`):** A sharp unimodal spike tightly centered on `100%` with **zero isolated failure tail** — only `1/144` heads (`L5H1`, `90.74%`) falls below `92%`, and it sits inside the 7-head backup guild.
- **General Prose (`min = 80.19%`, `p05 = 99.32%`, `median = 99.86%`, `max = 100.27%`):** Similarly tight unimodal bulk around `100%` with a single left outlier (`L0H1` at `80.19%`), while its verified backup partners (`L1H10` at `100.00%`, `L1H11` at `99.45%`) are completely indistinguishable from Unused heads in a solo-ablation histogram — demonstrating why multi-head clamped search is necessary to uncover backup guilds.
- **IOI (`min = 70.17%`, `p05 = 86.14%`, `median = 99.69%`, `max = 132.78%`):** Qualitatively different, heavy-tailed two-sided distribution with **`14` heads below `92%`** (the distinct left tail of S-Inhibition and subject-router Keystones at `70.2%–86.0%`) and **`11` heads above `105%`** (the right inhibitory tail led by Negative Name Movers `L10H7` at `132.8%` and `L11H10` at `122.2%`).

> **Methods Scope Note on `"0 Keystones"`:** Throughout this report, `"0 keystones"` means **zero single-head failures under intact solo mean ablation (`ALL_ON \ {h}`) and across our explored `MAP-Elites` + clamped-knockout masks** (with Batch B verification against the noise floor and 20 random single-head controls). It is **not** an exhaustive proof over all $2^{144}$ possible subnetwork masks — a head that is buffered in the intact network can still become load-bearing inside a heavily pruned subnetwork.

---

## Step 0 — Tasks, Mean vs. Zero Ablation, & Noise-Floor Gate

Before any search, we enforced exact sequence disjointness across **Calibration** (`16,384` WikiText-2 `train` tokens used solely to compute per-head mean activations $\mu_{l,h} \in \mathbb{R}^{64}$), **Batch A** (Stage 1 search), **Batch B** (locked Stage 2 verification), and **10 fresh noise-floor batches**.

Normalized capability retention for any mask $m \in \{0, 1\}^{144}$ is defined linearly between the all-heads-off mean-ablated floor $S_{\text{floor}}$ and the intact 144-head ceiling $S_{\text{intact}}$:
$$R(m) = \frac{S(m) - S_{\text{floor}}}{S_{\text{intact}} - S_{\text{floor}}}$$

| Task & Primary Metric | Scored Size / Batch | 10-Batch Intact ($\mu \pm \text{SD}$) | 10-Batch All-Off Floor (Mean Ablation) | All-Off Floor (Zero Ablation) | Dynamic Range | Gate SNR ($\ge 10\times$) |
|---|---:|---:|---:|---:|---:|---:|
| **Induction** (`mean_log_prob`, nats) | `64 × 24 = 1,536` tokens | `-0.4332 ± 0.0210` (`98.2%` acc) | `-13.3332 ± 0.0494` (`0.0%` acc) | `-14.2945` (`0.0%` acc) | `12.9000` nats | **613.5× (PASS)** |
| **IOI** (`LogitDiff = z(IO) - z(S)`) | `160` prompts (`80` ABBA + `80` BABA) | `+2.9281 ± 0.1199` (`98.8%` acc) | `+0.0493 ± 0.1909` (`~50%` acc) | `-0.1889` (`43.8%` acc) | `2.8788` logits | **24.0× (PASS)** |
| **General Prose** (`-CE`, WikiText-2) | `32 × 127 = 4,064` tokens | `-3.9439 ± 0.0503` (`PPL ~51.6`) | `-6.6673 ± 0.0693` (`PPL ~786`) | `-7.2587` (`PPL 1420.4`) | `2.7234` nats | **54.1× (PASS)** |

### Mean vs. Zero Ablation (Layer 0 LayerNorm Shock Check)

Ablating all 12 heads of **Layer 0** on Batch A confirms why calibrated mean ablation is mandatory: zero ablation strips away the constant residual-stream offset expected by downstream LayerNorms, creating large artificial drops that disappear under mean ablation:

| Task | Intact (144 Heads) | Layer 0 Mean-Ablated (`132/144` ON) | Layer 0 Zero-Ablated (`132/144` ON) | Artifactual Zero-Ablation Shock |
|---|---:|---:|---:|---:|
| **Induction** | `-0.424` nats (`98.2%` acc) | **`-0.593` nats (`95.4%` acc)** | `-4.205` nats (`60.5%` acc) | **`-3.61` nats / `-34.8 pp` fake crash** |
| **IOI** | `+2.869` diff (`98.8%` acc) | **`+2.914` diff (`94.4%` acc)** | `+1.276` diff (`79.4%` acc) | **`-1.64` logits / `-15.0 pp` fake crash** |
| **WikiText-2 Prose** | `CE 4.035` (`KLD 0.000`) | **`CE 4.160` (`KLD 0.207`, `PPL 64.1`)** | `CE 4.381` (`KLD 0.371`, `PPL 79.9`) | **`+79%` excess KLD distortion** |

---

## Step 1 — Stage 1 Mask Search: `MAP-Elites` vs. Greedy Single-Head LOO vs. Random Search

On Batch A, we ran `MAP-Elites` (`2,400` evaluations/task over `145 × 6 = 870` `(active_count, depth_center)` niches), an equal-budget (`2,400` evals) **stratified random-mask baseline** (`k ~ UniformInt(0, 144)`), and a **Greedy Single-Head LOO importance baseline** (ranking all 144 heads by single-head LOO drop on Batch A and keeping the top-$k$ heads). We then compared all three on **unseen held-out Batch B** at the exact minimal skeleton size $k^* = |m^*|$ discovered by `MAP-Elites`.

![Sparsity Curves: MAP-Elites vs. Greedy Single-Head LOO vs. Equal-Budget Stratified Random Search](figures/fig3_sparsity_frontiers.png)

### Held-Out Batch B Comparison at Matched Skeleton Size $k^*$ (and Minimum $k$ for $\ge 95\%$ on Batch A)

| Task | Matched Size $k^*$ | **`MAP-Elites` $m^*$ ($R_A$ / $R_B$)** | **Greedy LOO Top-$k^*$ ($R_A$ / $R_B$)** | **Random Best $\le k^*$ ($R_A$ / $R_B$)** | Min $k$ for $\ge 95\%$ on Batch A (`MAP-Elites` $m^*$ / Greedy LOO / Random) |
|---|---:|---:|---:|---:|---:|
| **Induction** | **`29`** | `95.2%` / **`95.4%`** | `45.6%` / **`47.5%`** (`-47.9 pp` vs. $m^*$) | `11.0%` / **`12.0%`** | **`29`** vs. **`75`** (`2.6×`) vs. **`88`** (`3.0×`) |
| **IOI** | **`24`** | `98.1%` / **`92.4%`** | `-7.7%` / **`-5.8%`** (`-98.1 pp` vs. $m^*$) | `21.3%` / **`22.5%`** | **`24`** vs. **`51`** (`2.1×`) vs. **`103`** (`4.3×`) |
| **General Prose** | **`85`** | `95.1%` / **`92.0%`** | `69.2%` / **`67.0%`** (`-25.0 pp` vs. $m^*$) | `87.8%` / **`85.5%`** | **`85`** vs. **`117`** (`1.4×`) vs. **`112`** (`1.3×`) |

- **Why Greedy Single-Head LOO fails at sparse $k^*$:** Ranking heads one-by-one from the intact network misses backup-guild members (whose individual LOO drops are near zero when partners compensate) and fails to select compatible multi-layer head combinations. On IOI, keeping the top-24 single-head LOO heads actually scores **below the all-heads-off floor** (`R_B = -5.8%`), and on General Prose, Greedy LOO top-85 (`R_B = 67.0%`) trails even stratified random search (`85.5%`) and requires `117` heads to reach `95%` on Batch A.

---

## Step 2 — Stage 2 Direct Ecological Verification (Unseen Batch B)

Every candidate Keystone, Backup Guild, and Unused head set was frozen at the end of Stage 1 and tested **once** on held-out Batch B.

![12x12 Attention Head Ecology Maps per Task (Verified on Held-Out Batch B)](figures/fig1_task_ecology_maps.png)

### 1. Verified Backup Guilds: Unconditional & Conditional Controls on Batch B

Across all three tasks, Stage 1 proposed **5 candidate guilds** and Stage 2 verified **4 Backup Guilds** on unseen Batch B (`k = 7` on Induction, `k = 3, 3` on IOI, `k = 3` on Prose). Below we report **raw percentage-point drops**, **random-draw win counts (`20/20`)**, **super-additive synergy**, and **conditional controls** holding each guild's strongest single member fixed OFF (and for Prose `G1`, additionally excluding all 10 universal heads from the random partner pool). Secondary $z$-scores are explicitly annotated with their exact denominator (the sample SD of the 20 random draws).

![Batch B Direct Backup Guild Verification vs. Matched Random-k Controls](figures/fig4_batch_b_guild_verification.png)

| Guild ID & Task | Size $k$ | Verified Member Heads | Worst Solo Drop (Anchor) | Full Guild Drop $\Delta R_B(G)$ | Super-Additive Synergy | 20× Random-$k$ Drop ($\mu \pm \text{SD}$) & Wins | **Conditional Control: Anchor + $(k-1)$ Random ($\mu \pm \text{SD}$)** | **Pure Backup Extra Drop / Cond. Synergy (Wins)** | Keep-1 Recovery (Min / Mean) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`PRO G1`** (Prose) | **3** | `L0H1, L1H10, L1H11` | `19.8 pp` (`L0H1`) | **`36.1 pp`** (`R_B = 64.0%`) | **`+15.7 pp`** | `0.8 ± 1.1 pp` (**20/20**) | `19.7 ± 2.6 pp` *(excl. 10 universal)* | **`+16.2 pp`** / **`+16.4 pp`** (**20/20**) | `+7.9` / **`+18.0 pp`** |
| **`IND G1`** (Induction) | **7** | `L0H8, L0H9, L0H10, L4H11, L5H1, L5H5, L6H9` | `9.3 pp` (`L5H1`) | **`90.7 pp`** (`R_B = 9.3%`) | **`+73.8 pp`** | `1.4 ± 1.3 pp` (**20/20**) | `11.2 ± 2.3 pp` | **`+81.4 pp`** / **`+79.5 pp`** (**20/20**) | `+7.2` / **`+26.8 pp`** |
| **`IOI G1`** (IOI) | **3** | `L0H9, L0H10, L1H1` | `12.9 pp` (`L1H1`) | **`38.1 pp`** (`R_B = 61.9%`) | **`+14.7 pp`** | `-1.1 ± 8.0 pp` (**20/20**) | `14.7 ± 3.0 pp` | **`+25.2 pp`** / **`+23.4 pp`** (**20/20**) | `+13.2` / **`+18.2 pp`** |
| **`IOI G2`** (IOI) | **3** | `L3H0, L5H5, L6H9` | `22.8 pp` (`L5H5`) | **`66.7 pp`** (`R_B = 33.3%`) | **`+14.8 pp`** | `-0.7 ± 9.8 pp` (**20/20**) | `21.1 ± 5.5 pp` | **`+43.9 pp`** / **`+45.5 pp`** (**20/20**) | `+18.4` / **`+26.3 pp`** |
| *(IOI cand.)* | *(6)* | *`L0H1, L0H11, L6H3, L7H1, L7H5, L7H8`* | *`4.0 pp`* | *`36.0 pp` (`R_B = 64.0%`)* | *`+34.0 pp`* | *`-0.6 ± 13.1 pp` (20/20)* | *—* | *Borderline ($z = 2.80 < 3.0 \to$ Supporting)* | *`+3.7` / `+11.3 pp`* |

*Secondary $z$-score note (denominator = sample SD of the 20 random draws):*
- Unconditional random-$k$ $z$-scores: `PRO G1`: `30.8` (`SD = 1.14 pp`); `IND G1`: `67.6` (`SD = 1.32 pp`); `IOI G1`: `4.88` (`SD = 8.03 pp`); `IOI G2`: `6.91` (`SD = 9.75 pp`). Because random-$k$ drops on Induction and Prose cluster tightly near `1%` (`SD ≈ 1.1–1.3 pp`), unconditional $z$-scores look artificially huge; raw percentage-point drops, `20/20` win counts, and conditional synergy are the primary interpretable effect sizes.
- Conditional random-$(k-1)$ $z$-scores (holding anchor OFF; denominator = SD of the 20 conditional draws): `PRO G1`: `6.31` (`SD = 2.60 pp`, pool excludes all 10 universal heads); `IND G1`: `34.85` (`SD = 2.28 pp`); `IOI G1`: `7.70` (`SD = 3.04 pp`); `IOI G2`: `8.26` (`SD = 5.51 pp`).

**Why the Prose conditional control matters:** Because `L0H1` alone already accounts for `19.81 pp` of the `36.05 pp` Prose guild drop, an unconditional 3-random-head control could in principle be inflated by `L0H1`'s baseline importance. Conditioning directly on `L0H1 = OFF` removes `L0H1`'s main effect completely: adding 2 random non-guild, non-universal heads to `L0H1` adds **`-0.15 ± 2.60 pp`** (noise around zero), whereas adding `L1H10 + L1H11` — two heads with **`0.00 pp`** and **`0.55 pp`** solo impact — adds **`+16.24 pp`** (`+16.39 pp` conditional synergy, **`20/20`** wins). This directly isolates `L1H10` and `L1H11` as latent emergency backups for `L0H1` on natural English prose.

### 2. Simultaneous Unused-Head Knockouts & Verification of the IOI `130.6%` Retention Jump

| Task | Unused Heads Dropped *Simultaneously* | Intact Batch B Performance | Unused-Off Batch B Performance | Batch B Retention $R_B$ | Verdict ($\ge 0.90$) |
|---|---:|---:|---:|---:|---:|
| **Induction** | **108 heads** (`36` kept ON) | `-0.392` nats (`98.4%` acc) | `-1.009` nats (`86.5%` acc, vs. `0.0%` floor) | **`95.25%`** | **VERIFIED** |
| **IOI** | **113 heads** (`31` kept ON) | `+2.912` diff (`99.4%` acc) | `+3.863` diff (`86.9%` acc, vs. `45.0%` floor) | **`130.63%`** | **VERIFIED** *(see decomposition below)* |
| **General Prose** | **57 heads** (`87` kept ON) | `CE 3.937` (`PPL 51.3`, `KLD 0.00`) | `CE 4.146` (`PPL 63.2`, `KLD 0.264` vs. `2.787` floor) | **`92.48%`** | **VERIFIED** |

#### Direct Decomposition of IOI's `130.6%` Unused-Bulk Retention (Batch B + Fresh IOI Seed)

To verify whether IOI's `130.6%` retention when dropping all 113 unused heads reflects real removal of inhibitory Negative Name Movers (`L10H7`, `L11H10`; Wang et al., 2022) or batch noise, we decomposed the 113-head unused set into `{L10H7, L11H10}` vs. the remaining `111` unused heads on both Phase 1 Batch B (`seed = 20261209`, 160 prompts) and an independent fresh IOI split (`seed = 20261210`, 160 disjoint prompts, 50/50 ABBA/BABA):

| IOI Mask Tested | Phase 1 Batch B (`seed 20261209`): LogitDiff / $R_B$ / Acc | Fresh IOI Seed (`seed 20261210`): LogitDiff / $R_B$ / Acc |
|---|---:|---:|
| **Intact (`144` ON)** | `+2.912` / `100.0%` / `99.4%` | `+2.982` / `100.0%` / `97.5%` |
| **Drop ONLY `L10H7 + L11H10` (`142` ON)** | **`+5.269`** / **`176.0%`** / `98.1%` | **`+5.359`** / **`187.1%`** / `96.9%` |
| *— Drop ONLY `L10H7` (`143` ON)* | *`+3.929` / `132.8%` / `98.1%`* | *`+4.044` / `138.9%` / `98.1%`* |
| *— Drop ONLY `L11H10` (`143` ON)* | *`+3.600` / `122.2%` / `99.4%`* | *`+3.665` / `125.0%` / `98.1%`* |
| **Drop all `113` Unused (`31` ON, incl. NNMs)** | **`+3.863`** / **`130.6%`** / `86.9%` | **`+3.746`** / **`128.0%`** / `85.6%` |
| **Drop the OTHER `111` Unused (keep `L10H7 + L11H10` ON, `33` ON)** | **`+2.588`** / **`89.6%`** / `86.3%` | **`+2.515`** / **`82.9%`** / `87.5%` |

**Neutral interpretation:** The `+30%` logit-difference increase is **reproducible interference removal** caused specifically by ablating the two Negative Name Movers (`L10H7`, `L11H10`), replicating closely across both seeds (`130.6%` vs. `128.0%`; ablating only those two heads raises logit difference to `176.0%`–`187.1%`). Equally importantly, keeping `L10H7 + L11H10` ON while dropping the other 111 unused heads lowers retention to **`89.6%`** on Batch B (`82.9%` on the fresh seed), and prompt accuracy sits at `85.6%–87.5%` (down from `97.5%–99.4%` intact) regardless of whether the two Negative Name Movers are on or off. Thus, the 113-head unused set's `130.6%` logit-difference retention combines a mild real capability dip (`~10–17 pp` from turning off the 8 Backup Name Movers and minor supporting heads) with a larger `+41–45 pp` positive logit-margin boost from turning off `L10H7 + L11H10`.

---

## Calibration Check Against Published `GPT-2 small` Circuits

We compared our zero-supervision ecological census against canonical published `GPT-2 small` induction heads (Olsson et al., 2022; Conmy et al., 2023) and the 26-head IOI circuit (Wang et al., 2022):

1. **Induction Calibration (`7 / 10` published heads recovered in 36 non-unused heads; hypergeometric $p = 2.46 \times 10^{-3}$):**
   - **Verified Backup Guild `IND G1` (`k = 7`):** Contains canonical induction heads **`L5H1`, `L5H5`, `L6H9`** and previous-token head **`L4H11`**, joined by early token/duplicate-token heads **`L0H8, L0H9, L0H10`**. Notably, `L5H5` was *absent* from the 29-head minimal skeleton $m^*$ and only surfaced when Stage 1 clamped `L5H1` and `L6H9` OFF.
   - **Supporting active circuit:** Captures induction head **`L7H2`** and previous-token heads **`L0H1`, `L2H2`**.
2. **IOI Calibration (`12 / 24` positive Wang et al. heads recovered in 31 non-unused heads; hypergeometric $p = 6.25 \times 10^{-4}$):**
   - **S-Inhibition (`L7H9, L8H6, L8H10`):** `3 / 4` published S-Inhibition heads are identified directly as **Verified Keystones** (`25.4–29.8 pp` solo loss each).
   - **Duplicate-Token & Induction (`L0H1, L0H10, L3H0, L5H5, L5H9, L6H9`):** `6 / 7` recovered — **`L0H10`** inside verified Backup Guild **`IOI G1`** (`{L0H9, L0H10, L1H1}`), **`L3H0, L5H5, L6H9`** forming verified Backup Guild **`IOI G2`**, **`L5H9`** as a Verified Keystone, and **`L0H1`** + previous-token head **`L4H11`** in Supporting.
   - **Primary & Backup Name Movers:** The minimal circuit retains **two Primary Name Movers (`L9H9`, `L10H0`)** in `Supporting` while placing `L9H6` and the 8 Backup Name Movers into `Unused` (because 2 primary movers suffice for logit-difference retention, while full-network ablation of just 2 movers is cushioned by the remaining 9; deep `k > 6` name-mover bank probing is a known boundary of the `max_guild_size = 6` Stage 1 cap).
   - **Negative Name Movers (`L10H7`, `L11H10`):** Correctly classified as `Unused` and directly verified as the source of the `+41–45 pp` interference-removal boost above.

---

## Cross-Seed Reproducibility Check (`seed = 20261209` vs. Independent `seed = 101`)

To test stability across completely independent data splits (fresh Batch A, Batch B, and 10 noise batches) and fresh evolutionary search streams, we ran the entire Stage 1 + Stage 2 census on `GPT-2 small` a second time with **`seed = 101`** (`/mnt/backup/models/census-runs/phase1-gpt2-small-seed101/phase1_summary.json`; full comparison in `/mnt/backup/models/census-runs/phase1-gpt2-small/phase1_seed_reproducibility.json`):

| Task | Minimal Skeleton $|m^*|$ (`20261209` vs. `101`) | Verified Keystones (`20261209` vs. `101`, Shared, Jaccard) | Verified Backup Guilds (`20261209` vs. `101`, Shared Members, Member Jaccard) | Unused Set Overlap (Count & Jaccard) |
|---|---:|---|---|---:|
| **Induction** | `29` vs. `33` | **`0` vs. `0`** (`J = 1.000`) | `k=7` vs. `k=7`: **`6 / 7` identical core heads** (`L0H9, L0H10, L4H11, L5H1, L5H5, L6H9`; `L0H8` vs. `L0H6`), **`J = 0.750`** | `108` vs. `109` (`96` shared, **`J = 0.793`**) |
| **IOI** | `24` vs. `26` | **`6` vs. `8`**: **`6 / 6` primary Keystones replicated** (`L1H3, L2H6, L5H9, L7H9, L8H6, L8H10`; `101` adds borderline `L1H1`, `L9H7`), **`J = 0.750`** | `2` (`k=3,3`) vs. `0 / 1` verified (**`J = 0.000`**; see note below) | `113` vs. `109` (`100` shared, **`J = 0.820`**) |
| **General Prose** | **`85` vs. `85`** | **`0` vs. `0`** (`J = 1.000`) | `k=3` (`{L0H1, L1H10, L1H11}`) vs. `k=3` (`{L0H1, L0H7, L1H11}`): **`2 / 3` shared** (`L0H1, L1H11`, identical `-36.1 pp` drop, `20/20`), **`J = 0.500`** | `57` vs. `57` (`34` shared, `J = 0.425`) |

- **What replicates cleanly across independent splits & seeds:**
  1. The **Keystone regime separation** replicates 100%: `0` Keystones on Induction & Prose (`J = 1.000`), and **all `6/6` primary IOI Keystones** (`L1H3, L2H6, L5H9, L7H9, L8H6, L8H10`) replicate in `seed = 101` (`J = 0.750`).
  2. **Induction's 7-head guild** shares `6/7` identical heads (`J = 0.750`, `-79.2 pp` joint drop in `seed = 101`, `20/20` wins), and **Prose's `k = 3` guild** recovers the same `{L0H1, L1H11}` anchor-backup core with an identical `-36.1 pp` drop (`20/20` wins) and exact `|m*| = 85` / `57` unused heads.
  3. **Algorithmic Unused sets** overlap strongly (`J = 0.793` on Induction, `J = 0.820` on IOI), whereas Prose's higher polygenic degeneracy yields lower exact-index Unused overlap (`J = 0.425`) despite identical count (`57` vs. `57`) and retention (`92.5%` vs. `94.6%`).
- **Transparent limitation on IOI guild merging (`seed = 101`):** In `seed = 101`, `L1H1` crossed the single-head Keystone threshold (`-12.1 pp`), and Stage 1's union-merge step merged the remaining overlapping IOI guild candidates (`L0H10, L3H0, L5H5, L6H9` plus 8 neighbors) into a single `k = 12` candidate bundle. While that 12-head knockout broke IOI (`-158.7 pp`, `+107.1 pp` synergy, `20/20` wins), it failed the strict `keep-1` recovery test (`pass_single_recovery = False`) because a single head cannot rescue a 12-head multi-stage ablation. Bounding union-merge size to `max_guild_size` is a clean refinement for future versions.

---

## Cross-Task Ecological Overlap (Universal vs. Specialist Heads)

![Cross-Task Attention Head Ecology Overlap Map on GPT-2 small](figures/fig2_cross_task_overlap.png)

| Cross-Task Ecological Niche | Head Count (`%` of 144) | Head Labels | Physical Interpretation |
|---|---:|---|---|
| **All 3 Tasks (Universal)** | **10 (`6.9%`)** | `L0H1, L0H3, L0H9, L0H10, L1H5, L2H11, L4H11, L6H3, L6H7, L6H9` | Core sequence-processing backbone: Layer 0 local/duplicate-token heads, `L4H11` previous-token head, and `L6H9` induction head. |
| **Induction + IOI** | **5 (`3.5%`)** | `L1H1, L1H3, L3H5, L5H5, L9H9` | Symbolic pointer & token-copying machinery shared across in-context copying and indirect-object extraction. |
| **Induction + Prose** | **10 (`6.9%`)** | `L0H8, L1H7, L2H2, L2H5, L2H8, L2H9, L3H7, L8H2, L9H3, L11H6` | Local n-gram / previous-token (`L2H2`) and exact-repeat continuation heads. |
| **IOI + Prose** | **12 (`8.3%`)** | `L0H7, L2H6, L4H3, L6H4, L7H1, L7H5, L7H8, L7H9, L8H3, L8H6, L8H10, L10H0` | Clause/entity tracking, S-inhibition (`L7H9, L8H6, L8H10`), and entity output head `L10H0`. |
| **Induction Only** | **11 (`7.6%`)** | `L1H4, L2H3, L3H4, L5H1, L6H2, L6H5, L7H0, L7H2, L7H6, L10H1, L11H9` | Dedicated long-range exact-repeat heads (`L5H1`, `L7H2`). |
| **IOI Only** | **4 (`2.8%`)** | `L0H11, L3H0, L4H0, L5H9` | Narrow multi-entity disambiguation specialists (`L3H0` duplicate-token, `L5H9` fuzzy induction). |
| **Prose Only** | **55 (`38.2%`)** | Distributed across `L0–L11` (incl. `L1H10, L1H11` backup guild) | Broad syntactic, lexical, and world-knowledge routing used on encyclopedic text. |
| **Unused Across All 3 Tasks** | **37 (`25.7%`)** | `L0H0, L1H2, L1H8, ... , L10H7, L11H4, L11H5, L11H8, L11H11` | Safe to drop on all three benchmarks (includes inhibitory Negative Name Movers like `L10H7`). |

---

## Architecture Readiness & Verification Suite

- **Model-Agnostic Core:** `MaskEvaluator`, `MAPElitesArchive`, `MAPElitesSearch`, `run_greedy_loo_baseline`, `ClampedKnockoutExplorer`, `DirectGuildVerifier`, and `run_conditional_guild_control` operate purely on binary vectors $\{0, 1\}^N$ and `UnitTopology(num_layers, units_per_layer)` with explicit NumPy `np.random.Generator` streams.
- **Unit Test Coverage (`pytest`):** Covers bit-for-bit all-ones identity, exact single-head isolation (zero cross-head bleed), mean vs. zero ablation affine math, batched vs. single-mask parity, sequence-disjoint splits, archive determinism, synthetic planted ecology recovery, rejection of purely additive bundles, conditional guild controls, greedy LOO baseline, and the Phase 2 `45M` `TinyGPT` masking hook.
