# Theseus — Stage A: Microscope Fixes & Re-Read of Existing Checkpoints

*Date: 2026-12-10 · Zero new training · All existing checkpoints re-evaluated on RTX 4090 (pinned by UUID) · `pytest`: 33/33 passing*

---

## Executive Summary

Stage A fixes the six measurement and code bugs identified in the 3-model blind audit and re-reads all existing GPT-2 small, 45M AdamW/Muon, 8 twin, and OLMoE-1B-7B checkpoints on disk without training a single new step.

**Bottom line:**
1. **Single-bar essentiality retires "Prose has 0 essential heads" and "developmental de-centralization."** Every Prose model (GPT-2 and all six 45M seeds) has `1–2` essential heads under one uniform `>= 8 pp` bar (e.g., GPT-2 `L0H1` at `0.55 nats / 19.8 pp`; 45M AdamW `L0H5` at `0.97 nats / 21.0 pp / 2.63×` PPL, which stays essential at every checkpoint from step `2,500` to `10,000`).
2. **Exact all-pairs top-20 maps (`190` passes/task), logit-scale scoring, and matched-solo-drop controls cleanly separate real parallel backup groups from serial pipelines and Layer-0 distortion.** The GPT-2 Prose trio (`L0H1, L1H10, L1H11`), both GPT-2 IOI trios (`L0H9, L0H10, L1H1` and `L3H0, L5H5, L6H9`), and 45M AdamW Induction (`L4H5, L5H3`) survive `19–20/20` matched active controls on both nats and logit scales. GPT-2's 7-head Induction set splits into three stage-pure pairs (`L5H1+L5H5`, `L0H9+L0H10`, `L4H11+L6H9`); 45M Muon's 7-head Prose set (`253.2%` drop) is catastrophic Layer-0 distortion; and bounded clustering (`k <= 6`) fixes the IOI `seed=101` `k=12` snowball failure (`0 -> 2` verified groups).
3. **True Sequential Backward Greedy beats `MAP-Elites` on all 7/7 dense attention-head benchmarks on Batch B.** Replacing the old static one-shot LOO baseline with real remove-one-and-re-measure elimination outperforms `MAP-Elites` at matched `k*` on every GPT-2 and 45M task and finds sparser `>= 95%` circuits (`k=27` vs `29` on GPT-2 Induction, `k=20` vs `24` on IOI, `k=74` vs `85` on Prose).
4. **Early slot lock-in is even stronger than reported, while simultaneous full-model swapping is much weaker than single-head averages.** Mapping all 8 existing twins directly shows AdamW places **6/6** Induction essential heads and **1/1** Prose essential head in the exact same `(l, h)` slots (`Jaccard = 1.00`) even when forked at **step 500 (5% of training)**. Meanwhile, separating `Mean Single-Head Swap` (`99.6%` at `k=2,500`) from `Simultaneous Full-Model Attention Swap` (`48.6%` AdamW, `45.6%` Muon) shows full-attention swapping degrades sharply, whereas **Simultaneous Essential-Head Swap** retains `87.2%` (`k=2,500`) and `94.3%` (`k=5,000`). **Layer 0** is the single worst layer in `16/16` twin×task cells (`47.9%` AdamW / `54.7%` Muon at `k=2,500` vs. Layer 6 at `94.4%` / `97.7%`).
5. **Fixing OLMoE's post-softmax pre-`topk` masking bug cuts routing-frequency pruning loss in half on Code & Math, while leaving MAP-Elites' ~2× PPL jump intact.** For `norm_topk_prob = False`, pre-softmax `-inf` masking accounted for **43%–80%** of measured nats loss on routing-frequency masks: after the fix, pruning **25%** of experts by routing frequency costs only `+0.005 nats` (`1.01×` PPL, `95.4%` top-1) on Code, `+0.044 nats` (`1.05×` PPL, `90.1%` top-1) on Math, and `+0.031 nats` (`1.03×` PPL, `75.0%` top-1) on Prose; pruning **50%** costs `+0.122 nats` (`1.13×` PPL) on Code and `+0.411 nats` (`1.51×` PPL) on Math.

---

## Before vs. After Verdict Table

| Earlier Claim (Phases 1–3) | Status | Before (Buggy Microscope) | After (Cleaned Stage A Microscope) |
|---|---|---|---|
| **GPT-2 Prose trio (`L0H1, L1H10, L1H11`) is a real backup group** | **Survives unchanged** | `20/20` conditional controls (`+16.24 pp`) | Top all-pairs hit (`L0H1+L1H11`), **20/20** matched-solo-drop controls on both nats (`+0.436 nats`) and logits (`+0.406 logits`). Note: `L0H1` is now also labeled `essential` (`19.8 pp`). |
| **GPT-2 IOI core circuit & Negative Name Movers** | **Survives (expanded)** | `6` essential heads; two 3-head backup groups; `seed=101` snowballed to `k=12` (`0` verified) | **11** essential heads under single bar (`+5` previously hidden in groups); both trios pass **20/20** matched controls on nats & logits (`keep1_sym = 0.47–0.54`); bounded clustering (`k <= 6`) fixes `seed=101` (`0 -> 2` verified groups, incl. `L5H5+L6H9`). |
| **Early slot lock-in of 45M Induction heads** | **Survives (strengthened)** | Inferred indirectly from swap recovery (`~50%/80%/95%`) | Directly verified by mapping all 8 twins: **AdamW `Jaccard = 1.00` (6/6 exact `(l, h)` slots) from fork `k=500` onward**; Muon `0.60 -> 0.70 -> 0.90 -> 1.00` (`Spearman r = 0.77 -> 0.97`). |
| **45M Muon Prose reaches `L1–L2` while AdamW stays in `L0`** | **Survives (narrowed)** | Reported alongside `>6 SD` group-size gap | Under single-bar essentiality on shuffled seeds (`102`, `103`), Muon Prose essential heads include `L1H2` / `L1H6` while AdamW stays strictly in `L0` (`L0H7, L0H0, L0H4`). |
| **OLMoE cold `MAP-Elites` loses to static routing frequency on Code** | **Survives (widened)** | Routing freq `+0.239 nats` vs `MAP-Elites` `+0.800 nats` at `k=513` | Gap widens to **7.5×**: fixed post-softmax routing freq costs `+0.119 nats` (`1.13×` PPL, `87.8%` top-1) vs `MAP-Elites` `+0.889 nats` (`2.43×` PPL, `65.3%` top-1). |
| **GPT-2 7-head Induction set is a 7-member parallel backup group** | **Shifts -> Serial chain** | Labeled one 7-head backup group (`5.36×` nats synergy) | Classified **`serial_or_asymmetric_chain`** (`keep1_sym = 0.17`, `L4H11` recovers only `8.0%`, synergy ratio drops `5.36× -> 3.02×` on logits). Bounded all-pairs splits it into three stage-pure pairs: `L5H1+L5H5`, `L0H9+L0H10`, `L4H11+L6H9`. |
| **45M Prose multi-head groups (`k=5–7`) are parallel backup groups** | **Shifts -> L0 distortion / anchor** | Muon `k=7` (`253%` drop) & `k=5` (`101%` drop) called backup groups; `L4H3+L5H0+L5H2` called backup group | Muon `k=7` & `k=5` reclassified **`catastrophic_l0_distortion`** (worse than all-heads-off); `L4H3+L5H0+L5H2` fails matched controls (`17/20` nats, `16/20` logits -> `non_synergistic`). AdamW `L4H5+L5H3` (`19/20`, symmetric) and `L0H0+L0H5` (`20/20`) survive. |
| **"`Unused`" heads are cost-free at `>= 90%` retention** | **Shifts -> Explicitly priced** | Reported only as normalized retention (`91%–131%`) | Exact raw Batch B costs now always reported: GPT-2 Induction `-11.9 pp` exact acc (`98.4% -> 86.5%`), IOI `-12.5 pp` acc (`99.4% -> 86.9%`, `40%` top-1), Prose `+0.21 nats` (`PPL 51.3 -> 63.2`, `68.7%` top-1); OLMoE `m*` stays `1.73×–2.43×` PPL. |
| **"All 64 heads swap = 99.6%" / "Whole-layer swap holds 92%"** | **Shifts -> Single vs Simultaneous & L0 exception** | Single-head mean mislabeled as all-64; layer mean hid Layer 0 | At `k=2,500` (AdamW Ind): `Mean Single-Head = 99.6%`, **`Simultaneous All-64 = 48.6%`**, `Simultaneous Essential = 87.2%`, `Layer mean = 92.3%`, **`Layer min = L0 (47.9%)` vs `L6 (94.4%)`**. |
| **OLMoE `2×` PPL jump at `50%` pruning** | **Shifts -> Split by mask type** | Pre-softmax `-inf` inflated top-8 weights across all 16 layers | On **`MAP-Elites` `m*`**, `~2×` PPL jump is **real** (`2.43×` Code, `2.08×` Math, `1.73×` Prose). On **routing-frequency pruning**, **43%–80%** of nats loss was our denominator bug (`50%` Code `1.28× -> 1.13×`, Math `2.05× -> 1.51×`; `25%` pruned `1.01×–1.05×` across all 3 tasks). |
| **"Prose has 0 essential heads" / "GPT-2 Induction has 0 essential heads"** | **Retired** | Dual bar (`8 pp` solo vs `30 pp` in a group) hid `L0H1`, `L5H1`, `L0H5` | Single uniform `8 pp` bar: GPT-2 Prose = `1` (`L0H1`), GPT-2 Induction = `1` (`L5H1`), 45M Prose = `1–2` essential heads in **6/6** final models (`AdamW`/`Muon` × 3 seeds). |
| **"Developmental de-centralization" (`L0H5` essential -> backup group)** | **Retired** | `L0H5` relabeled when grouped despite flat/rising solo drop | `L0H5` stays **`essential`** at every checkpoint: `16.3 pp` (`0.45 nats`, `1.56×` PPL) at step `2,500` -> `16.1 pp` (`0.62 nats`) at `5,000` -> `20.4 pp` (`0.75 nats`) at `7,500` -> `21.0 pp` (`0.97 nats`, `2.63×` PPL) at `10,000`. |
| **"`MAP-Elites` beats greedy pruning on GPT-2 and 45M"** | **Retired** | Compared only against `static_one_shot_loo` | True **Sequential Backward Greedy** beats `MAP-Elites` on **7/7** tasks at matched `k*` on Batch B and finds sparser or equal `k95` circuits on every task. |

---

## Detailed Findings by Deliverable (A1–A6)

### A1. Unified Raw-Unit Scoring & Single-Bar Essentiality

Code changes: [induction.py](../head_census/tasks/induction.py), [prose.py](../head_census/tasks/prose.py), [ioi.py](../head_census/tasks/ioi.py), [tiny_gpt.py](../head_census/models/tiny_gpt.py), [search.py](../head_census/core/search.py), [Stage 2 verifier](../head_census/verifier/guild_verifier.py).

Every evaluator now outputs raw `ce_loss` (`nats`), `ppl`, exact `accuracy`, `top1_agreement`, and `logit_margin` (`z(target) - max_{v != target} z(v)` or IOI `z(IO) - z(S)`), and both Stage 1 and Stage 2 enforce **one uniform essentiality threshold** across all heads regardless of backup-group membership.

#### Single-Bar Essential Heads & Raw Cost of Saved "`Unused`" Subsets (Batch B)

| Model & Task | Old Essential Count | **New Single-Bar Essential Heads (`raw drop`, `pp`)** | Saved `Unused` Count | `Unused` `R_B` | `Unused` Raw Drop | Exact Accuracy (Intact -> Unused) | Top-1 Agreement | PPL (Intact -> Unused) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| GPT-2 Induction | 0 | **1**: `L5H1` (`1.20 nats`, `9.3 pp`) | 108 | `95.2%` | `+0.617 nats` | `98.4% -> 86.5%` | `86.1%` | `1.48 -> 2.74` |
| GPT-2 IOI | 6 | **11**: `L8H6, L8H10, L7H9, L5H5, L5H9, L3H0, L2H6, L1H3, L1H1, L6H9, L9H7` (`0.36–0.93 logits`) | 113 | `130.6%` | `-0.950 logits` | `99.4% -> 86.9%` | `40.0%` | `2.85 -> 20.28` |
| GPT-2 Prose | 0 | **1**: `L0H1` (`0.55 nats`, `19.8 pp`) | 57 | `92.5%` | `+0.209 nats` | `31.8% -> 29.2%` | `68.7%` | `51.27 -> 63.18` |
| 45M AdamW Induction | 3 | **6**: `L6H4` (`3.89n`), `L2H4` (`3.11n`), `L0H5` (`2.48n`), `L6H0` (`1.80n`), `L5H3` (`1.54n`), `L4H5` (`0.95n`) | 52 | `96.9%` | `+0.280 nats` | `47.7% -> 42.5%` | `49.2%` | `54.44 -> 72.03` |
| 45M AdamW Prose | 0 | **1**: `L0H5` (`0.97 nats`, `21.0 pp`, `2.63×` PPL) | 29 | `94.8%` | `+0.240 nats` | `20.0% -> 18.6%` | `62.9%` | `249.06 -> 316.75` |
| 45M Muon Induction | 4 | **9**: `L2H3` (`7.43n`), `L1H5` (`3.50n`), `L3H2` (`3.22n`), `L3H0` (`2.85n`), `L0H4` (`2.29n`), `L0H3, L0H5, L4H3, L0H6` | 49 | `96.5%` | `+0.325 nats` | `67.4% -> 61.7%` | `59.1%` | `16.00 -> 22.13` |
| 45M Muon Prose | 0 | **1**: `L0H5` (`0.27 nats`, `9.6 pp`) | 29 | `93.8%` | `+0.171 nats` | `21.1% -> 19.7%` | `62.9%` | `221.79 -> 263.21` |

Across the two shuffled 45M multiseed final checkpoints (`seed_102`, `seed_103`), single-bar Prose essential heads are: AdamW `seed_102` = `L0H7, L0H0`; AdamW `seed_103` = `L0H4`; Muon `seed_102` = `L0H4, L1H2`; Muon `seed_103` = `L0H2, L1H6`.

---

### A2. Exact All-Pairs Top-20 Maps (`190` Passes/Task), Matched Controls & Bounded Clustering

Code changes: [pairwise.py](../head_census/analytics/pairwise.py), [Stage 2 verifier](../head_census/verifier/guild_verifier.py), [search.py](../head_census/core/search.py).

#### Top-20 Exact All-Pairs (`190` Passes) & Bounded Complete-Linkage Clusters (`k <= 6`)

| Model & Task | Top-3 Synergistic Pairs (Nats) | Top-3 Synergistic Pairs (Logits) | Bounded Clusters (`k <= 6`, Logits) |
|---|---|---|---|
| GPT-2 Induction | `L5H1+L5H5` (`+1.02`), `L5H1+L6H9` (`+0.61`), `L4H11+L6H9` (`+0.55`) | `L5H1+L5H5` (`+0.80`), `L0H9+L0H10` (`+0.76`), `L6H9+L5H5` (`+0.68`) | `['L5H1', 'L5H5']`, `['L0H9', 'L0H10']`, `['L4H11', 'L6H9']`, `['L7H6', 'L5H9']` |
| GPT-2 IOI | `L5H5+L6H9` (`+0.21`), `L10H0+L9H9` (`+0.14`), `L5H5+L3H0` (`+0.10`) | `L5H5+L6H9` (`+0.42`), `L5H5+L3H0` (`+0.17`), `L9H7+L7H3` (`+0.13`) | `['L5H5', 'L6H9']` |
| GPT-2 Prose | `L0H1+L1H11` (`+0.22`), `L0H3+L1H11` (`+0.13`), `L0H1+L3H10` (`+0.12`) | `L0H1+L1H11` (`+0.18`), `L0H3+L1H11` (`+0.10`), `L0H1+L3H10` (`+0.09`) | `['L0H1', 'L1H11']` |
| 45M AdamW Ind | `L0H5+L0H0` (`+2.79`), `L0H5+L0H2` (`+2.54`), `L5H3+L4H5` (`+1.87`) | `L0H5+L0H0` (`+3.47`), `L0H5+L0H2` (`+3.14`), `L5H3+L4H5` (`+2.09`) | `L0` cluster around `L0H5` + symmetric pair `L4H5+L5H3` |
| 45M AdamW Prose | `L0H5+L0H0` (`+0.72`), `L0H5+L0H2` (`+0.56`), `L0H5+L0H7` (`+0.43`) | `L0H5+L0H0` (`+0.70`), `L0H5+L0H2` (`+0.57`), `L0H5+L0H7` (`+0.46`) | `L0` star around `L0H5` |
| 45M Muon Ind | `L0H4+L0H5` (`+1.52`), `L0H4+L0H6` (`+1.26`), `L1H5+L1H7` (`+1.17`) | `L0H4+L0H5` (`+1.90`), `L0H4+L0H6` (`+1.60`), `L0H4+L0H3` (`+1.55`) | `L0` core (`L0H3, L0H4, L0H5, L0H6`) + `L1H5+L1H7` |
| 45M Muon Prose | `L0H5+L0H4` (`+0.67`), `L0H5+L0H3` (`+0.53`), `L0H4+L0H3` (`+0.36`) | `L0H5+L0H4` (`+0.38`), `L0H5+L0H3` (`+0.33`), `L0H5+L0H6` (`+0.24`) | `L0` clique (`L0H3, L0H4, L0H5, L0H6`) |

#### Re-Testing Candidate Backup Groups Against Matched-Solo-Drop Active Controls + Keep-1 Recovery

| Model & Task | Candidate Group | Synergy (Nats / Ratio / Wins) | Synergy (Logits / Ratio / Wins) | Per-Member Keep-1 Recovery (% of Joint Drop) | Stage A Classification |
|---|---|---|---|---|---|
| GPT-2 Prose | `L0H1, L1H10, L1H11` | `+0.436` / `1.77×` / **20/20** | `+0.406` / `1.70×` / **20/20** | `L0H1: 98.4%`, `L1H10: 21.9%`, `L1H11: 29.4%` | **Parallel backup** (anchor + 2 spares) |
| GPT-2 IOI | `L0H9, L0H10, L1H1` | `+0.242` / `1.60×` / **20/20** | `+0.456` / `1.63×` / **20/20** | `L0H9: 64.1%`, `L0H10: 45.0%`, `L1H1: 34.6%` | **Parallel backup** (`sym = 0.54`) |
| GPT-2 IOI | `L3H0, L5H5, L6H9` | `+0.326` / `2.05×` / **20/20** | `+0.460` / `1.29×` / **20/20** | `L3H0: 27.6%`, `L5H5: 58.6%`, `L6H9: 32.1%` | **Parallel backup** (`sym = 0.47`) |
| GPT-2 Induction | `L0H8, L0H9, L0H10, L4H11, L5H1, L5H5, L6H9` | `+9.576` / `5.36×` / 20/20 | `+9.994` / `3.02×` / 20/20 | `L4H11: 8.0%`, `L5H5: 22.9%`, `L5H1: 26.9%`, `L0H8/L6H9: 30.9%`, `L0H9: 40.9%`, `L0H10: 46.4%` | **Serial / asymmetric chain** (`span L0–L6`, `sym = 0.17`) |
| 45M AdamW Ind | `L4H5, L5H3` | `+1.874` / `1.75×` / **19/20** | `+2.085` / `1.56×` / **19/20** | `L4H5: 64.7%`, `L5H3: 78.2%` | **Parallel backup** (symmetric pair) |
| 45M AdamW Prose | `L0H0, L0H5` | `+0.719` / `1.68×` / **20/20** | `+0.701` / `1.64×` / **20/20** | `L0H0: 45.5%`, `L0H5: 95.2%` | **Parallel backup** |
| 45M Muon Ind | `L4H3, L5H0, L5H2` | `+0.800` / `1.35×` / 17/20 | `+0.730` / `1.25×` / 16/20 | `L4H3: 48.3%`, `L5H0: 37.6%`, `L5H2: 40.1%` | **Non-synergistic** (fails matched active control) |
| 45M Muon Ind | `L0H0, L0H3, L0H4, L0H5, L0H6` | `+4.090` / `1.78×` / 20/20 | `+4.970` / `1.75×` / 20/20 | `L0H0: 6.5%`, `L0H3/6: 10.2%`, `L0H5: 12.0%`, `L0H4: 26.8%` | **Catastrophic L0 distortion** (`j_drop = 100.7%`) |
| 45M Muon Prose | `L0H0, L0H3, L0H4, L0H5, L0H6, L1H5, L2H3` | `+5.830` / `6.17×` / 20/20 | `+6.150` / `5.80×` / 20/20 | `10.0%–33.9%` | **Catastrophic L0 distortion** (`j_drop = 253.2%`) |

**IOI `seed=101` bounded-clustering verification:** Re-running Stage 1 on the saved `seed=101` IOI archive with bounded clustering (`k <= 6`) eliminates the `k=12` snowball completely (`max_k = 6`), splitting candidates into `['L0H1', 'L0H3', 'L0H8', 'L0H11', 'L1H11', 'L3H0']`, `['L5H5', 'L6H9']`, and `['L5H8', 'L6H3', 'L6H7', 'L7H1', 'L7H5', 'L7H8']` — raising verified Batch B groups from **`0` to `2`**.

---

### A3. True Sequential Backward Greedy vs. Static One-Shot LOO vs. MAP-Elites

Code changes: renamed `run_greedy_loo_baseline` -> `static_one_shot_loo` and added `run_sequential_backward_greedy` in [search.py](../head_census/core/search.py) (plus all callers/tests).

| Model & Task | Matched `k*` | Static One-Shot LOO `R_B` at `k*` | `MAP-Elites` `R_B` at `k*` | **Seq. Backward Greedy `R_B` at `k*`** | `k_95` (Batch A): Static / `MAP-Elites` / **SBG** (`R_B` at SBG `k_95`) |
|---|---:|---:|---:|---:|---|
| GPT-2 Induction | 29 | `47.5%` | `95.4%` | **`97.6%`** | `75` / `29` / **`27`** (`96.1%`) |
| GPT-2 IOI | 24 | `-5.8%` | `92.4%` | **`183.0%`** | `51` / `24` / **`20`** (`99.4%`) |
| GPT-2 Prose | 85 | `66.9%` | `92.0%` | **`93.6%`** | `117` / `85` / **`74`** (`90.8%`) |
| 45M AdamW Induction | 10 | `60.7%` | `95.5%` | **`97.0%`** | `16` / `10` / **`10`** (`97.0%`) |
| 45M AdamW Prose | 35 | `93.4%` | `94.8%` | **`97.1%`** | `37` / `35` / **`28`** (`94.5%`) |
| 45M Muon Induction | 14 | `86.5%` | `95.1%` | **`96.2%`** | `18` / `14` / **`14`** (`96.2%`) |
| 45M Muon Prose | 35 | `94.1%` | `93.8%` | **`95.0%`** | `36` / `35` / **`33`** (`93.6%`) |

**Takeaway:** `MAP-Elites` only looked superior because the old baseline was static one-shot LOO. Against true Sequential Backward Greedy, deterministic backward elimination wins **7/7** on Batch B retention at matched `k*` and finds strictly sparser or equal `95%`-retention circuits on every dense model (`N <= 144`).

---

### A4. Fixed Swappability Tables & Direct Slot-Overlap Maps on All 8 Twins

Code changes: [swap.py](../head_census/models/swap.py), [run_phase2b_swappability.py](../scripts/run_phase2b_swappability.py), [run_stage_a_twins_and_swap.py](../scripts/run_stage_a_twins_and_swap.py).

#### Swappability: Mean Single-Head vs. Simultaneous Multi-Head / Full-Model & Layer Mean vs. Min (Induction, Batch B)

| Optimizer & Fork `k` | Mean Single-Head Swap (`64` 1-at-a-time) | **Simultaneous All-64 Heads Swap** | **Simultaneous Essential-Heads Swap** | Full-Layer Mean | **Worst Layer (`min`) = L0** | Layer 6 (critical ref.) |
|---|---:|---:|---:|---:|---:|---:|
| AdamW `k=500` | `98.3%` | `22.4%` | `45.7%` | `79.4%` | **`19.0%` (L0)** | `50.8%` |
| AdamW `k=1000` | `99.0%` | `29.6%` | `64.1%` | `86.7%` | **`28.7%` (L0)** | `80.7%` |
| AdamW `k=2500` | `99.6%` | `48.6%` | **`87.2%`** | `92.3%` | **`47.9%` (L0)** | `94.4%` |
| AdamW `k=5000` | `99.9%` | `76.3%` | **`94.3%`** | `96.8%` | **`78.0%` (L0)** | `97.1%` |
| Muon `k=500` | `95.9%` | `10.9%` | `12.8%` | `63.7%` | **`12.3%` (L0)** | `96.6%` |
| Muon `k=1000` | `97.7%` | `22.0%` | `31.8%` | `81.8%` | **`28.7%` (L0)** | `96.9%` |
| Muon `k=2500` | `99.0%` | `45.6%` | **`65.5%`** | `91.8%` | **`54.7%` (L0)** | `97.7%` |
| Muon `k=5000` | `99.8%` | `78.3%` | **`92.4%`** | `97.5%` | **`87.0%` (L0)** | `99.2%` |

*(Prose shows the identical pattern: at `k=2,500`, `Mean Single-Head = 99.9% / 99.7%`, `Simultaneous All-64 = 76.3% / 64.8%`, `Simultaneous Essential = 98.4% / 97.3%`, and `Layer min = L0` at `80.5% / 74.3%` vs. `L6` at `99.3% / 98.7%`.)*

#### Direct Slot-Overlap Map Across All 8 Twin Checkpoints (Parent vs. Twin at Step 10,000)

| Optimizer & Fork `k` | Induction Essential Jaccard (Shared / Parent) | Induction Top-5 Overlap | Induction Solo-Drop Spearman `r` | Prose Essential Match (`L0H5` Raw Drop) | Prose Top-5 Overlap | Prose Solo-Drop Spearman `r` |
|---|---:|---:|---:|---|---:|---:|
| AdamW `k=500` | **`1.00`** (`6/6` exact slots) | `4/5` | `0.663` | **`1.00`** (`0.94 nats` vs `0.97`) | `4/5` | `0.859` |
| AdamW `k=1000` | **`1.00`** (`6/6` exact slots) | `5/5` | `0.859` | **`1.00`** (`0.88 nats` vs `0.97`) | `5/5` | `0.888` |
| AdamW `k=2500` | **`1.00`** (`6/6` exact slots) | `5/5` | `0.893` | **`1.00`** (`1.00 nats` vs `0.97`) | `5/5` | `0.921` |
| AdamW `k=5000` | **`1.00`** (`6/6` exact slots) | `5/5` | `0.931` | **`1.00`** (`0.90 nats` vs `0.97`) | `5/5` | `0.939` |
| Muon `k=500` | `0.60` (`6/9` shared) | `4/5` | `0.772` | `L0H5` #1 (`0.16 nats`, `5.2 pp`, below `8 pp` bar) | `4/5` | `0.827` |
| Muon `k=1000` | `0.70` (`7/9` shared) | `4/5` | `0.819` | `L0H5` #1 (`0.17 nats`, `5.5 pp`, below `8 pp` bar) | `5/5` | `0.898` |
| Muon `k=2500` | `0.90` (`9/9` shared + `L5H2`) | `5/5` | `0.945` | **`1.00`** (`0.25 nats`, `8.4 pp`) | `4/5` | `0.962` |
| Muon `k=5000` | **`1.00`** (`9/9` exact slots) | `5/5` | `0.965` | `L0H5` #1 (`0.24 nats`, `8.1 pp`, right at `3σ` noise bar) | `5/5` | `0.950` |

**Key takeaway:** Forked twins do not merely stay compatible — they grow their essential circuits in the **exact same `(l, h)` addresses** (`6/6` exact matches in AdamW from step `500`, `5%` of training, long before induction emerges!). And swapping **only the essential heads simultaneously** (`87.2%` at `k=2,500`) dramatically outperforms swapping all 64 heads at once (`48.6%`), directly motivating Track 1's Layer-0+embedding physics test and surgical grafting benchmark.

---

### A5. OLMoE-1B-7B Post-Softmax Pre-`topk` Masking Fix (`olmoe.py`)

Code changes: [olmoe.py](../head_census/models/olmoe.py), [test_olmoe_masking.py](../tests/test_olmoe_masking.py), [run_stage_a_olmoe_fix.py](../scripts/run_stage_a_olmoe_fix.py).

OLMoE-1B-7B uses `norm_topk_prob = False`. Computing 64-way `F.softmax` **before** masking and selecting `topk` among active experts using unmasked weights eliminates denominator inflation across all 16 layers (verified numerically identical to the unmasked MLP output when masking non-top-8 experts in `test_olmoe_masking_non_top8_experts_preserves_weights_and_mlp_output_identically`).

#### Saved OLMoE Masks on Batch B: Before (Pre-Softmax `-inf`) vs. After (Post-Softmax Pre-`topk`)

| Task (Intact PPL) | Saved Mask (`k / 1024`) | BEFORE: `PPL` (`Ratio`), `Δ nats`, `Top-1` | AFTER: `PPL` (`Ratio`), `Δ nats`, `Top-1` | Change in `Δ nats` |
|---|---|---|---:|---:|
| **Python Code** (`4.69`) | `MAP-Elites` `m*` (`513`) | `10.45` (`2.23×`), `+0.800 nats`, `63.0%` | `11.42` (`2.43×`), `+0.889 nats`, `65.3%` | `+11%` (real damage) |
| **Python Code** (`4.69`) | Routing Freq at `k*` (`513`) | `5.96` (`1.27×`), `+0.239 nats`, `82.4%` | **`5.28` (`1.13×`), `+0.119 nats`, `87.8%`** | **`-50%` bug removed** |
| **Python Code** (`4.69`) | Routing Freq `75%` (`768`) | `4.81` (`1.03×`), `+0.025 nats`, `93.4%` | **`4.72` (`1.01×`), `+0.005 nats`, `95.4%`** | **`-80%` bug removed** |
| **Python Code** (`4.69`) | Routing Freq `50%` (`512`) | `6.00` (`1.28×`), `+0.247 nats`, `82.5%` | **`5.30` (`1.13×`), `+0.122 nats`, `87.5%`** | **`-51%` bug removed** |
| **Python Code** (`4.69`) | Random `50%` (`512`) | `26.82` (`5.72×`), `+1.743 nats`, `46.9%` | `17.24` (`3.67×`), `+1.301 nats`, `57.5%` | `-25%` bug removed |
| **Math** (`8.50`) | `MAP-Elites` `m*` (`542`) | `17.95` (`2.11×`), `+0.748 nats`, `59.4%` | `17.64` (`2.08×`), `+0.730 nats`, `62.2%` | `-2%` (real damage) |
| **Math** (`8.50`) | Routing Freq at `k*` (`542`) | `15.42` (`1.81×`), `+0.596 nats`, `68.7%` | **`11.97` (`1.41×`), `+0.342 nats`, `75.8%`** | **`-43%` bug removed** |
| **Math** (`8.50`) | Routing Freq `75%` (`768`) | `9.14` (`1.08×`), `+0.073 nats`, `87.0%` | **`8.88` (`1.05×`), `+0.044 nats`, `90.1%`** | **`-40%` bug removed** |
| **Math** (`8.50`) | Routing Freq `50%` (`512`) | `17.46` (`2.05×`), `+0.720 nats`, `66.1%` | **`12.82` (`1.51×`), `+0.411 nats`, `73.9%`** | **`-43%` bug removed** |
| **Math** (`8.50`) | Random `50%` (`512`) | `37.69` (`4.44×`), `+1.490 nats`, `45.6%` | `23.02` (`2.71×`), `+0.996 nats`, `58.6%` | `-33%` bug removed |
| **Prose** (`30.61`) | `MAP-Elites` `m*` (`593`) | `60.49` (`1.98×`), `+0.681 nats`, `49.2%` | `53.01` (`1.73×`), `+0.549 nats`, `53.1%` | `-19%` |
| **Prose** (`30.61`) | Routing Freq `75%` (`768`) | `32.93` (`1.08×`), `+0.073 nats`, `70.2%` | **`31.56` (`1.03×`), `+0.031 nats`, `75.0%`** | **`-58%` bug removed** |
| **Prose** (`30.61`) | Routing Freq `50%` (`512`) | `125.40` (`4.10×`), `+1.410 nats`, `38.8%` | `182.16` (`5.95×`), `+1.784 nats`, `38.2%` | `+27%` (Batch-A topic overfit) |
| **Prose** (`30.61`) | Random `50%` (`512`) | `210.46` (`6.88×`), `+1.928 nats`, `32.9%` | `124.76` (`4.08×`), `+1.405 nats`, `41.1%` | `-27%` bug removed |

**Interpretation:**
- The `~2×` PPL jump reported for Phase 3's `MAP-Elites` masks was **genuinely caused by bad masks** (near-random expert selection dropping `~40%` of active slots), not merely the softmax bug.
- Conversely, **43%–80%** of the measured nats loss on **routing-frequency pruning** in Code and Math (and at 25% pruning on Prose) was caused by our own pre-softmax denominator-shift bug! With the bug fixed, 25% routing-frequency pruning is almost lossless (`1.01×–1.05×` PPL), and 50% routing-frequency pruning on Python Code holds `PPL = 5.30` (`1.13×` intact, `87.5%` top-1 agreement) — making Track 3's head-to-head kill test against 4-bit quantization on HumanEval & GSM8K genuinely informative.

---

### A6. Verification & Saved Artifacts

- **Unit tests:** `uv run pytest -v` -> **`33 passed`** (covering single-bar essentiality, raw-unit unused reporting, bounded `k <= 6` clustering, all-pairs top-k & matched-solo-drop controls, `static_one_shot_loo` vs `run_sequential_backward_greedy`, simultaneous subset & full-attention swaps, OLMoE post-softmax non-top-8 weight/MLP identity, and GPU UUID safety guards).
- **Saved Stage A data files:**
  - [stage_a_gpt2_45m.json](file:///mnt/backup/models/census-runs/stage-a-microscope/stage_a_gpt2_45m.json)
  - [stage_a_twins_and_swap.json](file:///mnt/backup/models/census-runs/stage-a-microscope/stage_a_twins_and_swap.json)
  - [stage_a_olmoe_fix.json](file:///mnt/backup/models/census-runs/stage-a-microscope/stage_a_olmoe_fix.json)
