# Theseus — Track 1 Part 1E: Procrustes Basis Alignment, Head-Permutation Transplants, Linear Interpolation Barriers & `O(512)`-Invariant Noether Charges

*Date: 2026-12-10 · Strictly zero new training (existing `45M` `8L × 8H` `TinyGPT` checkpoints only) · Pinned exclusively to RTX 4090 by UUID · Strict Batch A (`11,456` unlabeled tokens: `4,096` Prose + `4,096` Code + `3,264` Induction, zero overlap) → held-out Batch B (`11,456` tokens) hygiene · [test_track1_procrustes.py](../tests/test_track1_procrustes.py): 4/4 passing before & after run*

---

## Executive Summary & Blunt Verdicts

Part 1E tests whether the raw-weight swap failures in **cross-optimizer forks (`AdamW <-> Muon`)** and **cross-early-window domain shocks (`mixed_control <-> code_first`)** are merely orthogonal residual-stream basis rotations/rescalings + within-layer head permutations, or genuinely incompatible circuit computations.

### Critical Methodological Finding (Caught by the Same-Basin Positive Control)
Before interpreting the target pairs, the same-basin positive control (`parent_seed201 <- twin_k0500_r0`) exposed a crucial geometric confound in naive residual-stream alignment:
- Fitting $R_l^{\text{out}}$ on the **pre-block residual stream $X_l$** (`ortho_residual`, `ortho_interface`, `similarity_interface`, `ridge_upper_bound`) **degrades even `twin_k0500_r0`** on multi-layer Induction `simEss` (`67.9%` raw → `44.5%` `ortho_interface` → `24.5%` `similarity_interface` → `12.2%` `ridge_upper_bound`) and `L2_attn` (`74.9% → 52.9% → 38.1% → 20.7%`), and *reduces* per-head $\Delta X_{l,h}$ cosine (`0.544 → 0.456`).
- **Why:** (1) Pre-block $X_l$ is dominated by MLP and embedding variance (`wte + mlp_0..l-1`), so rotating $X_l$ misrotates the orthogonal attention-write subspace $\Delta X_l = \text{attn}_l(\text{LN}_{1,l}(X_l))$; (2) MSE-optimal similarity scaling $\alpha = \text{Tr}(\Sigma)/\|A\|_F^2 = \cos \cdot (\|B\|_F/\|A\|_F)$ introduces regression-to-the-mean shrinkage ($\alpha_{\text{in}} \approx 0.83–0.85$ even when $\|U^D\| = \|U^H\|$), shrinking $q \cdot k$ by $\sim 0.72$ and exponentially damping multi-layer chains.
- **Fix (still strictly 1 orthogonal matrix + 1 scalar per interface, fitted purely on unlabeled Batch A):** Alongside all 5 canonical regimes, we evaluated **`attn_out_ortho`** ($R_l^{\text{in}}$ on $U_l$, $R_l^{\text{out}}$ on $\Delta X_l$, $\alpha = 1$) and **`attn_out_norm_matched`** (same, with norm-preserving ratios $\gamma_l^{\text{in}} = \|U^D\|_F/\|U^H\|_F$, $\gamma_l^{\text{out}} = \|\Delta X^H\|_F/\|\Delta X^D\|_F$). This immediately validates on every positive control (`twin_k0500_r0`: Induction `simEss` **`67.9% → 84.8%`**, `L2_attn` **`74.9% → 96.0%`**, `L0_attn` **`76.9% → 97.4%`**, beating Part 1B's `L0+wte(tied)` `92.1%` *without touching `wte`*; `code_window_500_1000`: Induction `simEss` **`28.1% → 81.2%`**, Prose `L0` **`35.2% → 92.2%`**) while **every mandatory negative control collapses right back to the ablation floor (`2.2%–5.8%`)**.

### Verdict Scorecard on Every Falsifiable Claim

| Claim / Question | Key Evidence (Batch B) | Blunt Verdict |
|---|---|---|
| **1. Cross-optimizer (`AdamW <-> Muon` at `k=500`):** Is raw swap failure pure orthogonal basis rotation + norm mismatch, or incompatible circuits? | **Both.** Muon inflates residual norms **`4.4×–6.1×`** (`L1–L7`) and $\Delta X_l$ **`5.8×`**, and explodes `O(512)`-invariant Noether charges (`3.8×` $C_{QK}$, `8.1×` $C_{VO}$). Hungarian finds **`62/64` exact identity slots** (`cos = 0.404`). Fixing $\Delta X_l$ rotation + norm rescues **Prose `L0H6` (`22.9% → 97.7%`, rev `69.9% → 87.7%`)** and single-layer `L1–L7` (`77.6%–99.8%`), **yet multi-layer Induction `simEss` fails to fully recover** (`parent <- muon`: `42.1%`, `Acc 2.3%`, *below* independent-init null `53.9%`; `muon <- parent`: **`5.6%`, `Acc 0.0%`**; pre-block $X_l$ / ridge all `<= 2.1%`). Muon kept `6/8` parent Induction slots, dropped `L2H6/L5H5`, and recruited `L0H3/L2H1`. | **Mixed (Split by Depth):** Basis+norm accounts for `L0H6` Prose & single layers; **genuine circuit/geometry incompatibility persists on multi-layer Induction** (`5.6%–42.1%`, `0–2.3%` Acc). |
| **2. Cross-window (`mixed <-> code_first`, `n=3` seeds):** Is cross-valley failure pure orthogonal rotation + head permutation, or incompatible circuit topology? | **Razor-sharp split by depth.** Under `attn_out_norm_matched` + Hungarian: **Layer-0 Prose/Code anchors ARE rescued across valleys** (`seed=301`: `L0H5 -> L0H1` **`95.8%`** vs `83.9%` abl / `85.1%` neg ctrl, `L0_attn` **`13.1% → 91.2%`** Prose / **`1.3% → 93.7%`** Code; `seed=302`: `L0H3 -> L0H0` **`92.3%`**, `L0_attn` **`-26.9% → 88.0%`**; `seed=303`: `L0_attn` **`-40.9% → 89.5%`**) — matching independent-init null (`96.8% / 93.2%`). **Conversely, multi-layer Induction `simEss` & `simAll64` FAIL COMPLETELY in `3/3` seeds (`4.1%–10.5%`, `0.0–0.1%` Acc, `simAll64 = 5.8%–14.6%`) — far worse than independent-init null (`53.9%`, `simAll64 = 47.3%`)!** | **Refines Part 1C-bis Exp 4:** Layer-0 Prose/Code *is* $O(512)$ + permutation-equivalent across valleys; **multi-layer Induction is genuinely topologically incompatible** (`code_first` shifted circuit depth shallower). |
| **3. Negative controls:** Can fitted $R_l$ matrices synthesize circuits from wrong/non-essential donor heads? | Across all pairs, transplanting non-essential donor heads or applying a deranged permutation $\pi_l^{\text{wrong}}$ with the **exact same** `similarity_interface`, `attn_out_norm_matched`, and `ridge_upper_bound` matrices collapses Induction `simEss` right back to the ablation floor (`2.2%–7.5%`, `0.0%` Acc) and Prose anchors back to ablation (`82.5%–90.0%`). | **Refuted (Clean Hygiene):** $R_l$ transports compatible heads; it never synthesizes missing circuits. |
| **4. Linear interpolation barriers:** Do slots commit at `k=250` before linear barriers vanish? Do `0–500` vs `500–1000` sit across vs inside a flat linear valley? | **Part 1A:** At `k=250` (where Induction `J = 0.67–0.75`), whole-model barrier is still **`+0.78n` Prose / `+3.03n` Induction** (`+0.41n / +0.97n` at `k=500`), while **`(wte+L0)`-only barrier is already negative (`-0.26n / -0.27n`)**. **Part 1C:** Neither `0–500` (`+3.23n PRO / +8.47n IND / +2.23n COD`) nor `500–1000` (`+2.04n / +7.27n / +0.59n`) sits in a zero-barrier linear valley, though the **Code barrier drops `3.8×–6.6×`** across step 500 (`2.23n → 0.59n → 0.34n`). | **Yes for pre-LMC lock-in (`k=250`); Nuanced for Part 1C:** Slot lock-in precedes flat whole-model LMC; `500–1000` is a curved/non-zero-barrier same-topology basin. |
| **5. Behavioral emergence (`parent_seed201`):** Does slot lock-in (`k=100 → 250`) precede behavioral emergence on the exact same run? | At steps `100`, `250`, `500`, and `1,000`, Batch B Induction accuracy is **`0.0%`** (`PPL = 94,811 / 106,611 / 189,009 / 59,564`). Induction emerges only between steps **`1,000` and `2,500`** (`0.0% → 25.1%`, `PPL 59,564 → 245.0`). | **Decisively Confirmed:** Slot addresses commit `4×–10×` earlier in tokens than Induction emergence. |
| **6. `O(512)`-invariant Noether charges (`routh-audit` bridge):** Are charges invariant? Do they separate optimizers, essential heads, or swap retention? | **(a)** Numerically invariant to **`1.8e-15 – 9.9e-14`** (`< 1e-10`). **(b)** Muon explodes `||C_QK||_F` **`3.8×`** (`26.42 vs 7.03`) and `||C_VO||_F` **`8.1×`** (`21.50 vs 2.67`), proving non-orthogonal weight divergence. Within-model: `||C_QK||_F` & `||C_VO||_F` are **null** vs `essential` status (`p = 0.33–0.94`), while RoPE-plane `||c_p||_2` is directionally **`1.6×–2.2×` higher** on Induction `essential` heads in `5/6` models (`p = 0.031–0.155`). Model-level charge distance cleanly separates same-basin (`5.30`) vs different-valley (`10.08`) vs cross-opt (`26.34`), but per-head (64-head) distance does not predict aligned single-head swap retention (`Sp = -0.13 to +0.28`). | **Invariance & Macro-Geometry Confirmed; Per-Head Predictor Null** (with suggestive `||c_p||_2` signal on Induction heads). |

---

## Deliverable 1 & 2.1: Cross-Optimizer Dissociation (`parent_seed201 <-> crossopt_muon_k0500`)

### Alignment Residuals (Batch A → Held-Out Batch B) & Residual-Stream Scale Mismatch
Muon's orthogonalized updates inflate internal norms dramatically relative to AdamW: across layers `L1–L7`, host/donor Frobenius ratios are `||X^H||/||X^D|| = 0.163–0.227` (Muon residual stream is **`4.4×–6.1×` larger**; `L0 = 1.45×`) and `||DX^H||/||DX^D|| = 0.17` (Muon attention output is **`5.8×` larger**).

| Direction & Alignment Regime | Batch A Res (`in / out / DX`) | Batch B Res (`in / out / DX`) | Hungarian ID (`64`) | Mean Matched / Same Cos |
|---|---:|---:|---:|---:|
| `parent <- muon` · `raw_unaligned` | `1.172 / 4.598 / 5.774` | `1.172 / 4.609 / 5.758` | `60/64` | `0.200 / 0.200` |
| `parent <- muon` · `ortho_residual` ($\alpha=1$) | `0.699 / 4.111 / 5.793` | `0.715 / 4.135 / 5.779` | — | — |
| `parent <- muon` · `ortho_interface` ($\alpha=1$) | `0.680 / 4.111 / 5.793` | `0.696 / 4.135 / 5.779` | `57/64` | `0.179 / 0.177` |
| `parent <- muon` · `similarity_interface` | `0.577 / 0.528 / 1.776` | `0.590 / 0.541 / 1.769` | `57/64` | `0.179 / 0.177` |
| `parent <- muon` · `ridge_upper_bound` ($\lambda=10^{-3}$) | `0.291 / 0.406 / 1.806` | `0.316 / 0.442 / 1.800` | `58/64` | `0.171 / 0.169` |
| `parent <- muon` · `attn_out_ortho` ($\Delta X_l, \alpha=1$) | `0.680 / 5.298 / 5.298` | `0.696 / 5.297 / 5.297` | `62/64` | `0.404 / 0.403` |
| **`parent <- muon` · `attn_out_norm_matched`** | `0.609 / 0.738 / 0.738` | `0.624 / 0.756 / 0.756` | **`62/64`** | **`0.404 / 0.403`** |
| `muon <- parent` · `attn_out_norm_matched` | `0.609 / 0.738 / 0.738` | `0.624 / 0.756 / 0.756` | **`62/64`** | **`0.404 / 0.403`** |

*(Batch A → Batch B generalization gap is tiny `~0.015–0.025`, confirming zero overfitting. Notice `similarity_interface` on $X_l$ cuts $X_l$ residual `4.61 → 0.54`, yet leaves $\Delta X_l$ residual at `1.77`! Aligning $\Delta X_l$ directly cuts $\Delta X_l$ residual `5.76 → 0.756` and doubles per-head cosine `0.200 → 0.404` with `62/64` exact identity matches!)*

### Cross-Optimizer Transplant Results on Batch B (Both Directions)
*(Intact `parent_seed201`: IND `CE=3.406, PPL=30.2, Acc=54.8%`, `abl_simEss=2.5%`; PRO `CE=5.297, PPL=199.7, Acc=21.4%`, `abl_L0H6=87.0%`. Intact `crossopt_muon_k0500`: IND `CE=2.762, PPL=15.8, Acc=66.9%`, `abl_simEss=-0.1%`; PRO `CE=5.293, PPL=199.0, Acc=22.0%`, `abl_L0H6=70.9%`.)*

| Direction & Regime | IND `simEss` (`same` / `hung`) (`CE / PPL / KLD / Acc / Top1`) | IND `simAll64` | IND `L0` → `L2` → `L6` | PRO `simEss` (`L0H6`) (`CE / KLD / Acc / Top1`) | PRO `L0` / `simAll64` |
|---|---|---:|---|---:|---:|
| **`parent <- muon`** · `raw_unaligned` | `13.4% / 13.4%` (`10.87 / 52k / 4.44 / 2.0% / 9.2%`) | `-61.0%` | `-4.2% / -0.2% / 40.5%` | `22.9%` (`7.72 / 2.41 / 7.1%`) | `-32.9% / -18.7%` |
| `parent <- muon` · `ortho_residual` | `-6.0% / -2.4%` (`12.53 / 278k / 4.83 / 0.1%`) | `1.3%` | `-9.2% / 6.2% / 77.2%` | `33.2%` (`7.40 / 2.25 / 7.3%`) | `-40.0% / -33.5%` |
| `parent <- muon` · `ortho_interface` | `-6.1% / 0.1%` (`12.54 / 280k / 4.84 / 0.0%`) | `1.8%` | `-17.8% / 5.3% / 78.4%` | `29.0%` (`7.53 / 2.35 / 6.8%`) | `-45.3% / -38.5%` |
| `parent <- muon` · `similarity_interface` | `-2.9% / -3.1%` (`12.27 / 213k / 4.06 / 0.0%`) | `-14.2%` | `-9.0% / 12.3% / 90.8%` | `65.0%` (`6.40 / 1.19 / 12.6%`) | `-10.3% / -23.0%` |
| `parent <- muon` · `ridge_upper_bound` | `-2.4% / -1.7%` (`12.23 / 205k / 4.01 / 0.0%`) | `-23.1%` | `-12.4% / 12.8% / 85.8%` | `76.6%` (`6.03 / 0.84 / 15.3%`) | `-19.4% / -66.2%` |
| `parent <- muon` · `attn_out_ortho` | `28.9% / 28.9%` (`9.53 / 13.7k / 3.62 / 3.3%`) | `10.6%` | `-5.1% / 26.5% / 84.8%` | `47.7%` (`6.94 / 1.67 / 10.1%`) | `9.4% / -42.3%` |
| **`parent <- muon` · `attn_out_norm_matched`** | **`42.1% / 42.1%`** (`8.40 / 4,427 / 2.03 / 2.3% / 10.0%`) | `8.6%` | `27.9% /` **`77.6%`** `/ 99.0%` | **`97.7%`** (`5.37 / 0.105 / 21.1% / 79.3%`) | `39.6% / -16.2%` |
| *Neg Ctrl (`parent <- muon`, `attn_out_norm`)* | `non-ess = 5.2% (0.0%)` · `wrong_perm = 5.4% (0.0%)` | — | — | `non-ess = 89.9%` · `wrong = 90.0%` | — |
| **`muon <- parent`** · `raw_unaligned` | `-0.7% / -0.7%` (`11.68 / 118k / 4.41 / 0.0%`) | `-14.6%` | `-2.9% / ...` | `69.9%` (`6.19 / 0.90 / 15.1%`) | `-14.2% / -39.6%` |
| `muon <- parent` · `similarity_interface` | `2.1% / 1.6%` (`11.43 / 92k / 4.13 / 0.0%`) | `-29.9%` | `-3.2% / ...` | `71.0%` (`6.16 / 0.89 / 15.6%`) | `-7.9% / -46.1%` |
| `muon <- parent` · `ridge_upper_bound` | `-0.9% / -0.9%` (`11.69 / 120k / 4.30 / 0.0%`) | `-5.1%` | `-3.1% / ...` | `68.3%` (`6.24 / 0.97 / 15.0%`) | `-0.4% / -55.1%` |
| **`muon <- parent` · `attn_out_norm_matched`** | **`5.6% / 5.6%`** (`11.12 / 67.5k / 3.88 / 0.0% / 8.6%`) | `-15.1%` | `37.1% / ...` | **`87.7%`** (`5.66 / 0.402 / 18.5% / 61.1%`) | **`71.2%`** `/ 26.9%` |
| *Neg Ctrl (`muon <- parent`, `attn_out_norm`)* | `non-ess = -5.7% (0.0%)` · `wrong_perm = -3.5% (0.0%)` | — | — | `non-ess = 58.4%` · `wrong = 58.4%` | — |

*(Per-layer `L0..L7` under `attn_out_norm_matched` for `parent <- muon`: Prose `[39.6, 96.5, 92.3, 93.6, 89.1, 93.6, 98.2, 97.4]%`; Induction `[27.9, 98.7, 77.6, 91.2, 82.8, 87.6, 99.0, 99.8]%`. Note that `simAll64` Hungarian matches `simAll64` same-index identically because within-layer head summation is permutation-invariant.)*

### Full Single-Bar & Top-10 Solo-Drop Profile: `crossopt_muon_k0500` vs. `parent_seed201`
Did Muon merely keep parent slots or recruit new ones? **It kept `6/8` parent Induction slots (`L0H2, L0H6, L2H7, L3H2, L4H0, L6H1`), kept `1/1` Prose slot (`L0H6`), dropped `L2H6` and `L5H5`, and genuinely recruited 2 new Induction slots (`L0H3`, `L2H1`) while sharpening `L2H7` (`38.5% → 71.7%`) and `L3H2` (`9.5% → 45.5%`):**

| Muon Rank | Induction Head | Muon Drop (`nats` / `%R_B` / Ess) | Parent Drop (`nats` / `%R_B` / Ess) | Prose Head | Muon Drop (`nats` / `%R_B` / Ess) | Parent Drop (`nats` / `%R_B` / Ess) |
|---:|---|---:|---:|---|---:|---:|
| #1 | **`L2H7`** | `6.348` (`71.7%`, **Yes**) | `3.313` (`38.5%`, **Yes**) | **`L0H6`** | `0.867` (`29.1%`, **Yes**) | `0.408` (`13.0%`, **Yes**) |
| #2 | **`L3H2`** | `4.033` (`45.5%`, **Yes**) | `0.814` (`9.5%`, **Yes**) | `L2H7` | `0.181` (`6.1%`, No) | `0.119` (`3.8%`, No) |
| #3 | **`L0H6`** | `2.453` (`27.7%`, **Yes**) | `1.202` (`14.0%`, **Yes**) | `L0H2` | `0.147` (`4.9%`, No) | `0.151` (`4.8%`, No) |
| #4 | **`L6H1`** | `1.652` (`18.7%`, **Yes**) | `1.632` (`18.9%`, **Yes**) | `L0H5` | `0.080` (`2.7%`, No) | `0.107` (`3.4%`, No) |
| #5 | **`L4H0`** | `1.530` (`17.3%`, **Yes**) | `2.745` (`31.9%`, **Yes**) | `L1H2` | `0.078` (`2.6%`, No) | `0.057` (`1.8%`, No) |
| #6 | **`L0H2`** | `1.469` (`16.6%`, **Yes**) | `1.042` (`12.1%`, **Yes**) | `L0H3` | `0.072` (`2.4%`, No) | `0.006` (`0.2%`, No) |
| #7 | **`L0H3`** *(new)* | `0.817` (`9.2%`, **Yes**) | `-0.092` (`-1.1%`, No) | `L0H4` | `0.070` (`2.3%`, No) | `0.066` (`2.1%`, No) |
| #8 | **`L2H1`** *(new)* | `0.731` (`8.3%`, **Yes**) | `0.430` (`5.0%`, No) | `L3H2` | `0.066` (`2.2%`, No) | `0.036` (`1.1%`, No) |
| #9 | `L0H5` | `0.691` (`7.8%`, No) | `0.193` (`2.2%`, No) | `L0H0` | `0.057` (`1.9%`, No) | `0.038` (`1.2%`, No) |
| #10 | `L1H2` | `0.639` (`7.2%`, No) | `0.502` (`5.8%`, No) | `L7H7` | `0.048` (`1.6%`, No) | `0.055` (`1.7%`, No) |

*(Parent-only essential heads dropped by Muon: `L2H6` [parent `#1`!] and `L5H5`. This asymmetric circuit factorization explains why `parent <- muon` partially recovers at `42.1%` while `muon <- parent` stays dead at `5.6%`: AdamW's weaker `L2H7` and `L3H2` cannot carry Muon's concentrated `71.7% + 45.5%` bottleneck.)*

---

## Deliverable 2.2: Cross-Window Domain Shock (`mixed_control <-> code_first`, `n = 3` Seeds)

### `seed = 301` Forward (`mixed_control <- code_first`) & Reverse (`code_first <- mixed_control`) + `seed = 302, 303` Replicates

| Pair & Regime | Batch B Res (`in / out / DX`) | **PRO** `same` / `role` / `hung` (`KLD`, `Acc`) | **PRO** `L0` / `simAll64` | **COD** `L0` / `simAll64` | **IND** `same` / `hung` / `roleInd` (`Acc`) | **IND** `L0` / `simAll64` |
|---|---:|---|---:|---:|---|---:|
| **`s301_mix <- s301_cf`** *(abl: PRO `83.9%`, IND `3.4%`)* | | | | | | |
| · `raw_unaligned` | `1.281 / 1.321 / 1.379` | `87.3% / 85.8% / 86.0%` (`0.56`, `17.0%`) | `13.1% / -22.6%` | `1.3% / 11.5%` | `2.8% / 0.1% / 0.6%` (`0.0%`) | `1.9% / -1.6%` |
| · `ortho_residual` | `0.654 / 0.600 / 1.385` | `87.4% / 90.1% / 91.0%` (`0.37`, `18.2%`) | `34.2% / 24.9%` | `47.8% / 10.1%` | `4.0% / 4.3% / 1.7%` (`0.0%`) | `14.4% / -11.0%` |
| · `ortho_interface` | `0.640 / 0.600 / 1.385` | `87.8% / 90.4% / 91.0%` (`0.38`, `18.2%`) | `34.4% / 27.5%` | `51.6% / 24.3%` | `4.1% / 4.4% / 2.0%` (`0.0%`) | `22.9% / -9.2%` |
| · `similarity_interface` | `0.611 / 0.576 / 1.184` | `87.9% / 90.5% / 91.1%` (`0.38`, `18.0%`) | `31.2% / 31.1%` | `42.7% / 27.9%` | `4.0% / 4.2% / 1.2%` (`0.0%`) | `21.4% / -3.4%` |
| · `ridge_upper_bound` | `0.532 / 0.480 / 1.301` | `88.1% / 90.5% / 90.5%` (`0.41`, `17.9%`) | `27.8% / 15.0%` | `42.4% / 23.8%` | `4.3% / 3.2% / -9.4%` (`0.0%`) | `23.9% / -8.9%` |
| · `attn_out_ortho` | `0.640 / 0.903 / 0.903` | `87.6% / 94.8% /` **`96.1%`** (`0.195`, `20.3%`) | `90.6% / 76.1%` | `93.1% / 84.6%` | `7.3% / 10.4% / 4.6%` (`0.1%`) | `81.7% / 8.1%` |
| · **`attn_out_norm_matched`** | `0.648 / 0.900 / 0.900` | `87.3% / 95.0% /` **`95.8%`** (`0.205`, `20.3%`) | **`91.2% / 76.4%`** | **`93.7% / 84.5%`** | **`7.2% / 10.5% / 4.3%`** (`0.1%`) | **`82.3%`** `/ 5.8%` |
| · *Neg Ctrl (`attn_out_norm`)* | — | `non-ess = 85.1%` · `wrong = 85.1%` | — | — | `non-ess = 2.3%` · `wrong = 4.4%` | — |
| **`s301_cf <- s301_mix` (rev)** *(abl: PRO ess `34.5%`, IND `7.2%`)* | | *(PRO `simEss` `L0H0+L0H5` same / hung)* | | | | |
| · `raw_unaligned` | `1.281 / 1.321 / 1.379` | `52.6% / 52.4%` (`1.52`, `9.1%`) | `-14.4% / -27.9%` | `-1.0% / -19.2%` | `2.6% / 6.7% / -4.4%` (`0.0%`) | `3.4% / 1.8%` |
| · `similarity_interface` | `0.611 / 0.576 / 1.184` | `56.9% / 68.8%` (`1.05`, `12.5%`) | `18.2% / 9.4%` | `-38.3% / -36.0%` | `6.7% / 5.3% / 5.5%` (`0.1%`) | `25.0% / 6.0%` |
| · **`attn_out_norm_matched`** | `0.648 / 0.900 / 0.900` | `68.1% /` **`91.6%`** (`0.330`, `18.0%`) | **`89.3% / 67.4%`** | **`90.4% / 75.8%`** | **`7.5% / 9.3% / -0.3%`** (`0.0%`) | **`81.5%`** `/ 14.6%` |
| · *Neg Ctrl (`attn_out_norm`)* | — | `non-ess = 50.6%` · `wrong = 79.2%` | — | — | `non-ess = 7.5%` · `wrong = 7.5%` | — |
| **`s302_mix <- s302_cf`** *(abl: PRO `82.1%`, IND `-1.8%`)* | | | | | | |
| · `raw_unaligned` | `1.298 / 1.327 / 1.404` | `84.1% / 82.7% / 82.7%` (`16.6%`) | `-26.9% / -49.2%` | `18.2% / 5.9%` | `-4.3% / -4.1% / -2.3%` (`0.0%`) | `-3.7% / -7.4%` |
| · `similarity_interface` | `0.629 / 0.587 / 1.196` | `86.3% / 86.1% / 86.2%` (`17.3%`) | `2.0% / -5.1%` | `-14.3% / -27.2%` | `-2.9% / -1.6% / -2.9%` (`0.0%`) | `10.6% / -4.0%` |
| · **`attn_out_norm_matched`** | `0.669 / 0.921 / 0.921` | `84.9% / 92.3% /` **`92.3%`** (`0.171`, `18.8%`) | **`88.0% / 66.9%`** | **`94.2% / 80.8%`** | **`-3.0% / 4.1% / -0.9%`** (`0.0%`) | **`87.5%`** `/ 10.4%` |
| · *Neg Ctrl (`attn_out_norm`)* | — | `non-ess = 86.3%` · `wrong = 82.5%` | — | — | `non-ess = -4.1%` · `wrong = -1.0%` | — |
| **`s303_mix <- s303_cf`** *(abl: PRO `94.5%`, IND `4.0%`)* | | *(same / roleL0 `L0H5->L0H4` / hung)* | | | | |
| · `raw_unaligned` | `1.248 / 1.257 / 1.387` | `96.1% / 93.8% / 96.1%` | `-40.9% / -47.2%` | `-55.0% / -5.9%` | `3.9% / 4.1% / 3.9%` (`0.0%`) | `-16.4% / -0.8%` |
| · `similarity_interface` | `0.635 / 0.596 / 1.203` | `97.6% / 96.4% / 97.6%` | `4.3% / 4.1%` | `-0.7% / 0.1%` | `3.4% / 4.5% / 2.4%` (`0.0%`) | `22.1% / 3.2%` |
| · **`attn_out_norm_matched`** | `0.677 / 0.922 / 0.922` | `98.0% /` **`99.4%`** `/ 98.0%` (`0.112`) | **`89.5% / 62.5%`** | **`92.6% / 73.6%`** | **`5.2% / 9.1% / 15.2%`** (`0.1%`) | **`87.5%`** `/ 13.6%` |
| · *Neg Ctrl (`attn_out_norm`)* | — | `non-ess = 94.3%` · `wrong = 95.4%` | — | — | `non-ess = 3.8%` · `wrong = 3.4%` | — |

*(Note: on `s301_mix <- s301_cf`, dual anchor `L0H0->L0H1, L0H5->L0H5` jumps `83.8%` raw → `96.4%` `attn_out_norm_matched` [`97.3%` `attn_out_ortho`, `Acc 20.5%`]; and Hungarian automatically discovers `L0H5 -> L0H1` on `seed=301`, `L0H3 -> L0H0` on `seed=302`, and `L0H0->L0H0, L0H1->L0H5` on reverse `seed=301` strictly from unlabeled Batch A activations! On `seed=303`, cross-layer `L1H3 -> L0H4` fails at `20.1%` under `attn_out_norm_matched`, whereas same-layer `L0H5 -> L0H4` rescues to `99.4%`.)*

---

## Deliverable 2.3 & 2.4: Positive Controls & Independent-Init Null Reference (`null_fresh_seed202`)

| Pair (`Host <- Donor`) | Hungarian ID (`64`) | Batch B Res (`in / DX`, `attn_out_norm`) | IND `simEss` (`raw` → `simIF` → **`attn_out_norm`** [`same / hung`]) | IND `simAll64` (`raw` → **`attn_out_norm`**) | IND `L0` (`raw` → **`attn_out_norm`**) | PRO `simEss` / `L0` / `simAll64` (`attn_out_norm`) |
|---|---:|---:|---|---:|---:|---|
| **`parent <- twin_k0000_r0`** | `45/64` | `0.559 / 0.664` | `10.6% → 8.6% →` `17.3% /` **`74.6%`** | `22.6% →` **`71.6%`** | `34.5% →` **`94.8%`** | `98.0% / 95.8% / 89.3%` |
| **`parent <- twin_k0100_r0`** | `52/64` | `0.556 / 0.721` | `9.2% → 9.5% →` `12.7% / 16.2%` | `18.6% → 45.6%` | `2.8% →` **`92.2%`** | `97.5% / 95.6% / 85.2%` |
| **`parent <- twin_k0250_r0`** | `62/64` | `0.529 / 0.612` | `26.1% → 12.1% →` `32.3% /` **`78.8%`** | `62.3% →` **`77.8%`** | `72.6% →` **`96.2%`** | `98.4% / 97.3% / 92.7%` |
| **`parent <- twin_k0500_r0`** | **`64/64`** | `0.498 / 0.565` | `67.9% → 24.5% →` **`84.8% / 84.8%`** (`Acc 36.2%`) | `68.9% →` **`80.4%`** | `76.9% →` **`97.4%`** | **`98.9% / 98.2% / 93.6%`** |
| **`s301_mix <- win_500_1000`** | `62/64` | `0.578 / 0.710` | `28.1% → 15.4% →` `67.6% /` **`81.2%`** | `4.8% →` **`70.0%`** | `-6.8% →` **`84.3%`** | `97.9% / 92.2% / 86.6%` |
| **`s301_mix <- win_1000_1500`** | **`64/64`** | `0.510 / 0.625` | `43.1% → 20.9% →` **`51.2% / 51.2%`** | `-0.4% →` **`74.8%`** | `1.3% →` **`88.5%`** | `98.7% / 95.9% / 92.0%` |
| **`parent <- null_seed202`** *(Null!)* | `9/64` | `0.623 / 0.875` | `3.9% → 5.4% →` `5.0% /` **`53.9%`** (`Acc 5.9%`, `KLD 1.39`) | `-63.8% →` **`47.3%`** | `-5.1% →` **`89.4%`** | **`96.8%` (hung) `/ 93.2% / 77.6%`** |

*(Negative controls on `twin_k0500_r0` under `attn_out_norm_matched`: IND `non-ess = 5.8%`, `wrong = 4.8%`; PRO `non-ess = 89.6%`, `wrong = 89.2%`. On `null_seed202`: IND `non-ess = 4.3%`, `wrong = 3.2%`; PRO `non-ess = 90.6%`, `wrong = 89.6%`. On `win_1000_1500`: IND `non-ess = 2.2%`, `wrong = 4.7%`; PRO `non-ess = 84.5%`, `wrong = 87.2%`.)*

**Why `null_seed202` (`53.9%`) crushes `code_first` (`4.1%–10.5%`) on Hungarian-aligned Induction:** Both `parent_seed201` and `null_fresh_seed202` were trained on identical FineWeb-Edu Prose and built Induction circuits at the same depth (`L0 + L2–L6`), so within-layer $O(512)$ rotation + head permutation finds compatible partners (`53.9%`, `simAll64 = 47.3%`, `L0..L7 = [89.4, 101.6, 64.3, 90.1, 93.9, 86.9, 95.4, 96.5]%`). By contrast, `code_first` shifted Induction circuits into **different layers** (shallower depth), so even optimal within-layer $O(512)$ + Hungarian matching (`4.1%–10.5%`) AND cross-layer rank-matched ridge (`-11.4% to -3.2%`) fail completely!

---

## Deliverable 3.1: Straight-Line Weight-Interpolation Loss Barriers ($\lambda \in \{0, 0.25, 0.5, 0.75, 1.0\}$)

| Pair (`Model A vs Model B`) | Whole-Model Midpoint Barrier (`PRO / IND / COD` nats) | Whole-Model Max Barrier (`PRO / IND`) | `(wte_tied + L0_attn)`-Only Midpoint Barrier (`PRO / IND` nats) |
|---|---:|---:|---:|
| `parent_seed201` vs `twin_k0000_r0` | `+1.404n / +7.230n` | `+1.404n / +7.230n` | **`-0.705n`** `/ +0.117n` |
| `parent_seed201` vs `twin_k0100_r0` | `+1.523n / +6.714n` | `+1.523n / +6.714n` | **`-0.643n`** `/ +0.506n` |
| **`parent_seed201` vs `twin_k0250_r0`** *(slot lock-in!)* | **`+0.778n / +3.031n`** | `+0.778n / +3.031n` | **`-0.258n / -0.267n`** |
| `parent_seed201` vs `twin_k0500_r0` | `+0.405n / +0.973n` | `+0.405n / +0.973n` | **`-0.130n / -0.074n`** |
| `parent_seed201` vs `crossopt_muon_k0500` | **`+2.238n / +6.417n`** | `+2.238n / +6.417n` | `+0.880n / +1.394n` |
| `parent_seed201` vs `null_fresh_seed202` | `+4.543n / +9.770n` | `+4.543n / +9.770n` | `+1.551n / +3.136n` |
| `s301_mixed` vs `code_first_0_100` | `+3.249n / +8.319n / +2.552n` | `+3.249n / +8.319n` | `-0.323n / +5.765n` |
| `s301_mixed` vs `code_first_0_250` | `+2.741n / +8.466n / +2.285n` | `+2.741n / +8.466n` | `+3.035n / +12.354n` |
| `s301_mixed` vs `code_first_0_500` | `+3.233n / +8.474n / +2.229n` | `+3.233n / +8.474n` | `+1.396n / +3.247n` |
| `s301_mixed` vs `code_window_500_1000` | **`+2.042n / +7.266n / +0.591n`** | `+2.042n / +7.266n` | `+1.161n / +7.533n` |
| `s301_mixed` vs `code_window_1000_1500` | **`+1.242n / +4.097n / +0.340n`** | `+1.242n / +4.097n` | `-0.283n / +3.516n` |

**Takeaways:**
1. **Head addresses commit BEFORE whole-model linear barriers disappear:** At `k = 250`, Induction slots are already locked (`J = 0.67–0.75, p = 0.0001`), yet the whole-model Induction barrier is still **`+3.031 nats`** (and `+0.973 nats` at `k = 500`). By contrast, the **`(wte + L0)`-only barrier** is already negative at `k = 0` for Prose (`-0.705n`, matching step-0 `L0H6` lock-in!) and turns negative at `k = 250` for Induction (`-0.267n`)!
2. **Post-lock-in shocks (`500–1000` and `1000–1500`) do NOT sit in a zero-barrier linear valley:** Even `1000–1500` retains a `+1.242n` Prose / `+4.097n` Induction whole-model barrier (though Code barrier plunges `2.229n → 0.591n → 0.340n`). Thus functional slot lock-in and Procrustes-aligned grafting (`500–1000` Induction `simEss = 81.2%`) live inside a **curved, non-zero-barrier topological basin**, not strictly flat linear mode connectivity.

---

## Deliverable 3.2: Saved-Checkpoint Behavioral Emergence Curve (`parent_seed201`)

| Step | Tokens Seen | FineWeb Val PPL | **Induction Batch B (`CE / PPL / Acc / Margin`)** | **Prose Batch B (`CE / PPL / Acc / Margin`)** | Part 1A Slot Lock-In Status |
|---:|---:|---:|---|---|---|
| `0` | `0.00M` | `54,485` | `10.929 / 55,769 / 0.0% / -2.84` | `10.875 / 52,854 / 0.0% / -2.79` | Prose `L0H6` locked (`J=1.00`); IND `J=0.27–0.33` |
| `100` | `1.64M` | `4,258` | `11.460 / 94,811 / 0.0% / -6.10` | `8.250 / 3,829 / 4.7% / -4.64` | IND still flat (`J=0.25–0.30`) |
| **`250`** | **`4.10M`** | `1,852` | **`11.577 / 106,611 / 0.0% / -6.30`** | `7.542 / 1,885 / 9.5% / -4.23` | **IND SHARP LOCK-IN (`J=0.67–0.75, p=0.0001`)** |
| `500` | `8.19M` | `889` | **`12.150 / 189,009 / 0.0% / -6.54`** | `7.121 / 1,237 / 10.5% / -4.09` | IND near-complete (`J=0.78–0.88`, `7/8` shared) |
| `1,000` | `16.38M` | `317` | **`10.995 / 59,564 / 0.0% / -5.29`** | `6.626 / 755 / 12.3% / -3.93` | Still `0.0%` Induction accuracy! |
| **`2,500`** | **`40.96M`** | `115` | **`5.501 / 245.0 / 25.1% / -1.62`** | `5.855 / 349 / 18.3% / -3.54` | **Induction behavior emerges (`1k → 2.5k`)** |
| `10,000` | `163.84M` | `53.1` | `3.406 / 30.15 / 54.8% / +0.02` | `5.297 / 199.7 / 21.4% / -3.25` | Final trained checkpoint |

**Headline:** Multi-layer Induction head addresses commit at **steps `100 → 250` (`4.1M` tokens)** — while Induction loss is still *worse* than uniform random guessing (`11.58` vs `ln(50257) = 10.82`) and **at least `750–2,000` steps (`4×–10×` more tokens) before Induction shows even `0.1%` accuracy**.

---

## Deliverable 3.3: `O(512)`-Invariant Per-Head Noether Charges (`routh-audit` Bridge)

### (a) Exact Numerical `O(512)` Invariance Check (`float64`, all 64 heads)
- `parent_seed201` under random $R_{\text{in}}, R_{\text{out}} \in O(512)$ ($\det = \pm 1$): max drift `||C_QK||_F = 7.11e-15`, `||c_p||_2 = 1.78e-15`, `||C_VO||_F = 6.22e-15`.
- `crossopt_muon_k0500` under fitted Procrustes $R_l^{\text{in}}, R_l^{\text{out}} \in O(512)$: max drift `||C_QK||_F = 2.13e-14`, `||c_p||_2 = 2.13e-14`, `||C_VO||_F = 9.95e-14`.

### (b) Per-Model Charge Magnitudes & Essential vs. Non-Essential Separation (Induction)

| Model | `||C_QK||_F` All (`Ess / Non`, MWU `p`) | `||c_p||_2` RoPE All (`Ess / Non`, MWU `p`, `Sp`) | `||C_VO||_F` All (`Ess / Non`, MWU `p`) |
|---|---:|---:|---:|
| `parent_seed201` (AdamW) | `7.026` (`6.79 / 7.06`, `p=0.60`) | `1.383` (**`2.34 / 1.25`**, `p=0.054`, `+0.16`) | `2.669` (`2.71 / 2.66`, `p=0.82`) |
| `twin_k0500_r0` (AdamW) | `6.982` (`7.16 / 6.96`, `p=0.78`) | `1.420` (**`2.55 / 1.28`**, **`p=0.031`**, `+0.17`) | `2.670` (`2.66 / 2.67`, `p=0.90`) |
| **`crossopt_muon_k0500` (Muon)** | **`26.417`** (`24.42 / 26.70`, `p=0.50`) | **`6.242`** (**`9.55 / 5.77`**, `p=0.138`, `+0.24`) | **`21.500`** (`20.05 / 21.71`, `p=0.33`) |
| `null_fresh_seed202` (AdamW) | `7.062` (`7.41 / 7.01`, `p=0.91`) | `1.324` (**`1.98 / 1.23`**, `p=0.057`, `+0.06`) | `2.674` (`2.95 / 2.63`, `p=0.94`) |
| `seed301_mixed_control` (AdamW) | `7.422` (`6.79 / 7.48`, `p=0.33`) | `1.183` (`1.30 / 1.17`, `p=0.627`, `-0.02`) | `2.861` (`3.91 / 2.77`, `p=0.049`) |
| `seed301_code_first` (AdamW) | `7.016` (`7.96 / 6.88`, `p=0.83`) | `1.261` (**`2.44 / 1.09`**, `p=0.155`, `-0.07`) | `2.969` (`3.21 / 2.93`, `p=0.53`) |

### (c) Parent-vs-Donor Charge Distances & 64-Head Swap-Retention Correlations

| Pair | Mean Dist (`C_QK / c_p / C_VO`) | IND `C_QK` vs Ret (`raw / simIF / dx_norm` `Sp`) | IND `C_VO` vs Ret (`raw / simIF / dx_norm` `Sp`) | PRO `C_QK` vs Ret (`raw / simIF / dx_norm` `Sp`) |
|---|---:|---:|---:|---:|
| `parent` vs `twin_k0500_r0` | **`5.30 / 0.45 / 2.04`** | `+0.03 / +0.11 / -0.11` | `-0.05 / +0.09 / -0.09` | `+0.17 / +0.12 / +0.05` |
| `parent` vs `null_fresh_seed202` | `10.04 / 1.77 / 3.75` | `-0.04 / -0.16 / -0.13` | `+0.28 / +0.19 / +0.28` | `+0.13 / -0.04 / -0.06` |
| `s301_mix` vs `s301_code_first` | `10.08 / 1.62 / 4.05` | `+0.16 / +0.08 / +0.21` | `+0.22 / +0.04 / +0.01` | `+0.29 / +0.25 / +0.11` |
| **`parent` vs `crossopt_muon_k0500`** | **`26.34 / 6.30 / 21.75`** | `-0.20 / +0.08 / +0.14` | `+0.38 / +0.48 / +0.06` | `-0.10 / +0.39 / -0.07` |

**Interpretation:** Because `||C_QK||_F`, `||c_p||_2`, and `||C_VO||_F` are strictly `O(512)`-invariant, Muon's **`3.8×` ($C_{QK}$), `4.5×` ($c_p$), and `8.1×` ($C_{VO}$)** charge explosion is a coordinate-free proof that AdamW and Muon occupy genuinely different weight-space geometries — not an $O(512)$ gauge orbit. Across models, mean charge distance cleanly orders basin similarity (`twin_k0500 = 5.30 < different-valley/null = 10.04–10.08 << Muon = 26.34`), and RoPE-plane `||c_p||_2` is elevated `1.6×–2.2×` on Induction `essential` heads in `5/6` models. However, full `||C_QK||_F` / `||C_VO||_F` do not tag `essential` heads, and per-head charge distance is **not** a reliable predictor of per-head aligned swap retention.

---

## Verification & Saved Artifacts

- **Unit tests (`4/4` passing before & after main run):** `uv run pytest tests/test_track1_procrustes.py -v` ([test_track1_procrustes.py](../tests/test_track1_procrustes.py)) verifying exact `< 1e-5` synthetic $O(512)$ + scalar gauge recovery on `W_Q, W_K, W_V, W_O` and logits (`similarity_interface` & `attn_out_norm_matched`), `8/8` Hungarian + Procrustes permutation recovery with `100.0%` logit identity, Batch A/B overlap guard, bit-exact host weight + `wte/lm_head` tying pointer restoration, and `< 1e-10` analytical `O(512)` invariance matching [metrics.py](https://github.com/thisis-Blake/theseus) to `< 1e-12`.
- **Code isolation:** Zero files inside `head_census/` or prior `scripts/run_track1_*.py` were modified.
- **Script:** [run_track1_part1e_procrustes.py](../scripts/run_track1_part1e_procrustes.py)
- **Raw JSON results:** [part1e_procrustes_summary.json](file:///mnt/backup/models/census-runs/track1-lockin/part1e_procrustes/part1e_procrustes_summary.json)
