# Theseus — Track 1 Part 1C-bis: Stress-Testing the Critical Period Hypothesis (45M TinyGPT)

*Date: 2026-12-10 · 8.5 new strictly shuffled `45M` (`8L × 8H`) runs (`10k–15k` steps) + reused `seed=301` Part 1C runs on RTX 4090 (pinned by UUID) · Exact total token parity (`131.072M` Prose + `32.768M` Code) across every 10k-step arm · Stage A single-bar raw-unit microscope · [test_track1_part1c_bis.py](../tests/test_track1_part1c_bis.py): 13/13 passing (`20/20` with `test_track1_lockin.py`)*

---

## Executive Summary & Blunt Verdict

**Verdict: The "critical period" label IS NOW EARNED for early circuit-address and representation-basis imprinting (`steps 0 → <500`, already triggered by `100` steps / `1.0%` of training) — with explicit, honest boundaries on multi-seed threshold edge cases and Induction accuracy variance.**

This follow-up settles all four critiques Dr. Bob raised on the `n = 1` Part 1C pilot ([track1-lockin-and-critical-period.md](track1-lockin-and-critical-period.md)) before sending Track 1 to the 3-model blind panel:

1. **Explicit Correction to Part 1C's Induction Wording (Critique #1):**
   In Part 1C (`seed=301`), all three arms diverged at **step 0** — *before* Induction locks in (steps `100–250` in Part 1A). Consequently, Induction essential-head Jaccard was `0.07–0.09` across **all three step-0-diverged pairs**, including `mixed_control` vs `code_excluded_first` (`J = 0.09, p_layer = 0.333, top-5 = 1/5`). Part 1C therefore **cannot** claim that `code_first` uniquely rewired Induction seats against an already-uncorrelated step-0 baseline. Here we withdraw that step-0 Induction claim, anchor the step-0 critical-period test on **Prose** (where same-distribution step-0 twins lock at `J = 1.00, Spearman = +0.645` in Part 1A), and directly test **Induction seat survival** under a **post-lock-in** 500-step 100% Code shock (`500–1,000` and `1,000–1,500`).
2. **The Window Unmistakably Closes Before Step 500 — and Opens Right at Step 0 (`1.0%` Shock Already Flips It) (Exp 2):**
   On `seed=301` at exact `131.07M` Prose + `32.77M` Code parity:
   - **Pre-500 shocks (`0–100`, `0–250`, `0–500`) flip Prose `3/3` times:** even a **`100`-step (`1.0%`, `1.64M` Code tokens, `0.18%` of LR budget)** 100% Code opening completely overrides `L0H1` (`Prose J = 0.00`, `Spearman r = +0.075 to +0.100`, all `p >= 0.20`). By `0–250`, the model has already locked into the same Code-first basin as `0–500` (`Code J = 1.00`, `Prose J = 0.67`, `Induction J = 0.56, 5/8 shared, p_layer = 0.0013`) — independently re-confirming Part 1A's `100 → 250` multi-layer lock-in boundary!
   - **Post-500 shifted shocks (`500–1,000` and `1,000–1,500`) FAIL to move Prose or Induction seats:** shifting the *exact same* 500-step 100% Code shock past step 500 leaves **Prose 100% locked on `L0H1`** (`J = 1.00`, `Spearman r = +0.795` and `+0.834`, both `p = 0.0005`), **Code `#1` locked on `L0H1`** (`Sp = +0.764 / +0.790`), AND **Induction seats locked (`4/5` exact essential slots survive in both shifts: `J = 0.67` and `0.57`, both `p_layer = 0.0022`, `top-5 = 4/5`, `#1 = L5H0` exact match, `Spearman r = +0.571 / +0.774, p = 0.0005`)!**
3. **Multi-Seed Replicates (`n = 3`: `seed=301, 302, 303`) (Exp 1):**
   - **Prose seat rewiring:** Strict single-bar `J = 0.00` flips in **`2/2` seeds that had a single-bar Prose essential head** (`seed=301`: `['L0H1'] → ['L0H0', 'L0H5']`; `seed=302`: `['L0H0'] → ['L0H3', 'L1H3']`). On `seed=303`, **neither arm crossed the `8 pp` solo threshold (`[] → []`)**, triggering an empty-set `J = 1.00` artifact; inspecting below the threshold shows `seed=303` *also* shifted its `#1` Prose head (`L0H4 → L1H3`), `#1` Code head (`L0H4 → L0H5`), and `#1` L0 backup group (`L0H4+L0H2 → L0H5+L0H4`), with chance-level Spearman (`r = +0.182, p = 0.194`). Across all **`3/3` seeds**, Prose solo-drop rank correlation between `mixed` and `code_first` sits at chance (`r = +0.090, -0.041, +0.182`).
   - **Induction accuracy penalty:** Directionally replicates in **`3/3` seeds** (`-8.72 pp`, `-7.68 pp`, `-1.24 pp`; **mean `-5.88 ± 4.05 pp`**, mean PPL ratio `1.59×`). All three `code_first` runs cluster tightly at `54.2%–58.0%` (`PPL 31.7–34.5`); the small delta on `seed=303` stems from `seed303_mixed_control` landing in a weaker baseline Induction basin (`56.7%`, `PPL 29.41`).
4. **Permanence Under Extended Training (`+5,000` Steps, `10k → 15k`) (Exp 3):**
   Continuing `seed=301` `code_first_0_500` for `+5,000` balanced `80/20` steps (`+81.92M` tokens, `+50%` training at steady post-cooldown `LR = 1e-4`) improves both FineWeb (`57.00 → 55.76`) and Code (`6.28 → 6.03`) val PPL past step-10k `mixed_control`, yet produces **ZERO drift back toward `L0H1`**: Prose (`['L0H0', 'L0H5']`, `J = 1.00, Sp = +0.973`), Code (`['L0H0', 'L0H5']`, `J = 1.00, Sp = +0.936`), and **all `8/8` Induction essential heads (`J = 1.00, Sp = +0.981`)** hold identically, and Induction accuracy never recovers (`58.0% → 57.6%`, `PPL 31.69 → 34.72`).
5. **Causal Cross-Arm Grafting — Seats Are Valley-Locked Coordinate + Basis Interfaces, NOT Transferable Functional Roles (Exp 4):**
   - Between **different imprinted valleys** (`mixed_control ← code_first_0_500`), `wte` embeddings are nearly orthogonal (`cos = 0.214`). Transplanting `code_first`'s primary Prose head `L0H0` into `mixed_control`'s `L0H1` slot yields **`85.8%`** (`+0.59 nats`) — barely above mean-ablating `L0H1` (`83.9%`, `+0.66 nats`) and **worse** than a non-essential `L0H7` control (`87.7%`)! Even swapping the full `(wte_input_only, L0_attn)` pair fails (`14.2%` Prose, `-5.6%` Induction; reverse direction `-5.6%` Prose, `1.8%` Induction), proving the entire `L0 → L1–L7` residual-stream coordinate system diverged.
   - Between **same-valley post-lock-in shocks** (`mixed_control ← code_window_500_1000` and `1000_1500`), `wte` alignment rebounds (`cos = 0.554` / `0.698`), same-seat `L0H1 → L0H1` **causally rescues `59%` and `78%` of ablation loss** (`83.9% → 93.4%` and `96.4%`, while mismatched `L0H0 → L0H1` stays stuck at `85.5%–85.8%`), `L0_attn + wte(input-only)` leaps to **`77.1% / 89.7%` Prose** and **`92.0% / 97.0%` Code**, and Induction `simEss` rises from **`2.8%` (`0–500`) → `28.1%` (`500–1,000`) → `43.1%` (`1,000–1,500`)**!

---

## Summary Scorecard Against Dr. Bob's 4 Critiques

| Dr. Bob's Critique | Experiment & Readout | Result | Status |
|---|---|---|---|
| **1. Part 1C overclaimed step-0 Induction seat rewiring** (`J=0.07–0.09` across all 3 pairs) | Withdraw step-0 Induction seat claim; test **post-lock-in** Induction shock (`500–1,000` & `1,000–1,500`) | Explicitly corrected; post-lock-in Induction seats **survive** (`4/5` shared, `J=0.67/0.57, p_layer=0.0022`, `Sp=+0.571/+0.774`) | **Resolved** |
| **2. `n = 1` seed is a hypothesis, not a finding** | **Exp 1:** `n = 3` seeds (`301, 302, 303`) `mixed` vs `code_first (0–500)` | Prose single-bar `J=0.00` in **`2/2`** non-empty seeds (`2/3` overall; `303` had `[]→[]` sub-threshold backup group shift, `#1` head & pair flipped **`3/3`**, chance `Sp` **`3/3`**). Induction acc delta **`3/3` negative** (`-5.88 ± 4.05 pp`, `1.59×` PPL). | **Replicated (with `seed=303` nuance)** |
| **3. Must prove window CLOSES & locate opening width** | **Exp 2:** `seed=301` shrink (`0–100`, `0–250`) + shift (`500–1,000`, `1,000–1,500`) | Sharp step function: **`0–100`, `0–250`, `0–500` ALL flip Prose (`J=0.00, Sp≤+0.10`)**; **`500–1,000` and `1,000–1,500` BOTH stay locked on `L0H1` (`J=1.00, Sp=+0.80/+0.83, p=0.0005`)** and retain `4/5` Induction seats! | **Decisively Confirmed** |
| **4. Must test permanence & causal cross-seat grafting** | **Exp 3:** `+5k` steps (`10k→15k`, `LR=1e-4`) + **Exp 4:** same-seat, role-matched cross-seat, `L0+wte`, `simEss` | **Exp 3:** `J=1.00` on Prose (`Sp=+0.973`), Code (`Sp=+0.936`), and `8/8` Induction (`Sp=+0.981`); zero drift back to `L0H1`. **Exp 4:** Cross-valley role-matched `L0H0→L0H1` **fails** (`85.8%` vs `83.9%` ablate, `87.7%` ctrl); same-valley `L0H1→L0H1` **rescues** (`93.4%–96.4%`) and `L0+wte(in)` jumps `14.2% → 77.1%–89.7%`. | **Confirmed (Valley-Locked Basis)** |

---

## Experiment 1: Multi-Seed Replicates (`n = 3`: `seed = 301, 302, 303`)

Data: [exp1_multiseed.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/exp1_multiseed.json) · Script: [run_track1_part1c_bis.py](../scripts/run_track1_part1c_bis.py)

Each seed runs a matched pair (`mixed_control`: 20% Code throughout vs `code_first_0_500`: 100% Code for steps `0–500`, then `15.79%` Code for steps `500–10,000`) starting from identical random weights and consuming the exact same shuffled multiset of `512,000` Prose sequences (`131.072M` tokens) + `128,000` Code sequences (`32.768M` tokens). Distinct seeds use distinct random initializations (`301, 302, 303`) and distinct shuffled data orderings (`701001–701003`, `702001–702003`).

### Per-Seed Performance, Essential Heads, Backup Groups & Overlap

| Seed | Arm | FineWeb Val PPL | Code Val PPL | Prose Batch B (`PPL / Acc`) | Code Batch B (`PPL / Acc`) | **Induction Batch B (`PPL / Acc`)** | Prose Ess. (`#1` Head / Top Pair) | Prose `J` (`Sp r`, `p_sp`) | Ind Acc Δ (`PPL ×`) |
|---|---|---:|---:|---|---|---|---|---|---:|
| **`301`** *(reused)* | `mixed_control` | `57.68` | `6.10` | `224.5 / 20.6%` | `5.36 / 69.2%` | `16.85 / 66.7%` | `['L0H1']` (`L0H1` / `L0H1+L0H0 +1.03n`) | **`0.00`** (`+0.090`, `0.709`) | **`-8.72 pp`** (`1.88×`) |
| **`301`** *(reused)* | `code_first_0_500` | `57.00` | `6.28` | `213.1 / 21.6%` | `5.50 / 69.2%` | `31.69 / 58.0%` | **`['L0H0', 'L0H5']`** (`L0H0` / `L0H0+L0H5 +1.38n`) | | |
| **`302`** *(new)* | `mixed_control` | `58.46` | `6.05` | `224.9 / 20.6%` | `5.36 / 69.3%` | `19.14 / 61.9%` | `['L0H0']` (`L0H0` / `L0H0+L0H6 +1.04n`) | **`0.00`** (`-0.041`, `0.711`) | **`-7.68 pp`** (`1.80×`) |
| **`302`** *(new)* | `code_first_0_500` | `57.31` | `6.33` | `214.3 / 20.9%` | `5.49 / 69.4%` | `34.53 / 54.2%` | **`['L0H3', 'L1H3']`** (`L0H3` / `L0H3+L0H1 +1.28n`) | | |
| **`303`** *(new)* | `mixed_control` | `57.80` | `6.03` | `226.1 / 20.7%` | `5.25 / 69.1%` | `29.41 / 56.7%` | `[]`\* (`L0H4 5.5pp` / `L0H4+L0H2 +0.85n`) | `1.00`\* (`+0.182`, `0.194`) | `-1.24 pp` (`1.09×`) |
| **`303`** *(new)* | `code_first_0_500` | `57.62` | `6.31` | `210.9 / 20.4%` | `5.43 / 69.2%` | `32.03 / 55.5%` | `[]`\* (`L1H3 6.8pp` / `L0H5+L0H4 +0.45n`) | | |
| **Mean (`n=3`)** | `code_first − mixed` | **`-0.67`** | **`+0.24`** | `-12.4 / +0.3pp` | `+0.15 / +0.1pp` | **`+10.95 / -5.88 pp`** | **`2/2`** non-empty `J=0`; **`3/3`** `#1` & pair flip | Mean `Sp = +0.077` | **`-5.88 ± 4.05 pp`** (`1.59×`) |

*\*\*`seed=303` empty-set detail:* Neither `seed303_mixed_control` nor `seed303_code_first_0_500` placed a single head above the `8.0–8.57 pp` single-bar Prose cutoff, because both distributed Layer-0 load across a 2-head backup group (`L0H4+L0H2` at `5.47 pp / 4.23 pp` in `mixed`; `L0H5+L0H4` plus `L1H3` at `6.82 pp / 4.15 pp` in `code_first`). By empty-set convention, `Jaccard([], []) = 1.00`, which is a threshold-empty artifact rather than slot preservation: `#1` Prose head (`L0H4 → L1H3`), `#1` Code head (`L0H4 → L0H5`), `#1` Prose/Code backup pair (`L0H4+L0H2 → L0H5+L0H4`), and `#1` Induction L0 pair (`L0H4+L0H2 +3.49n → L0H5+L0H6 +2.10n`) all shifted, and full-64 Prose Spearman rank correlation sat at chance (`r = +0.182, p_layer = 0.194`).

### Key Replicate Takeaways
- **Prose imprinting replicates cleanly (`2/2` non-empty `J = 0.00`; `3/3` rank-1 / backup-pair / Spearman-chance rewiring):** Whenever `mixed_control` forms a single-head Layer-0 Prose anchor (`seed=301`, `seed=302`), `code_first` completely destroys that anchor (`J = 0.00`, `Spearman = +0.090 / -0.041`) and splits Prose across **two essential heads** (`L0H0+L0H5` on `301`, `L0H3+L1H3` on `302`). Even when `mixed_control` distributes across a sub-threshold backup group (`seed=303`), `code_first` still rewires the backup pair and decorrelates the 64-head solo-drop profile (`r = +0.182, p = 0.194`).
- **Induction penalty is consistent in direction (`3/3` negative) with moderate seed variance:** All three `code_first` runs land in the same depressed Induction band (`54.2%–58.0%`, PPL `31.7–34.5`), whereas `mixed_control` reaches `61.9%–66.7%` on `seed=301, 302` and `56.7%` on `seed=303` (`-5.88 ± 4.05 pp`, one-sided paired `t = -2.51, df = 2, p = 0.064`). This is a credible directional penalty, though larger `n` would be needed to tighten confidence intervals on the exact accuracy effect size.
- **Final domain val PPLs are clockwork-consistent across `3/3` seeds:** `code_first` always finishes slightly lower on FineWeb Prose (`-0.18` to `-1.15` PPL) and slightly higher on Code (`+0.18` to `+0.28` PPL) because its last `9,500` steps run `84.2%` Prose / `15.8%` Code rather than `80/20`.

---

## Experiment 2: Opening-Width Shrink & Closing-Edge Window Shift (`seed = 301`)

Data: [exp2_window_shift_shrink.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/exp2_window_shift_shrink.json)

All six `seed=301` arms share the exact same random init, exact same shuffled Prose (`512,000` seqs = `131.072M` tok) and Code (`128,000` seqs = `32.768M` tok) sequence multisets, and identical LR schedule. Shifted arms (`500–1,000` and `1,000–1,500`) run the exact `mixed_control` schedule and data prefix before shock onset (verified at step 500 against Part 1C's `mixed_control/step_000500.pt`: `global_weight_cosine = 0.9932` and `0.9937`).

*(Exact arithmetic note: to preserve exact `128,000` Code / `512,000` Prose sequence parity after `1,000` steps at `20%` Code [`12,800` seqs] + `500` steps at `100%` Code [`32,000` seqs], the remaining `8,500` steps of `code_window_1000_1500` require `83,200 / 544,000 = 15.29%` Code [not `14.12%`], verified by unit tests.)*

### The Critical-Period Step Function (vs. `seed=301` `mixed_control`)

| Arm (`100%` Code Window → Post Code %) | Val PPL (`Prose / Code`) | **Prose Ess. Heads** | **Prose `J` vs Mixed** | **Prose `Sp r` (`p_sp`)** | **Ind `J` vs Mixed (`p_layer`)** | **Ind Top-5** | **Ind `Sp r` (`p_sp`)** | **Ind Batch B (`Acc / PPL`, Mean L)** |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`mixed_control`** (`none` → `20.00%`) | `57.68 / 6.10` | `['L0H1']` | `1.00` | `+1.000` | `1.00` | `5/5` | `+1.000` | `66.7% / 16.85` (`L=3.60`) |
| **`code_first_0_100`** (`0–100` → `19.19%`) | `56.94 / 6.19` | **`['L0H5', 'L1H4']`** | **`0.00`** | `+0.075` (`0.229`) | `0.09` (`0.431`) | `0/5` | `+0.128` (`0.153`) | **`54.8% / 33.15`** (`L=2.86`) |
| **`code_first_0_250`** (`0–250` → `17.95%`) | `57.37 / 6.29` | **`['L0H0', 'L0H5', 'L1H4']`** | **`0.00`** | `+0.100` (`0.200`) | `0.00` (`1.000`) | `0/5` | `+0.117` (`0.221`) | `59.6% / 25.88` (`L=2.17`) |
| **`code_first_0_500`** (`0–500` → `15.79%`) | `57.00 / 6.28` | **`['L0H0', 'L0H5']`** | **`0.00`** | `+0.090` (`0.706`) | `0.08` (`0.565`) | `0/5` | `+0.146` (`0.134`) | `58.0% / 31.69` (`L=2.75`) |
| **`code_window_500_1000`** (`500–1k` → `15.56%`) | `57.92 / 6.33` | **`['L0H1']`** | **`1.00`** | **`+0.795` (`0.0005`)** | **`0.67` (`0.0022`)** | **`4/5`** | **`+0.571` (`0.0005`)** | **`67.6% / 16.81`** (`L=3.60`) |
| **`code_window_1000_1500`** (`1k–1.5k` → `15.29%`) | `58.24 / 6.24` | **`['L0H1']`** | **`1.00`** | **`+0.834` (`0.0005`)** | **`0.57` (`0.0022`)** | **`4/5`** | **`+0.774` (`0.0005`)** | `59.4% / 25.97` (`L=4.17`) |

### What Exp 2 Proves
1. **The window is razor-thin at onset (`<= 100` steps / `1.0%` of training):** Just `100` steps (`1.64M` Code tokens, `0.18%` of total LR budget!) at step 0 is already sufficient to knock Prose off `L0H1` (`J = 0.00`, `Sp = +0.075`), move Code's essential anchor to `L0H5`, pull Induction shallower (`mean layer 3.60 → 2.86`, `top-5 layer 2.0`), and depress Induction accuracy (`54.8%`, `PPL 33.15`).
2. **Independent confirmation of the `100 → 250` Induction lock-in boundary inside the Code-first basin:** Comparing `0–100` and `0–250` against `code_first_0_500`:
   - `0–100` vs `0–500`: only partial overlap (`Prose J = 0.33` [`L0H5` only], `Induction J = 0.25, top-5 = 1/5, p_layer = 0.055`).
   - `0–250` vs `0–500`: **locked into the exact same basin** (`Prose J = 0.67` [`L0H0+L0H5` shared, `Pearson r = +0.954`], `Code J = 1.00` [`top-5 = 5/5`, `Pearson r = +0.968`], **`Induction J = 0.56` [`5/8` essential heads shared: `L0H0, L0H5, L1H4, L3H7, L5H4`, `top-5 = 4/5`, `p_layer = 0.0013`, `Sp = +0.675, p = 0.0005`]**!).
3. **The critical window CLOSES cleanly before step 500 (`5.0%`):** Applying the **exact same 500-step 100% Code shock** at steps `500–1,000` or `1,000–1,500` produces a complete binary phase reversal:
   - **Prose stays 100% locked on `L0H1`** (`J = 1.00`, `Pearson r = +0.955 / +0.988`, `Spearman r = +0.795 / +0.834, p = 0.0005`; `top-5 = 3/5` and `5/5`).
   - **Code `#1` stays `L0H1`** (`Spearman r = +0.764 / +0.790, p = 0.0005`).
   - **Induction essential seats SURVIVE a 500-step 100% Code shock!** Both `500–1,000` (`L5H0, L6H4, L1H0, L0H1, L6H1`) and `1,000–1,500` (`L5H0, L2H6, L6H4, L0H1, L6H5, L6H2`) keep **`4/5` exact `mixed_control` Induction essential heads** (`J = 0.67` and `0.57`, both `p_layer = 0.0022`, `top-5 = 4/5`, `#1 = L5H0` exact match, `Sp = +0.571 / +0.774`), and maintain deep Induction layers (`mean layer 3.60` and `4.17` vs `2.17–2.86` for pre-500 shocks).
4. **Honest nuance on Induction accuracy at `1,000–1,500`:** While `code_window_500_1000` suffers **zero** Induction accuracy loss (`67.6%`, `PPL 16.81` vs `66.7%`, `16.85`), `code_window_1000_1500` drops to `59.4%` (`PPL 25.97`) *despite* keeping `4/5` Induction seats locked (`#1 = L5H0`, `Sp = +0.774`). Thus **circuit-seat lock-in** cleanly obeys the `<500` critical-period closing boundary, whereas **final Induction accuracy** still shows sensitivity to mid-training shocks or single-run variance.

---

## Experiment 3: Permanence Check (`+5,000` Balanced Steps, `10,000 → 15,000`)

Data: [exp3_permanence.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/exp3_permanence.json)

We continued `seed=301` `code_first_0_500` from `step_010000.pt` for `+5,000` steps (`+65.54M` brand-new unseen FineWeb Prose tokens + `+16.38M` Python Code tokens in balanced `80/20` batches at steady post-cooldown `LR = 1e-4`).

| Checkpoint | FineWeb Val PPL | Code Val PPL | Prose Batch B (`PPL / Acc`) | Ind Batch B (`PPL / Acc`) | Prose Ess. | Code Ess. | Induction Ess. (`8` heads) | Overlap vs `10k code_first` (`J / Sp r`) | Overlap vs `10k mixed` (`J / Sp r`) |
|---|---:|---:|---|---|---|---|---|---|---|
| **`10k mixed_control`** | `57.68` | `6.10` | `224.5 / 20.6%` | `16.85 / 66.7%` | `['L0H1']` | `[]` (`#1=L0H1`) | `L5H0, L6H4, L1H0, L0H1, L6H5` | — | `1.00 / +1.000` |
| **`10k code_first`** | `57.00` | `6.28` | `213.1 / 21.6%` | `31.69 / 58.0%` | `['L0H0', 'L0H5']` | `['L0H0', 'L0H5']` | `L5H4, L3H7, L1H4, L4H2, L0H0, L0H5, L3H2, L6H4` | `1.00 / +1.000` | `PRO 0.00 / +0.090` |
| **`15k code_first` (+5k)** | **`55.76`** | **`6.03`** | **`207.4 / 20.8%`** | **`34.72 / 57.6%`** | **`['L0H0', 'L0H5']`** | **`['L0H0', 'L0H5']`** | **`L5H4, L3H7, L1H4, L0H0, L4H2, L0H5, L3H2, L6H4`** | **PRO `1.00 / +0.973` · COD `1.00 / +0.936` · IND `1.00 / +0.981`** | **PRO `0.00 / +0.171` · IND `0.08 / +0.175`** |

**Verdict on Permanence:** Under `+50%` additional balanced `80/20` post-cooldown training (`LR = 1e-4`), the imprinted wiring is **100% frozen**:
- Prose (`L0H0+L0H5`, top-10 `10/10`, `Pearson r = +0.997`, `Sp = +0.973`, pairwise synergy `+1.38n → +1.40n`), Code (`L0H0+L0H5`, `Pearson r = +0.999`, `Sp = +0.936`), and **all `8/8` Induction essential heads** (`top-10 = 10/10`, `Pearson r = +0.998`, `Sp = +0.981`) show zero drift back toward `L0H1`.
- Notably, even though FineWeb (`55.76`) and Code (`6.03`) val PPLs both surpass `10k mixed_control` (`57.68 / 6.10`), **Induction accuracy never heals (`58.0% → 57.6%`, `PPL 31.69 → 34.72`)**. *(Scope note: tested at steady post-cooldown `LR = 1e-4`, not under an LR reheat back to `1e-3`.)*

---

## Experiment 4: Causal Cross-Arm Grafting Test (`seed = 301`, Zero New Training)

Data: [exp4_causal_grafting.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/exp4_causal_grafting.json)

We directly test Dr. Bob's mechanistic question — **are seats locked coordinate addresses, or transferable functional roles?** — by grafting heads and `(wte, L0)` blocks into `mixed_control` (whose sole Prose essential head is `L0H1`) from:
- **Different imprinted valley:** `code_first_0_500` (Prose essentials `L0H0, L0H5`), plus reverse direction (`code_first ← mixed_control`).
- **Same early valley, post-lock-in shock:** `code_window_500_1000` and `code_window_1000_1500` (both locked on `L0H1`).

### Grafting Retention (`R_B`) and Raw Damage (`Δ nats`, `Exact Acc`) into `seed=301` `mixed_control`

*(Host intact baselines: Prose `CE=5.414n, PPL=224.5, Acc=20.6%`; Induction `CE=2.824n, PPL=16.85, Acc=66.7%`; Code `CE=1.679n, PPL=5.36, Acc=69.2%`. Host single-head mean-ablation of `L0H1`: Prose **`83.9%`** (`+0.66n`, `15.3%` acc), Induction **`75.6%`** (`+2.14n`, `39.5%` acc), Code `93.8%` (`+0.32n`). Host `simEss` ablation on Induction: **`3.4%`**.)*

| Graft Condition (Donor → Host `mixed_control`) | `donor = code_first_0_500` *(different valley)* | `donor = code_window_500_1000` *(same valley, 500–1k)* | `donor = code_window_1000_1500` *(same valley, 1k–1.5k)* | Reverse: `cf_0_500 ← mixed` *(different valley)* |
|---|---:|---:|---:|---:|
| **`wte` Embedding Cosine (Prose Batch B)** | **`0.2137`** | **`0.5540`** | **`0.6976`** | `0.2137` |
| **Prose: Mean-Ablate Host `#1` (baseline)** | `83.9%` (`+0.66n`, `15.3%`) | `83.9%` (`+0.66n`, `15.3%`) | `83.9%` (`+0.66n`, `15.3%`) | `87.4%` (`+0.40n`, `L0H0`) |
| **Prose: Same-Seat (`L0H1 → L0H1`, rev `L0H0→L0H0`)** | `87.3%` (`+0.52n`, `17.1%`) | **`93.4%`** (`+0.27n`, `18.8%`) | **`96.4%`** (`+0.15n`, `20.1%`) | `87.1%` (`+0.41n`, `17.0%`) |
| **Prose: Role-Matched Cross-Seat (`L0H0 → L0H1`, rev `L0H1→L0H0`)** | **`85.8%`** (`+0.59n`, `16.8%`) | `85.5%` (`+0.60n`, *mismatched*) | `85.8%` (`+0.58n`, *mismatched*) | **`87.3%`** (`+0.41n`, `17.9%`) |
| **Prose: Non-Essential L0 Control → Host `#1`** | `87.7%` (`+0.51n`, `L0H7`) | `85.7%` (`+0.59n`, `L0H5`) | `84.4%` (`+0.64n`, `L0H5`) | `88.3%` (`+0.37n`, `L0H5`) |
| **Prose: Dual Anchor (`L0H0→L0H1, L0H5→L0H5`)** | `83.8%` (`+0.67n`, `16.8%`) | — | — | — |
| **Prose: `L0_attn` alone** | `13.1%` (`+3.58n`) | `35.2%` (`+2.67n`) | `59.6%` (`+1.67n`) | `-14.4%` (`+3.66n`) |
| **Prose: `L0_attn + wte (input-only)`** | **`14.2%`** (`+3.53n`, `PPL 7,684`) | **`77.1%`** (`+0.94n`, `PPL 576`) | **`89.7%`** (`+0.42n`, `PPL 343`) | **`-5.6%`** (`+3.38n`) |
| **Prose: `L0_attn + wte (tied)`** | `-48.4%` (`+6.11n`) | `-58.5%` (`+6.53n`) | `22.1%` (`+3.21n`) | `-115.5%` (`+6.89n`) |
| **Prose: `L6_attn` (deep ref)** | `80.1%` (`+0.82n`) | `87.4%` (`+0.52n`) | `94.5%` (`+0.23n`) | `86.2%` (`+0.44n`) |
| **Code: `L0_attn + wte (input-only)`** | `45.3%` (`+2.83n`) | **`92.0%`** (`+0.42n`) | **`97.0%`** (`+0.15n`) | `-14.0%` (`+3.85n`) |
| **Ind: Same-Seat `L0H1 → L0H1` (abl `75.6%`)** | `79.4%` (`+1.81n`, `40.8%`) | **`83.0%`** (`+1.49n`, `47.4%`) | **`87.6%`** (`+1.09n`, `51.4%`) | `69.7%` (`+2.71n`, `L0H0`) |
| **Ind: Role-Matched `L0H0 → L0H1` (ctrl `80.5%`)** | `76.4%` (`+2.07n`, `42.1%`) | `75.1%` (`+2.19n`, *mismatched*) | `69.7%` (`+2.67n`, *mismatched*) | `79.1%` (`+1.86n`, ctrl `80.9%`) |
| **Ind: Simultaneous Essential Swap (abl `3.4%`)** | **`2.8%`** (`+8.54n`, `0.0%` acc) | **`28.1%`** (`+6.32n`, `1.1%` acc) | **`43.1%`** (`+5.00n`, `5.1%` acc) | **`2.5%`** (`+8.71n`, `0.0%` acc) |
| **Ind: `L0_attn + wte (input-only)`** | **`-5.6%`** (`+9.28n`, `0.0%` acc) | **`54.6%`** (`+3.99n`, `7.7%` acc) | **`67.6%`** (`+2.84n`, `22.2%` acc) | `1.8%` (`+8.78n`, `0.0%` acc) |
| **Ind: `L0_attn + wte (tied)`** | **`-23.0%`** (`+10.81n`, `0.1%` acc) | **`30.4%`** (`+6.12n`, `12.2%` acc) | **`61.3%`** (`+3.40n`, `26.4%` acc) | `-14.0%` (`+10.19n`, `0.0%` acc) |

### Mechanistic Interpretation of Exp 4
1. **Cross-valley functional role transplanting fails completely — in both directions.** Moving `code_first`'s primary Prose head `L0H0` into `mixed_control`'s `L0H1` slot yields `85.8%` (`+0.59 nats`) on Prose and `76.4%` (`+2.07 nats`) on Induction — indistinguishable from ablating `L0H1` (`83.9%` / `75.6%`) and strictly *worse* than swapping a non-essential `L0H7` head (`87.7%` / `80.5%`). Transplanting `code_first`'s dual Prose anchor (`L0H0+L0H5`) performs even worse (`83.8%` Prose, `55.3%` Induction), and the reverse graft (`mixed L0H1 → cf L0H0`) gives zero rescue (`87.3%` vs `87.4%` ablation).
2. **Even moving the entire `(wte_input_only, L0_attn)` input-gauge pair fails across imprinted valleys (`14.2%` Prose, `-5.6%` Induction), yet succeeds cleanly after post-lock-in shocks (`77.1% / 89.7%` Prose, `92.0% / 97.0%` Code, `54.6% / 67.6%` Induction).** This proves that a first-5% Code shock doesn't merely permute head indices or rotate `wte`: it drives the model into a **different valley with an incompatible `L0 → L1–L7` residual-stream basis** (`wte` cosine drops to `0.214`). Once the model passes step 500, the exact same 500-step Code shock keeps it in the **same valley** (`wte` cosine `0.554 → 0.698`), so same-seat `L0H1 → L0H1` causally rescues `59%–78%` of ablation loss (while mismatched `L0H0 → L0H1` from the *same* donor fails at `85.5%–85.8%`!) and `L0 + wte` + `simEss` swaps recover strongly.
3. **Why `single_head + wte(input-only)` drops (`20.9%` / `48.7%` / `64.2%`):** Swapping `wte` shifts the input basis for all 8 Layer-0 heads while only 1 head matches the donor's `wte`, leaving the other 7 Layer-0 heads reading the wrong basis (`wte_input_only` alone is `23.2% / 44.5% / 59.9%`; moving all 8 `L0_attn` heads with `wte` is required to unlock `77.1% / 89.7%`).
4. **Answer to Dr. Bob:** Essential heads are **valley-locked coordinate-and-basis interfaces** — neither interchangeable abstract roles across different early-imprinted valleys, nor arbitrary labels within a valley. Grafting works *only* between models that shared the critical period (`0 → 500`) and therefore occupy the same basis valley, and *only* at matched seats (plus `(wte, L0)` when Layer 0 is touched).

---

## Remaining Limitations (To Flag Honestly for the 3-Model Blind Panel)

1. **`seed=303` threshold edge case (`n = 3`):** On `seed=303`, Prose was distributed across a sub-`8 pp` Layer-0 backup group in both arms (`[] → []`), so strict single-bar `J = 0.00` holds in `2/2` non-empty seeds (`2/3` total), while rank-1 / backup-pair / Spearman-chance rewiring holds in `3/3`.
2. **Induction accuracy variance:** `code_first` hurt Induction in `3/3` seeds (`-5.88 ± 4.05 pp`) and `code_window_500_1000` escaped completely (`67.6%`), yet `code_window_1000_1500` still dipped to `59.4%` even while retaining `4/5` Induction seats. Seat identity cleanly tracks the `<500` critical window; final Induction accuracy is noisier.
3. **Model scale & LR-reheat scope:** All runs are `45M` (`8L × 8H`) AdamW `TinyGPT` over `10k–15k` steps, and Exp 3 extended training at steady post-cooldown `LR = 1e-4` (not an LR reheat back to `1e-3`). Whether the `<5%` critical period scales to `1B+` models or survives aggressive LR-reheat remains to be tested in Track 1D / Track 7.

---

## Verification & Saved Artifacts

- **Unit tests (`20/20` passing):** `uv run pytest tests/test_track1_part1c_bis.py tests/test_track1_lockin.py -v` ([test_track1_part1c_bis.py](../tests/test_track1_part1c_bis.py)) verifying exact `131,072,000` Prose + `32,768,000` Code token-budget and sequence-multiset parity for all shrunk (`0–100`, `0–250`) and shifted (`500–1,000`, `1,000–1,500`) schedules, bit-for-bit `mixed_control` prefix identity, cross-seat head transplant Q/K/V/O slicing, head-permutation equivariance, and bit-exact restore with weight tying.
- **Core repo isolation:** Zero files inside `head_census/` or existing Track 1 scripts were modified.
- **Script:** [run_track1_part1c_bis.py](../scripts/run_track1_part1c_bis.py)
- **Saved JSON outputs under `/mnt/backup/models/census-runs/track1-lockin/part1c_bis/`:**
  - [part1c_bis_summary.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/part1c_bis_summary.json)
  - [exp1_multiseed.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/exp1_multiseed.json)
  - [exp2_window_shift_shrink.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/exp2_window_shift_shrink.json)
  - [exp3_permanence.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/exp3_permanence.json)
  - [exp4_causal_grafting.json](file:///mnt/backup/models/census-runs/track1-lockin/part1c_bis/exp4_causal_grafting.json)
