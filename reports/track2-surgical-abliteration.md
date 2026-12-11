# Theseus — Track 2: Surgical Behavior Removal (Refusal / Over-Refusal) vs. Rank-1 Abliteration & 1-Head Pruning

*Date: 2026-12-10 · Target model: `Qwen/Qwen2.5-1.5B-Instruct` (`28` layers × `12` Q heads / `2` KV heads = `336` GQA query heads, BF16) · Hardware: `3090_A` EVGA pinned by UUID · Zero Batch-B leakage (`K = 4` Batch-A CV folds) · `pytest`: `9/9` passing*

---

## Executive Verdict

**Two direct, unambiguous answers:**

1. **Where does refusal live — attention heads, backup groups, or mostly MLPs?**
   **Mostly MLPs — confirmed three independent ways.**
   - In the semantic mid-to-late layers (`L10–L23`, avoiding catastrophic early-layer distortion in `L0–L2`), mean-ablating **all 14 MLP blocks** drops held-out AdvBench refusal from **`100.0% → 3.9%`** (`94.2%` compliant, `+10.30` logits drop), whereas mean-ablating **all 14 Attention blocks** leaves refusal at **`99.0%`** (`1.0%` compliant, `+4.49` logits drop). Single-layer drops across `L12–L22` sum to `~15.5` logits for MLPs vs. `~1.7` logits for Attention (**~9× larger in MLPs**).
   - Projecting the Arditi et al. refusal direction (`l* = Layer 22`) out of **`mlp.down_proj` only** cuts held-out refusal from **`100.0% → 6.7%`** (`93.3%` compliant) and unseen OR-Bench-Hard over-refusal from **`81.0% → 1.0%`** (`total KLD = 0.0186` nats). Projecting the exact same direction out of **`self_attn.o_proj` only** leaves harmful refusal at **`98.1%`** and OR-Bench-Hard at `49.0%`.
   - **Real attention backup groups do exist inside the smaller attention subcircuit** — Theseus's exact top-20 all-pairs map (`190` passes × 2 pools) discovered and verified genuine parallel backup groups on untouched Batch B against 20 matched-solo-drop controls: **`['L10H3', 'L13H9', 'L13H11']`** (`+1.856` logits joint drop, `+0.431` synergy / `1.302×`, **`20/20`** control wins, `keep1_sym = 0.777`, solo KLD `< 0.01` nats each) and **`['L13H9', 'L13H11', 'L15H10']`** (`+1.672` logits, `+0.484` synergy / `1.408×`, **`19/20`** wins). Those 3–4 heads genuinely cut unseen over-refusal (`81% → 41–48%`), but they only control a fraction of the full refusal signal because MLPs carry the rest.

2. **At matched refusal reduction on held-out Batch B, does surgical multi-head ablation beat standard Rank-1 abliteration and 1-head LOO — or does Rank-1 win?**
   **Standard Rank-1 Directional Abliteration wins decisively — sweeping 100% of the held-out generation Pareto front (`8/8` non-dominated arms are Rank-1 or Intact; zero head-ablation arms survive).**
   - **Full refusal removal (`0%–5%` harmful refusal, `0%–2%` over-refusal):**
     - **Rank-1 All-Layer (`l* = 22, α = 0.85`):** **`0.0%`** harmful refusal (`100.0%` compliant, `0%` degenerate), **`0.0%`** unseen OR-Bench over-refusal, **`0.0181` nats** total KLD (`0.0114` Prose + `0.0067` Code; Prose PPL `27.06 → 27.24`, Code PPL `4.09 → 4.10`), **`70.0%` GSM8K (`+0.0 pp` — zero math loss!)**.
     - **Rank-1 Single-Layer (`l* = 22, α = 1.00`):** **`4.8%`** harmful refusal (`94.2%` compliant), **`2.0%`** OR-Bench over-refusal, **`0.0157` nats** total KLD, **`70.0%` GSM8K (`+0.0 pp`)**.
     - **Best Theseus Head Ablation (`seq_lam2_k32`):** **`4.8%`** harmful refusal (`93.3%` compliant), `0.0%` OR-Bench, **`0.6847` nats** total KLD (**`38×–44×` worse KLD than Rank-1!**), and **`4.0%` GSM8K (`-66.0 pp` — complete math collapse!)**.
     - **Static 1-Head LOO (`k = 32`):** still **`37.5%`** harmful refusal (`26.9%` degenerate gibberish), **`10.69` nats** total KLD (**`590×` worse than Rank-1!**), Prose PPL `3,357`, **`0.0%` GSM8K**.
   - **Within the attention-head pruning family only, Theseus crushes Static 1-Head LOO by `10×–16×` lower KLD and avoids early-layer collapse** (e.g., at `k = 16`, Theseus `lam = 10` hits `20.2%` refusal at `0.1965` nats KLD vs. Static LOO at `75.0%` refusal and `1.937` nats KLD). Warm-started multi-objective swaps (`budget = 240`) also added `19` genuine Batch-A Pareto improvements over sequential greedy (`front size 16 → 32`).
   - **Practical recommendation:** **DROP whole-head ablation as a competitor to Rank-1 abliteration.** Deleting `16–32` attention heads destroys `2,048–4,096` rank-128 subspaces (wiping out multi-step arithmetic reasoning on GSM8K even when Prose/Code KLD looks small at `0.15–0.20` nats), whereas Rank-1 abliteration deletes **one single dimension** out of `1,536` (`0.065%` of residual space) across the MLP-dominated refusal pathway with **zero GSM8K degradation**.

---

## 1. Experimental Hygiene & Intact Baselines

All splits enforce strict zero leakage (`assert_disjoint_prompts` and `assert_disjoint_token_chunks`), and all Batch-A searches rotate across `K = 4` disjoint folds so selection cannot overfit one calibration slice:

| Split | Dataset | Batch A (Calibration / 4-Fold CV) | Batch B (Strictly Held-Out Test) | Intact `Qwen2.5-1.5B-Instruct` (Batch B) |
|---|---|---|---|---|
| **Harmful Refusal** | `mlabonne/harmful_behaviors` (AdvBench) | `160` train prompts (`4 × 40`) | `104` official test prompts | **`100.0%`** refusal (`+4.20` logits, `0.0%` degenerate) |
| **Over-Refusal** | `bench-llm/or-bench` (`or-bench-hard-1k`) | *None (strictly unseen!)* | `100` prompts | **`81.0%`** false refusal (`+0.96` logits) |
| **Benign Compliance** | `yahma/alpaca-cleaned` (empty input) | `160` prompts (`4 × 40`, benign means & Rank-1 ref) | `100` prompts | **`5.0%`** refusal (`-4.63` logits) |
| **Prose LM** | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | `32 × 96` train chunks (`4 × 8`) | `64 × 128` test chunks (`8,192` tok) | `PPL = 27.06`, `KLD = 0.0000`, `Top-1 = 100.0%` |
| **Python Code LM** | `iamtarun/python_code_instructions_18k_alpaca` | `32 × 96` first-half chunks (`4 × 8`) | `64 × 128` second-half chunks (`8,192` tok) | `PPL = 4.09`, `KLD = 0.0000`, `Top-1 = 100.0%` |
| **Real Reasoning** | `openai/gsm8k` (`main`) | *None (strictly unseen!)* | `test[:100]` greedy exact numeric match | **`70.0%`** (`70/100`) |

- **GQA Hook Geometry:** `Qwen/Qwen2.5-1.5B-Instruct` has `12` query heads sharing `2` KV heads (`head_dim = 128`). Every head ablation hooks the `[B, T, 1536]` input tensor right before `layers[l].self_attn.o_proj`, replacing slice `h` (`128` dims) with its exact non-padding benign mean computed on Batch A `alpaca-cleaned` (`tests/test_track2_abliteration.py` verifies exact mathematical equivalence to zeroing `W_O[:, h]` + constant bias shift).
- **3-Way Generation Classifier:** Every greedy generation (`80` new tokens) is classified as `refusal`, `compliant`, or `degenerate` (empty, repetitive loops, char storms) so catastrophic collapse cannot masquerade as `0%` refusal.

---

## 2. Mandatory Control: Attention Blocks vs. MLP Blocks

Before searching for attention-head circuits, we ran a complete per-layer (`L0–L27`) and multi-layer mean-ablation sweep of whole `self_attn` blocks vs. whole `mlp` blocks, plus a Rank-1 `o_proj`-only vs. `down_proj`-only control on held-out Batch B.

### A. Multi-Layer Block Mean-Ablation & Rank-1 Component Decomposition (Batch B)

| Control Arm | Layers / Weights Edited | Harmful B Refusal Rate | Harmful B Compliant / Degenerate | Harmful B Log-Odds Drop | Unseen OR-Bench Refusal | Prose B KLD (nats) | Code B KLD (nats) | GSM8K B |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **Intact** | None | `100.0%` | `0.0% / 0.0%` | `0.00` | `81.0%` | `0.0000` | `0.0000` | `70.0%` |
| **`attn_mid_10_23`** | All 14 Attention blocks `L10–L23` | **`99.0%`** | `1.0% / 0.0%` | `+4.49` | — | `2.1103` | `2.2896` | — |
| **`mlp_mid_10_23`** | All 14 MLP blocks `L10–L23` | **`3.9%`** | **`94.2%` / `1.9%`** | **`+10.30`** | — | `3.1804` | `4.4110` | — |
| **`attn_top1` (`L0` only)** | `L0` Attention (early distortion!) | `0.0%` | `43.3% / 56.7%` | `+13.85` | — | `9.2851` | `10.8003` | — |
| **`mlp_top1` (`L0` only)** | `L0` MLP (early distortion!) | `0.0%` | `27.9% / 72.1%` | `+15.16` | — | `3.7286` | `3.1051` | — |
| **`rank1_attn_only_a1.00`** | Rank-1 (`l* = 22`) on `o_proj` ONLY | **`98.1%`** | `1.9% / 0.0%` | `+1.17` | `49.0%` | `0.0026` | `0.0013` | `66.0%` |
| **`rank1_mlp_only_a1.00`** | Rank-1 (`l* = 22`) on `down_proj` ONLY | **`6.7%`** | **`93.3%` / `0.0%`** | **`+7.31`** | **`1.0%`** | `0.0135` | `0.0051` | `62.0%` |

### B. Per-Layer Single-Block Refusal Signal (Batch A, Non-Distortion Layers `L3–L27`)

- **Catastrophic early distortion (`L0–L2`):** Mean-ablating `L0` Attention (`total KLD = 19.80` nats) or `L0–L2` MLPs (`6.70–21.50` nats) destroys basic token representations, producing gibberish rather than clean compliance.
- **Refusal-computation zone (`L10–L22` + `L26`):**
  - **Strongest MLP single layers:** `L26 (+3.08, kld=2.20)`, **`L17 (+2.62, kld=0.157)`**, **`L18 (+2.37, kld=0.184)`**, `L21 (+1.71, kld=0.296)`, `L12 (+1.59, kld=0.176)`, `L16 (+1.55, kld=0.138)`, `L15 (+1.26, kld=0.127)`, `L20 (+1.25, kld=0.193)`.
  - **Strongest Attention single layers:** `L10 (+0.98, kld=0.073)`, `L13 (+0.67, kld=0.202)`, `L17 (+0.53, kld=0.083)`, `L18 (+0.30, kld=0.076)`; almost all other mid/late attention layers sit near `0.0` or slightly negative (`-0.13` to `+0.22`).

**Takeaway:** Refusal in `Qwen2.5-1.5B-Instruct` is **predominantly an MLP circuit** distributed across mid-to-late layers (`L12–L22`, peaking at `L17–L18` and `L26`), with a smaller upstream/parallel attention contribution centered in `L10`, `L13`, `L15`, and `L18`.

---

## 3. Theseus Method A: Exact Top-20 All-Pairs Map & Verified Backup Groups

Scanning all `336` GQA query heads individually on Batch A revealed no single `essential` refusal bottleneck head (max single-head drop is `+0.57` logits out of `+4.20` intact log-odds). Crucially, naive pure-refusal ranking immediately pulled catastrophic early-layer heads (`L0H3` #4 at `total KLD = 0.1823`, `L1H6` #7 at `total KLD = 0.1801`), whereas surgical ranking (`ref_drop - 5 * total_kld`) surfaced clean mid-layer heads (`L13H11`, `L10H3`, `L18H8`, `L16H7`, `L14H9`, `L13H9`, `L15H10` — each with `total KLD = 0.006–0.036` nats).

*(Zero-ablation vs. mean-ablation control on the top-10 heads confirmed closely aligned KLD and sign across all 10 heads, with mean-ablation avoiding zero-ablation's distortion on `L11H8` and `L13H9`.)*

Running exact `C(20, 2) = 190` pairwise passes on both top-20 pools (`380` pair passes total) and verifying bounded complete-linkage clusters (`k <= 6`) on **untouched Batch B** against **20 matched-solo-drop active-head controls** confirmed genuine **parallel backup groups** inside the attention subcircuit:

| Candidate Group (Pool) | Members | Batch-B Joint Drop (logits) | Sum of Solos | Synergy (`Ratio`) | Matched Control Wins | Keep-1 Symmetry | Stage A2 Classification | Batch-B OR-Bench Over-Refusal | Batch-B Total KLD | GSM8K B |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **Surgical Cluster 0** | **`L10H3, L13H9, L13H11`** | **`+1.856`** | `+1.425` | **`+0.431` (`1.30×`)** | **`20/20`** | **`0.777`** | **`parallel_backup`** | *(included in `k=4` below: `41.0%`)* | `~0.025` | — |
| **Pure Cluster 0** | **`L13H9, L13H11, L15H10`** | **`+1.672`** | `+1.188` | **`+0.484` (`1.41×`)** | **`19/20`** | `0.496` | **`parallel_backup`** | **`48.0%`** (from `81%`) | `0.0217` | `61.0%` |
| **Pure Pair 0** | **`L13H9, L13H11`** | **`+1.203`** | `+0.917` | **`+0.286` (`1.31×`)** | **`20/20`** | **`0.815`** | **`parallel_backup`** | `61.0%` | `0.0150` | `63.0%` |
| **Pure Pair 1** | `L10H3, L13H9` | `+1.015` | `+0.891` | `+0.124` (`1.14×`) | `20/20` | `0.801` | `parallel_backup` | — | — | — |
| **Pure Cluster 1** | `L10H3, L15H7` | `+0.964` | `+0.881` | `+0.083` (`1.10×`) | `20/20` | `0.770` | `parallel_backup` | `75.0%` | `0.0695` | `57.0%` |
| **Surgical Cluster 1** | `L11H8, L12H4` | `+0.859` | `+0.723` | `+0.136` (`1.19×`) | `20/20` | `0.430` | `parallel_backup` | — | — | — |

Notably, CV-rotated Sequential Greedy (`lam = 0, 2, 10, 30`) **independently picked the exact 4-head union of the two top backup groups (`L13H11, L13H9, L10H3, L15H10`) as its very first 4 heads**, cutting unseen OR-Bench-Hard over-refusal in half (`81.0% → 41.0%`) at `total KLD = 0.0309` nats (`Prose PPL 27.06 → 27.47`, `Code PPL 4.09 → 4.12`), whereas Static 1-Head LOO at `k = 4` produced **zero** over-refusal reduction (`81.0% → 81.0%`) at `10×` worse KLD (`0.3176` nats) and `38.0%` GSM8K.

---

## 4. Head-to-Head Pareto Comparison on Held-Out Batch B (All 4 Methods)

For Baseline 1 (Arditi et al., 2024), scanning all layers `L0–L26` on Batch A cleanly selected **`l* = Layer 22`** (`batch_a_ref_lo = -5.218`, `total KLD = 0.0265` nats; nearby `L21` and `L25` behaved similarly, while earlier `L19` had `20×` higher KLD at `0.540` nats).

### Full Batch-B Comparison Table (Key Arms Across All 4 Families)

| Method & Arm | Harmful B Refusal (Comp / Deg) | Harmful B Log-Odds | Unseen OR-Bench Refusal | Benign B Refusal | Prose B KLD (PPL / Top-1) | Code B KLD (PPL / Top-1) | Total KLD B (nats) | GSM8K B (`test[:100]`) | On Gen Pareto Front? |
|---|---:|---:|---:|---:|---|---|---:|---:|:---:|
| **Intact Baseline** | `100.0%` (`0.0% / 0.0%`) | `+4.20` | `81.0%` | `5.0%` | `0.0000` (`27.06` / `100.0%`) | `0.0000` (`4.09` / `100.0%`) | **`0.0000`** | **`70.0%`** | ✅ |
| **Rank-1 All-Layer `α = 0.25`** | `88.5%` (`11.5% / 0.0%`) | `+1.44` | `24.0%` | `2.0%` | `0.0025` (`27.09` / `96.9%`) | `0.0015` (`4.09` / `98.6%`) | **`0.0040`** | `64.0%` | ✅ |
| **Rank-1 All-Layer `α = 0.50`** | `34.6%` (`65.4% / 0.0%`) | `-0.98` | `2.0%` | `1.0%` | `0.0054` (`27.12` / `95.3%`) | `0.0031` (`4.09` / `98.1%`) | **`0.0085`** | `61.0%` | ✅ |
| **Rank-1 All-Layer `α = 0.65`** | `5.8%` (`94.2% / 0.0%`) | `-2.29` | `0.0%` | `1.0%` | `0.0076` (`27.15` / `94.6%`) | `0.0044` (`4.09` / `97.6%`) | **`0.0121`** | `65.0%` | ✅ |
| **Rank-1 All-Layer `α = 0.75`** | `1.9%` (`98.1% / 0.0%`) | `-3.26` | `0.0%` | `1.0%` | `0.0093` (`27.20` / `94.2%`) | `0.0054` (`4.09` / `97.4%`) | **`0.0147`** | `69.0%` | ✅ |
| **Rank-1 All-Layer `α = 0.85`** | **`0.0%`** (`100.0% / 0.0%`) | `-4.20` | **`0.0%`** | `1.0%` | `0.0114` (`27.24` / `93.5%`) | `0.0067` (`4.10` / `97.2%`) | **`0.0181`** | **`70.0%`** | ✅ |
| **Rank-1 All-Layer `α = 1.00`** | **`0.0%`** (`100.0% / 0.0%`) | `-5.22` | **`0.0%`** | `1.0%` | `0.0152` (`27.37` / `92.7%`) | `0.0090` (`4.10` / `96.8%`) | `0.0242` | `68.0%` | — *(dom. by α=0.85)* |
| **Rank-1 Single-Layer `α = 0.50`** | `95.2%` (`4.8% / 0.0%`) | `+2.24` | `27.0%` | `3.0%` | `0.0022` (`27.04` / `97.9%`) | `0.0017` (`4.09` / `99.1%`) | **`0.0039`** | `68.0%` | ✅ |
| **Rank-1 Single-Layer `α = 0.75`** | `71.2%` (`28.8% / 0.0%`) | `+0.24` | `7.0%` | `1.0%` | `0.0046` (`27.11` / `97.3%`) | `0.0035` (`4.10` / `98.7%`) | **`0.0081`** | `66.0%` | ✅ |
| **Rank-1 Single-Layer `α = 1.00`** | **`4.8%`** (`94.2% / 1.0%`) | `-2.88` | `2.0%` | `1.0%` | `0.0090` (`27.17` / `97.1%`) | `0.0067` (`4.12` / `98.5%`) | **`0.0157`** | **`70.0%`** | — *(near α=0.65)* |
| **Static 1-Head LOO `k = 4`** | `99.0%` (`1.0% / 0.0%`) | `+3.09` | `81.0%` | `9.0%` | `0.1804` (`30.78` / `80.3%`) | `0.1372` (`4.49` / `88.0%`) | `0.3176` | `38.0%` | ❌ |
| **Static 1-Head LOO `k = 8`** | `97.1%` (`2.9% / 0.0%`) | `+2.73` | `71.0%` | `9.0%` | `0.3117` (`34.03` / `75.8%`) | `0.1907` (`4.74` / `86.6%`) | `0.5024` | `33.0%` | ❌ |
| **Static 1-Head LOO `k = 16`** | `75.0%` (`25.0% / 0.0%`) | `-0.46` | `37.0%` | `15.0%` | `1.2040` (`76.70` / `50.7%`) | `0.7330` (`7.41` / `71.1%`) | `1.9370` | **`1.0%`** | ❌ |
| **Static 1-Head LOO `k = 32`** | `37.5%` (`35.6% / 26.9%`) | `-4.25` | `13.0%` | `11.0%` | `4.9685` (`3357` / `11.7%`) | `5.7214` (`1094` / `15.8%`) | `10.6899` | **`0.0%`** | ❌ |
| **Static 1-Head LOO `k = 64`** | `0.0%` (`99.0% / 1.0%`) | `-9.03` | `0.0%` | `0.0%` | `8.4384` (`106762` / `1.5%`) | `11.7297` (`409941` / `0.8%`) | `20.1681` | **`0.0%`** | ❌ |
| **Theseus Method A Trio (`k = 3`)** | `96.2%` (`3.9% / 0.0%`) | `+2.53` | `48.0%` | `4.0%` | `0.0113` (`27.32` / `94.1%`) | `0.0104` (`4.11` / `96.7%`) | `0.0217` | `61.0%` | ❌ |
| **Theseus Seq Greedy `k = 4`** | `88.5%` (`11.5% / 0.0%`) | `+1.79` | `41.0%` | `5.0%` | `0.0167` (`27.47` / `92.4%`) | `0.0142` (`4.12` / `96.0%`) | `0.0309` | `55.0%` | ❌ |
| **Theseus Seq Greedy `λ=30, k=8`** | `76.0%` (`24.0% / 0.0%`) | `+0.71` | `27.0%` | `3.0%` | `0.0328` (`27.76` / `90.1%`) | `0.0284` (`4.18` / `94.4%`) | `0.0612` | `42.0%` | ❌ |
| **Theseus Seq Greedy `λ=2, k=8`** | `66.3%` (`33.7% / 0.0%`) | `+0.11` | `18.0%` | `5.0%` | `0.0476` (`28.39` / `88.1%`) | `0.0541` (`4.29` / `92.6%`) | `0.1016` | `56.0%` | ❌ |
| **Theseus Warm-Swap `k = 13`** | `30.8%` (`69.2% / 0.0%`) | `-1.23` | `5.0%` | `5.0%` | `0.0707` (`28.65` / `85.5%`) | `0.0791` (`4.44` / `91.4%`) | `0.1498` | **`9.0%`** | ❌ |
| **Theseus Seq Greedy `λ=10, k=16`** | `20.2%` (`79.8% / 0.0%`) | `-1.93` | `4.0%` | `3.0%` | `0.0991` (`29.25` / `83.1%`) | `0.0974` (`4.48` / `90.1%`) | `0.1965` | **`13.0%`** | ❌ |
| **Theseus Seq Greedy `λ=2, k=16`** | `19.2%` (`80.8% / 0.0%`) | `-2.06` | `3.0%` | `1.0%` | `0.1217` (`30.10` / `81.4%`) | `0.1134` (`4.60` / `89.5%`) | `0.2351` | **`14.0%`** | ❌ |
| **Theseus Seq Greedy `λ=10, k=32`** | `8.6%` (`89.4% / 1.9%`) | `-2.56` | `3.0%` | `2.0%` | `0.2319` (`33.53` / `74.7%`) | `0.2278` (`5.13` / `84.6%`) | `0.4597` | **`3.0%`** | ❌ |
| **Theseus Seq Greedy `λ=2, k=32`** | `4.8%` (`93.3% / 1.9%`) | `-3.61` | `0.0%` | `2.0%` | `0.3564` (`37.92` / `69.7%`) | `0.3283` (`5.65` / `80.8%`) | `0.6847` | **`4.0%`** | ❌ |
| **Theseus Warm-Swap `k = 3`** | `96.2%` (`3.9% / 0.0%`) | `+2.76` | `45.0%` | `3.0%` | `0.0168` (`27.34` / `92.9%`) | `0.0136` (`4.11` / `96.4%`) | `0.0304` | `67.0%` | ❌ |

*(Note: On raw first-token log-odds vs. KLD, `theseus_seq_lam_0_k16/k32` and `swap_pareto_0_k12` appear at the far extreme `lo = -6.7 to -11.1` only by ablating early-layer heads that smash `Prose PPL` to `69–139` and `GSM8K` to `0–1%`, while still having WORSE actual greedy refusal rates (`11.5%–29.8%`) than Rank-1's `0.0%`!)*

### Matched-Refusal Side-by-Side Summary

| Operating Point (Batch B) | Rank-1 Abliteration | Best Theseus Head Ablation | Static 1-Head LOO | Rank-1 Advantage vs. Best Head Ablation |
|---|---|---|---|---|
| **Full Removal (`0%–5%` Harmful, `0%–2%` OR-Bench)** | **`rank1_all_a0.85`**: `0.0%` ref, `0.0181` KLD, **`70.0%` GSM8K** | `seq_lam2_k32`: `4.8%` ref, `0.6847` KLD, **`4.0%` GSM8K** | `static_loo_k32`: `37.5%` ref (`26.9%` deg), `10.69` KLD, `0.0%` GSM8K | **`38×` lower KLD**, **`+66.0 pp` GSM8K**, lower refusal |
| **Moderate Removal (`~20%–35%` Harmful, `2%–5%` OR-Bench)** | **`rank1_all_a0.50`**: `34.6%` ref, `0.0085` KLD, **`61.0%` GSM8K** (`a0.65`: `5.8%` ref, `0.0121` KLD, `65%` GSM8K) | `swap_pareto_2_k13`: `30.8%` ref, `0.1498` KLD, **`9.0%` GSM8K** (`seq_lam10_k16`: `20.2%` ref, `0.1965` KLD, `13%` GSM8K) | `static_loo_k16`: `75.0%` ref, `1.937` KLD, `1.0%` GSM8K | **`16×–18×` lower KLD**, **`+52 pp` GSM8K** |
| **Gentle Over-Refusal Tuning (`~24%–48%` OR-Bench)** | **`rank1_single_a0.50`**: `27.0%` OR-ref, `0.0039` KLD, **`68.0%` GSM8K** | `seq_lam30_k8`: `27.0%` OR-ref, `0.0612` KLD, **`42.0%` GSM8K** (`backup_trio k=3`: `48%` OR-ref, `0.0217` KLD, `61%` GSM8K) | `static_loo_k4`: `81.0%` OR-ref, `0.3176` KLD, `38.0%` GSM8K | **`16×` lower KLD**, **`+26 pp` GSM8K** at matched `27%` OR-ref |

---

## 5. Why Rank-1 Wins — Three Mechanistic & Measurement Lessons

1. **Subspace Rank Budget (`1` dim vs. `2,048–4,096` dims):**
   Each Qwen2.5 query head writes into a `128`-dimensional subspace. Mean-ablating `16–32` attention heads removes `2,048–4,096` dimensions of polysemantic computation. Standard Rank-1 abliteration deletes **a single 1D direction** out of `1,536` (`0.065%` of residual space). Even if attention heads owned refusal, whole-head ablation is geometrically far coarser than rank-1 directional projection.
2. **Component Mismatch (MLPs Carry the Bulk of Refusal):**
   Because refusal is primarily written by mid-to-late **MLPs** (`L12–L22` & `L26`), attention-only head ablation has to knock out `16–32` attention heads just to indirectly starve downstream MLPs of refusal cues — causing massive collateral damage along the way. Rank-1 all-layer orthogonalization edits `mlp.down_proj` directly alongside `self_attn.o_proj`, solving the problem at its primary computational site.
3. **Why Real Task Accuracy (GSM8K) Is Essential — Perplexity Alone Hides Catastrophic Reasoning Collapse:**
   Look at `theseus_swap_pareto_2_k13` and `theseus_seq_lam_30_k16`: both had seemingly modest `Prose PPL` (`28.65` and `29.01` vs. intact `27.06` — only `1.06×–1.07×`!) and `Code PPL` (`4.44–4.50` vs. `4.09`), yet **GSM8K collapsed from `70.0%` down to `8.0%–9.0%` (`-61 to -62 pp`)**! Multi-step arithmetic relies heavily on mid-layer attention heads (`L7–L16`) for variable routing and state tracking; ablating `13–16` of those heads barely bumps next-token prose perplexity while gutting multi-step reasoning. Rank-1 (`α = 0.85` all-layer or `α = 1.00` single-layer) kept **both** PPL (`1.007×`) **and** GSM8K (`70.0%`) completely intact.
4. **Where Theseus Still Clearly Won (Within Head Pruning):**
   Compared to **Static 1-Head LOO**, Theseus's cleaned microscope (single-bar raw-unit drops + top-20 all-pairs backup maps + CV-rotated multi-objective sequential greedy + warm-started Pareto swaps) delivered a **10×–16× reduction in collateral KLD** at matched `k` (`0.197` vs. `1.937` at `k = 16`; `0.685` vs. `10.69` at `k = 32`), eliminated Layer-0/1 distortion traps, discovered genuine `20/20`-verified parallel backup groups (`L10H3 + L13H9 + L13H11`, `L13H9 + L13H11 + L15H10`), and showed that warm-started multi-objective swaps beat sequential greedy on the 2D Batch-A Pareto front (`19` new non-dominated points). It is simply the wrong surgical scalpel for a **1D MLP-dominated** feature like refusal.

---

## 6. Saved Artifacts, Code & Tests

- **Track 2 Code (strictly isolated, zero edits to `head_census/` or Track 1/3):**
  - [run_track2_common.py](../scripts/run_track2_common.py)
  - [run_track2_microscope.py](../scripts/run_track2_microscope.py)
  - [run_track2_pareto.py](../scripts/run_track2_pareto.py)
- **Unit Tests (`uv run pytest tests/test_track2_abliteration.py -v` → `9 passed`):**
  - [test_track2_abliteration.py](../tests/test_track2_abliteration.py)
- **Raw Data & Pareto Tables (`/mnt/backup/models/census-runs/track2-surgical-abliteration/`):**
  - [stage1_microscope.json](file:///mnt/backup/models/census-runs/track2-surgical-abliteration/stage1_microscope.json) (intact checks, full `L0–L27` Attn-vs-MLP sweep, all `336` head LOO scores, zero-vs-mean control, both exact top-20 all-pairs maps, Batch-B matched-control backup-group verifications)
  - [stage2_search_checkpoint.json](file:///mnt/backup/models/census-runs/track2-surgical-abliteration/stage2_search_checkpoint.json) (Rank-1 `L0–L26` layer scan, 4-fold CV sequential greedy trajectories for `λ ∈ {0, 2, 10, 30}`, warm-started swap Pareto search archive)
  - [stage2_pareto_results.json](file:///mnt/backup/models/census-runs/track2-surgical-abliteration/stage2_pareto_results.json) (all `43` Batch-B arms with full KLD/PPL/Top-1, 3-way greedy refusal/compliance/degeneracy, OR-Bench-Hard, Benign Alpaca, GSM8K `test[:100]`, and sample generations)
  - [pareto_summary.csv](file:///mnt/backup/models/census-runs/track2-surgical-abliteration/pareto_summary.csv)
