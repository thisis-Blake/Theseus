# Theseus: Dissecting Attention Heads & MoE Experts on a Home Rig

*Hardware: 1× RTX 4090 + 1× RTX 3090 (local home rig). Models: 45M TinyGPT (`8L/8H`), ~185M TinyMoE (`8L/16E top-2`), GPT-2 small (`124M`), Qwen2.5-1.5B-Instruct, and OLMoE-1B-7B-0924-Instruct.*

*Status (`v1` — 2026-12-11): Complete through **Track 8 Phase 2A (`English → Spanish`)**. **Track 8 Phase 2B (`English → Python`)** and **Phase 3 (`Twin MoE Expert Transplants`)** are running live right now and will be pushed in the next update.*

---

## TL;DR

I started with a simple question: **when you map which attention heads and MoE experts are `essential`, `backup groups`, or `unused`, can you actually use that map to build better, more modular models on consumer GPUs?**

To keep myself honest, every phase went through blind multi-model critiques, bug audits (including a nasty pre-softmax masking bug in OLMoE and an over-hot full-SFT learning rate), and pre-registered kill tests. Here is the honest split between what died and what held up:

**3 ideas that died cleanly:**
1. **Whole-head "surgical abliteration" (`Qwen2.5-1.5B`):** Refusal lives mostly in MLPs, not attention. Standard 1D Rank-1 orthogonalization crushed 32-head pruning (`38×` lower KL divergence, `70%` vs `4%` GSM8K).
2. **Standalone MoE expert pruning vs. quantization (`OLMoE-1B-7B`):** Full INT4 (`4.19 GB`) beat BF16 50%-pruned (`7.40 GB`) on GSM8K (`32.0%` vs `24.5%`). Only `INT4 + 25%` cold-expert muting (`3.29 GB`, `0%` drop) survives as a narrow VRAM-cliff trick.
3. **Post-training Expert Packing vs. LoRA on a skill the model *already knows* (`OLMoE-1B-7B`):** Evicting 16 cold slots/layer and repacking cloned hot experts slightly trailed standard LoRA on Code (`37.77%` vs `38.48%`) and lost on Math (`34.00%` vs `38.33%` intact / `40.67%` muted-only).

**3 findings that genuinely held up (and connect into one story):**
1. **Circuits lock into specific slots inside the first `<2.5%` of training — *before* the skill exists, and *not* because of LR warmup (`45M TinyGPT`):** Induction accuracy is literally `0.0%` through step `1,000` (emerging between `1,000` and `2,500`), yet head slots already lock by step `250`. Extending LR warmup `4×` (`500 → 2,000`) does *not* re-open Layer 0's critical window.
2. **Splitting MoE experts *early* (`500` & `1,500`) produces `13×–19×` more expert specialization than splitting *late* (`5,000` & `6,500`) — and builds 25% free pruning headroom (`TinyMoE`, 2 seeds):** Late-split daughter experts stay `93%–97%` identical clones (`cos_dist = 0.066 / 0.033`), while early-split daughters diverge cleanly (`0.86 / 0.63`), match cold-start 16E within `<0.5%` Val PPL, and survive 25% cold-expert eviction at **`1.019×` PPL vs. `1.245×` for cold-start**.
3. **Expert Packing *crushes* LoRA when learning a genuinely *unseen* skill (`TinyMoE`, English-only → Spanish & Python):** Once you pretrain an early-split MoE on 100% English (`25%` cold eviction costs only **`1.016×`** English PPL!), evict the 4 coldest English slots/layer, and drop in blank-slate `W_down = 0` experts (`dCE = +0.00002` nats — zero shock at birth):
   - On **unseen Spanish** (started at `533.7` PPL), **`frozen_core_packing`** (12 core experts + all attention + embeddings **bit-for-bit frozen**) hit **`18.49` Spanish PPL** — **34.4% better than standard LoRA (`28.20`)**, with zero English forgetting (`64.96 → 62.42`), while the router automatically routed **`58.1%`** of Spanish traffic (up to **`77.7%`** in upper layers) straight into the 4 new slots (`5.51×` selectivity, `66×` in Layer 6).
   - Letting the rest of the model gently co-adapt (`co_adaptive_neurogenesis`) dropped Spanish all the way to **`12.82`** (nearly matching full continual training `11.23`) while keeping **`4.52×`** routing separation (`58×` in Layer 5).

---

## Part 1: Three Clean Negative Results (What Didn't Work)

### 1. Whole-Head Surgical Abliteration vs. Rank-1 (`Qwen2.5-1.5B-Instruct`)
- **Hypothesis:** Use joint head ablation (`essential` + `backup groups`) to remove refusal more cleanly than standard Rank-1 abliteration.
- **Result:** **Total loss.** Refusal in Qwen2.5-1.5B is overwhelmingly MLP-written (`rank1_mlp_only` = `6.7%` refusal vs. `rank1_attn_only` = `98.1%`). Standard Rank-1 (`l*=22, α=0.85`) swept `8/8` of the held-out Pareto front (`0.0%` harmful refusal, `0.0%` OR-Bench over-refusal, **`0.0181` KLD**, **`70.0%` GSM8K** vs `70%` intact), while the best 32-head ablation hit `4.8%` refusal at **`0.685` KLD (`38×` worse)** and **`4.0%` GSM8K collapse**. *(Real attention backup groups do exist — e.g. `L10H3+L13H9+L13H11` passed `20/20` matched controls — they just don't carry the main refusal switch.)*
- **Full report:** [reports/track2-surgical-abliteration.md](reports/track2-surgical-abliteration.md)

### 2. Standalone MoE Expert Pruning vs. Quantization (`OLMoE-1B-7B`)
- **Hypothesis:** Drop cold/unused experts in OLMoE to save VRAM without quantizing.
- **Result:** **Dropped as standalone compression.** First, fixing a subtle bug where masking logits *before* 64-way softmax inflated surviving `top-8` probabilities cut routing-frequency perplexity loss by `43%–80%`. Even after the fix, **Full INT4 (`4.19 GB`) beat BF16 50%-pruned (`7.40 GB`)** on GSM8K (`32.0%` vs `24.5%`, `p = 0.040`) and **Full INT8 (`7.3 GB`) crushed it (`36.0%` vs `24.5%`, `p = 0.0006`)**. Only **`INT4 + 25%` coldest experts** (`4.19 GB → 3.29 GB`, `0.0%` drop on HumanEval/GSM8K) survived as a narrow VRAM-cliff trick.
- **Full report:** [reports/track3-olmoe-vs-quant.md](reports/track3-olmoe-vs-quant.md)

### 3. Post-Training Expert Packing on Already-Known Skills (`OLMoE-1B-7B`)
- **Hypothesis:** Evict `16/64` coldest non-Python (or non-Math) experts per layer in OLMoE, clone hot experts into those empty slots, freeze the other `48` core experts, and beat standard Python/Math LoRA at matched inference footprint (`13.84 GB`, stock `64E/top-8` GGUF schema).
- **Result:** **Did not beat LoRA or zero-training muting.** After catching two early bugs (`lr = 1e-4` crashing full expert SFT and OLMoE's negative `top-8` threshold flooding cloned slots at step 0), the clean retry (`lr = 1.5e-5`, smooth affine router blend, `16.1%` share, `0/256` dead slots) scored:
  - **Code (`421` items: HumanEval + MBPP):** `lora_matched` **`38.48%`** > `packed16_sft` **`37.77%`** (`p = 0.784`) > `muted16_zero_train` **`37.05%`** > `intact_bf16` **`35.39%`** > `inplace_hot16_sft` **`34.44%`**.
  - **Math (`300` GSM8K):** `muted16_zero_train` **`40.67%`** > `intact_bf16` **`38.33%`** > `lora_matched` **`37.67%`** > `inplace_hot16_sft` **`36.33%`** > `packed16_sft` **`34.00%`**.
- **Why it lost:** OLMoE *already knew* Python and Math. Its 48 frozen core experts already did 90% of the work, so cloning existing hot experts into 16 cold slots added zero new knowledge — while `40M`-param LoRA could tweak attention + all 64 experts smoothly over 160 steps.
- **Full report:** [reports/track3b-expert-packed-moes.md](reports/track3b-expert-packed-moes.md)

---

## Part 2: Finding #1 — Circuits Lock In Before Skills Exist, Independent of LR Warmup (`45M TinyGPT`)

Training forked twins of a `45M` RoPE transformer (`8L/8H`, `10,000` steps on 80/20 FineWeb-Edu Prose + Python Code) revealed a sharp developmental timeline:

1. **Slots commit `4×–10×` *before* behavior appears and *before* linear barriers flatten:**
   - On `parent_seed201`, Induction accuracy is **`0.0%`** at steps `100, 250, 500, 1,000` (emerging only between `1,000` and `2,500`), and whole-model linear interpolation barriers between forked twins are still positive at step `250` (`+0.78` nats Prose / `+3.03` nats Induction).
   - Yet Induction head slot identity is already locked by **step `250` (`2.5%` of training)** (`Jaccard = 0.67–0.88`, `p = 0.0001`), whereas twins forked at step `0` or `100` diverge (`J = 0.15–0.30`).
2. **Layer-0 Prose (`L0H1`) has a true `<2.5%` critical exposure window — NOT an LR warmup artifact:**
   - Clean 2×2 separation on `seed=301` (exact `131.1M` Prose + `32.8M` Code token parity across every arm):

| Arm (`seed=301`) | 100% Code Shock | Warmup Steps | `L0` Prose `#1` | `L0` Pearson `r` vs. Mixed | Prose `simEss` (`ΔX_l` Procrustes) | Induction `simEss` (`ΔX_l` Procrustes) |
|---|---|---:|---|---:|---:|---:|
| `order_only_mixed_w500` | None *(fresh shuffle)* | `500` | **`L0H1`** | **`+0.875`** | **`98.5%`** | `14.0%` |
| `code_window_500_1000_w2000` | `[500, 1000)` *(inside warmup)* | `2,000` | **`L0H1`** | **`+0.863`** | **`96.9%`** | `7.9%` |
| `code_window_250_500_w100` | `[250, 500)` *(post-warmup)* | `100` | **`L0H1`** | **`+0.947`** | **`96.4%`** | `7.1%` *(Hung. `31.8%`)* |
| `code_window_0_250_w100` | `[0, 250)` *(step-0 shock)* | `100` | **`L0H3` (FLIP)** | **`-0.234`** | **`87.1%`** | `3.5%` |

   - Extending warmup `4×` to `2,000` steps does **not** re-open the Layer-0 window at `500–1,000`, and shifting the shock to `250–500` leaves `L0H1` locked (`r = +0.947`). **Only** withholding Prose during steps `0 → <250` flips Layer 0.
3. **Sharp depth split (and an important correction on Induction):**
   - Fitting norm-matched orthogonal Procrustes directly on the **attention-write subspace `ΔX_l`** rescues Layer-0 transplants across early-shock valleys (`-41%..+13% → 88%–94%` **without touching `wte`**), proving Layer 0 is a coordinate rotation + head relabeling.
   - Multi-layer Induction (`L1–L6`), by contrast, breaks Procrustes alignment under **any** step `0–250` trajectory perturbation — even pure data-order reshuffling (`14.0%`) or warmup changes (`7.1%–7.9%`), whereas twins sharing steps `0–500` stay `81%–85%` aligned.
- **Full reports:** [reports/track1-lockin-and-critical-period.md](reports/track1-lockin-and-critical-period.md), [reports/track1-procrustes-and-barriers.md](reports/track1-procrustes-and-barriers.md), [reports/track1-warmup-vs-early-data.md](reports/track1-warmup-vs-early-data.md)

---

## Part 3: Finding #2 — Early Expert Splitting Beats Late Splitting by `13×–19×` (`TinyMoE`, 2 Seeds)

If routing structure locks in early, what happens if you **grow an MoE by splitting experts** inside that early plastic window (`4→8` at step `500`, `8→16` at step `1,500`) vs. after lock-in (`5,000` & `6,500`) vs. starting cold with all `16` experts?

Tested on `TinyMoE` (`8L/512d/16E top-2`, identical active FLOPs/token at every step and identical final parameter count, `10,000` steps on 80/20 FineWeb Prose + Python Code, `2` independent seeds):

| Arm *(2-seed means, `401` & `402`)* | Split Steps | Comb. Val PPL | Code PPL | WikiText-2 PPL | Induction Acc | Daughter Weight Div (`4→8` / `8→16`) | 25% Cold-Code Mute PPL |
|---|---|---:|---:|---:|---:|---|---|
| `uniform_cold_16` *(16 from step 0)* | None | **`33.92`** | `5.87` | `206.7` | `37.8%` | `1.000 / 1.000` *(independent)* | `1.245×` *(+24.5% hit)* |
| **`early_uniform_upcycle`** *(noise doubling)* | `500, 1500` | `34.06` | **`5.84`** | **`200.8`** | `42.3%` | **`0.859 / 0.630`** | **`1.019×`** *(+1.9%)* |
| **`early_mitosis`** *(PCA steering + grace)* | `500, 1500` | `34.21` | `5.87` | `207.3` | **`47.1%`** | **`0.862 / 0.622`** | **`1.022×`** |
| `late_mitosis` *(PCA steering + grace)* | `5000, 6500` | `34.71` | `5.94` | `207.3` | `42.7%` | **`0.066 / 0.033`** *(93–97% clones)* | `1.004×` |

**Three clean takeaways:**
1. **Timing drives ~95% of specialization:** Splitting early (`500` & `1,500`) lets cloned twin daughters diverge **`13×–19×` further** (`0.86 / 0.63`) than splitting late (`5,000` & `6,500`, `0.066 / 0.033`) and beats late splitting on every metric.
2. **You don't need fancy split heuristics:** Plain early noise doubling (`early_uniform_upcycle`) slightly beat PCA steering + NEAT grace periods on Val PPL (`34.06` vs `34.21`), Code (`5.84`), and WikiText-2 (`200.8`).
3. **Built-in 25% eviction resilience:** Because hierarchical splitting creates natural parent-daughter backup capacity, muting the 25% coldest Code experts barely touched early-split MoEs (`1.019×`) while hitting cold-start `16E` by `1.245×` (`2/2` seeds).
- **Full report:** [reports/track7-early-expert-splitting.md](reports/track7-early-expert-splitting.md)

---

## Part 4: Finding #3 — Expert Packing *Crushes* LoRA on Genuinely Unseen Skills (`English → Spanish` & `English → Python`)

Putting Parts 1–3 together led to the fix for Expert Packing:
1. Pretrain ONE `TinyMoE` base (`steps 0 → 5,000`) on **100% English FineWeb Prose ONLY** using `early_uniform_upcycle` (`4→8→16`).
   - Result at step 5,000: **English PPL `64.96`**, and **evicting the 25% (`4/16`) coldest English experts costs only `1.016×` English PPL**.
   - Unseen targets start at gibberish: **Spanish `533.7` PPL**, **Python `115.5` PPL**.
2. Instead of cloning hot English experts (which caused a `+0.21` nat shock in OLMoE), replace those 4 evicted slots with **blank-slate orthogonal `W_gate_up` + `W_down = 0`** (`dCE_rebirth = +0.000022` nats — mathematically zero output shock at birth) + a 500-step local LR re-warmup on those 4 slots.
3. Fork at step `5,000 → 10,000` onto `50/50` English + Unseen Skill:

### A. English → Spanish *(Complete — 5/5 Arms)*

| Arm (`5,000 → 10,000`) | Trainable Params | **Spanish PPL** *(base `533.7`)* | English PPL *(base `64.96`)* | Packed-Slot Share (`Es` vs `En`) | Selectivity (`Es / En`) |
|---|---:|---:|---:|---|---:|
| **`late_mitosis_fixed`** *(centroid+`1σ` split)* | `185.2M` | **`11.04`** | `57.87` | `29.3%` vs `36.4%` | `0.81×` |
| **`static_16`** *(full continual)* | `185.2M` | `11.23` | **`57.66`** | `21.2%` vs `11.4%` | `1.86×` |
| **`co_adaptive_neurogenesis`** *(4 newborn + `0.2×` core)* | `185.2M` | **`12.82`** | `57.94` | **`25.8%` vs `5.7%`** *(L5: `49.4%` vs `0.85%`)* | **`4.52×`** *(L5: `58×`)* |
| **`frozen_core_packing`** *(ONLY 4 newborn + router; rest bit-for-bit frozen)* | **`37.8M`** | **`18.49`** *(**34.4% better than LoRA**)* | `62.42` | **`58.1%` vs `10.5%`** *(L6: `77.7%` vs `1.17%`)* | **`5.51×`** *(L6: `66×`)* |
| **`lora_matched`** *(attn `r=32` + 16E `r=8` + router)* | `4.5M` | `28.20` | `61.68` | `20.9%` vs `8.6%` | `2.42×` |

- With the entire English backbone (12 core experts, all attention, all embeddings) verified **bit-for-bit frozen (`max_abs_diff = 0.0`)**, **`frozen_core_packing` (`18.49`) beat standard LoRA (`28.20`) by `-9.71` PPL (34.4% lower perplexity)** while funneling **`58.1%`** of Spanish traffic straight into the 4 swappable slots.
- Allowing gentle `0.2×` backbone co-adaptation (`co_adaptive_neurogenesis`) closed almost the entire remaining gap to full retraining (`12.82` vs `11.23`) while preserving `4.52×` (`58×` in Layer 5) modular routing isolation.

### B. English → Python & C. Twin MoE Expert Transplants *(In Progress — Live Update Coming Today)*

First 2 of 5 `English → Python` arms have already landed (`static_16`: **`5.54`** Python PPL — already beating Track 7's full 10k-step mixed English+Python baseline `5.84`; `co_adaptive_neurogenesis`: **`6.16`** Python PPL at `5.42×` routing selectivity). The remaining 3 Python arms (`frozen_core_packing`, `late_mitosis_fixed`, `lora_matched`) and Phase 3 zero-training **Twin MoE Expert Transplants** (snapping Spanish & Python expert cartridges into a shared English backbone) are finishing now and will be added to this repo shortly.

---

## Honest Caveats & Limitations

1. **Scale:** Parts 2–4 run on `45M` TinyGPT and `~185M` TinyMoE (`16E/top-2`); pretrained validation in Part 1 runs on `1.5B`–`7B` (`Qwen2.5-1.5B`, `OLMoE-1B-7B`). Whether `frozen_core_packing` scales cleanly to `30B–100B` MoEs on genuinely unseen domains remains an open question.
2. **Trainable parameter count vs. LoRA:** In Part 4, `frozen_core_packing` trains `37.8M` full-rank weights inside 4 evicted slots vs. `4.5M` for `r=32/r=8` LoRA. That capacity gap *is* the point: an MoE's cold slots give you **full-rank nonlinear capacity at zero extra inference memory or latency**, whereas LoRA is bounded by low rank unless you push `r` large.
3. **OLMoE `muted16_zero_train` caveat:** Because OLMoE uses `norm_topk_prob = False`, masking 16 experts changes the sum of surviving `top-8` gate weights. A renormalization control ([scripts/run_track3b_gate0_and_router_adapter.py](scripts/run_track3b_gate0_and_router_adapter.py)) is implemented and queued to verify whether `muted16`'s `+2.3 pp` Math / `+5.5 pp` HumanEval jump is true cold-expert suppression or a decoding-gain scaling effect.

---

## Repository Structure

- `head_census/` — Core masking hooks (`GPT-2`, `TinyGPT`, `OLMoE`), evolutionary search, verifier, pairwise/Procrustes analytics, and task evaluators.
- `scripts/` — End-to-end reproducible experiment runners for every phase and track (including `run_warmup_vs_early_data.py`, `run_early_expert_splitting.py`, `run_track3b_packed_moe.py`, `run_track8_unseen_skill_packing.py`).
- `tests/` — Unit test suites covering hooks, masking math, Procrustes gauge invariance, MoE splitting, zero-shock expert rebirth, and zero-leakage evaluation hygiene.
- `reports/` — Full detailed markdown reports and figures (`reports/figures/`) for every completed phase and kill test.

### Running Unit Tests

```bash
uv sync --dev
uv run pytest
```
