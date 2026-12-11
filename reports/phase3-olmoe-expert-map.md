# Phase 3 — `OLMoE-1B-7B` Mixture-of-Experts Mapping (`1,024` Experts Across Code, Math & Prose)

*Date: 2026-12-10 | Repo: `theseus` | Model: `allenai/OLMoE-1B-7B-0924-Instruct` (revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`; instruction-tuned from `allenai/OLMoE-1B-7B-0924`; `16` layers × `64` experts = `1,024` binary genes, `top_k = 8`, `norm_topk_prob = False`, BF16) | Hardware: physical GPU 1 (`NVIDIA GeForce RTX 4090`, `CUDA_VISIBLE_DEVICES=1`, peak VRAM **`14.25 GB`**, strictly `< 22 GB`, on local RTX 4090) | Artifacts: `/mnt/backup/models/census-runs/phase3-olmoe/phase3_olmoe_summary.json`.*

---

## Executive Summary

1. **Strict pre-top-k `-inf` router masking (verified by unit tests) reveals an ultra-diffuse, zero-single-point-of-failure MoE regime:**
   - Masking expert `(l, e)` injects `-inf` into the router logits **before** `softmax` and `top-8` selection (never post-top-k zeroing), guaranteeing masked experts are never selected and affected tokens reroute cleanly to the highest-logit runner-up active expert.
   - Across all three tasks (`Python Code`, `Math`, and `General Prose`), **zero single experts are essential (`0 / 1,024`)** and **zero small backup groups (`k <= 6`) break capability** under forced-reroute knockout (`0` verified essential experts, `0` verified small backup groups on unseen Batch B). With `64` experts per layer and `top-8` routing, knocking out any `1–6` experts simply shifts affected tokens onto runner-up experts in the same layer with negligible loss.
2. **Yet `42%–50%` of all `1,024` experts can be removed *simultaneously* per task while holding `~91%` normalized capability on unseen Batch B:**
   - **Python Code:** `511 / 1,024` (`49.9%`) experts simultaneously **unused** (`R_B = 91.2%`, verified `>= 90%`).
   - **Math (`GSM8K`):** `482 / 1,024` (`47.1%`) experts simultaneously **unused** (`R_B = 90.7%`, verified `>= 90%`).
   - **General Prose (`WikiText-2`):** `431 / 1,024` (`42.1%`) experts simultaneously **unused** (`R_B = 91.0%`, verified `>= 90%`).
3. **Sharp domain-concentration crossover between `MAP-Elites` and static routing-frequency pruning:**
   - On narrow, syntax-heavy **Python Code** (where one expert fires on `97.0%` of tokens, `14` experts receive `0` tokens, and routing frequency correlates strongly with solo knockout drop, `r = 0.535`), **static routing-frequency pruning dominates** (**`97.4%`** on unseen Batch B at `k* = 513`, reaching `>= 95%` on Batch A at only **`k = 417`** experts) vs. `MAP-Elites` `m*` (`91.2%`, `k* = 513`), Greedy LOO (`91.8%`, `k95 = 569`), and Random (`73.3%`).
   - On **Math** (`max routing rate = 85.3%`, `r = 0.278`), static routing frequency holds a smaller Batch B lead (`92.8%` vs. `MAP-Elites` `90.7%`, Random `86.5%`, Greedy LOO `84.6%`), while `MAP-Elites` reaches `95%` on Batch A with fewer experts (`542` vs. `596` static routing / `651` Greedy LOO).
   - On broad, diffuse **General Prose** (`max routing rate = 57.9%`, `r = 0.193`), **`MAP-Elites` `m*` (`91.0%`, `k* = 593`) beats static routing frequency (`88.1%`, `-2.9 pp`, `k95 = 640`) and Random (`84.1%`, `-7.0 pp`)**, tying Greedy LOO (`91.0%`, `k95 = 668`).
4. **Moderate cross-task specialization (`Jaccard = 0.363–0.394`) around a 172-expert universal core:**
   - Only **`172 / 1,024` (`16.8%`)** experts are active across all three task skeletons, while `98` (Code), `112` (Math), and `138` (Prose) are task-exclusive, and **`112 / 1,024` (`10.9%`)** are simultaneously unused across all three domains.

---

## 1. Pre-Top-K Masking Protocol & Interpretation Boundary

In `head_census/models/olmoe.py` (`OLMoEExpertMasker`), a forward hook on every layer's `OlmoeTopKRouter` (`model.model.layers[l].mlp.gate`) applies `router_logits.masked_fill(~layer_active, -inf)` **strictly before** `softmax` and `top-8` selection:
- When `k_avail >= 8` experts remain active in layer `l`, masked experts receive exact probability `0.0`, are **never** selected in `router_indices`, and tokens that would have routed to a masked expert cleanly reroute to the highest-logit remaining active expert (verified by `tests/test_olmoe_masking.py`, which also asserts that pre-top-k `-inf` rerouting produces strictly different MLP outputs from post-top-k zeroing).
- When `0 < k_avail < 8`, only active experts are selected and remaining slots use `OlmoeExperts`'s built-in sentinel index (`64`) with weight `0.0`.
- When `k_avail == 0` (`all_off_mask()` floor calibration), all slots use sentinel `64` and weight `0.0` (exact residual-plus-attention floor with zero NaNs).

> **Honest interpretation — forced-reroute backup capacity:** Unlike zero/mean head ablation in dense Transformers (where removed heads leave a fixed void), pre-top-k `-inf` masking forces the router to send displaced tokens to runner-up experts trained under a slightly different token distribution. Finding `0` essential single experts and `0` small backup groups (`k <= 6`) therefore measures **high forced-reroute backup capacity** at the expert level — it does **not** mean experts are identical, nor does it guarantee zero distribution-shift degradation on long-horizon generation or exact benchmark accuracy when `~50%` of experts are removed (`top-1` agreement at `k*` drops to `49.7%–63.5%` even while normalized negative-CE retention holds at `~91%`).

---

## 2. Step 0 Noise-Floor Gate & Stage 1 Sparsity Baselines

All three tasks used strictly disjoint token-chunk splits (`seq_len = 128`, `batch_size = 16` = `2,048` tokens per batch, `micro_batch_size = 4`, verified zero sequence overlap across Batch A, Batch B, and `10` noise batches) and cleared the Step 0 `SNR >= 10` gate by `4×–7.5×`:

| Task | Dataset | Step 0 SNR | Intact CE / PPL (Batch B) | All-Off Floor CE (Batch A) | Max Routing Rate / Zero-Routed | Corr(Routing Freq, Solo LOO) |
|---|---|---:|---:|---:|---:|---:|
| **Python Code** | `python_code_instructions_18k_alpaca` | **63.1×** | `1.545` / `4.69` | `10.86` | `97.0%` / `14` | **`0.535`** |
| **Math** | `openai/gsm8k` (`main`) | **74.7×** | `2.141` / `8.51` | `10.44` | `85.3%` / `0` | `0.278` |
| **General Prose** | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | **40.5×** | `3.423` / `30.67` | `10.74` | `57.9%` / `0` | `0.193` |

![OLMoE-1B-7B Pruning Curves & Matched-k* Baselines](figures/phase3_fig1_olmoe_pruning_baselines.png)

### Matched-Sparsity Comparison on Unseen Batch B (`MAP-Elites` vs. Static Routing, Greedy LOO & Random)

| Task | Minimal Skeleton $k^*$ (out of `1,024`) | **`MAP-Elites` $m^*$ ($R_B$ / `top-1` agree)** | **Static Routing Freq at $k^*$ ($R_B$ / $k_{95}$ on A)** | **Greedy LOO at $k^*$ ($R_B$ / $k_{95}$ on A)** | **Random Best $\le k^*$ ($R_B$ / $k_{95}$ on A)** |
|---|---:|---:|---:|---:|---:|
| **Python Code** | `513` (`50.1%`) | `91.2%` (`63.5%`) | **`97.4%`** (**`417`**) | `91.8%` (`569`) | `73.3%` (`713`) |
| **Math** | `542` (`52.9%`) | `90.7%` (`59.2%`) | **`92.8%`** (`596`) | `84.6%` (`651`) | `86.5%` (`655`) |
| **General Prose** | `593` (`57.9%`) | **`91.0%`** (`49.7%`) | `88.1%` (`640`) | `91.0%` (`668`) | `84.1%` (`796`) |

**Key takeaway on search vs. routing heuristics at `N = 1,024`:**
- When a task is concentrated onto a narrow subset of experts (**Python Code**, `r = 0.535`), static routing frequency is a near-optimal zero-search pruning signal and outperforms a `1,600`-evaluation black-box `MAP-Elites` run (`1.56×` the gene count) by **`+6.2 pp`** on unseen Batch B.
- As task breadth widens (**Math** $\to$ **General Prose**, `r = 0.193`), routing frequency stops tracking functional importance reliably and falls **`-2.9 pp`** behind `MAP-Elites` on Prose, while `MAP-Elites` also beats equal-budget Random search across all three domains (`+4.2` to `+17.9 pp`).

---

## 3. Stage 2 Held-Out Batch B Verification & Expert Maps

![OLMoE-1B-7B 16x64 Verified Expert Maps](figures/phase3_fig2_olmoe_expert_maps.png)

| Task | Verified Essential (Single-Point) | Verified Backup Groups (`k <= 6`) | Supporting Experts | Verified Simultaneously Unused ($R_B$ / PPL / KLD) |
|---|---:|---:|---:|---:|
| **Python Code** | **0** | **0** (`0` members) | `513` | **`511`** (`91.2%` / `10.37` / `1.13`) |
| **Math** | **0** | **0** (`0` members) | `542` | **`482`** (`90.7%` / `18.06` / `1.29`) |
| **General Prose** | **0** | **0** (`0` members) | `593` | **`431`** (`91.0%` / `60.31` / `1.37`) |

Why did **zero** single-point essential experts and **zero** small (`k <= 6`) backup groups appear in OLMoE, in sharp contrast to our dense attention-head censuses (`GPT-2 small` and `45M TinyGPT`)?
- In dense multi-head attention (`8–12` heads/layer), every head writes an independent low-rank subspace into the residual stream; ablating a single key head or a 2–7 head backup group leaves an uncompensated hole.
- In fine-grained MoE (`64` experts/layer, `top-8`), the router dynamically redistributes load across up to `63` remaining experts in the same layer. No single expert (nor any compact `2–6` expert subset) creates a `>= 8–15 pp` drop on its own — redundancy is spread smoothly across **large** diffuse pools (`~25–40` active experts per layer), which only break once roughly half of all experts are removed simultaneously.

---

## 4. Cross-Task Overlap & Layer-Wise Profile

![OLMoE-1B-7B Layer Profile & Cross-Task Overlap](figures/phase3_fig3_olmoe_cross_task_and_layers.png)

- **Pairwise active overlap (out of `1,024` experts):**
  - `Python Code` $\cap$ `Math`: **`281`** shared active (`Jaccard = 0.363`)
  - `Python Code` $\cap$ `Prose`: **`306`** shared active (`Jaccard = 0.383`)
  - `Math` $\cap$ `Prose`: **`321`** shared active (`Jaccard = 0.394`)
- **3-way partition:** **`172`** universal active core experts (`16.8%`), **`98`** Code-only, **`112`** Math-only, **`138`** Prose-only, and **`112`** simultaneously unused across all three tasks (`10.9%`).
- **Layer profile:** Minimal active expert counts stay surprisingly balanced across all 16 layers (`26–38` per layer in Code; `26–40` in Math; `30–44` in Prose), with slightly higher density in upper layers (`L10–L15`) on Math and Prose — every layer stays well above the `top-8` floor (`3.2×–5.5×` `top_k`).

---

## 5. Caveats & Scope Boundaries

1. **Search budget vs. gene dimensionality (`1,600` evals over `2^{1024}`):** At `N = 1,024`, a `1,600`-evaluation `MAP-Elites` budget is much tighter relative to dimension than Phase 1 (`144` heads) or Phase 2 (`64` heads); hybrid initialization (seeding `MAP-Elites` with the static routing-frequency frontier) would likely yield even sparser skeletons on Python Code and Math.
2. **Small-group bound (`max_group_size = 6`):** `"0 verified backup groups"` applies specifically to compact groups of `k <= 6` experts under our `>= 15 pp` joint-drop threshold; larger layer-scale coalitions (`k = 16–32` experts) clearly exist because removing `~50%` of experts together does reduce Batch B retention to `~91%`.
3. **Metric scope:** Next-token cross-entropy retention (`R_B`) captures distributional fidelity cleanly with high SNR (`40–75×`), but downstream multi-step code execution (`HumanEval`) or exact-match `GSM8K` accuracy can degrade faster than negative-CE (`top-1` token agreement at `k*` was `49.7%–63.5%`).
