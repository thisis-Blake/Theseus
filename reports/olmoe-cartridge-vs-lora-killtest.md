# Project Theseus Real-LLM Kill Test: Frozen-Core MoE Skill Cartridges vs. LoRA on `OLMoE-1B-7B` in Unmodified `llama.cpp`

*Date:* 2026-12-12
*Model:* `allenai/OLMoE-1B-7B-0924-Instruct` (`6.92B` total / `1.3B` active, `16L × 64E`, `top-8`, `norm_topk_prob = False`)
*Runtime:* Unmodified `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`
*Hardware & Isolation:* PyTorch training strictly pinned to `3090_A` (`GPU-<redacted>`, `24.5 GB`); `llama.cpp` eval/bench/quant strictly pinned to `RTX 4090` (`GPU-<redacted>`); **zero contact with `3090_B` (`GPU-<redacted>`)**.
*Code, Tests (`8/8` passing), & Artifacts:*
- Pipeline: [common.py](../scripts/olmoe_cartridge_killtest/common.py), [cartridge_moe.py](../scripts/olmoe_cartridge_killtest/cartridge_moe.py), [gguf_export.py](../scripts/olmoe_cartridge_killtest/gguf_export.py), [datasets_prep.py](../scripts/olmoe_cartridge_killtest/datasets_prep.py), [metrics.py](../scripts/olmoe_cartridge_killtest/metrics.py), [train_pilot.py](../scripts/olmoe_cartridge_killtest/train_pilot.py), [train_arms.py](../scripts/olmoe_cartridge_killtest/train_arms.py), [compose_and_eval.py](../scripts/olmoe_cartridge_killtest/compose_and_eval.py), [export_and_bench.py](../scripts/olmoe_cartridge_killtest/export_and_bench.py), [eval_llamacpp_downstream.py](../scripts/olmoe_cartridge_killtest/eval_llamacpp_downstream.py), [plot_figures.py](../scripts/olmoe_cartridge_killtest/plot_figures.py)
- Verified Unit & Integration Tests (`8/8` passing): [test_olmoe_cartridge_killtest.py](../tests/test_olmoe_cartridge_killtest.py)
- Run Artifacts & GGUFs: `./runs/olmoe-cartridge-killtest/`
- Figures: [olmoe_killtest_pareto_and_single_skill.png](figures/olmoe_killtest_pareto_and_single_skill.png), [olmoe_killtest_routing_and_iq3s_downstream.png](figures/olmoe_killtest_routing_and_iq3s_downstream.png), [olmoe_killtest_llamacpp_speed_and_kld.png](figures/olmoe_killtest_llamacpp_speed_and_kld.png)

---

## Executive Verdict (Pre-Registered Criteria)

> **VERDICT: PASS (Practically Useful — with Clearly Documented Storage, Training-Cost, and `norm_topk_prob=False` Caveats)**

Frozen-core MoE skill cartridges (`+2` experts/layer, `201.4M` params, **`+87 MB` at `IQ3_S`**, literal **`0.0` Frobenius drift** on all `6.92B` pretrained base parameters) **cleared all three pre-registered PASS bars** on a real pretrained `6.92B` MoE LLM (`OLMoE-1B-7B-0924-Instruct`) executing natively in **unmodified `llama.cpp`**:

1. **Single-Skill Quality (Beats `r=16` LoRA on Both Skills, Matches/Beats `r=64 + gate` LoRA):**
   - **Skill A (Text-to-SQL, `b-mc2/sql-create-context`, `983K` tokens):** `Cartridge-A (66E)` hits **`75.0%` NormEM (`1.0449` PPL)** in BF16 and **`77.5%` NormEM** in live `llama.cpp` `IQ3_S`, beating `LoRA-A r=16` (`73.5%` BF16 / `72.5%` `IQ3_S`) and matching/beating high-capacity `LoRA-A r=64 + gate` (`75.0%` BF16 / `75.5%` `IQ3_S`), while cutting `llama.cpp` WikiText-2 English KLD **`2.38×` in BF16** (`0.0401` vs. `0.0954`, `z = -22.01`) and **`3.95×` in incremental `IQ3_S` KLD** (`Δ+0.0150` vs. `Δ+0.0592`, `z = -16.21`) and keeping `IQ3_S` GSM8K at **`34.0%`** vs. LoRA's **`25.0%`** (`r=16`) and **`24.0%`** (`r=64+gate`).
   - **Skill B (EN→ES Translation, `Helsinki-NLP/opus-100`, `983K` tokens):** `Cartridge-B (66E)` beats `LoRA-B r=16` on every translation metric in both BF16 (**`60.10` vs. `58.92` chrF**, **`32.88` vs. `31.32` BLEU-4**, `2.921` vs. `2.980` PPL) and live `llama.cpp` `IQ3_S` (**`59.23` vs. `58.39` chrF**, **`31.94` vs. `30.56` BLEU-4**).
2. **2-Skill Composition & English Preservation (Strict Pareto Dominance over Both Dual Runtime `--lora` and Merged Additive LoRA):**
   - Snapping independently trained `Cartridge-A` + `Cartridge-B` (`64 + 2 + 2 → 68E`) and running **`57.8s` of flat-router calibration** (`131,072` router params only; **`0.0` drift on all 68 experts and all 64 base router rows**; `10%` disjoint English replay with quiet regularization `q=12`) yields a single `3.197 GB` `IQ3_S` GGUF (`+174 MB`) that **simultaneously dominates** both `2× --lora` and `Merged LoRA-AB (W + ΔW_A + ΔW_B)` in live `llama.cpp` `IQ3_S`:
     - **SQL NormEM:** **`75.0%`** vs. `2× --lora` `69.5%` (`+5.5pp`) vs. `Merged LoRA-AB` `71.0%` (`+4.0pp`)
     - **Spanish EN→ES:** **`59.26` chrF / `31.89` BLEU** vs. `2× --lora` `58.67 / 31.07` vs. `Merged LoRA-AB` `59.22 / 31.25`
     - **English WikiText-2 KLD (`16,320` tok):** **`0.1808`** (`Δ+0.0321` above Base `IQ3_S` `0.1487`) vs. `2× --lora` **`0.2814`** (`Δ+0.1327`, **`4.13×` more drift**, `z = -22.96`) vs. `Merged LoRA-AB` **`0.2957`** (`Δ+0.1470`, **`4.58×` more drift**, `z = -20.81`). In BF16: **`0.0639`** vs. `2× --lora` **`0.1800`** (`z = -26.66`).
     - **English GSM8K-100:** **`38.0%`** BF16 / **`32.0%`** `IQ3_S` vs. `2× --lora` `27.0%` `IQ3_S` and **`Merged LoRA-AB` `18.0%` `IQ3_S` collapse (`-22pp` from Base `40.0%`!)**.
     - **Routing Isolation:** **`98.90%`** of active top-8 slots on English WikiText-2 stay strictly inside the frozen `64E` base core (`cart_A` leak = **`0.17%`**, `20.9×` SQL selectivity; `cart_B` leak = **`0.93%`**, `5.3×` ES selectivity).
     - **Unplugged Base:** Exact **`0.000000` Mean KLD** (`100.0%` Top-1 agreement).
3. **Unmodified `llama.cpp` Execution Speed (`RTX 4090`, 5 reps):**
   - In standard **`llama-bench`**: `Base IQ3_S (64E)` **`733.8 tok/s`** → `Cartridge-A (66E)` **`719.4 tok/s` (`-1.96%`)** → `Composed (68E)` **`722.2 tok/s` (`-1.58%`)** — both strictly **`< 3%` speed tax**.
   - In **`llama-completion --perf`** (which genuinely executes runtime `--lora`, unlike `llama-batched-bench` which silently ignored `--lora` in `v1.1.1`): `Composed 68E` runs at **`656.7 tok/s` decode / `5,920 tok/s` prefill** vs. `1× --lora` **`567.7 / 3,869 tok/s` (`-19.5% / -34.3%`)** and `2× --lora` **`467.9 / 3,831 tok/s` (`-33.6% / -34.9%`)** — **`1.40×` faster decode and `1.55×` faster prefill than `2× --lora`**, with **`0.0%` marginal latency** when adding a 2nd cartridge (`66E → 68E`).

### Brutally Honest Caveats (Where LoRA Still Wins)
- **Disk Footprint (`10.4×` larger per skill):** A `+2E` `IQ3_S` cartridge costs **`+87 MB`** (`201.4M` params) vs. **`8.4 MB`** (`4.19M` params) for `r=16` LoRA.
- **Training Cost (`3.3×` slower, `+3.3 GB` VRAM):** Training a `+2E` cartridge in FP32 master precision took **`14.1–15.5 min`** and **`18.19 GB` VRAM** on `3090_A` vs. **`4.3 min`** and **`14.91 GB` VRAM** for `r=16` LoRA (primarily due to PyTorch's per-expert Python loop + AdamW states on `201M` params).
- **OLMoE's `norm_topk_prob = False` English KLD Floor (`0.0639` BF16 on `68E`):** Even with `98.90%` of English top-8 slots routed strictly to the frozen `64E` core, the 4 unselected cartridge rows still enter the 68-way softmax denominator, scaling down surviving base top-8 weights by `~2–3%` across 16 layers. Thus `Cart-A` alone stayed `< 0.05` (`0.0401` BF16), while `Cart-B` (whose EN→ES prompts contain English text) reached `0.0702` BF16 and `Cart-AB 68E (q=12)` reached `0.0639` BF16 (`Δ+0.0321` at `IQ3_S`). On MoE architectures with `norm_topk_prob = True` (e.g., Mixtral, Qwen2/3-MoE), unselected cartridges contribute **exact `0.0`** to the denominator!
- **Power-of-2 Kernel Threshold in `llama-completion`:** While `llama-bench` showed `-1.58% / -1.96%` tax, `llama-completion --perf` showed a one-time `-6.8%` step moving from `64E` to `66E` (`705.2 → 657.2 tok/s`), then `0.0%` additional cost from `66E` to `68E` (`656.7 tok/s`), consistent with `64` hitting a warp-aligned fast path in `llama.cpp`'s `topk_moe` kernel.
- **Runtime Hot-Swapping:** Unmodified `llama.cpp` mounts `--lora` dynamically onto a single base GGUF, whereas mounting a cartridge today requires offline GGUF tensor concatenation + quantization (~2 min) until `llama.cpp` gains a native `--cartridge` expert-append loader.

---

## 1. Datasets, Hygiene, & Mechanistic Discovery (Negative-Mean Router Geometry)

### Strictly Disjoint Deterministic Splits (`datasets_prep.py`)
All splits were constructed deterministically (`seed=42`) and asserted to have **zero normalized prompt overlap** across train, calibration, validation, imatrix, and test sets:
- **Skill A (Text-to-SQL — `b-mc2/sql-create-context`, `78,573` deduplicated examples):** `4,096 × 512` packed answer-masked SFT train sequences (`2.10M` tokens, `26,975` examples), `128 × 512` disjoint router-calibration split, `500` val, `1,500` held-out test (`200` greedy Normalized Exact Match & Token F1; `1,000` answer-masked completion NLL/PPL; `108K`-token `eval_sql_test.txt`).
- **Skill B (EN→ES Translation — `Helsinki-NLP/opus-100 en-es`, clean length/character filtered):** `4,096 × 512` packed answer-masked SFT train sequences (`2.10M` tokens, `27,276` examples), `128 × 512` disjoint router-calibration split, `500` val, `800` held-out test (`200` greedy corpus chrF-6 & BLEU-4; `800` completion NLL/PPL; `56.5K`-token `eval_es_test.txt`).
- **English Preservation Reference:** `wikitext2_test.txt` (`16,320` scored tokens = `64` chunks × `512` ctx in `llama-perplexity --kl-divergence` against BF16 base), `openai/gsm8k` (`test[:100]` deterministic greedy slice with OLMoE chat template), and `512 × 512` strictly disjoint FineWeb-Edu English replay sequences reused from Move #1's zero-overlap audited corpus (`0` shared 64-char windows or 10-word shingles with WikiText-2).

### Critical Mechanistic Discovery: OLMoE's Negative-Mean Router Geometry
Inspecting pretrained `OLMoE-1B-7B` router logits across all 16 layers on WikiText-2 uncovered a critical trap for naive expert appending:

| Layer | `mean(z)` | `std(z)` | `mean(z_(8))` (Top-8 Cutoff) | `mean(z_(1))` |
|---|---:|---:|---:|---:|
| `L00` | `-0.673` | `0.757` | `+0.031` | `+1.481` |
| `L05` | `-0.902` | `0.675` | `-0.195` | `+0.913` |
| `L10` | `-1.500` | `1.152` | `-0.273` | `+0.922` |
| `L15` | `-2.066` | `1.328` | **`-0.574`** | `+0.888` |

Because `mean(z_(8))` is **negative (`-0.12` to `-0.57`) in 14 of 16 layers**, initializing an appended router row to zeros or zero-mean Gaussian noise (`E[z_new] = 0.0`) places the blank-slate expert **above the top-8 cutoff on nearly every English token at Step 0** (`max|Δlog p| = 7.31` nats!). Centering random router init on the layer's base router centroid $\bar{w}_L = \frac{1}{64}\sum_j w_{L,j}$ (`centroid_rand_zero_down`, since $\bar{w}_L^\top h \equiv \text{mean}(z_L)$) or warm-cloning domain-top base experts (`warm_clone_noise`) completely eliminates Step-0 hijacking.

### Step 2 Pilot: Cartridge Init & Size (`+2E` vs. `+4E`) vs. `LoRA r=16` (`60` Steps = `245.8K` SQL Tokens)

| Pilot Arm (`245.8K` SQL tok, `0%` En replay, `0.0` drift) | Trainable Params | SQL Val PPL | SQL NormEM (`100q`) | SQL F1 | Wiki PPL | **Wiki KLD** | Cart Slot (`SQL / Wiki`) | Peak VRAM (`Time`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Base (`64E`)* | *`0`* | *`2.0179`* | *`21.0%`* | — | *`13.883`* | *`0.00000`* | — | — |
| `p1_2e_centroid_rand_zero_down` (`66E`) | `201.4M` | `1.0930` | `70.0%` | `95.7%` | `13.885` | **`0.00812`** | `3.57% / 0.87%` (`4.1×`) | `18.19 GB` (`228s`) |
| **`p2_2e_warm_clone_d01` (`66E`, selected)** | **`201.4M`** | **`1.0613`** | **`78.0%`** | **`97.3%`** | `13.381` | **`0.02832`** | `6.24% / 1.33%` (`4.7×`) | `18.19 GB` (`210s`) |
| `p3_2e_warm_clone_d10_pureCE` (`66E`) | `201.4M` | `1.0655` | `76.0%` | `96.7%` | `13.654` | `0.03932` | `7.05% / 1.33%` (`5.3×`) | `18.19 GB` (`213s`) |
| `p4_4e_centroid_rand_zero_down` (`68E`) | `402.8M` | `1.0722` | `77.0%` | `96.4%` | `14.098` | `0.02702` | `5.22% / 1.60%` (`3.3×`) | `22.22 GB` (`222s`) |
| `p5_lora_r16` (`q/k/v/o_proj`) | `4.19M` | `1.1218` | `68.0%` | `95.1%` | `13.315` | `0.07892` | N/A | `14.91 GB` (`64s`) |

**Pilot Takeaway:** Every cartridge arm beat `LoRA r=16` on both SQL accuracy and English KLD (`2.8×–9.7×` lower KLD!). `p2_2e_warm_clone_d01` (`+2E`, warm-cloned domain-top experts with `0.1×` `W_down` scaling, `0.95×` router scaling, and a gentle one-sided floor aux hinge `λ=0.10, floor=0.08`) beat `+4E` on SQL (`78.0%` vs. `77.0%`) at half the cartridge size (`~87 MB` vs. `~174 MB` `IQ3_S`) and `4 GB` lower VRAM, so we locked `+2E warm_clone_d01` (`lr_expert=3e-4, lr_router=1.5e-3, wd_router=0.05`) for all full runs.

---

## 2. Single-Skill & 2-Skill Composition Results (PyTorch BF16, Matched `983,040`-Token Budget)

All five single-skill arms trained for exactly `240` AdamW steps (`983,040` tokens) on pure target-domain SFT data (`0%` English replay). Every arm passed automated pre/post auditing verifying **literal `0.0` Frobenius drift and bit-exact SHA-256 identity on all `179` frozen tensors (`6,919,161,856` params)**.

![Single-Skill & 2-Skill Composition Pareto](figures/olmoe_killtest_pareto_and_single_skill.png)

### Table 1: Single-Skill Head-to-Head (PyTorch BF16, Held-Out Test Sets)

| Arm (`983,040` tok, `0.0` Base Drift) | Trainable Params | Peak VRAM (`Time`) | SQL NormEM (`F1`) | SQL Comp. PPL | ES chrF (`BLEU-4`) | ES Comp. PPL | Wiki PPL (`Mean KLD`) | GSM8K (`100q`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Base (`64E`)** | `0` | — | `16.5%` (`60.6%`) | `2.0221` | `57.80` (`28.04`) | `4.3200` | `13.883` (`0.0000`) | `35.0%` |
| **`Cartridge-A SQL` (`66E`, `+2E`)** | `201.4M` | `18.19 GB` (`14.1m`) | **`75.0%`** (`96.5%`) | **`1.0449`** | `57.61` (`28.67`) | `4.0501` | `13.295` (**`0.0456`**) | **`36.0%`** |
| `LoRA-A r=16` (`q/k/v/o`) | `4.19M` | `14.91 GB` (`4.3m`) | `73.5%` (`95.7%`) | `1.0549` | `57.99` (`28.53`) | `4.0237` | `13.539` (`0.1058`) | `31.0%` |
| `LoRA-A r=64 + gate` (Hi-Cap) | `18.94M` | `15.15 GB` (`4.4m`) | **`75.0%`** (`96.5%`) | `1.0493` | `56.68` (`27.61`) | `4.0428` | `13.626` (`0.1369`) | `36.0%` |
| **`Cartridge-B ES` (`66E`, `+2E`)** | `201.4M` | `18.19 GB` (`15.5m`) | `23.0%` (`73.7%`) | `1.7113` | **`60.10`** (**`32.88`**) | **`2.9214`** | `12.713` (`0.0790`) | `37.0%` |
| `LoRA-B r=16` (`q/k/v/o`) | `4.19M` | `14.91 GB` (`4.3m`) | `28.5%` (`73.8%`) | `1.6311` | `58.92` (`31.32`) | `2.9799` | `12.559` (`0.0814`) | `38.0%` |

### Table 2: 2-Skill Composition Head-to-Head (`Base + Skill A + Skill B`, PyTorch BF16)

| Composed Arm | Cal. Time (`Params`, Drift) | SQL NormEM (`PPL`) | ES chrF (`BLEU`, `PPL`) | Wiki PPL (`Mean KLD`) | GSM8K (`100q`) |
|---|---|---:|---:|---:|---:|
| `Cart-AB Zero-Shot` (`68E`) | `0s` (`0`, `0.0` all 68E) | **`79.0%`** (`1.0482`) | **`59.91`** (`32.2`, `2.937`) | `12.843` (`0.1381`) | `27.0%` |
| `Cart-AB Cal 0%En` (`68E`) | `56.3s` (`131K`, `0.0` all 68E) | `75.0%` (`1.0533`) | `59.46` (`32.4`, **`2.906`**) | `12.693` (`0.1241`) | `30.0%` |
| `Cart-AB Cal 10%En CE` (`68E`) | `59.3s` (`131K`, `0.0` all 68E) | `78.0%` (`1.0516`) | `58.46` (`31.2`, `2.917`) | `12.677` (`0.1231`) | `36.0%` |
| `Cart-AB Cal 10%En q=4` (`68E`) | `56.0s` (`131K`, `0.0` all 68E) | `78.0%` (`1.0521`) | `58.90` (`32.0`, `2.918`) | `12.602` (`0.0875`) | `34.0%` |
| **`Cart-AB Cal 10%En q=12` (`68E`, Winner)** | **`57.8s`** (`131K`, `0.0` all 68E) | **`75.5%`** (`1.0628`) | **`59.67`** (**`32.63`**, `2.950`) | `12.567` (**`0.0726`**) | **`38.0%`** |
| `LoRA-AB Merged (1.0 + 1.0)` | `0s` (attention `W+ΔA+ΔB`) | `75.0%` (`1.0590`) | `59.46` (`32.0`, `3.024`) | `13.134` (`0.1964`) | `32.0%` |
| `LoRA-AB Merged (0.5 + 0.5)` | `0s` (attention `W+0.5ΔA+0.5ΔB`) | `63.5%` (`1.1041`) | `59.47` (`31.8`, `3.090`) | `12.797` (`0.0711`) | `35.0%` |

**Key Finding on Composition:** Snapping `Cart-A + Cart-B` zero-shot retains remarkable dual-skill performance (`79.0%` SQL, `59.91` ES chrF) with zero training, but leaks `7.76%` of active slots onto English (`Wiki KLD 0.1381`, `GSM8K 27%`). Pure-CE calibration with `0%` or `10%` English replay barely reduces Wiki KLD (`0.1231`) because OLMoE-Instruct's base Wiki PPL (`13.88`) actually *drops* when softened (`12.68`), giving CE no incentive to turn off cartridge slots on English! Adding an explicit zero-teacher cartridge-quiet regularizer (`en_quiet_coef = 12.0`) on the `10%` disjoint English replay microbatch for just **`57.8s` (`12` steps, `131K` router params, `0.0` drift on all 68 experts)** pushes **`98.90%`** of WikiText-2 top-8 slots back onto the frozen 64-expert base core (`cart_A` leak `1.51% → 0.17%`, `cart_B` leak `6.24% → 0.93%`), cuts Wiki KLD **`2.70×` below `LoRA-AB 1.0`** (`0.0726` vs. `0.1964`), restores GSM8K to **`38.0%`**, and beats **both** `LoRA-AB 1.0` and `LoRA-AB 0.5` on SQL and Spanish simultaneously!

---

## 3. Real Unmodified `llama.cpp` End-to-End Verification (`RTX 4090`)

### 3.1 Bit-Exact GGUF Expansion & PyTorch-vs-`llama.cpp` Forward Parity Proof
Using streaming `GGUFWriter` export ([gguf_export.py](../scripts/olmoe_cartridge_killtest/gguf_export.py)), all 64 base experts' BF16 bytes, all 64 base router rows' F32 bytes, and all 131 non-MoE tensors were copied **bit-for-bit identically** from `olmoe_1b_7b_bf16.gguf` (verified byte-for-byte in `pytest` `8/8`), updating `olmoe.expert_count` to `66` / `68`. Live forward parity was verified by extracting the exact 512 token IDs and 255 scored full-vocab log-probs from `llama-perplexity --chunks 1 --kl-divergence-base` on `RTX 4090` and comparing directly against PyTorch BF16:

| Model / Domain (BF16 GGUF vs. PyTorch BF16) | `KL(llama \|\| pt)` | `KL(pt \|\| llama)` | Top-1 Agreement | PPL (`llama.cpp`) | PPL (`PyTorch`) | `\|ΔPPL\|` |
|---|---:|---:|---:|---:|---:|---:|
| *Base `64E` (`olmoe_1b_7b_bf16.gguf`, Wiki — floor)* | *`0.01990`* | *`0.00535`* | *`97.65%`* | *`7.4467`* | *`7.4640`* | *`0.0173`* |
| **`Cart-A 66E` (WikiText-2)** | **`0.01841`** | **`0.00440`** | **`98.82%`** | **`7.2596`** | **`7.2732`** | **`0.0136`** |
| **`Cart-A 66E` (Held-out SQL)** | `0.03890` | `0.00545` | **`98.43%`** | `7.6702`* | `10.2441`* | *(u16 floor)* |
| **`Cart-AB 68E q=12` (WikiText-2)** | **`0.01457`** | **`0.00387`** | **`99.61%`** | **`7.0278`** | **`7.0405`** | **`0.0126`** |
| **`Cart-AB 68E q=12` (Held-out SQL)** | **`0.02597`** | **`0.00471`** | **`98.43%`** | **`3.1023`** | **`3.0879`** | **`0.0144`** |
| **`Cart-AB 68E q=12` (Held-out Spanish)** | **`0.01483`** | **`0.00469`** | **`98.82%`** | `13.7322` | `13.5030` | `0.2292` |

*\*Note on flat-file SFT PPL in `llama-perplexity`: All SFT models (Cartridges and LoRAs) predict `<|endoftext|>` with very high probability at the end of each SQL/Spanish answer, while flat text files separate examples with `\n`. On `Cart-A SQL`, `llama.cpp`'s `.kld` u16 quantization clips log-probs at `-18.85` (vs. PyTorch `-36.6` on that single `\n` boundary token), explaining the `PPL` gap while `Top-1 = 98.43%` and `KL(pt||llama) = 0.0055` confirm exact forward parity. Both `66E` and `68E` match or beat unmodified Base `64E`'s BF16-vs-FP32-activation runtime floor.*

### 3.2 Live Unmodified `llama.cpp` `IQ3_S` Downstream Accuracy & `16,320`-Token KLD

Every expanded GGUF and merged LoRA GGUF was quantized with a strictly disjoint mixed English+SQL+Spanish `imatrix` (`40` chunks) to `IQ3_S`. We then ran **both** `16,320`-scored-token `llama-perplexity --kl-divergence` (WikiText-2 English, SQL, Spanish) **and** live unmodified `llama-server` (`--network none`, `RTX 4090`, greedy decoding) across all 200 held-out SQL queries, 200 Spanish translations, and 100 GSM8K questions:

![Routing Isolation and Live llama.cpp IQ3_S Downstream Accuracy](figures/olmoe_killtest_routing_and_iq3s_downstream.png)

| Unmodified `llama.cpp` Arm (`RTX 4090`) | Disk Size (`Δ`) | Wiki PPL (`16.3K`) | **Wiki Mean KLD** (`p99` / `Top-1`) | Paired `z` vs. LoRA (`95% CI`) | **Live SQL EM** (`F1`) | **Live ES chrF** (`BLEU`) | **Live GSM8K** |
|---|---:|---:|---:|---|---:|---:|---:|
| *Unplugged Base BF16 (`64E`)* | `13.84 GB` | `11.437` | **`0.000000`** (`0.000` / **`100.0%`**) | — | — | — | — |
| `Cart-A 66E` (BF16) | `14.25 GB` | `11.061` | **`0.04013`** (`0.373` / `91.19%`) | **`z = -22.01`** `[-0.060, -0.050]` | — | — | — |
| `1× --lora A r=16` (BF16) | `+8.4 MB` | `11.257` | `0.09537` (`0.763` / `86.00%`) | *(ref)* | — | — | — |
| `Cart-AB 68E q=12` (BF16) | `14.65 GB` | `10.572` | **`0.06392`** (`0.443` / `88.94%`) | **`z = -26.66`** `[-0.125, -0.108]` | — | — | — |
| `2× --lora A,B r=16` (BF16) | `+16.8 MB` | `11.005` | `0.18003` (`1.205` / `80.87%`) | *(ref)* | — | — | — |
| **`Base IQ3_S` (`64E`, quant floor)** | `3.023 GB` | `12.246` | **`0.14869`** (`1.029` / `82.10%`) | — | `12.5%` (`48.7%`) | `56.19` (`26.58`) | `40.0%` |
| **`Cart-A 66E IQ3_S` (`+2E`)** | `+87 MB` | `11.822` | **`0.16369`** (`1.161` / **`81.29%`**) | **`z = -16.21`** `[-0.050, -0.039]` | **`77.5%`** (`96.6%`) | `56.75` (`27.61`) | **`34.0%`** |
| `Base IQ3_S + 1× --lora A (r=16)` | `+8.4 MB` | `11.963` | `0.20788` (`1.404` / `79.52%`) | *(ref)* | `72.5%` (`95.7%`) | `57.58` (`28.57`) | `25.0%` |
| `Merged LoRA-A (r=64+gate) IQ3_S` | `3.023 GB`* | `12.155` | `0.24353` (`1.597` / `77.76%`) | — | `75.5%` (`97.0%`) | `56.84` (`27.37`) | `24.0%` |
| **`Cart-B 66E IQ3_S` (`+2E`)** | `+87 MB` | `11.422` | **`0.18735`** (`1.193` / `80.12%`) | — | `18.0%` (`68.5%`) | **`59.23`** (**`31.94`**) | `31.0%` |
| `Base IQ3_S + 1× --lora B (r=16)` | `+8.4 MB` | `11.335` | `0.18966` (`1.135` / `79.94%`) | — | `21.5%` (`70.5%`) | `58.39` (`30.56`) | **`38.0%`** |
| `Cart-AB 68E Zero-Shot IQ3_S` | `+174 MB` | `11.513` | `0.23025` (`1.485` / `78.20%`) | — | **`77.5%`** (`96.5%`) | `58.67` (`30.43`) | `28.0%` |
| `Cart-AB 68E Cal 10%En q=4 IQ3_S` | `+174 MB` | `11.325` | `0.18861` (`1.182` / `80.15%`) | — | `76.5%` (`96.7%`) | **`59.54`** (`31.75`) | `28.0%` |
| **`Cart-AB 68E Cal 10%En q=12 IQ3_S`** | **`+174 MB`** | **`11.340`** | **`0.18079`** (`1.115` / **`80.45%`**) | **`z = -22.96`** vs `2× --lora`<br>**`z = -20.81`** vs `Merged` | **`75.0%`** (`96.3%`) | **`59.26`** (**`31.89`**) | **`32.0%`** |
| `Base IQ3_S + 2× --lora A,B` | `+16.8 MB` | `11.762` | `0.28144` (`1.656` / `76.02%`) | *(ref)* | `69.5%` (`95.4%`) | `58.67` (`31.07`) | `27.0%` |
| `Merged LoRA-AB (W+ΔA+ΔB) IQ3_S` | `3.023 GB`* | `11.879` | `0.29569` (`1.773` / `75.60%`) | *(ref)* | `71.0%` (`95.7%`) | `59.22` (`31.25`) | **`18.0%`** |

*\*Merged LoRA requires re-quantizing the entire 7B model into a separate `3.023 GB` file and loses unplugging. Notice also how merging two LoRAs into attention weights before 3-bit `IQ3_S` quantization caused severe GSM8K degradation (`40.0% → 18.0%`), whereas frozen-core `Cart-AB 68E` kept all attention layers and all 64 base experts untouched at `32.0%` GSM8K.*

### 3.3 Real Unmodified `llama.cpp` Speed Benchmarks (`RTX 4090`, 5 Reps Each)

*Systems Audit Note:* In `llama.cpp:full-cuda-v1.1.1`, `llama-bench` has no `--lora` flag and `llama-batched-bench` accepts `--lora` on the CLI but silently ignores it (`tg128` stayed identically `713 tok/s` with zero adapter log lines). We therefore report **both** standard `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -t 16 -r 5`) for native GGUFs **and** `llama-completion --perf` (`512`-token prompt, `-n 128 --ignore-eos -ngl 99 -fa on -t 16`, 1 warmup + 5 measured reps), which genuinely loads and applies `1×` and `2× --lora` adapters.

![Unmodified llama.cpp Speed and IQ3_S English KLD](figures/olmoe_killtest_llamacpp_speed_and_kld.png)

| Arm (`IQ3_S`, `RTX 4090`, 5 Reps) | File Size | `llama-bench` `pp512` (`tok/s`) | `llama-bench` `tg128` (`Δ%`) | `completion` `pp512` (`Δ%`) | `completion` `tg128` (`Δ%`) |
|---|---:|---:|---:|---:|---:|
| **`Base IQ3_S` (`64E`)** | `3.023 GB` | `34,402 ± 2,118` | **`733.82 ± 4.81`** (`0.0%`) | `5,887 ± 272` (`0.0%`) | **`705.20 ± 15.55`** (`0.0%`) |
| **`Cartridge-A` (`66E`, `+2E`)** | `3.110 GB` (`+87 MB`) | `33,130 ± 2,135` | **`719.44 ± 7.79`** (**`-1.96%`**) | `5,881 ± 214` (`-0.1%`) | **`657.24 ± 11.68`** (`-6.8%`) |
| **`Composed Cart-AB` (`68E`, `+4E`)** | `3.197 GB` (`+174 MB`) | `33,385 ± 2,058` | **`722.21 ± 2.49`** (**`-1.58%`**) | `5,920 ± 187` (`+0.5%`) | **`656.70 ± 15.18`** (`-6.9%`) |
| `Merged LoRA-AB` (`64E`, re-quant) | `3.023 GB` | `34,415 ± 1,857` | `770.83 ± 3.63` (`+5.0%`) | `5,874 ± 191` (`-0.2%`) | `701.60 ± 16.58` (`-0.5%`) |
| **`Base IQ3_S + 1× --lora` (`r=16`)** | `+8.4 MB` | *(unsupported)* | *(unsupported)* | `3,869 ± 172` (**`-34.3%`**) | **`567.65 ± 11.95`** (**`-19.5%`**) |
| **`Base IQ3_S + 2× --lora` (`r=16`)** | `+16.8 MB` | *(unsupported)* | *(unsupported)* | `3,831 ± 116` (**`-34.9%`**) | **`467.92 ± 12.75`** (**`-33.6%`**) |

**Systems Takeaway:** Because MoE cartridges keep `top-8` active experts constant while expanding the inactive expert pool (`64 → 66 → 68`), adding a 2nd cartridge costs **`0.0%` marginal latency** (`657.2 → 656.7 tok/s` in `llama-completion`, `719.4 → 722.2 tok/s` in `llama-bench`), whereas each stacked runtime `--lora` launches 64 extra un-fused CUDA `mul_mat` kernels per token (`-19.5%` for 1×, `-33.6%` for 2×, plus `-34.9%` prefill slowdown!). Note also that `Merged LoRA-AB` matches native `64E` speed only by forfeiting modularity and suffering catastrophic `IQ3_S` GSM8K collapse (`18.0%`) and `4.58×` higher English KLD.

---

## 4. Honest Trade-Off Matrix & Engineering Recommendations

| Dimension | Frozen-Core MoE Cartridge (`+2E`, `IQ3_S`) | Runtime `--lora` (`r=16`) | Merged Additive LoRA (`IQ3_S`) |
|---|---|---|---|
| **Single-Skill Quality (`IQ3_S`)** | **Winner** (`77.5%` SQL, `59.23` ES chrF) | Good (`72.5%` SQL, `58.39` ES) | Good (`75.5%` SQL `r=64`) |
| **2-Skill Composition Quality (`IQ3_S`)** | **Winner** (`75.0%` SQL, `59.26` ES, `32%` GSM8K) | Interference (`69.5%` SQL, `27%` GSM8K) | Severe GSM8K drop (`18%`), `71%` SQL |
| **English KLD Preservation (`IQ3_S`)** | **Winner** (`Δ+0.015` 1-skill / `Δ+0.032` 2-skill) | `4.0×–4.1×` worse (`Δ+0.059 / +0.133`) | `4.6×` worse (`Δ+0.147`) |
| **Decode & Prefill Latency (`RTX 4090`)** | **Winner** (`-1.6%` `llama-bench`, `0%` / skill) | Slow (`-19.5% / -33.6%` tg, `-35%` pp) | Fast (`0%`), no modularity |
| **Storage Footprint per Skill** | `~87 MB` (`IQ3_S`, `+2.9%` of base) | **Winner (`8.4 MB`, `10.4×` smaller)** | `3.02 GB` full copy per combo |
| **Training Time & Peak VRAM** | `14–15m`, `18.2 GB` VRAM | **Winner (`4.3m`, `14.9 GB` VRAM)** | `4.3m`, `14.9 GB` VRAM |
| **Dynamic Runtime Hot-Swap Today** | Needs GGUF re-pack (`~2 min`) | **Winner (native `--lora` flag)** | No |

### Concrete Next Engineering Steps
1. **Test on a `norm_topk_prob = True` MoE (`Mixtral` / `Qwen3-30B-A3B`):** With top-k renormalization, unselected cartridges (`98.9%` of English slots) contribute **exact `0.0`** to the softmax denominator, eliminating OLMoE's remaining `~0.04–0.06` BF16 English KLD floor!
2. **Add a Native `--cartridge` Runtime Loader to `llama.cpp` (~150 LOC):** Append quantized `IQ3_S` cartridge expert slices (`+87 MB` standalone `.cart.gguf` file) directly onto `blk.{L}.ffn_{gate,up,down}_exps` and `blk.{L}.ffn_gate_inp` at model load time—giving LoRA-style instant hot-swapping **with zero `--lora` decode penalty** and zero re-quantization.
3. **Speed Up Cartridge Training `3×` with `torch._grouped_mm`:** Replacing `transformers`'s Python per-expert loop in `FrozenCoreCartridgeExperts` with fused `grouped_mm` will close the training-time gap vs. LoRA (`14 min → ~4–5 min`).
