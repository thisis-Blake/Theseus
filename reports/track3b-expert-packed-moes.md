# Expert Packed MoEs (`Track 3B`) — OLMoE-1B-7B Specialization Kill Test

*Date: 2026-12-10*
*Model:* `allenai/OLMoE-1B-7B-0924-Instruct` (`16` layers × `64` experts, `top-8`, `norm_topk_prob = False`)
*Code:* [run_track3b_packed_moe.py](../scripts/run_track3b_packed_moe.py) (`9/9` unit tests passing in [test_track3b_packed_moe.py](../tests/test_track3b_packed_moe.py))
*Artifacts:* `/mnt/backup/models/census-runs/track3b-packed-moe/` (`track3b_summary.json`, `code/`, `math/`)

---

## Executive Verdict: **Negative vs. Standard LoRA & Zero-Training Muting (Clean Falsification)**

Evicting the `16` coldest off-domain experts/layer (`25%`), cloning hot experts into those empty slots at full `1.0×` strength with smooth zero-dead-slot router calibration, and full-training those `16` packed experts + router (`packed16_sft`, `48` core experts bit-for-bit frozen) **did not beat standard LoRA (`lora_matched`) or zero-training cold-expert muting (`muted16_zero_train`)**:

- **Code (`421` items: `164` HumanEval + `257` MBPP-sanitized):** `packed16_sft` reached **`37.77%`** (`HE 31.71%`, `MBPP 41.63%`) — beating `intact_bf16` (`35.39%`, `+2.38 pp`, `p = 0.295`), `muted16_zero_train` (`37.05%`), and `inplace_hot16_sft` (`34.44%`, `+3.33 pp`, `p = 0.076`), while **statistically tying / slightly trailing `lora_matched` (`38.48%`, `-0.71 pp`, `p = 0.784`)** and doubling Prose perplexity (`30.61 → 54.36`, `1.78×`) because the `16` Prose-heavy slots were repurposed.
- **Math (`300` GSM8K test items, zero-shot):** `packed16_sft` scored **`34.00%`** — trailing `muted16_zero_train` (**`40.67%`**), `intact_bf16` (`38.33%`, `p = 0.177`), `lora_matched` (`37.67%`, `p = 0.169`), and `inplace_hot16_sft` (`36.33%`).
- **Pre-registered stop rule triggered:** Because `packed16_sft` failed to beat `lora_matched` on Code and `muted16_zero_train` on Math under a verified clean recipe, `packed32`, `SQL`, and `best_packed_int4` were skipped to save ~2.5 GPU-hours.

---

## Clean Head-to-Head Scoreboard (`lr_experts = 1.5e-5`, `lr_router = 3.0e-5`, `160` steps)

### Code (`RTX 4090`, `421` items: HumanEval + MBPP-sanitized, leak-filtered Alpaca Python SFT)

| Arm | Combined | HumanEval | MBPP | Code / Math / Prose PPL | Footprint | Exact McNemar vs. `lora_matched` |
|---|---:|---:|---:|---|---:|---:|
| `intact_bf16` | `35.39%` | `31.10%` | `38.13%` | `4.69 / 8.50 / 30.61` | `13.84 GB` | `p = 0.148` |
| `intact_int4_g64` | `35.63%` | `29.27%` | `39.69%` | `4.90 / 8.81 / 31.62` | `4.19 GB` | `p = 0.224` |
| `muted16_zero_train` *(0 train)* | `37.05%` | **`36.59%`** | `37.35%` | `4.70 / 9.78 / 59.40` | `10.62 GB` | `p = 0.581` |
| **`lora_matched`** *(attn `r=32` + 64E `r=4`)* | **`38.48%`** | `32.32%` | **`42.41%`** | **`4.34 / 7.41 / 26.37`** | `13.84 GB` | — |
| `inplace_hot16_sft` *(full SFT hot 16)* | `34.44%` | `25.61%` | `40.08%` | `4.35 / 7.67 / 28.84` | `13.84 GB` | `p = 0.0115` |
| **`packed16_sft`** *(freeze 48, pack 16)* | **`37.77%`** | `31.71%` | `41.63%` | `4.89 / 10.24 / 54.36` | `13.84 GB` | `p = 0.784` |

### Math (`3090_A`, `300` GSM8K test items, leak-filtered GSM8K train SFT)

| Arm | GSM8K Exact Match | Code / Math / Prose PPL | Footprint | Exact McNemar vs. `intact_bf16` |
|---|---:|---|---:|---:|
| `intact_bf16` *(4-shot guard: `33.00%`)* | `38.33%` | `4.69 / 8.51 / 30.58` | `13.84 GB` | — |
| `intact_int4_g64` | `36.33%` | `4.90 / 8.81 / 31.65` | `4.19 GB` | `p = 0.586` |
| **`muted16_zero_train`** *(0 train)* | **`40.67%`** | `5.70 / 8.93 / 68.53` | `10.62 GB` | `p = 0.489` *(vs 4-shot `p = 0.013`)* |
| `lora_matched` | `37.67%` | `4.45 / 6.60 / 28.08` | `13.84 GB` | `p = 0.914` |
| `inplace_hot16_sft` *(full SFT hot 16)* | `36.33%` | `4.53 / 6.71 / 29.69` | `13.84 GB` | `p = 0.581` |
| **`packed16_sft`** *(freeze 48, pack 16)* | **`34.00%`** | `6.32 / 8.19 / 76.29` | `13.84 GB` | `p = 0.177` |

---

## Diagnostic Catch That Made This a Fair Test (`v1` Buggy vs. `v2` Clean)

An initial `v1` run (archived under `arms_v1_buggy_lr1e4/`) hit two severe confounders before we fixed them and re-ran cleanly:

1. **Full-SFT LR was `~7×` too hot (`lr_experts = 1e-4`, `lr_router = 2e-4`):** Even the plain `inplace_hot16_sft` control (zero cloning, zero packing) crashed to **`17.10%` on Code** and **`25.67%` on Math**. Dropping to `1.5e-5 / 3.0e-5` immediately rescued `inplace_hot16_sft` by **`+17.34 pp` on Code (`34.44%`)** and **`+10.66 pp` on Math (`36.33%`)**.
2. **OLMoE negative top-8 threshold trap in step-0 packing:** Because OLMoE's `top-8` router threshold is negative (`-0.06` to `-1.03` across layers) while cold experts sit at `-1.10` to `-3.07`, positive norm-scaling of a hot router vector (`s_c * u_c` with `down_proj_scale = 0.15`) flooded `46.2%–59.8%` of `top-8` traffic with `0.15×`-scaled clones (`dCE = +0.73` to `+2.56 nats`). Switching to **full-strength clones (`down_proj_scale = 1.0`) + per-slot affine router blending** `w_c(α) = (1-α) w_c_orig + α w_target` calibrated every layer cleanly to **`16.05%–16.20%` share**, **`0/256` dead slots**, and **`dCE = +0.189 / +0.213 nats`** (`4×` lower shock, `9×` lower step-1 `gnorm`).

---

## Two Real Mechanistic Takeaways Worth Keeping

1. **Zero-training 25% off-domain expert muting (`muted16_zero_train`) is weirdly strong for free:** Simply masking the `16` coldest off-domain experts/layer improved *both* domains with zero training (`35.39% → 37.05%` Code with HumanEval `+5.49 pp`; `38.33% → 40.67%` Math) because top-16 experts already carry `69.6%` of Code / `55.0%` of Math traffic while bottom-16 carry only `3.6%` / `6.7%`.
2. **Freezing the 75% core protects Code generation far better than in-place expert SFT:** Even at `lr = 1e-4`, `packed16_sft` beat `inplace_hot16_sft` by **`+20.0 pp`** (`37.05%` vs `17.10%`), and at the clean `1.5e-5` LR it still beat `inplace_hot16_sft` by **`+3.33 pp`** (`37.77%` vs `34.44%`, `p = 0.076`) while leaving `48/64` experts bit-for-bit untouched. However, **standard LoRA** (`38.48%` Code, `26.37` Prose PPL, `~40M` params) remains simpler, faster, preserves cross-domain Prose, and slightly outperforms `packed16_sft` at matched compute.
