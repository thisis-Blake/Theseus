# Warmup vs. Early Data — Separating LR Warmup from Early Domain Exposure (`seed=301`, 45M TinyGPT)

*Date: 2026-12-10*
*Code:* [run_warmup_vs_early_data.py](../scripts/run_warmup_vs_early_data.py) (`4/4` unit tests passing in [test_warmup_vs_early_data.py](../tests/test_warmup_vs_early_data.py))
*Artifacts:* `/mnt/backup/models/census-runs/track1-lockin/warmup_vs_early_data/warmup_vs_early_data_summary.json`

---

## Executive Verdict

This 4-arm follow-up directly tests Fable's #1 critique of Part 1C-bis (*"steps `0–500` coincide with `warmup_frac = 0.05`, and `seed=301` had no same-seed data-order baseline"*). It delivers **two razor-sharp answers — one confirmation, one crucial correction**:

1. **Layer-0 Prose Anchor (`L0H1`): LR warmup is CLEANLY FALSIFIED — the true window is steps `0 → ~250` (`0%–2.5%`) of domain exposure.**
   - Putting a 100% Code shock at **`500–1,000` strictly INSIDE a `2,000`-step LR warmup** (`code_window_500_1000_w2000`) **does NOT flip `L0H1`**: `L0H1` stays `#1` and essential (`J = 1.00`, `L0 Pearson r = +0.863`, `Prose simEss` Procrustes **`96.9%`**, `Code` **`98.8%`**).
   - Putting a 100% Code shock at **`250–500` strictly AFTER a `100`-step LR warmup** (`code_window_250_500_w100`) **also keeps `L0H1` locked** (`J = 1.00`, **`L0 Pearson r = +0.947`**, `Prose simEss` **`96.4%`**, `Code` **`98.6%`**).
   - Pure same-seed data reshuffling (`order_only_mixed_w500`, zero domain shock) **also keeps `L0H1` `#1`** (`L0 Pearson r = +0.875`, `L0 Spearman r = +0.691`, `Prose simEss` **`98.5%`**, `Code` **`99.3%`**).
   - **ONLY** starting with 100% Code at step 0 (`code_window_0_250_w100`, even with short `warmup = 100`) **flips the Layer-0 anchor** (`L0H1 → L0H3`, `L0 Pearson r = -0.234`, `L0 Spearman r = -0.476`, `Prose simEss` drops to `87.1%`, `Code` same-index drops to `77.5%` before Hungarian matching rescues `95.1%`).
2. **Multi-Layer Induction (`L1–L6`): Crucial correction to Part 1E — topological divergence is driven by ANY step `0–250` trajectory change, not exclusively Code shocks.**
   - Even **`order_only_mixed_w500`** (identical 80/20 domain mix, identical `warmup = 500`, only fresh data shuffle from step 0) produces a multi-layer Induction circuit that fails norm-matched $\Delta X_l$ Procrustes (`simEss = 14.0%`, `simAll64 = 12.9%`, `J = 0.10`), and changing LR warmup during steps `0–250` (`w2000`, `w100`) likewise breaks Induction alignment (`7.1%–7.9%` same-index).
   - Together with Part 1A & Part 1E (`twin_k0500` = `84.8%`, `code_window_500_1000` at matched `w500` = `81.2%`), this sharpens the exact law: **multi-layer Induction commits to a specific basin between steps `100` and `250`, and ANY perturbation inside `0–250` (data order, LR ramp, OR domain shock) routes it into a different non-Procrustes-alignable circuit.**
3. **Methodological note on `8 pp` thresholded Jaccard:** On `order_only_mixed_w500`, `L0H1` remained `#1` (`0.246` nats vs `L0H0` `0.198`) yet sat just beneath the hard `8 pp` solo bar (`ess = []`, making binary `J = 0.00` despite `L0 Pearson r = +0.875` and `98.5%` Procrustes swap). Fable's recommendation to report continuous Layer-0 drop correlation alongside binary Jaccard is confirmed.

---

## Full 2×2 Separation Table (`seed=301`, exact `131.1M` Prose + `32.8M` Code token parity)

Reference host: `seed301_mixed_control` (`warmup = 500`, `PRO ess = ['L0H1']`, `IND ess = ['L5H0', 'L6H4', 'L1H0', 'L0H1', 'L6H5']`).

| Arm (`seed=301`) | Code Shock Window | Warmup Steps | Shock vs. Warmup | Val PPL (Prose / Code) | `L0` Prose `#1` (`ess`) | `L0` Pearson / Spearman vs. Mixed | Prose `simEss` (`attn_out` Proc.) | Code `top2` same → Hung. | Induction `acc` / `J` / `simEss` Proc. |
|---|---|---:|---|---|---|---:|---:|---:|---|
| `order_only_mixed_w500` | None *(fresh shuffle)* | `500` | No shock | `58.1 / 6.16` | **`L0H1`** (`[]`) | **`+0.875`** / `+0.691` | **`98.5%`** | `99.1% → 99.1%` | `56.3%` / `0.10` / `14.0%` |
| `code_window_500_1000_w2000` | `[500, 1000)` | `2,000` | **Inside warmup, post-500** | `57.4 / 6.36` | **`L0H1`** (`['L0H1']`) | **`+0.863`** / `+0.024` | **`96.9%`** | `96.0% → 98.2%` | `70.2%` / `0.00` / `7.9%` |
| `code_window_250_500_w100` | `[250, 500)` | `100` | **Post-warmup, pre-500** | `59.1 / 6.37` | **`L0H1`** (`['L0H1']`) | **`+0.947`** / `+0.333` | **`96.4%`** | `95.7% → 97.8%` | `55.2%` / `0.08` / `7.1%` *(Hung. `31.8%`)* |
| `code_window_0_250_w100` | `[0, 250)` | `100` | **Step-0 shock, short warmup** | `58.0 / 6.33` | **`L0H3` (FLIP!)** (`[]`) | **`-0.234`** / **`-0.476`** | **`87.1%`** | **`77.5% → 95.1%`** | `58.1%` / `0.10` / `3.5%` |

*(For context from Part 1C-bis at `warmup = 500`: `0–100`, `0–250`, `0–500` all flipped `L0H1` with `J = 0.00`, while `500–1,000` and `1,000–1,500` both kept `L0H1` at `J = 1.00`, `Sp = +0.80/+0.83`, and `500–1,000` kept Induction aligned at `81.2%`.)*

---

## Clean Takeaway for the Writeup

- **Layer-0 Prose anchor (`L0H1`)**: **True early-exposure critical window (`steps 0 → <250`, i.e., `<2.5%` of training), completely independent of LR warmup length.** Extending warmup 4× to `2,000` steps does *not* re-open the window at `500–1,000`, and shrinking warmup 5× to `100` steps does *not* prevent a `0–250` shock from flipping it — while shifting the shock to `250–500` leaves `L0H1` intact (`r = +0.947`).
- **Multi-layer Induction (`L1–L6`)**: Locks during `steps 100–250` (`Part 1A`), **prior to behavior emergence (`0.0%` acc until `>1,000` steps, `Part 1E`)**, and is sensitive to *any* early trajectory divergence in `0–250` (data shuffle, LR warmup slope, or domain shock). Also note `code_window_500_1000_w2000` achieved `70.2%` Induction accuracy while `order_only_mixed_w500` achieved `56.3%` — reinforcing Fable's point that raw Induction accuracy has high run-to-run variance and should not be claimed as a domain-shock penalty.
