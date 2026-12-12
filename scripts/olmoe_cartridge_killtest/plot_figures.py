"""Generate 3 publication-grade summary figures for the OLMoE Cartridge vs. LoRA Kill Test."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(".")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.olmoe_cartridge_killtest.common import FIGURES_DIR, RUN_DIR

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def plot_fig1_pareto_single_and_composed(eval_dir: Path, out_path: Path) -> None:
    base = _load(eval_dir / "pt_base_64e.json")["eval"]
    cart_a = _load(eval_dir / "pt_cart_a_sql.json")["eval"]
    cart_b = _load(eval_dir / "pt_cart_b_es.json")["eval"]
    lora_a = _load(eval_dir / "pt_lora_a_r16.json")["eval"]
    lora_b = _load(eval_dir / "pt_lora_b_r16.json")["eval"]
    lora_a64 = _load(eval_dir / "pt_lora_a_r64_gate.json")["eval"]

    c_zs = _load(eval_dir / "pt_cart_ab_zeroshot.json")["eval"]
    c_cal0 = _load(eval_dir / "pt_cart_ab_cal_0en.json")["eval"]
    c_cal10 = _load(eval_dir / "pt_cart_ab_cal_10en.json")["eval"]
    c_q4 = _load(eval_dir / "pt_cart_ab_cal_10en_quiet.json")["eval"]
    c_q12 = _load(eval_dir / "pt_cart_ab_cal_10en_q12.json")["eval"]
    l_ab1 = _load(eval_dir / "pt_lora_ab_merged_1.0.json")["eval"]
    l_ab05 = _load(eval_dir / "pt_lora_ab_merged_0.5.json")["eval"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left Panel: Single-Skill SQL & Spanish Comparison (Grouped bars + Wiki KLD overlay)
    labels = [
        "Base\n(64E)",
        "Cart-A SQL\n(+2E, 66E)",
        "LoRA-A\n(r=16)",
        "LoRA-A\n(r=64+gate)",
        "Cart-B ES\n(+2E, 66E)",
        "LoRA-B\n(r=16)",
    ]
    arms = [base, cart_a, lora_a, lora_a64, cart_b, lora_b]
    sql_em = [a["sql_test_gen_200"]["norm_exact_pct"] for a in arms]
    es_chrf = [a["es_test_gen_200"]["chrf"] for a in arms]
    wk_kld = [a["wiki_probe"]["mean_kld"] for a in arms]
    gsm = [a["gsm8k_100"]["acc_pct"] for a in arms]

    x = np.arange(len(labels))
    w = 0.28
    b1 = ax1.bar(x - w, sql_em, width=w, color="#1f77b4", label="SQL NormEM (%)")
    b2 = ax1.bar(x, es_chrf, width=w, color="#2ca02c", label="Spanish EN→ES chrF")
    b3 = ax1.bar(x + w, gsm, width=w, color="#7f7f7f", alpha=0.85, label="English GSM8K (%)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Downstream Score (% / chrF)")
    ax1.set_ylim(0, 96)
    ax1.set_title("A. Single-Skill Quality & English Preservation (BF16, 983K tok)")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Secondary axis for English WikiText-2 KLD
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, wk_kld, color="#d62728", marker="D", linewidth=2.0, markersize=6.5, label="WikiText-2 KLD (↓ better)")
    ax1_r.axhline(0.05, color="#d62728", linestyle=":", linewidth=1.1, alpha=0.65)
    ax1_r.set_ylabel("English WikiText-2 Mean KLD (nats)", color="#d62728")
    ax1_r.tick_params(axis="y", labelcolor="#d62728")
    ax1_r.set_ylim(0, 0.22)
    for xi, k in zip(x, wk_kld):
        if k > 0.001:
            ax1_r.annotate(f"{k:.3f}", (xi, k), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color="#b2182b", fontweight="bold")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 10:
                ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7.0)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    # Right Panel: 2-Skill Composition Pareto (Wiki KLD vs SQL NormEM, annotated cleanly with zero overlap)
    comp_points = [
        ("Cart-AB Zero-Shot (68E, 0s)", c_zs, "#ff7f0e", "o", (0.148, 82.2)),
        ("Cart-AB Cal 10%En (59s)", c_cal10, "#9467bd", "^", (0.132, 79.8)),
        ("Cart-AB Cal 0%En (56s)", c_cal0, "#e377c2", "s", (0.128, 70.6)),
        ("Cart-AB Cal 10%En q=4 (56s)", c_q4, "#17becf", "P", (0.042, 81.3)),
        ("Cart-AB Cal 10%En q=12\n(58s, Winner)", c_q12, "#1f77b4", "*", (0.036, 71.0)),
        ("LoRA-AB Merged (1.0)\n(W+ΔA+ΔB)", l_ab1, "#d62728", "X", (0.163, 66.2)),
        ("LoRA-AB Merged (0.5)\n(0.5ΔA+0.5ΔB)", l_ab05, "#8c564b", "v", (0.088, 62.6)),
    ]
    for label, ev, col, mk, text_xy in comp_points:
        xk = ev["wiki_probe"]["mean_kld"]
        ys = ev["sql_test_gen_200"]["norm_exact_pct"]
        es_c = ev["es_test_gen_200"]["chrf"]
        g_acc = ev["gsm8k_100"]["acc_pct"]
        ms = 175 if mk == "*" else 95
        ax2.scatter([xk], [ys], color=col, marker=mk, s=ms, edgecolors="black", linewidths=0.8, zorder=5)
        ax2.annotate(
            f"{label}\nES={es_c:.1f} | GSM={g_acc:.0f}%",
            xy=(xk, ys),
            xytext=text_xy,
            textcoords="data",
            fontsize=7.5,
            fontweight="bold" if mk == "*" else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.8, shrinkA=2, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92, lw=0.9),
            zorder=6,
        )

    ax2.axvline(0.05, color="#888888", linestyle=":", linewidth=1.0, alpha=0.7)
    ax2.axhline(cart_a["sql_test_gen_200"]["norm_exact_pct"], color="#1f77b4", linestyle="--", linewidth=1.0, alpha=0.45, label="Single-skill Cart-A SQL (75.0%)")
    ax2.set_xlabel("English WikiText-2 Mean KLD vs. BF16 Base (↓ better preservation)")
    ax2.set_ylabel("Held-Out SQL Normalized Exact Match (%) (↑ better)")
    ax2.set_xlim(0.03, 0.228)
    ax2.set_ylim(59.5, 85.2)
    ax2.set_title("B. 2-Skill Composition Pareto: SQL + Spanish + English Retention")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_routing_and_iq3s_downstream(eval_dir: Path, out_path: Path) -> None:
    c_zs = _load(eval_dir / "pt_cart_ab_zeroshot.json")["eval"]["routing_matrix"]
    c_q12 = _load(eval_dir / "pt_cart_ab_cal_10en_q12.json")["eval"]["routing_matrix"]
    ds_summary = _load(eval_dir / "step5_llamacpp_downstream_summary.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.7), gridspec_kw={"width_ratios": [1.0, 1.0, 1.85]})

    doms = ["on_sql", "on_es", "on_wiki_en"]
    dom_labels = ["SQL Test", "Spanish EN→ES", "WikiText-2 En"]
    cols = ["base_64", "cart_a_sql", "cart_b_es"]
    col_labels = ["Base Core\n(64E)", "Cart-A SQL\n(+2E)", "Cart-B ES\n(+2E)"]

    for ax, rm, title in [
        (ax1, c_zs, "A. Zero-Shot 68E Routing\n(% of Active Top-8 Slots)"),
        (ax2, c_q12, "B. 58s Calibrated 68E (q=12)\n(% of Active Top-8 Slots)"),
    ]:
        mat = np.array([[rm[d][c]["slot_frac"] * 100.0 for c in cols] for d in doms])
        # Use log-like visual contrast on cartridge columns while showing exact % text
        disp = np.copy(mat)
        disp[:, 0] = disp[:, 0] / 10.0  # put 90-99% and 0-9% on readable color scale
        im = ax.imshow(disp, cmap="YlGnBu", vmin=0.0, vmax=11.0, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels(col_labels, fontsize=8.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels(dom_labels if ax is ax1 else ["", "", ""], fontsize=8.8)
        ax.set_title(title, fontsize=10.5)
        for i in range(3):
            for j in range(3):
                val = mat[i, j]
                txt_col = "white" if disp[i, j] > 6.5 else "black"
                ax.text(j, i, f"{val:.2f}%", ha="center", va="center", color=txt_col, fontsize=9.2, fontweight="bold")

    # Panel C: Live Unmodified llama.cpp IQ3_S Downstream Accuracy
    order = [
        ("base_64e_iq3s", "Base\nIQ3_S"),
        ("cart_a_66e_iq3s", "Cart-A\n66E IQ3_S"),
        ("lora_a_r16_iq3s", "1× --lora\nA (r=16)"),
        ("cart_b_66e_iq3s", "Cart-B\n66E IQ3_S"),
        ("lora_b_r16_iq3s", "1× --lora\nB (r=16)"),
        ("cart_ab_cal10q12_68e_iq3s", "Cart-AB\n68E q=12"),
        ("lora_ab_2x_iq3s", "2× --lora\nA+B"),
        ("merged_lora_ab_iq3s", "Merged\nLoRA-AB"),
    ]
    present = [(k, lbl) for k, lbl in order if k in ds_summary]
    x = np.arange(len(present))
    w = 0.27
    sql_v = [ds_summary[k]["sql_200"]["norm_exact_pct"] for k, _ in present]
    es_v = [ds_summary[k]["es_200"]["chrf"] for k, _ in present]
    gsm_v = [ds_summary[k]["gsm8k_100"]["acc_pct"] for k, _ in present]

    b1 = ax3.bar(x - w, sql_v, width=w, color="#1f77b4", label="SQL NormEM (%)")
    b2 = ax3.bar(x, es_v, width=w, color="#2ca02c", label="Spanish chrF")
    b3 = ax3.bar(x + w, gsm_v, width=w, color="#7f7f7f", alpha=0.85, label="English GSM8K (%)")

    ax3.set_xticks(x)
    ax3.set_xticklabels([lbl for _, lbl in present], fontsize=8.0)
    ax3.set_ylabel("Live llama.cpp IQ3_S Score (% / chrF)")
    ax3.set_ylim(0, 95)
    ax3.set_title("C. Live Unmodified llama.cpp IQ3_S Downstream Accuracy (RTX 4090)")
    ax3.grid(axis="y", alpha=0.25, linestyle="--")
    ax3.legend(loc="upper right", frameon=True, fontsize=8.0)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax3.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6.8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_llamacpp_speed_and_kld(eval_dir: Path, out_path: Path) -> None:
    s5 = _load(eval_dir / "step5_llamacpp_summary.json")
    comp_b = s5["completion_bench"]
    l_bench = s5["llama_bench"]
    l_eval = s5["llama_eval"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Left Panel: llama-completion --perf + llama-bench native tg128 (5 reps) on RTX 4090
    b_order = [
        ("base_64e_iq3s", "Base IQ3_S\n(64E)"),
        ("cart_a_66e_iq3s", "Cartridge-A\n(66E, +87MB)"),
        ("cart_ab_68e_iq3s", "Composed\n(68E, +174MB)"),
        ("merged_lora_ab_iq3s", "Merged LoRA\n(64E, re-quant)"),
        ("base_iq3s_1lora_r16", "Base IQ3_S\n+ 1× --lora"),
        ("base_iq3s_2lora_r16", "Base IQ3_S\n+ 2× --lora"),
    ]
    b_present = [(k, lbl) for k, lbl in b_order if k in comp_b]
    x = np.arange(len(b_present))
    tg_m = [comp_b[k]["tg128"]["avg_ts"] for k, _ in b_present]
    tg_s = [comp_b[k]["tg128"]["stddev_ts"] for k, _ in b_present]
    base_tg = comp_b["base_64e_iq3s"]["tg128"]["avg_ts"]

    colors = ["#4d4d4d", "#1f77b4", "#17becf", "#8c564b", "#ff7f0e", "#d62728"]
    bars = ax1.bar(x, tg_m, yerr=tg_s, capsize=4, color=colors[: len(b_present)], alpha=0.90, width=0.56, label="llama-completion --perf (512p+128g)")
    ax1.axhline(base_tg, color="#333333", linestyle="--", linewidth=1.0, alpha=0.55)

    # Overlay native llama-bench tg128 where supported (non-LoRA GGUFs)
    lb_x, lb_y = [], []
    lb_base = l_bench["base_64e_iq3s"]["tg128"]["avg_ts"]
    for idx, (k, _) in enumerate(b_present):
        if k in l_bench:
            lb_x.append(idx)
            lb_y.append(l_bench[k]["tg128"]["avg_ts"])
    ax1.scatter(lb_x, lb_y, color="black", marker="D", s=45, zorder=6, label="llama-bench native tg128 (-r 5)")
    for xi, yi in zip(lb_x, lb_y):
        dp = 100.0 * (yi - lb_base) / lb_base
        ax1.annotate(f"lb: {yi:.0f} ({dp:+.1f}%)", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.2, color="#111111")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in b_present], fontsize=8.2)
    ax1.set_ylabel("Decode Throughput tg128 (tok/s, ↑ faster)")
    ax1.set_ylim(0, max(max(tg_m), max(lb_y)) * 1.24)
    ax1.set_title("A. Unmodified llama.cpp RTX 4090 Decode Speed (tg128, 5 reps)")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    for bar, val in zip(bars, tg_m):
        delta_pct = 100.0 * (val - base_tg) / base_tg
        sign = "+" if delta_pct >= 0 else ""
        ax1.annotate(
            f"{val:.1f}\n({sign}{delta_pct:.1f}%)",
            (bar.get_x() + bar.get_width() / 2, val * 0.52),
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="white",
        )

    # Right Panel: Unmodified llama-perplexity WikiText-2 English KLD (16,320 tokens, IQ3_S)
    k_order = [
        ("base_64e_iq3s", "Base IQ3_S\n(64E, quant floor)", "#4d4d4d"),
        ("cart_a_66e_iq3s", "Cart-A SQL\n(66E IQ3_S)", "#1f77b4"),
        ("lora_a_r16_iq3s", "1× --lora A\n(r=16)", "#ff7f0e"),
        ("merged_lora_a_r64_iq3s", "Merged LoRA-A\n(r=64+gate)", "#bcbd22"),
        ("cart_ab_cal10q12_68e_iq3s", "Cart-AB 68E\nCal 10%En q=12", "#17becf"),
        ("cart_ab_zs_68e_iq3s", "Cart-AB 68E\nZero-Shot", "#9467bd"),
        ("lora_ab_2x_iq3s", "2× --lora A+B\n(runtime)", "#d62728"),
        ("merged_lora_ab_iq3s", "Merged LoRA-AB\n(W+ΔA+ΔB)", "#8c564b"),
    ]
    k_present = [(k, lbl, col) for k, lbl, col in k_order if k in l_eval]
    y = np.arange(len(k_present))
    klds = [l_eval[k]["wiki"]["mean_kld"] for k, _, _ in k_present]
    top1s = [l_eval[k]["wiki"]["same_top1_pct"] for k, _, _ in k_present]
    base_kld = l_eval["base_64e_iq3s"]["wiki"]["mean_kld"]

    hbars = ax2.barh(y, klds, color=[c for _, _, c in k_present], alpha=0.90, height=0.62)
    ax2.axvline(base_kld, color="#333333", linestyle="--", linewidth=1.1, alpha=0.7, label=f"Base IQ3_S quant floor ({base_kld:.4f})")
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl, _ in k_present], fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel("WikiText-2 Mean KLD vs. BF16 Base (16,320 scored tokens, ↓ better)")
    ax2.set_xlim(0, max(klds) * 1.48)
    ax2.set_title("B. llama.cpp IQ3_S English Preservation (16,320-tok WikiText-2 KLD)")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    for bar, kv, t1 in zip(hbars, klds, top1s):
        dk = kv - base_kld
        ax2.annotate(
            f"{kv:.4f} (Δ+{dk:.4f}, Top1 {t1:.1f}%)",
            (kv, bar.get_y() + bar.get_height() / 2),
            textcoords="offset points",
            xytext=(5, 0),
            va="center",
            fontsize=7.6,
            fontweight="bold" if kv <= 0.19 else "normal",
        )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    eval_dir = RUN_DIR / "eval"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p1 = FIGURES_DIR / "olmoe_killtest_pareto_and_single_skill.png"
    p2 = FIGURES_DIR / "olmoe_killtest_routing_and_iq3s_downstream.png"
    p3 = FIGURES_DIR / "olmoe_killtest_llamacpp_speed_and_kld.png"

    plot_fig1_pareto_single_and_composed(eval_dir, p1)
    plot_fig2_routing_and_iq3s_downstream(eval_dir, p2)
    plot_fig3_llamacpp_speed_and_kld(eval_dir, p3)
    print(f"Generated 3 figures:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
