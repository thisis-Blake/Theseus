"""Generate Phase 3 OLMoE-1B-7B expert mapping figures using plain terminology.

Terminology strictly enforced:
  - essential (single point of failure)
  - backup group (redundant group)
  - supporting
  - unused
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_PATH = Path("/mnt/backup/models/census-runs/phase3-olmoe/phase3_olmoe_summary.json")
FIG_DIR = Path("reports/figures")

TASK_ORDER = ["python_code", "math", "prose"]
TASK_LABELS = {
    "python_code": "Python Code",
    "math": "Math (GSM8K)",
    "prose": "General Prose (WikiText-2)",
}
ROLE_TO_CODE = {
    "unused": 0,
    "supporting": 1,
    "backup_guild": 2,
    "keystone": 3,
}


def plot_fig1_pruning_baselines(data: dict) -> Path:
    """Sparsity curves on Batch A + matched-k* Batch B bars (MAP-Elites vs baselines)."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), gridspec_kw={"height_ratios": [1.25, 1.0]})
    fig.suptitle(
        "Phase 3 — OLMoE-1B-7B (1,024 Experts): MAP-Elites vs. Static Routing, Greedy LOO & Random",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    for col, task in enumerate(TASK_ORDER):
        t = data["tasks"][task]
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        if not t.get("passed_snr_gate"):
            ax_top.text(0.5, 0.5, "Skipped (SNR < 10)", ha="center", va="center")
            ax_bot.axis("off")
            continue

        s1 = t["stage1"]
        k_star = int(s1["minimal_skeleton_k"])
        ret_a_star = 100.0 * float(s1["minimal_skeleton_ret_a"])

        rt_curve = s1["static_routing_curve_a"]
        gl_curve = s1["greedy_loo_curve_a"]
        ax_top.plot(
            [p["k"] for p in rt_curve],
            [100.0 * p["retention_a"] for p in rt_curve],
            color="#d95f02",
            lw=2.0,
            label="Static routing freq",
        )
        ax_top.plot(
            [p["k"] for p in gl_curve],
            [100.0 * p["retention_a"] for p in gl_curve],
            color="#7570b3",
            lw=2.0,
            linestyle="--",
            label="Greedy single-expert LOO",
        )
        ax_top.scatter(
            [k_star],
            [ret_a_star],
            color="#1b9e77",
            s=85,
            zorder=6,
            marker="D",
            label=f"MAP-Elites m* (k*={k_star})",
        )
        ax_top.axhline(95.0, color="#555555", ls=":", lw=1.1, label="95% threshold")
        ax_top.set_title(TASK_LABELS[task], fontsize=11, fontweight="bold")
        ax_top.set_xlabel("Active Experts Kept (out of 1,024)")
        if col == 0:
            ax_top.set_ylabel("Batch A Capability Retention (%)")
        ax_top.set_xlim(-10, 1040)
        ax_top.set_ylim(-5, 110)
        ax_top.grid(alpha=0.25)
        ax_top.legend(loc="lower right", fontsize=8)

        # Bottom panel: Held-out Batch B retention at matched sparsity k*
        methods = ["MAP-Elites\nm*", "Greedy\nLOO", "Static\nRouting", "Random\n<= k*"]
        vals = [
            100.0 * float(s1["minimal_skeleton_ret_b"]),
            100.0 * float(s1["greedy_loo_at_k_star"]["retention_b"] or 0.0),
            100.0 * float(s1["static_routing_at_k_star"]["retention_b"] or 0.0),
            100.0 * float(s1["random_best_at_k_star"]["retention_b"] or 0.0),
        ]
        colors = ["#1b9e77", "#7570b3", "#d95f02", "#999999"]
        bars = ax_bot.bar(methods, vals, color=colors, edgecolor="#222222", linewidth=0.7)
        ax_bot.axhline(95.0, color="#555555", ls=":", lw=1.0)
        ax_bot.set_title(f"Held-Out Batch B at Matched k* = {k_star}", fontsize=10)
        if col == 0:
            ax_bot.set_ylabel("Held-Out Batch B Retention (%)")
        ax_bot.set_ylim(0, max(112.0, max(vals) + 10.0))
        ax_bot.grid(axis="y", alpha=0.25)
        for bar, v in zip(bars, vals, strict=True):
            ax_bot.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(v, 2.0) + 1.8,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIG_DIR / "phase3_fig1_olmoe_pruning_baselines.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig2_expert_maps(data: dict) -> Path:
    """16x64 verified expert ecology heatmaps across Python Code, Math, and Prose."""
    fig, axes = plt.subplots(3, 1, figsize=(15.5, 9.2), sharex=True)
    fig.suptitle(
        "Phase 3 — OLMoE-1B-7B Verified Expert Maps (16 Layers x 64 Experts, Held-Out Batch B)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    cmap = matplotlib.colors.ListedColormap(["#e8ecf1", "#6baed6", "#1b9e77", "#d95f02"])
    norm = matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    for row, task in enumerate(TASK_ORDER):
        ax = axes[row]
        t = data["tasks"][task]
        s2 = t["stage2_batch_b"]
        roles = s2["role_by_unit"]
        grid = np.zeros((16, 64), dtype=np.int32)
        for u_str, role in roles.items():
            u = int(u_str)
            grid[u // 64, u % 64] = ROLE_TO_CODE.get(role, 1)
        ax.imshow(grid, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        n_ess = int(s2["verified_keystone_count"])
        n_bg = int(s2["verified_guild_count"])
        n_bgm = int(s2["verified_guild_member_count"])
        n_un = int(s2["unused_count"])
        n_sup = int(s2["supporting_count"])
        ax.set_title(
            f"{TASK_LABELS[task]} — Essential: {n_ess} | Backup Groups: {n_bg} ({n_bgm} experts) "
            f"| Supporting: {n_sup} | Unused: {n_un} (R_B={100*s2['unused_retention_b']:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_ylabel("Layer")
        ax.set_yticks([0, 4, 8, 12, 15])
    axes[-1].set_xlabel("Expert Index Within Layer (0..63)")

    legend_handles = [
        matplotlib.patches.Patch(color="#e8ecf1", label="Unused (safe simultaneous removal)"),
        matplotlib.patches.Patch(color="#6baed6", label="Supporting (active in skeleton)"),
        matplotlib.patches.Patch(color="#1b9e77", label="Backup Group (verified redundant)"),
        matplotlib.patches.Patch(color="#d95f02", label="Essential (single point of failure)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.955))
    out = FIG_DIR / "phase3_fig2_olmoe_expert_maps.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig3_cross_task_and_layers(data: dict) -> Path:
    """Layer-wise active expert density and 3-way cross-task overlap summary."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.suptitle(
        "Phase 3 — OLMoE-1B-7B Layer Profile & Cross-Task Overlap (Code vs. Math vs. Prose)",
        fontsize=12.5,
        fontweight="bold",
    )

    colors = {"python_code": "#1b9e77", "math": "#7570b3", "prose": "#d95f02"}
    layers = np.arange(16)
    for task in TASK_ORDER:
        t = data["tasks"][task]
        m_act = [row["m_star_active"] for row in t["layer_summary"]]
        ax_l.plot(layers, m_act, marker="o", lw=2.0, color=colors[task], label=TASK_LABELS[task])
    ax_l.axhline(8, color="#666666", ls="--", lw=1.0, label="Router top-k = 8")
    ax_l.set_title("Minimal Skeleton Active Experts per Layer", fontsize=11, fontweight="bold")
    ax_l.set_xlabel("MoE Layer Index (0..15)")
    ax_l.set_ylabel("Active Experts in m* (out of 64)")
    ax_l.set_xticks(layers)
    ax_l.set_ylim(0, 66)
    ax_l.grid(alpha=0.25)
    ax_l.legend(fontsize=8.5)

    ov = data.get("cross_task_overlap", {})
    labels = [
        "All 3\nActive Core",
        "Code\nOnly",
        "Math\nOnly",
        "Prose\nOnly",
        "All 3\nUnused",
    ]
    ex = ov.get("exclusive_active_counts", {})
    vals = [
        ov.get("all_three_active_count", 0),
        ex.get("python_code", 0),
        ex.get("math", 0),
        ex.get("prose", 0),
        ov.get("all_three_unused_count", 0),
    ]
    bar_colors = ["#2b8cbe", "#1b9e77", "#7570b3", "#d95f02", "#bdbdbd"]
    bars = ax_r.bar(labels, vals, color=bar_colors, edgecolor="#222222", linewidth=0.7)
    ax_r.set_title("Cross-Task Expert Partition (1,024 Experts)", fontsize=11, fontweight="bold")
    ax_r.set_ylabel("Number of Experts")
    ax_r.grid(axis="y", alpha=0.25)
    for bar, v in zip(bars, vals, strict=True):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 8,
            str(v),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    pw = ov.get("pairwise", {})
    jacc_lines = [
        f"Jaccard Code–Math: {pw.get('python_code__vs__math', {}).get('jaccard', 0):.3f}",
        f"Jaccard Code–Prose: {pw.get('python_code__vs__prose', {}).get('jaccard', 0):.3f}",
        f"Jaccard Math–Prose: {pw.get('math__vs__prose', {}).get('jaccard', 0):.3f}",
    ]
    ax_r.text(
        0.97,
        0.95,
        "\n".join(jacc_lines),
        transform=ax_r.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG_DIR / "phase3_fig3_olmoe_cross_task_and_layers.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for fn in (plot_fig1_pruning_baselines, plot_fig2_expert_maps, plot_fig3_cross_task_and_layers):
        p = fn(data)
        print(f"[Saved] {p}")


if __name__ == "__main__":
    main()
