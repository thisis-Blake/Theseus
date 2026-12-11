"""Publication-grade figure generation for head-census Phase 1."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from head_census.core.interfaces import CalibrationStats, UnitTopology
from head_census.core.search import SearchRunResult, Stage1Candidates
from head_census.verifier.guild_verifier import GuildVerification, Stage2VerificationReport

# Okabe-Ito-inspired colorblind-safe palette (matching evorlab/analytics/style.py aesthetics)
KEYSTONE_COLOR = "#D55E00"  # Vermilion (high-alert single point of failure)
SUPPORTING_COLOR = "#B8C4D0"  # Cool slate (active distributed support)
UNUSED_COLOR = "#F3F4F6"  # Soft light neutral gray
GUILD_PALETTE: tuple[str, ...] = (
    "#0072B2",  # Blue
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#F0E442",  # Yellow
    "#332288",  # Indigo
    "#882255",  # Wine
    "#44AA99",  # Teal
    "#999933",  # Olive
)

DPI = 300

RC_STYLE = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
}
matplotlib.rcParams.update(RC_STYLE)

TASK_TITLES = {
    "induction": "Induction ([BOS + A + A])",
    "ioi": "IOI (Indirect Object ID)",
    "prose": "General Prose (WikiText-2)",
}


def _luminance(hex_color: str) -> float:
    r, g, b = to_rgb(hex_color)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _draw_single_12x12_map(
    ax,
    topology: UnitTopology,
    report: Stage2VerificationReport,
    title: str,
) -> list[mpatches.Patch]:
    n_layers = topology.num_layers
    n_heads = topology.units_per_layer[0]
    img = np.ones((n_layers, n_heads, 3), dtype=np.float64)

    max_gid = max(report.guild_id_by_unit.values(), default=0)
    for u in range(topology.num_units):
        layer, head = topology.to_layer_unit(u)
        role = report.role_by_unit[u]
        if role == "keystone":
            col = KEYSTONE_COLOR
            txt = "K"
        elif role == "backup_guild":
            gid = report.guild_id_by_unit[u]
            col = GUILD_PALETTE[(gid - 1) % len(GUILD_PALETTE)]
            txt = f"G{gid}"
        elif role == "supporting":
            col = SUPPORTING_COLOR
            txt = "S"
        else:
            col = UNUSED_COLOR
            txt = "·"

        img[layer, head] = to_rgb(col)
        text_col = "#FFFFFF" if _luminance(col) < 0.53 else "#1F2937"
        weight = "bold" if role in ("keystone", "backup_guild") else "normal"
        ax.text(
            head,
            layer,
            txt,
            ha="center",
            va="center",
            fontsize=7.5 if len(txt) <= 2 else 6.5,
            fontweight=weight,
            color=text_col,
        )

    ax.imshow(img, aspect="equal", interpolation="nearest")
    ax.set_xticks(np.arange(n_heads))
    ax.set_xticklabels([f"H{h}" for h in range(n_heads)])
    ax.set_yticks(np.arange(n_layers))
    ax.set_yticklabels([f"L{lyr}" for lyr in range(n_layers)])
    ax.set_xticks(np.arange(-0.5, n_heads, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_layers, 1), minor=True)
    ax.grid(which="minor", color="#D1D5DB", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Head Index")
    ax.set_ylabel("Layer Index (0 = input, 11 = output)")
    ax.set_title(title)

    n_k = sum(1 for r in report.role_by_unit.values() if r == "keystone")
    n_g_units = sum(1 for r in report.role_by_unit.values() if r == "backup_guild")
    n_s = sum(1 for r in report.role_by_unit.values() if r == "supporting")
    n_u = sum(1 for r in report.role_by_unit.values() if r == "unused")

    handles = [
        mpatches.Patch(facecolor=KEYSTONE_COLOR, edgecolor="#374151", label=f"Keystone ({n_k})"),
    ]
    for gid in range(1, max_gid + 1):
        g_col = GUILD_PALETTE[(gid - 1) % len(GUILD_PALETTE)]
        g_sz = sum(1 for u_gid in report.guild_id_by_unit.values() if u_gid == gid)
        handles.append(
            mpatches.Patch(
                facecolor=g_col,
                edgecolor="#374151",
                label=f"Backup Guild G{gid} (k={g_sz})",
            )
        )
    if max_gid == 0:
        handles.append(
            mpatches.Patch(
                facecolor=GUILD_PALETTE[0], edgecolor="#374151", label=f"Backup Guild ({n_g_units})"
            )
        )
    if n_s > 0:
        handles.append(
            mpatches.Patch(
                facecolor=SUPPORTING_COLOR, edgecolor="#374151", label=f"Supporting ({n_s})"
            )
        )
    handles.append(
        mpatches.Patch(
            facecolor=UNUSED_COLOR, edgecolor="#9CA3AF", label=f"Unused / Safe Off ({n_u})"
        )
    )
    return handles


def plot_per_task_ecology_maps(
    topology: UnitTopology,
    reports_by_task: dict[str, Stage2VerificationReport],
    out_dir: Path,
) -> dict[str, Path]:
    """Generate both a 3-panel 12x12 ecology figure and individual per-task 12x12 PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    ordered_tasks = [t for t in ("induction", "ioi", "prose") if t in reports_by_task]

    # Combined 3-panel figure
    fig, axes = plt.subplots(
        1, len(ordered_tasks), figsize=(5.2 * len(ordered_tasks), 6.5), layout="constrained"
    )
    if len(ordered_tasks) == 1:
        axes = [axes]

    for ax, task_name in zip(axes, ordered_tasks, strict=True):
        rep = reports_by_task[task_name]
        handles = _draw_single_12x12_map(ax, topology, rep, TASK_TITLES.get(task_name, task_name))
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.11),
            ncol=2,
            frameon=False,
        )

    combined_path = out_dir / "fig1_task_ecology_maps.png"
    fig.savefig(combined_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    saved["combined"] = combined_path

    # Standalone high-resolution per-task 12x12 figures
    for task_name in ordered_tasks:
        rep = reports_by_task[task_name]
        fig_s, ax_s = plt.subplots(1, 1, figsize=(5.8, 6.5), layout="constrained")
        handles = _draw_single_12x12_map(ax_s, topology, rep, TASK_TITLES.get(task_name, task_name))
        ax_s.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=2,
            frameon=False,
        )
        p = out_dir / f"map_{task_name}_12x12.png"
        fig_s.savefig(p, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig_s)
        saved[task_name] = p

    return saved


def plot_cross_task_overlap_map(
    topology: UnitTopology,
    reports_by_task: dict[str, Stage2VerificationReport],
    out_path: Path,
) -> Path:
    """Plot 12x12 Cross-Task Overlap Map showing universal vs task-specialized heads."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_layers = topology.num_layers
    n_heads = topology.units_per_layer[0]

    # Colors for all 8 subsets of {Induction, IOI, Prose}
    subset_style: dict[tuple[str, ...], tuple[str, str, str]] = {
        ("induction", "ioi", "prose"): ("#111827", "ALL", "All 3 Tasks (Universal)"),
        ("induction", "ioi"): ("#7C3AED", "I+O", "Induction + IOI"),
        ("induction", "prose"): ("#0284C7", "I+P", "Induction + Prose"),
        ("ioi", "prose"): ("#D97706", "O+P", "IOI + Prose"),
        ("induction",): ("#009E73", "IND", "Induction Only"),
        ("ioi",): ("#CC79A7", "IOI", "IOI Only"),
        ("prose",): ("#56B4E9", "PRO", "Prose Only"),
        (): ("#F3F4F6", "·", "Unused Across All 3 Tasks"),
    }

    counts: dict[tuple[str, ...], int] = {k: 0 for k in subset_style}
    fig, ax = plt.subplots(1, 1, figsize=(7.0, 6.6), layout="constrained")
    img = np.ones((n_layers, n_heads, 3), dtype=np.float64)

    for u in range(topology.num_units):
        layer, head = topology.to_layer_unit(u)
        active_tasks = tuple(
            t
            for t in ("induction", "ioi", "prose")
            if t in reports_by_task and reports_by_task[t].role_by_unit[u] != "unused"
        )
        counts[active_tasks] = counts.get(active_tasks, 0) + 1
        col, short_lbl, _ = subset_style[active_tasks]
        img[layer, head] = to_rgb(col)

        # Mark with '*' if verified Keystone or Backup Guild member on >= 1 task
        is_kg = any(
            t in reports_by_task
            and reports_by_task[t].role_by_unit[u] in ("keystone", "backup_guild")
            for t in ("induction", "ioi", "prose")
        )
        cell_txt = f"{short_lbl}*" if (is_kg and active_tasks) else short_lbl
        text_col = "#FFFFFF" if _luminance(col) < 0.53 else "#1F2937"
        ax.text(
            head,
            layer,
            cell_txt,
            ha="center",
            va="center",
            fontsize=6.5 if len(cell_txt) >= 3 else 8.0,
            fontweight="bold" if active_tasks else "normal",
            color=text_col,
        )

    ax.imshow(img, aspect="equal", interpolation="nearest")
    ax.set_xticks(np.arange(n_heads))
    ax.set_xticklabels([f"H{h}" for h in range(n_heads)])
    ax.set_yticks(np.arange(n_layers))
    ax.set_yticklabels([f"L{lyr}" for lyr in range(n_layers)])
    ax.set_xticks(np.arange(-0.5, n_heads, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_layers, 1), minor=True)
    ax.grid(which="minor", color="#D1D5DB", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Head Index  (* = verified Keystone or Backup Guild member)")
    ax.set_ylabel("Layer Index (0 = input, 11 = output)")
    ax.set_title("Cross-Task Head Ecology Overlap (GPT-2 small, Verified Batch B)")

    handles = []
    for key, (col, _short, desc) in subset_style.items():
        cnt = counts.get(key, 0)
        if cnt > 0 or key in (("induction", "ioi", "prose"), ()):
            handles.append(
                mpatches.Patch(facecolor=col, edgecolor="#374151", label=f"{desc} ({cnt})")
            )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=False,
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return out_path


def plot_sparsity_curves(
    map_elites_by_task: dict[str, SearchRunResult],
    random_by_task: dict[str, SearchRunResult],
    calibrations_a: dict[str, CalibrationStats],
    s1_by_task: dict[str, Stage1Candidates],
    out_path: Path,
    *,
    greedy_curves_by_task: dict[str, tuple[list[int], list[float]]] | None = None,
) -> Path:
    """Plot MAP-Elites sparsity frontier vs equal-budget random search and optional Greedy LOO."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_tasks = [t for t in ("induction", "ioi", "prose") if t in map_elites_by_task]
    fig, axes = plt.subplots(
        1, len(ordered_tasks), figsize=(4.5 * len(ordered_tasks), 3.8), layout="constrained"
    )
    if len(ordered_tasks) == 1:
        axes = [axes]

    for ax, task_name in zip(axes, ordered_tasks, strict=True):
        cal = calibrations_a[task_name]
        me_front = map_elites_by_task[task_name].archive.sparsity_frontier()
        rnd_front = random_by_task[task_name].archive.sparsity_frontier()
        s1 = s1_by_task[task_name]

        me_x = [e.active_units for e in me_front]
        me_y = [cal.normalize(e.score) for e in me_front]
        rnd_x = [e.active_units for e in rnd_front]
        rnd_y = [cal.normalize(e.score) for e in rnd_front]

        # Monotone upper envelope (best capability achievable with <= k heads)
        me_env = np.maximum.accumulate(me_y) if me_y else []
        rnd_env = np.maximum.accumulate(rnd_y) if rnd_y else []

        ax.scatter(rnd_x, rnd_y, s=11, alpha=0.30, color="#9CA3AF", label="Random niches")
        ax.plot(
            rnd_x, rnd_env, color="#4B5563", linestyle="--", linewidth=1.6, label="Random envelope"
        )

        if greedy_curves_by_task and task_name in greedy_curves_by_task:
            gx, gy = greedy_curves_by_task[task_name]
            ax.plot(
                gx,
                gy,
                color="#009E73",
                linestyle="-.",
                linewidth=1.8,
                label="Greedy single-head LOO",
            )

        ax.scatter(me_x, me_y, s=13, alpha=0.45, color="#56B4E9", label="MAP-Elites niches")
        ax.plot(me_x, me_env, color="#0072B2", linewidth=2.0, label="MAP-Elites envelope")

        min_k = int(np.sum(s1.minimal_working_mask))
        ax.scatter(
            [min_k],
            [s1.minimal_working_retention],
            s=65,
            color=KEYSTONE_COLOR,
            zorder=6,
            marker="*",
            label=f"Minimal m* (k={min_k})",
        )
        ax.axhline(0.95, color="#D55E00", linestyle=":", linewidth=1.1, label="95% threshold")
        extra_y = (
            list(greedy_curves_by_task[task_name][1])
            if (greedy_curves_by_task and task_name in greedy_curves_by_task)
            else []
        )
        top_y = max([1.14, *me_y, *rnd_y, *extra_y]) + 0.08
        bot_y = min([-0.06, *extra_y]) - 0.04
        num_units = len(s1.minimal_working_mask)
        ax.set_xlim(-2, num_units + 2)
        ax.set_ylim(max(-0.25, bot_y), min(1.50, top_y))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel(f"Active Heads (out of {num_units})")
        ax.set_ylabel("Normalized Capability R(m)")
        ax.set_title(TASK_TITLES.get(task_name, task_name))
        ax.legend(loc="lower right", frameon=False, fontsize=7.0)

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return out_path


def plot_batch_b_guild_verification(
    reports_by_task: dict[str, Stage2VerificationReport],
    out_path: Path,
) -> Path:
    """Bar chart comparing verified Backup Guild drops vs solo drops, keep-1, and random-k."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, int, GuildVerification]] = []
    for task_name in ("induction", "ioi", "prose"):
        if task_name not in reports_by_task:
            continue
        for v_idx, g in enumerate(reports_by_task[task_name].verified_guilds, start=1):
            items.append((task_name, v_idx, g))

    if not items:
        # Fallback if a toy run has 0 guilds: plot candidate guilds or clean placeholder
        for task_name in ("induction", "ioi", "prose"):
            if task_name in reports_by_task:
                for c_idx, g in enumerate(reports_by_task[task_name].guilds, start=1):
                    items.append((task_name, c_idx, g))

    n_bars = max(1, len(items))
    fig_w = max(7.5, 1.45 * n_bars + 2.0)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, 4.8), layout="constrained")

    if items:
        x = np.arange(len(items))
        width = 0.20

        max_solo_drops = [max(g.solo_drops_b.values()) for _, _, g in items]
        joint_drops = [g.joint_drop_b for _, _, g in items]
        keep1_rem_drops = [
            1.0 - float(np.mean(list(g.keep_one_retentions_b.values()))) for _, _, g in items
        ]
        rand_k_means = [g.random_k_mean_drop_b for _, _, g in items]
        rand_k_sds = [g.random_k_sd_drop_b for _, _, g in items]

        ax.bar(
            x - 1.5 * width,
            max_solo_drops,
            width,
            color="#56B4E9",
            edgecolor="#1F2937",
            linewidth=0.6,
            label="Worst 1-Member Drop (skill survives)",
        )
        bars_joint = ax.bar(
            x - 0.5 * width,
            joint_drops,
            width,
            color="#D55E00",
            edgecolor="#1F2937",
            linewidth=0.6,
            label="Drop Entire Guild G (skill breaks)",
        )
        ax.bar(
            x + 0.5 * width,
            keep1_rem_drops,
            width,
            color="#009E73",
            edgecolor="#1F2937",
            linewidth=0.6,
            label="Keep 1 Guild Member (drop k-1 -> recovers)",
        )
        ax.bar(
            x + 1.5 * width,
            rand_k_means,
            width,
            yerr=rand_k_sds,
            capsize=2.5,
            color="#9CA3AF",
            edgecolor="#1F2937",
            linewidth=0.6,
            label="20x Random-k Control (mean ± SD)",
        )

        for rect, (_, _, g) in zip(bars_joint, items, strict=True):
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.02,
                f"-{100.0 * g.joint_drop_b:.1f} pp\n({g.wins_vs_random_k}/20)",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color="#9A3412",
            )

        x_labels = []
        for task_name, disp_gid, g in items:
            short_task = task_name.upper()[:3]
            head_str = ",".join(g.labels[:3]) + (f"+{g.size - 3}" if g.size > 3 else "")
            x_labels.append(f"{short_task} G{disp_gid} (k={g.size})\n[{head_str}]")

        min_y = min([-0.01, *(m - s for m, s in zip(rand_k_means, rand_k_sds, strict=True))]) - 0.04
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=15, ha="right", fontsize=7.8)
        ax.set_ylim(min_y, max(1.14, max(joint_drops) + 0.18))
    else:
        ax.text(0.5, 0.5, "No candidate guilds to display", ha="center", va="center")

    ax.axhline(0.0, color="#374151", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("Batch B Normalized Capability Loss (1 - R_B)")
    ax.set_title("Held-Out Batch B Direct Backup Guild Verification vs. Matched Random-k Controls")
    ax.legend(loc="upper right", frameon=False)

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return out_path
