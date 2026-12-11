"""Generate Phase 2b figures (3-seed mean +/- SD AdamW vs. Muon + SGD & swappability).

Terminology strictly enforced: essential, backup group, supporting, unused.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MULTISEED_PATH = Path("/mnt/backup/models/census-runs/phase2b-45m/phase2b_multiseed_summary.json")
SWAP_PATH = Path(
    "/mnt/backup/models/census-runs/phase2b-45m/swappability/phase2b_swappability_summary.json"
)
FIG_DIR = Path("reports/figures")

OPT_STYLES = {
    "adamw": {"label": "AdamW (n=3)", "color": "#1f78b4", "marker": "o"},
    "muon": {"label": "Muon (n=3)", "color": "#e31a1c", "marker": "s"},
    "sgd": {"label": "SGD + momentum (n=1)", "color": "#33a02c", "marker": "^"},
}


def plot_fig1_multiseed_trajectories(ms: dict) -> Path:
    """Mean +/- SD over training tokens for AdamW (n=3), Muon (n=3), and SGD (n=1)."""
    mt = ms["aggregates"]["matched_tokens"]
    steps = [500, 1000, 2500, 5000, 7500, 10000]
    tokens_m = [s * 16384 / 1e6 for s in steps]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    fig.suptitle(
        "Phase 2b — 45M Multi-Seed Census (Mean ± SD): AdamW (n=3) vs. Muon (n=3) vs. SGD (n=1)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    panel_specs = [
        ("induction", "essential_count", "Induction: Verified Essential Heads"),
        ("induction", "backup_group_members", "Induction: Backup-Group Members"),
        ("induction", "k_star", "Induction: Minimal Working Heads |m*|"),
        ("prose", "essential_count", "Prose: Verified Essential Heads"),
        ("prose", "backup_group_members", "Prose: Backup-Group Members"),
        ("prose", "k_star", "Prose: Minimal Working Heads |m*|"),
    ]

    for idx, (task, metric, title) in enumerate(panel_specs):
        ax = axes[idx // 3, idx % 3]
        for opt_name in ("adamw", "muon", "sgd"):
            if opt_name not in mt:
                continue
            st = OPT_STYLES[opt_name]
            xs, ys, sds = [], [], []
            for s, tm in zip(steps, tokens_m, strict=True):
                entry = mt[opt_name][str(s)]["tasks"][task]
                m = entry["metrics"].get(metric)
                if m and m["n"] > 0 and math.isfinite(m["mean"]):
                    xs.append(tm)
                    ys.append(m["mean"])
                    sds.append(m["sd"])
            if not xs:
                continue
            xs_a = np.asarray(xs)
            ys_a = np.asarray(ys)
            sds_a = np.asarray(sds)
            ax.plot(
                xs_a,
                ys_a,
                color=st["color"],
                marker=st["marker"],
                lw=2.0,
                label=st["label"],
            )
            if opt_name != "sgd":
                ax.fill_between(
                    xs_a,
                    np.maximum(0.0, ys_a - sds_a),
                    ys_a + sds_a,
                    color=st["color"],
                    alpha=0.18,
                )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Training Tokens (Millions)")
        ax.set_ylabel("Head Count (out of 64)")
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIG_DIR / "phase2b_fig1_multiseed_trajectories.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig2_matched_loss_bars(ms: dict) -> Path:
    """Mean +/- SD comparison at matched FineWeb validation loss vs. matched tokens."""
    mv = ms["aggregates"]["matched_val_loss"]["optimizers"]
    mt = ms["aggregates"]["matched_tokens"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    fig.suptitle(
        "Phase 2b — Matched-Token (163.8M) vs. Matched-Val-Loss Regime Check (Mean ± SD)",
        fontsize=12.5,
        fontweight="bold",
    )

    metrics = [
        ("induction", "essential_count", "Ind.\nEssential"),
        ("induction", "backup_group_members", "Ind.\nBackup Mem."),
        ("prose", "essential_count", "Prose\nEssential"),
        ("prose", "backup_group_members", "Prose\nBackup Mem."),
        ("prose", "unused_count", "Prose\nUnused"),
    ]
    x = np.arange(len(metrics))
    width = 0.26

    panels = [
        ("Matched Tokens (163.84M, Step 10,000)", "tokens"),
        ("Matched Validation Loss", "valloss"),
    ]
    for panel_idx, (panel_title, source_mode) in enumerate(panels):
        ax = axes[panel_idx]
        for o_i, opt_name in enumerate(("adamw", "muon", "sgd")):
            st = OPT_STYLES[opt_name]
            means, sds = [], []
            for task, mkey, _lbl in metrics:
                if source_mode == "tokens":
                    m = mt.get(opt_name, {}).get("10000", {}).get("tasks", {}).get(task, {}).get(
                        "metrics", {}
                    ).get(mkey)
                else:
                    m = mv.get(opt_name, {}).get("tasks", {}).get(task, {}).get("metrics", {}).get(
                        mkey
                    )
                if m and m["n"] > 0 and math.isfinite(m["mean"]):
                    means.append(m["mean"])
                    sds.append(m["sd"])
                else:
                    means.append(0.0)
                    sds.append(0.0)
            ax.bar(
                x + (o_i - 1) * width,
                means,
                width=width,
                yerr=sds if opt_name != "sgd" else None,
                capsize=3.5,
                color=st["color"],
                edgecolor="#222222",
                linewidth=0.6,
                label=st["label"],
            )
        ax.set_title(panel_title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([m[2] for m in metrics], fontsize=9)
        ax.set_ylabel("Head Count (out of 64)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = FIG_DIR / "phase2b_fig2_matched_loss_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig3_swappability(sw: dict) -> Path:
    """Head-level & per-layer twin swap retention vs. fork step k (AdamW vs. Muon)."""
    fork_steps = sw["fork_steps"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.5), sharex=True)
    fig.suptitle(
        "Phase 2b — Module Swappability (Twin Branches Forked at Step k -> Step 10,000, Batch B)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    for row, opt_name in enumerate(("adamw", "muon")):
        forks = sw["optimizers"][opt_name]["forks"]
        for col, task in enumerate(("induction", "prose")):
            ax = axes[row, col]
            act_sw = [
                100 * forks[str(k)]["tasks"][task]["active_heads"]["mean_swap_ret"]
                for k in fork_steps
            ]
            act_ab = [
                100 * forks[str(k)]["tasks"][task]["active_heads"]["mean_ablate_ret"]
                for k in fork_steps
            ]
            lay_sw = [
                100 * forks[str(k)]["tasks"][task]["per_layer_mean_swap_ret"]
                for k in fork_steps
            ]
            rnd_sw = [
                100 * forks[str(k)]["tasks"][task]["random_same_layer_control"]["mean_ret"]
                for k in fork_steps
            ]

            ax.plot(
                fork_steps,
                act_sw,
                marker="o",
                lw=2.2,
                color="#1b9e77",
                label="Active heads (single-head swap)",
            )
            if task == "induction":
                ess_sw = [
                    100 * forks[str(k)]["tasks"][task]["essential_heads"]["mean_swap_ret"]
                    for k in fork_steps
                ]
                ess_ab = [
                    100 * forks[str(k)]["tasks"][task]["essential_heads"]["mean_ablate_ret"]
                    for k in fork_steps
                ]
                ax.plot(
                    fork_steps,
                    ess_sw,
                    marker="D",
                    lw=2.2,
                    color="#d95f02",
                    label="Essential heads (single-head swap)",
                )
                ax.axhline(
                    ess_ab[0],
                    color="#d95f02",
                    ls=":",
                    lw=1.2,
                    label=f"Essential mean ablation ({ess_ab[0]:.1f}%)",
                )
            else:
                bg_sw = [
                    100 * forks[str(k)]["tasks"][task]["backup_group_heads"]["mean_swap_ret"]
                    for k in fork_steps
                ]
                ax.plot(
                    fork_steps,
                    bg_sw,
                    marker="D",
                    lw=2.2,
                    color="#d95f02",
                    label="Backup-group heads (single-head swap)",
                )

            ax.plot(
                fork_steps,
                lay_sw,
                marker="s",
                lw=2.0,
                color="#7570b3",
                label="Per-layer full attn swap (8 heads)",
            )
            ax.plot(
                fork_steps,
                rnd_sw,
                marker="x",
                lw=1.6,
                ls="--",
                color="#666666",
                label="Random same-layer head swap control",
            )
            ax.axhline(act_ab[0], color="#1b9e77", ls=":", lw=1.0, alpha=0.8)
            ax.axhline(100.0, color="#333333", ls="-", lw=0.7, alpha=0.5)

            ax.set_title(
                f"{opt_name.upper()} — {task.capitalize()}", fontsize=11, fontweight="bold"
            )
            if col == 0:
                ax.set_ylabel("Batch B Retention (%)")
            if row == 1:
                ax.set_xlabel("Fork Step k (Twin Trained k -> 10,000)")
            ax.set_xticks(fork_steps)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIG_DIR / "phase2b_fig3_swappability.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if MULTISEED_PATH.exists():
        ms = json.loads(MULTISEED_PATH.read_text(encoding="utf-8"))
        print(f"[Saved] {plot_fig1_multiseed_trajectories(ms)}")
        print(f"[Saved] {plot_fig2_matched_loss_bars(ms)}")
    if SWAP_PATH.exists():
        sw = json.loads(SWAP_PATH.read_text(encoding="utf-8"))
        print(f"[Saved] {plot_fig3_swappability(sw)}")


if __name__ == "__main__":
    main()
