"""Generate Phase 2 (45M AdamW vs. Muon) publication-grade PNG figures from census JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from head_census.analytics.figures import (  # noqa: E402
    DPI,
    GUILD_PALETTE,
    KEYSTONE_COLOR,
    SUPPORTING_COLOR,
    UNUSED_COLOR,
    _luminance,
)
from head_census.core.archive import MAPElitesArchive  # noqa: E402
from head_census.core.interfaces import CalibrationStats, MaskScore, UnitTopology  # noqa: E402

OPT_COLORS = {
    "adamw": "#0072B2",  # Okabe-Ito Blue
    "muon": "#D55E00",  # Okabe-Ito Vermilion
}
OPT_LABELS = {
    "adamw": "AdamW (lr=1e-3, wd=0.1)",
    "muon": "Muon (lr=2e-2, wd=0.01)",
}
OPT_MARKERS = {
    "adamw": "o",
    "muon": "s",
}
TASK_LABELS = {
    "induction": "Induction ([BOS + A + A])",
    "prose": "General Prose (WikiText-2)",
}


def _extract_series(
    recs: list[dict[str, Any]], task_name: str, x_key: str
) -> dict[str, list[float]]:
    xs: list[float] = []
    ks: list[float] = []
    g_cnt: list[float] = []
    g_mem: list[float] = []
    k_star: list[float] = []
    unused: list[float] = []
    snr: list[float] = []

    for r in recs:
        t = r["tasks"][task_name]
        if not t["passed_snr_gate"]:
            continue
        x_val = r["tokens_seen"] / 1e6 if x_key == "tokens_m" else float(r["val_loss"])
        s2 = t["stage2_batch_b"]
        s1 = t["stage1"]
        xs.append(x_val)
        ks.append(float(s2["verified_keystone_count"]))
        g_cnt.append(float(s2["verified_guild_count"]))
        g_mem.append(float(s2["verified_guild_member_count"]))
        k_star.append(float(s1["minimal_skeleton_k"]))
        unused.append(float(s2["unused_count"] if s2["unused_verified"] else 0))
        snr.append(float(t["step0_gate"]["snr"]))

    return {
        "x": xs,
        "keystones": ks,
        "guild_count": g_cnt,
        "guild_members": g_mem,
        "k_star": k_star,
        "unused": unused,
        "snr": snr,
    }


def plot_redundancy_trajectories(
    census: dict[str, Any],
    out_path: Path,
    *,
    x_mode: str = "tokens_m",
) -> Path:
    """Plot 2x4 grid of ecological redundancy metrics vs tokens (M) or validation loss."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("keystones", "Verified Keystones (Batch B)"),
        ("guild_count", "Verified Backup Guilds (Batch B)"),
        ("guild_members", "Backup Guild Member Heads"),
        ("k_star", "Minimal Skeleton Size |m*| (of 64)"),
    ]
    tasks = ("induction", "prose")
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 6.4), layout="constrained")

    for row_i, task_name in enumerate(tasks):
        for col_i, (m_key, m_title) in enumerate(metrics):
            ax = axes[row_i, col_i]
            for opt_name in ("adamw", "muon"):
                if opt_name not in census["optimizers"]:
                    continue
                recs = census["optimizers"][opt_name]
                series = _extract_series(recs, task_name, x_mode)
                if not series["x"]:
                    continue
                ax.plot(
                    series["x"],
                    series[m_key],
                    color=OPT_COLORS[opt_name],
                    marker=OPT_MARKERS[opt_name],
                    linewidth=2.0,
                    markersize=5.5,
                    label=OPT_LABELS[opt_name],
                )
                # Mark first checkpoint clearing SNR >= 10 when plotting vs tokens
                if x_mode == "tokens_m" and col_i == 0:
                    ax.axvline(
                        series["x"][0],
                        color=OPT_COLORS[opt_name],
                        linestyle=":",
                        alpha=0.55,
                        linewidth=1.1,
                    )

            if row_i == 0:
                ax.set_title(m_title, fontsize=9.5, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(f"{TASK_LABELS[task_name]}\nCount", fontsize=8.8, fontweight="bold")
            if row_i == 1:
                ax.set_xlabel(
                    "Training Tokens (Millions)"
                    if x_mode == "tokens_m"
                    else "FineWeb Val Loss (nats, lower = better ->)"
                )
            if x_mode == "val_loss":
                ax.invert_xaxis()
            if m_key == "k_star":
                ax.set_ylim(0, 66)
            else:
                ymax = max(ax.get_ylim()[1], 3.0)
                ax.set_ylim(-0.2, ymax + 0.5)
            ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if row_i == 0 and col_i == 3:
                ax.legend(loc="best", frameon=False, fontsize=7.8)

    x_desc = "Training Tokens" if x_mode == "tokens_m" else "Matched Validation Loss"
    fig.suptitle(
        f"Phase 2 (46.7M GPT, 8L×8H): Head Ecology Crystallization Over {x_desc} — AdamW vs. Muon",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return out_path


def _draw_8x8_ecology_from_dict(
    ax,
    topo: UnitTopology,
    s2_raw: dict[str, Any],
    title: str,
) -> list[mpatches.Patch]:
    n_layers = topo.num_layers
    n_heads = topo.units_per_layer[0]
    img = np.ones((n_layers, n_heads, 3), dtype=np.float64)

    role_by_u = {int(u): r for u, r in s2_raw["role_by_unit"].items()}
    gid_by_u: dict[int, int] = {}
    v_cnt = 0
    for g in s2_raw["guilds"]:
        if g["verified"]:
            v_cnt += 1
            for u in g["units"]:
                gid_by_u[int(u)] = v_cnt

    for u in range(topo.num_units):
        layer, head = topo.to_layer_unit(u)
        role = role_by_u[u]
        if role == "keystone":
            col, txt = KEYSTONE_COLOR, "K"
        elif role == "backup_guild":
            gid = gid_by_u[u]
            col, txt = GUILD_PALETTE[(gid - 1) % len(GUILD_PALETTE)], f"G{gid}"
        elif role == "supporting":
            col, txt = SUPPORTING_COLOR, "S"
        else:
            col, txt = UNUSED_COLOR, "·"

        img[layer, head] = to_rgb(col)
        text_col = "#FFFFFF" if _luminance(col) < 0.53 else "#1F2937"
        weight = "bold" if role in ("keystone", "backup_guild") else "normal"
        ax.text(
            head,
            layer,
            txt,
            ha="center",
            va="center",
            fontsize=8.0,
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
    ax.set_ylabel("Layer Index (0 = input, 7 = output)")
    ax.set_title(title, fontsize=9.5, fontweight="bold")

    n_k = sum(1 for r in role_by_u.values() if r == "keystone")
    n_g = sum(1 for r in role_by_u.values() if r == "backup_guild")
    n_s = sum(1 for r in role_by_u.values() if r == "supporting")
    n_u = sum(1 for r in role_by_u.values() if r == "unused")

    handles = [
        mpatches.Patch(facecolor=KEYSTONE_COLOR, edgecolor="#374151", label=f"Keystone ({n_k})"),
    ]
    for gid in range(1, v_cnt + 1):
        g_col = GUILD_PALETTE[(gid - 1) % len(GUILD_PALETTE)]
        g_sz = sum(1 for ug in gid_by_u.values() if ug == gid)
        handles.append(
            mpatches.Patch(facecolor=g_col, edgecolor="#374151", label=f"Guild G{gid} (k={g_sz})")
        )
    if v_cnt == 0:
        handles.append(
            mpatches.Patch(
                facecolor=GUILD_PALETTE[0], edgecolor="#374151", label=f"Backup Guild ({n_g})"
            )
        )
    handles.append(
        mpatches.Patch(facecolor=SUPPORTING_COLOR, edgecolor="#374151", label=f"Supporting ({n_s})")
    )
    handles.append(
        mpatches.Patch(facecolor=UNUSED_COLOR, edgecolor="#9CA3AF", label=f"Unused ({n_u})")
    )
    return handles


def plot_final_ecology_maps_side_by_side(
    census: dict[str, Any],
    topo: UnitTopology,
    out_path: Path,
) -> Path:
    """2x2 final-checkpoint 8x8 Head Ecology Maps (Induction & Prose; AdamW vs Muon)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 11.2), layout="constrained")

    for row_i, task_name in enumerate(("induction", "prose")):
        for col_i, opt_name in enumerate(("adamw", "muon")):
            ax = axes[row_i, col_i]
            final_rec = census["optimizers"][opt_name][-1]
            t_rec = final_rec["tasks"][task_name]
            if not t_rec["passed_snr_gate"]:
                ax.text(0.5, 0.5, "Did not pass SNR >= 10 gate", ha="center", va="center")
                ax.set_title(f"{opt_name.upper()} — {TASK_LABELS[task_name]}")
                continue
            s2 = t_rec["stage2_batch_b"]
            k_star = t_rec["stage1"]["minimal_skeleton_k"]
            u_ret = 100.0 * s2["unused_retention_b"]
            title = (
                f"{opt_name.upper()} — {TASK_LABELS[task_name]}\n"
                f"({final_rec['tokens_seen'] / 1e6:.1f}M tok, val={final_rec['val_loss']:.3f}, "
                f"|m*|={k_star}, Unused R_B={u_ret:.1f}%)"
            )
            handles = _draw_8x8_ecology_from_dict(ax, topo, s2, title)
            ax.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.14),
                ncol=2,
                frameon=False,
                fontsize=7.6,
            )

    fig.suptitle(
        "Final-Checkpoint Head Ecology Maps (46.7M GPT, 8L×8H): AdamW vs. Muon (Verified Batch B)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return out_path


def _load_archive(topo: UnitTopology, path: Path) -> MAPElitesArchive:
    arc = MAPElitesArchive(topo, num_depth_bins=6)
    records = json.loads(path.read_text(encoding="utf-8"))
    for rec in records:
        m = np.zeros(topo.num_units, dtype=np.int8)
        m[rec["active_indices"]] = 1
        arc.offer(
            m,
            MaskScore(score=float(rec["score"]), metrics=dict(rec["metrics"])),
            eval_step=int(rec["eval_step"]),
        )
    return arc


def plot_final_sparsity_comparison(
    census: dict[str, Any],
    topo: UnitTopology,
    archives_dir: Path,
    out_path: Path,
) -> Path:
    """2x2 sparsity frontier comparison (MAP-Elites vs Greedy LOO vs Random) at final checkpoint."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), layout="constrained")

    for row_i, task_name in enumerate(("induction", "prose")):
        for col_i, opt_name in enumerate(("adamw", "muon")):
            ax = axes[row_i, col_i]
            final_rec = census["optimizers"][opt_name][-1]
            step = int(final_rec["step"])
            t_rec = final_rec["tasks"][task_name]
            if not t_rec["passed_snr_gate"]:
                ax.text(0.5, 0.5, "Did not pass SNR >= 10 gate", ha="center", va="center")
                continue

            g0 = t_rec["step0_gate"]
            cal_a = CalibrationStats(
                intact_score=float(g0["batch_a_intact"]["score"]),
                floor_score=float(g0["batch_a_floor_mean_ablation"]["score"]),
                noise_sd=float(g0["noise_intact_sd"]),
            )
            me_arc = _load_archive(
                topo, archives_dir / f"{opt_name}_step{step:06d}_{task_name}_me.json"
            )
            rnd_arc = _load_archive(
                topo, archives_dir / f"{opt_name}_step{step:06d}_{task_name}_rnd.json"
            )
            me_front = me_arc.sparsity_frontier()
            rnd_front = rnd_arc.sparsity_frontier()

            me_x = [e.active_units for e in me_front]
            me_y = [cal_a.normalize(e.score) for e in me_front]
            rnd_x = [e.active_units for e in rnd_front]
            rnd_y = [cal_a.normalize(e.score) for e in rnd_front]
            me_env = np.maximum.accumulate(me_y) if me_y else []
            rnd_env = np.maximum.accumulate(rnd_y) if rnd_y else []

            s1 = t_rec["stage1"]
            g_curve = s1["greedy_loo_curve_a"]
            gx = [int(p["k"]) for p in g_curve]
            gy = [float(p["retention_a"]) for p in g_curve]

            ax.scatter(rnd_x, rnd_y, s=11, alpha=0.30, color="#9CA3AF")
            ax.plot(
                rnd_x,
                rnd_env,
                color="#4B5563",
                linestyle="--",
                linewidth=1.6,
                label="Random envelope",
            )
            ax.plot(
                gx,
                gy,
                color="#009E73",
                linestyle="-.",
                linewidth=1.8,
                label="Greedy single-head LOO",
            )
            ax.scatter(me_x, me_y, s=13, alpha=0.45, color="#56B4E9")
            ax.plot(me_x, me_env, color="#0072B2", linewidth=2.1, label="MAP-Elites envelope")

            k_star = int(s1["minimal_skeleton_k"])
            ax.scatter(
                [k_star],
                [float(s1["minimal_skeleton_ret_a"])],
                s=75,
                color=KEYSTONE_COLOR,
                marker="*",
                zorder=6,
                label=f"Minimal m* (k={k_star})",
            )
            ax.axhline(0.95, color="#D55E00", linestyle=":", linewidth=1.1, label="95% threshold")

            # Batch B callout box at matched k* (placed cleanly in open right-middle space)
            me_rb = 100.0 * float(s1["minimal_skeleton_ret_b"])
            gr_rb = 100.0 * float(s1["greedy_loo_at_k_star"]["retention_b"])
            rn_rb = 100.0 * float(s1["random_best_at_k_star"]["retention_b"] or 0.0)
            ax.text(
                0.97,
                0.47,
                f"Held-Out Batch B @ k*={k_star}:\n"
                f"  MAP-Elites m*: {me_rb:5.1f}%\n"
                f"  Greedy LOO:    {gr_rb:5.1f}%\n"
                f"  Random best:   {rn_rb:5.1f}%",
                transform=ax.transAxes,
                va="center",
                ha="right",
                fontsize=7.6,
                family="monospace",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "#D1D5DB",
                    "alpha": 0.94,
                },
            )

            ax.set_xlim(-1, topo.num_units + 1)
            bot_y = min([-0.05, *gy]) - 0.03
            top_y = max([1.10, *me_y, *rnd_y, *gy]) + 0.06
            ax.set_ylim(max(-0.25, bot_y), min(1.35, top_y))
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_xlabel(f"Active Heads (out of {topo.num_units})")
            ax.set_ylabel("Normalized Capability R(m)")
            ax.set_title(
                f"{opt_name.upper()} — {TASK_LABELS[task_name]} ({final_rec['tokens_seen'] / 1e6:.1f}M tok)",
                fontsize=9.5,
                fontweight="bold",
            )
            ax.legend(loc="lower right", frameon=False, fontsize=7.4)

    fig.suptitle(
        "Phase 2 Sparsity Comparison (Final Checkpoint): MAP-Elites vs. Greedy LOO vs. Random",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return out_path


def main() -> None:
    run_dir = Path("/mnt/backup/models/census-runs/phase2-45m")
    fig_dir = Path("reports/figures")
    census = json.loads((run_dir / "phase2_census_summary.json").read_text(encoding="utf-8"))

    cfg = census["training_meta"]["config"]
    topo = UnitTopology.uniform(int(cfg["n_layer"]), int(cfg["n_head"]), unit_prefix="H")

    p1 = plot_redundancy_trajectories(
        census, fig_dir / "phase2_fig1_redundancy_vs_tokens.png", x_mode="tokens_m"
    )
    p1b = plot_redundancy_trajectories(
        census, fig_dir / "phase2_fig1b_redundancy_vs_valloss.png", x_mode="val_loss"
    )
    p2 = plot_final_ecology_maps_side_by_side(
        census, topo, fig_dir / "phase2_fig2_final_ecology_maps.png"
    )
    p3 = plot_final_sparsity_comparison(
        census, topo, run_dir / "final_archives", fig_dir / "phase2_fig3_sparsity_comparison.png"
    )
    print(f"[Done] Saved Phase 2 figures:\n  - {p1}\n  - {p1b}\n  - {p2}\n  - {p3}")


if __name__ == "__main__":
    main()
