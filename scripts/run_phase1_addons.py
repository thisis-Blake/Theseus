"""Part A Add-Ons on GPT-2 small:
1. 144-head solo mean-ablation retention histograms on Batch B (Induction, IOI, Prose)
   -> saves JSON + publication-grade PNG ``fig5_solo_ablation_histograms.png``.
2. Cross-seed reproducibility comparison between Phase 1 primary run (seed=20261209)
   and independent 2nd-seed replicate (seed=101) -> saves ``phase1_seed_reproducibility.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from head_census.analytics.figures import (  # noqa: E402
    DPI,
    GUILD_PALETTE,
    KEYSTONE_COLOR,
    SUPPORTING_COLOR,
    TASK_TITLES,
)
from head_census.core.interfaces import CalibrationStats  # noqa: E402
from head_census.hygiene import enforce_hf_home, resolve_4090_device  # noqa: E402
from head_census.models.gpt2 import GPT2HeadMasker, load_gpt2_small  # noqa: E402
from head_census.tasks.induction import (  # noqa: E402
    GPT2InductionEvaluator,
    build_induction_splits,
)
from head_census.tasks.ioi import GPT2IOIEvaluator, build_ioi_splits  # noqa: E402
from head_census.tasks.prose import GPT2ProseEvaluator, build_wikitext2_splits  # noqa: E402


def compute_144_head_batch_b_solo_histograms(
    run_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Compute all 144 single-head mean-ablation retentions on Batch B and plot histograms."""
    t0 = time.perf_counter()
    summary = json.loads((run_dir / "phase1_summary.json").read_text(encoding="utf-8"))
    seed = int(summary["seed"])

    enforce_hf_home()
    device = resolve_4090_device(allow_cpu=False)
    model, tokenizer = load_gpt2_small(device=device, dtype=torch.float32)
    masker = GPT2HeadMasker(model, ablation_mode="zero")
    topo = masker.topology

    master_rng = np.random.default_rng(seed)
    split_rng, _, _ = master_rng.spawn(3)
    pr_rng, ind_rng, ioi_rng = split_rng.spawn(3)

    prose_corpus = build_wikitext2_splits(
        tokenizer, pr_rng, seq_len=128, batch_size=32, calibration_chunks=128, num_noise_batches=10
    )
    cal_ids = prose_corpus.calibration_batch.input_ids
    masker.calibrate_means([cal_ids[i : i + 32] for i in range(0, cal_ids.shape[0], 32)])
    masker.set_ablation_mode("mean")

    induction_splits = build_induction_splits(
        vocab_size=int(model.config.vocab_size),
        bos_token_id=int(tokenizer.eos_token_id),
        rng=ind_rng,
        batch_size=64,
        half_len=25,
        num_noise_batches=10,
    )
    ioi_splits = build_ioi_splits(tokenizer, ioi_rng, batch_size=160, num_noise_batches=10)

    task_specs = [
        (
            "induction",
            induction_splits,
            lambda b: GPT2InductionEvaluator(masker, b, mask_chunk_size=8),
        ),
        ("ioi", ioi_splits, lambda b: GPT2IOIEvaluator(masker, b, mask_chunk_size=16)),
        (
            "prose",
            prose_corpus.eval_splits,
            lambda b: GPT2ProseEvaluator(masker, b, mask_chunk_size=8),
        ),
    ]

    solo_data: dict[str, Any] = {}
    for task_name, splits, ev_factory in task_specs:
        ev_b = ev_factory(splits.batch_b)
        intact_b = ev_b.evaluate(ev_b.all_on_mask())
        floor_b = ev_b.evaluate(ev_b.all_off_mask())
        cal_b = CalibrationStats(
            intact_score=intact_b.score,
            floor_score=floor_b.score,
            noise_sd=float(summary["step0_gate"][task_name]["noise_intact_sd"]),
        )

        solo_masks = []
        for u in range(topo.num_units):
            m = ev_b.all_on_mask()
            m[u] = 0
            solo_masks.append(m)
        solo_scores = ev_b.evaluate_batch(np.stack(solo_masks, axis=0))
        rets = np.asarray([cal_b.normalize(ms.score) for ms in solo_scores], dtype=np.float64)
        roles = {
            int(u): r
            for u, r in summary["stage2_batch_b_verification"][task_name]["role_by_unit"].items()
        }

        per_head = [
            {
                "unit": u,
                "label": topo.label(u),
                "role": roles[u],
                "retention_b": float(rets[u]),
                "drop_b": float(1.0 - rets[u]),
            }
            for u in range(topo.num_units)
        ]
        # Summary by role
        by_role: dict[str, list[float]] = {}
        for row in per_head:
            by_role.setdefault(row["role"], []).append(row["retention_b"])
        role_summary = {
            r: {
                "count": len(vals),
                "min_ret": float(np.min(vals)),
                "median_ret": float(np.median(vals)),
                "max_ret": float(np.max(vals)),
                "mean_drop": float(1.0 - np.mean(vals)),
            }
            for r, vals in by_role.items()
        }
        solo_data[task_name] = {
            "intact_b": intact_b.score,
            "floor_b": floor_b.score,
            "min_ret_b": float(np.min(rets)),
            "p05_ret_b": float(np.percentile(rets, 5)),
            "median_ret_b": float(np.median(rets)),
            "p95_ret_b": float(np.percentile(rets, 95)),
            "max_ret_b": float(np.max(rets)),
            "count_below_092": int(np.sum(rets < 0.92)),
            "count_above_105": int(np.sum(rets > 1.05)),
            "role_summary": role_summary,
            "per_head": per_head,
        }
        print(
            f"[Solo Hist | {task_name:9s}] min={100 * np.min(rets):.2f}% | "
            f"p05={100 * np.percentile(rets, 5):.2f}% | med={100 * np.median(rets):.2f}% | "
            f"max={100 * np.max(rets):.2f}% | <92%: {int(np.sum(rets < 0.92))} | >105%: {int(np.sum(rets > 1.05))}"
        )
        del ev_b
        torch.cuda.empty_cache()

    masker.remove_hooks()
    del masker, model
    torch.cuda.empty_cache()

    out_json = run_dir / "phase1_solo_histograms_b.json"
    out_json.write_text(
        json.dumps(
            {"seed": seed, "elapsed_seconds": time.perf_counter() - t0, "tasks": solo_data},
            indent=2,
        ),
        encoding="utf-8",
    )

    # Plot 3-panel stacked histogram color-coded by verified ecological role
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), layout="constrained")
    role_order = ("keystone", "backup_guild", "supporting", "unused")
    role_colors = {
        "keystone": KEYSTONE_COLOR,
        "backup_guild": GUILD_PALETTE[0],
        "supporting": SUPPORTING_COLOR,
        "unused": "#D1D5DB",
    }
    role_labels = {
        "keystone": "Verified Keystone",
        "backup_guild": "Verified Backup Guild",
        "supporting": "Supporting",
        "unused": "Verified Unused",
    }

    for ax, task_name in zip(axes, ("induction", "ioi", "prose"), strict=True):
        rows = solo_data[task_name]["per_head"]
        all_rets = [100.0 * r["retention_b"] for r in rows]
        lo = min(all_rets) - 1.5
        hi = max(all_rets) + 1.5
        bins = np.linspace(lo, hi, 32)

        series = []
        colors = []
        labels = []
        for role in role_order:
            vals = [100.0 * r["retention_b"] for r in rows if r["role"] == role]
            if vals:
                series.append(vals)
                colors.append(role_colors[role])
                labels.append(f"{role_labels[role]} ({len(vals)})")

        ax.hist(
            series,
            bins=bins,
            stacked=True,
            color=colors,
            edgecolor="#374151",
            linewidth=0.45,
            label=labels,
        )
        ax.axvline(
            100.0, color="#111827", linestyle="--", linewidth=1.0, alpha=0.75, label="Intact (100%)"
        )
        ax.axvline(
            92.0,
            color=KEYSTONE_COLOR,
            linestyle=":",
            linewidth=1.2,
            alpha=0.9,
            label="Keystone min drop (92%)",
        )

        # Annotate standout tails
        if task_name == "ioi":
            ax.annotate(
                "Negative Name Movers\n(L10H7: 132.8%, L11H10: 122.2%)",
                xy=(127.0, 2.0),
                xytext=(106.0, 18.0),
                fontsize=7.2,
                arrowprops={"arrowstyle": "->", "color": "#4B5563", "lw": 0.9},
                ha="left",
            )
            ax.annotate(
                "6 Keystones\n(70.2%–86.0%)",
                xy=(76.0, 2.0),
                xytext=(68.0, 22.0),
                fontsize=7.2,
                fontweight="bold",
                color=KEYSTONE_COLOR,
                arrowprops={"arrowstyle": "->", "color": KEYSTONE_COLOR, "lw": 0.9},
            )
        elif task_name == "prose":
            ax.annotate(
                "L0H1 (80.2%)\nbacked by L1H10, L1H11\n(99.5%–100.0%)",
                xy=(80.2, 1.5),
                xytext=(81.5, 22.0),
                fontsize=7.2,
                fontweight="bold",
                color=GUILD_PALETTE[0],
                arrowprops={"arrowstyle": "->", "color": GUILD_PALETTE[0], "lw": 0.9},
            )
        elif task_name == "induction":
            ax.annotate(
                "L5H1 (90.7%)\nin 7-head guild\n(no solo crash)",
                xy=(90.7, 1.5),
                xytext=(90.3, 28.0),
                fontsize=7.2,
                fontweight="bold",
                color=GUILD_PALETTE[0],
                arrowprops={"arrowstyle": "->", "color": GUILD_PALETTE[0], "lw": 0.9},
            )

        ax.set_xlabel("Single-Head Mean-Ablation Retention $R_B$ (%)")
        ax.set_ylabel("Number of Heads (out of 144)")
        ax.set_title(TASK_TITLES[task_name], fontsize=10.0, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper left" if task_name != "prose" else "upper left", frameon=False, fontsize=7.0
        )

    fig.suptitle(
        "GPT-2 small (144 Heads): Held-Out Batch B Single-Head Ablation Distributions by Verified Role",
        fontsize=11.0,
        fontweight="bold",
    )
    fig_path = figures_dir / "fig5_solo_ablation_histograms.png"
    fig.savefig(fig_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"[Done] Saved 144-head Batch B solo histogram -> {fig_path}")
    return solo_data


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return 1.0 if not union else float(len(a & b) / len(union))


def compare_seed_replicates(primary_dir: Path, replicate_dir: Path) -> dict[str, Any]:
    """Compare verified Keystones, Backup Guilds, and Active/Unused sets across two independent seeds."""
    p_sum = json.loads((primary_dir / "phase1_summary.json").read_text(encoding="utf-8"))
    r_sum = json.loads((replicate_dir / "phase1_summary.json").read_text(encoding="utf-8"))

    topo_labels = {int(row["unit"]): row["label"] for row in p_sum["cross_task_head_table"]}
    out: dict[str, Any] = {
        "primary_seed": int(p_sum["seed"]),
        "replicate_seed": int(r_sum["seed"]),
        "tasks": {},
    }

    print(
        f"\n=== Cross-Seed Reproducibility Comparison (seed {p_sum['seed']} vs seed {r_sum['seed']}) ==="
    )
    for task_name in ("induction", "ioi", "prose"):
        p_s2 = p_sum["stage2_batch_b_verification"][task_name]
        r_s2 = r_sum["stage2_batch_b_verification"][task_name]

        p_ks = {k["label"] for k in p_s2["keystones"] if k["verified"]}
        r_ks = {k["label"] for k in r_s2["keystones"] if k["verified"]}

        p_guilds = [sorted(g["labels"]) for g in p_s2["guilds"] if g["verified"]]
        r_guilds = [sorted(g["labels"]) for g in r_s2["guilds"] if g["verified"]]
        p_g_members = {lbl for g in p_guilds for lbl in g}
        r_g_members = {lbl for g in r_guilds for lbl in g}

        p_active = {
            topo_labels[int(u)] for u, role in p_s2["role_by_unit"].items() if role != "unused"
        }
        r_active = {
            topo_labels[int(u)] for u, role in r_s2["role_by_unit"].items() if role != "unused"
        }
        p_unused = {
            topo_labels[int(u)] for u, role in p_s2["role_by_unit"].items() if role == "unused"
        }
        r_unused = {
            topo_labels[int(u)] for u, role in r_s2["role_by_unit"].items() if role == "unused"
        }

        p_kstar = int(
            p_sum["stage1_search_summary"][task_name]["candidates"]["minimal_working_units"]
        )
        r_kstar = int(
            r_sum["stage1_search_summary"][task_name]["candidates"]["minimal_working_units"]
        )

        rec = {
            "minimal_skeleton_k": {"primary": p_kstar, "replicate": r_kstar},
            "keystones": {
                "primary": sorted(p_ks),
                "replicate": sorted(r_ks),
                "shared": sorted(p_ks & r_ks),
                "jaccard": round(_jaccard(p_ks, r_ks), 4),
            },
            "backup_guilds": {
                "primary_guilds": p_guilds,
                "replicate_guilds": r_guilds,
                "primary_members": sorted(p_g_members),
                "replicate_members": sorted(r_g_members),
                "shared_members": sorted(p_g_members & r_g_members),
                "member_jaccard": round(_jaccard(p_g_members, r_g_members), 4),
            },
            "active_circuit": {
                "primary_count": len(p_active),
                "replicate_count": len(r_active),
                "shared_count": len(p_active & r_active),
                "jaccard": round(_jaccard(p_active, r_active), 4),
            },
            "unused_set": {
                "primary_count": len(p_unused),
                "replicate_count": len(r_unused),
                "shared_count": len(p_unused & r_unused),
                "jaccard": round(_jaccard(p_unused, r_unused), 4),
                "primary_retention_b": float(p_s2["unused_retention_b"]),
                "replicate_retention_b": float(r_s2["unused_retention_b"]),
            },
        }
        out["tasks"][task_name] = rec
        print(
            f"  [{task_name:9s}] |m*|={p_kstar} vs {r_kstar} | "
            f"Keystones: {len(p_ks)} vs {len(r_ks)} (shared={len(p_ks & r_ks)}, J={rec['keystones']['jaccard']:.3f}) | "
            f"Guild members: {len(p_g_members)} vs {len(r_g_members)} "
            f"(shared={len(p_g_members & r_g_members)}, J={rec['backup_guilds']['member_jaccard']:.3f}) | "
            f"Active J={rec['active_circuit']['jaccard']:.3f} | Unused J={rec['unused_set']['jaccard']:.3f}"
        )

    out_path = primary_dir / "phase1_seed_reproducibility.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Done] Saved cross-seed reproducibility summary -> {out_path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Part A add-ons: Batch B histograms & seed comparison."
    )
    parser.add_argument("--histograms", action="store_true")
    parser.add_argument("--compare-seeds", action="store_true")
    parser.add_argument(
        "--primary-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase1-gpt2-small"),
    )
    parser.add_argument(
        "--replicate-dir",
        type=Path,
        default=Path("/mnt/backup/models/census-runs/phase1-gpt2-small-seed101"),
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
    )
    args = parser.parse_args()

    if args.histograms:
        compute_144_head_batch_b_solo_histograms(args.primary_dir, args.figures_dir)
    if args.compare_seeds:
        compare_seed_replicates(args.primary_dir, args.replicate_dir)


if __name__ == "__main__":
    main()
