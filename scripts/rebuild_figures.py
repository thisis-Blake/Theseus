"""Rebuild Phase 1 PNG figures on CPU directly from saved JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from head_census.analytics.figures import (
    plot_batch_b_guild_verification,
    plot_cross_task_overlap_map,
    plot_per_task_ecology_maps,
    plot_sparsity_curves,
)
from head_census.core.archive import MAPElitesArchive
from head_census.core.interfaces import CalibrationStats, MaskScore, UnitTopology
from head_census.core.search import SearchRunResult, Stage1Candidates
from head_census.verifier.guild_verifier import (
    GuildVerification,
    KeystoneVerification,
    Stage2VerificationReport,
    UnusedVerification,
)


def _load_archive(topology: UnitTopology, path: Path) -> MAPElitesArchive:
    arc = MAPElitesArchive(topology, num_depth_bins=6)
    records = json.loads(path.read_text(encoding="utf-8"))
    for rec in records:
        m = np.zeros(topology.num_units, dtype=np.int8)
        m[rec["active_indices"]] = 1
        arc.offer(
            m,
            MaskScore(score=float(rec["score"]), metrics=dict(rec["metrics"])),
            eval_step=int(rec["eval_step"]),
        )
    return arc


def main() -> None:
    run_dir = Path("/mnt/backup/models/census-runs/phase1-gpt2-small")
    fig_dir = Path("reports/figures")
    summary = json.loads((run_dir / "phase1_summary.json").read_text(encoding="utf-8"))
    topo = UnitTopology.uniform(12, 12, unit_prefix="H")

    me_by_task: dict[str, SearchRunResult] = {}
    rnd_by_task: dict[str, SearchRunResult] = {}
    cal_a_by_task: dict[str, CalibrationStats] = {}
    s1_by_task: dict[str, Stage1Candidates] = {}
    s2_by_task: dict[str, Stage2VerificationReport] = {}

    for t in ("induction", "ioi", "prose"):
        g0 = summary["step0_gate"][t]
        cal_a = CalibrationStats(
            intact_score=float(g0["batch_a_intact"]["score"]),
            floor_score=float(g0["batch_a_floor_mean_ablation"]["score"]),
            noise_sd=float(g0["noise_intact_sd"]),
            floor_sd=float(g0["noise_floor_sd"]),
        )
        cal_a_by_task[t] = cal_a

        me_arc = _load_archive(topo, run_dir / f"archive_map_elites_{t}.json")
        rnd_arc = _load_archive(topo, run_dir / f"archive_random_{t}.json")
        me_by_task[t] = SearchRunResult(
            method="map_elites",
            budget=summary["search_budget_per_task"],
            evaluations_used=summary["search_budget_per_task"],
            archive=me_arc,
            working_score_threshold=cal_a.raw_for_retention(0.95),
        )
        rnd_by_task[t] = SearchRunResult(
            method="random_stratified",
            budget=summary["search_budget_per_task"],
            evaluations_used=summary["search_budget_per_task"],
            archive=rnd_arc,
            working_score_threshold=cal_a.raw_for_retention(0.95),
        )

        c_raw = summary["stage1_search_summary"][t]["candidates"]
        m_min = np.zeros(topo.num_units, dtype=np.int8)
        m_min[c_raw["minimal_working_indices"]] = 1
        s1_by_task[t] = Stage1Candidates(
            task_name=t,
            working_retention=float(c_raw["working_retention"]),
            minimal_working_mask=m_min,
            minimal_working_retention=float(c_raw["minimal_working_retention"]),
            solo_full_retentions=np.ones(topo.num_units),
            candidate_keystones=list(c_raw["candidate_keystones"]),
            candidate_guilds=[tuple(g) for g in c_raw["candidate_guilds"]],
            supporting_units=list(c_raw["supporting_units"]),
            candidate_unused=list(c_raw["candidate_unused"]),
            unused_simultaneous_retention_a=float(c_raw["unused_simultaneous_retention_a"]),
            backup_links=[],
            knockout_evaluations_used=int(c_raw["knockout_evaluations_used"]),
        )

        s2_raw = summary["stage2_batch_b_verification"][t]
        intact_b = MaskScore(
            score=float(s2_raw["batch_b_intact"]["score"]),
            metrics=dict(s2_raw["batch_b_intact"]["metrics"]),
        )
        floor_b = MaskScore(
            score=float(s2_raw["batch_b_floor"]["score"]),
            metrics=dict(s2_raw["batch_b_floor"]["metrics"]),
        )
        cal_b = CalibrationStats(
            intact_score=intact_b.score,
            floor_score=floor_b.score,
            noise_sd=float(s2_raw["noise_sd_from_step0"]),
        )
        ks_list = [
            KeystoneVerification(
                unit=int(k["unit"]),
                label=k["label"],
                raw_score=0.0,
                retention_b=float(k["retention_b"]),
                drop_retention_b=float(k["drop_retention_b"]),
                raw_drop_b=float(k["raw_drop_b"]),
                z_vs_noise=float(k["z_vs_noise"]),
                z_vs_random_1=float(k["z_vs_random_1"]),
                wins_vs_random_1=int(k["wins_vs_random_1"]),
                num_random_controls=20,
                verified=bool(k["verified"]),
            )
            for k in s2_raw["keystones"]
        ]
        guilds_list = [
            GuildVerification(
                guild_id=int(g["guild_id"]),
                units=tuple(int(u) for u in g["units"]),
                labels=tuple(g["labels"]),
                size=int(g["size"]),
                solo_retentions_b={int(u): float(v) for u, v in g["solo_retentions_b"].items()},
                solo_drops_b={int(u): 1.0 - float(v) for u, v in g["solo_retentions_b"].items()},
                min_solo_retention_b=float(g["min_solo_retention_b"]),
                joint_raw_score_b=0.0,
                joint_retention_b=float(g["joint_retention_b"]),
                joint_drop_b=float(g["joint_drop_b"]),
                synergy_b=float(g["synergy_b"]),
                random_k_drops_b=(),
                random_k_mean_drop_b=float(g["random_k_mean_drop_b"]),
                random_k_sd_drop_b=float(g["random_k_sd_drop_b"]),
                z_vs_random_k=float(g["z_vs_random_k"]),
                wins_vs_random_k=int(g["wins_vs_random_k"]),
                keep_one_retentions_b={
                    int(u): float(v) for u, v in g["keep_one_retentions_b"].items()
                },
                keep_one_recoveries_b={
                    int(u): float(v) for u, v in g["keep_one_recoveries_b"].items()
                },
                min_keep_one_recovery_b=float(g["min_keep_one_recovery_b"]),
                mean_keep_one_recovery_b=float(g["mean_keep_one_recovery_b"]),
                random_k_minus_1_retentions_b=(),
                random_k_minus_1_mean_retention_b=float(g["random_k_minus_1_mean_retention_b"]),
                pass_solo_survival=bool(g["pass_solo_survival"]),
                pass_joint_break_and_control=bool(g["pass_joint_break_and_control"]),
                pass_single_recovery=bool(g["pass_single_recovery"]),
                verified=bool(g["verified"]),
            )
            for g in s2_raw["guilds"]
        ]
        role_by_u = {int(u): r for u, r in s2_raw["role_by_unit"].items()}
        gid_by_u: dict[int, int] = {}
        v_cnt = 0
        for g in guilds_list:
            if g.verified:
                v_cnt += 1
                for u in g.units:
                    gid_by_u[u] = v_cnt
        unused_units = tuple(u for u, r in role_by_u.items() if r == "unused")
        supporting_u = tuple(u for u, r in role_by_u.items() if r == "supporting")
        s2_by_task[t] = Stage2VerificationReport(
            task_name=t,
            batch_b_intact=intact_b,
            batch_b_floor=floor_b,
            batch_b_calibration=cal_b,
            keystones=ks_list,
            guilds=guilds_list,
            unused=UnusedVerification(
                units=unused_units,
                num_unused=int(s2_raw["unused_count"]),
                raw_score=0.0,
                retention_b=float(s2_raw["unused_retention_b"]),
                drop_retention_b=1.0 - float(s2_raw["unused_retention_b"]),
                metrics=dict(s2_raw["unused_metrics_b"]),
                min_retention_required=0.90,
                verified=bool(s2_raw["unused_verified"]),
            ),
            supporting_units=supporting_u,
            role_by_unit=role_by_u,
            guild_id_by_unit=gid_by_u,
            guild_size_distribution={
                int(k): int(v) for k, v in s2_raw["guild_size_distribution"].items()
            },
            evaluations_used_b=int(s2_raw["evaluations_used_b"]),
        )

    polish_path = run_dir / "phase1_polish_controls.json"
    greedy_curves: dict[str, tuple[list[int], list[float]]] | None = None
    if polish_path.exists():
        polish = json.loads(polish_path.read_text(encoding="utf-8"))
        greedy_curves = {}
        for t in ("induction", "ioi", "prose"):
            pts = polish["greedy_loo_vs_map_elites_vs_random"][t]["greedy_full"]["curve"]
            greedy_curves[t] = (
                [int(p["k"]) for p in pts],
                [float(p["retention_a"]) for p in pts],
            )

    plot_per_task_ecology_maps(topo, s2_by_task, fig_dir)
    plot_cross_task_overlap_map(topo, s2_by_task, fig_dir / "fig2_cross_task_overlap.png")
    plot_sparsity_curves(
        me_by_task,
        rnd_by_task,
        cal_a_by_task,
        s1_by_task,
        fig_dir / "fig3_sparsity_frontiers.png",
        greedy_curves_by_task=greedy_curves,
    )
    plot_batch_b_guild_verification(s2_by_task, fig_dir / "fig4_batch_b_guild_verification.png")
    print("Rebuilt all PNG figures cleanly.")


if __name__ == "__main__":
    main()
