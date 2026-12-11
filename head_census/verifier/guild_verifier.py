"""Stage 2 Direct Guild Verifier: one-shot verification strictly on held-out Batch B."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore
from head_census.core.search import Stage1Candidates
from head_census.science import guild_synergy, z_score_against_control


def raw_unit_for_task(task_name: str) -> str:
    """Return human-readable raw primary unit ('logits' for IOI, 'nats' for CE/LM tasks)."""
    name = str(task_name).lower()
    if "ioi" in name:
        return "logits"
    if any(k in name for k in ("induction", "prose", "code", "math", "lm", "wiki")):
        return "nats"
    return "raw"


@dataclass(frozen=True)
class KeystoneVerification:
    """Batch B single-head knockout test for one candidate Essential unit (single-bar rule)."""

    unit: int
    label: str
    raw_score: float
    retention_b: float
    drop_retention_b: float
    raw_drop_b: float
    z_vs_noise: float
    z_vs_random_1: float
    wins_vs_random_1: int
    num_random_controls: int
    verified: bool
    raw_unit: str = "raw"
    metrics_b: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class UnusedVerification:
    """Batch B simultaneous ablation test across all candidate Unused units with raw costs."""

    units: tuple[int, ...]
    num_unused: int
    raw_score: float
    retention_b: float
    drop_retention_b: float
    metrics: dict[str, float]
    min_retention_required: float
    verified: bool
    raw_drop_b: float = 0.0
    raw_unit: str = "raw"
    intact_metrics: dict[str, float] = field(default_factory=dict)
    accuracy_b: float | None = None
    intact_accuracy_b: float | None = None
    top1_agreement_b: float | None = None
    ppl_b: float | None = None
    intact_ppl_b: float | None = None


@dataclass(frozen=True)
class ConditionalGuildControl:
    """Conditional Batch B control measuring pure backup contribution beyond a fixed anchor head.

    Compares ``drop(anchor + partners)`` against ``num_random_controls`` draws of
    ``drop(anchor + random_(k-1))`` sampled from a non-guild control pool (optionally also
    excluding universal heads or keystones).
    """

    guild_units: tuple[int, ...]
    anchor_unit: int
    anchor_label: str
    partner_units: tuple[int, ...]
    partner_labels: tuple[str, ...]
    excluded_units: tuple[int, ...]
    anchor_solo_drop_b: float
    partner_solo_drops_b: dict[int, float]
    joint_drop_b: float
    pure_backup_marginal_drop_b: float
    random_cond_drops_b: tuple[float, ...]
    random_cond_mean_drop_b: float
    random_cond_sd_drop_b: float
    random_cond_marginal_mean_b: float
    conditional_synergy_b: float
    conditional_superadditive_synergy_b: float
    wins_vs_conditional: int
    num_random_controls: int
    z_vs_conditional: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "guild_units": list(self.guild_units),
            "anchor_unit": self.anchor_unit,
            "anchor_label": self.anchor_label,
            "partner_units": list(self.partner_units),
            "partner_labels": list(self.partner_labels),
            "excluded_units": list(self.excluded_units),
            "anchor_solo_drop_b": self.anchor_solo_drop_b,
            "partner_solo_drops_b": {str(u): v for u, v in self.partner_solo_drops_b.items()},
            "joint_drop_b": self.joint_drop_b,
            "pure_backup_marginal_drop_b": self.pure_backup_marginal_drop_b,
            "random_cond_drops_b": list(self.random_cond_drops_b),
            "random_cond_mean_drop_b": self.random_cond_mean_drop_b,
            "random_cond_sd_drop_b": self.random_cond_sd_drop_b,
            "random_cond_marginal_mean_b": self.random_cond_marginal_mean_b,
            "conditional_synergy_b": self.conditional_synergy_b,
            "conditional_superadditive_synergy_b": self.conditional_superadditive_synergy_b,
            "wins_vs_conditional": self.wins_vs_conditional,
            "num_random_controls": self.num_random_controls,
            "z_vs_conditional": self.z_vs_conditional,
        }


@dataclass(frozen=True)
class MatchedSoloDropControl:
    """Batch B backup-group control matching member solo drops from other active heads.

    Unlike uniform random-k controls (which draw mostly low-impact/dead heads), each control
    draw picks ``k`` distinct non-group heads whose individual solo drops match the candidate
    group's member solo drops. Evaluates joint drop and super-additive synergy in both raw
    primary units (nats or logits) and logit-margin scale.
    """

    guild_units: tuple[int, ...]
    labels: tuple[str, ...]
    raw_unit: str
    joint_raw_drop_b: float
    synergy_raw_b: float
    control_joint_raw_drops_b: tuple[float, ...]
    control_synergy_raw_b: tuple[float, ...]
    control_mean_joint_raw_b: float
    control_sd_joint_raw_b: float
    control_mean_synergy_raw_b: float
    control_sd_synergy_raw_b: float
    wins_joint_raw: int
    wins_synergy_raw: int
    z_joint_raw: float
    z_synergy_raw: float
    num_controls: int
    # Optional logit-margin scale comparison (for CE/nats tasks that also expose logit_margin)
    joint_logit_drop_b: float | None = None
    synergy_logit_b: float | None = None
    control_mean_synergy_logit_b: float | None = None
    control_sd_synergy_logit_b: float | None = None
    wins_synergy_logit: int | None = None
    z_synergy_logit: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "guild_units": list(self.guild_units),
            "labels": list(self.labels),
            "raw_unit": self.raw_unit,
            "joint_raw_drop_b": self.joint_raw_drop_b,
            "synergy_raw_b": self.synergy_raw_b,
            "control_mean_joint_raw_b": self.control_mean_joint_raw_b,
            "control_sd_joint_raw_b": self.control_sd_joint_raw_b,
            "control_mean_synergy_raw_b": self.control_mean_synergy_raw_b,
            "control_sd_synergy_raw_b": self.control_sd_synergy_raw_b,
            "wins_joint_raw": self.wins_joint_raw,
            "wins_synergy_raw": self.wins_synergy_raw,
            "z_joint_raw": self.z_joint_raw,
            "z_synergy_raw": self.z_synergy_raw,
            "num_controls": self.num_controls,
            "joint_logit_drop_b": self.joint_logit_drop_b,
            "synergy_logit_b": self.synergy_logit_b,
            "control_mean_synergy_logit_b": self.control_mean_synergy_logit_b,
            "control_sd_synergy_logit_b": self.control_sd_synergy_logit_b,
            "wins_synergy_logit": self.wins_synergy_logit,
            "z_synergy_logit": self.z_synergy_logit,
        }


@dataclass(frozen=True)
class GuildVerification:
    """Batch B 3-way test + 20 matched-size random controls for one candidate Backup Group."""

    guild_id: int
    units: tuple[int, ...]
    labels: tuple[str, ...]
    size: int
    solo_retentions_b: dict[int, float]
    solo_drops_b: dict[int, float]
    min_solo_retention_b: float
    joint_raw_score_b: float
    joint_retention_b: float
    joint_drop_b: float
    synergy_b: float
    random_k_drops_b: tuple[float, ...]
    random_k_mean_drop_b: float
    random_k_sd_drop_b: float
    z_vs_random_k: float
    wins_vs_random_k: int
    keep_one_retentions_b: dict[int, float]
    keep_one_recoveries_b: dict[int, float]
    min_keep_one_recovery_b: float
    mean_keep_one_recovery_b: float
    random_k_minus_1_retentions_b: tuple[float, ...]
    random_k_minus_1_mean_retention_b: float
    pass_solo_survival: bool
    pass_joint_break_and_control: bool
    pass_single_recovery: bool
    verified: bool
    conditional_control: ConditionalGuildControl | None = None
    raw_unit: str = "raw"
    solo_raw_drops_b: dict[int, float] = field(default_factory=dict)
    joint_raw_drop_b: float = 0.0
    synergy_raw_b: float = 0.0
    keep_one_raw_recoveries_b: dict[int, float] = field(default_factory=dict)
    joint_metrics_b: dict[str, float] = field(default_factory=dict)
    essential_members: tuple[int, ...] = ()
    matched_control: MatchedSoloDropControl | None = None


@dataclass
class Stage2VerificationReport:
    """Complete Batch B ecological verification output for one task."""

    task_name: str
    batch_b_intact: MaskScore
    batch_b_floor: MaskScore
    batch_b_calibration: CalibrationStats
    keystones: list[KeystoneVerification]
    guilds: list[GuildVerification]
    unused: UnusedVerification
    supporting_units: tuple[int, ...]
    role_by_unit: dict[int, str]
    guild_id_by_unit: dict[int, int]
    guild_size_distribution: dict[int, int]
    evaluations_used_b: int

    @property
    def verified_keystones(self) -> list[KeystoneVerification]:
        return [k for k in self.keystones if k.verified]

    @property
    def verified_guilds(self) -> list[GuildVerification]:
        return [g for g in self.guilds if g.verified]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "batch_b_intact": {
                "score": self.batch_b_intact.score,
                "metrics": self.batch_b_intact.metrics,
            },
            "batch_b_floor": {
                "score": self.batch_b_floor.score,
                "metrics": self.batch_b_floor.metrics,
            },
            "batch_b_dynamic_range": self.batch_b_calibration.dynamic_range,
            "noise_sd_from_step0": self.batch_b_calibration.noise_sd,
            "verified_keystone_count": len(self.verified_keystones),
            "verified_guild_count": len(self.verified_guilds),
            "verified_guild_member_count": sum(g.size for g in self.verified_guilds),
            "guild_size_distribution": {
                str(k): v for k, v in sorted(self.guild_size_distribution.items())
            },
            "unused_verified": self.unused.verified,
            "unused_count": self.unused.num_unused,
            "unused_retention_b": self.unused.retention_b,
            "unused_raw_drop_b": self.unused.raw_drop_b,
            "unused_raw_unit": self.unused.raw_unit,
            "unused_accuracy_b": self.unused.accuracy_b,
            "unused_intact_accuracy_b": self.unused.intact_accuracy_b,
            "unused_top1_agreement_b": self.unused.top1_agreement_b,
            "unused_ppl_b": self.unused.ppl_b,
            "unused_intact_ppl_b": self.unused.intact_ppl_b,
            "unused_metrics_b": self.unused.metrics,
            "supporting_count": len(self.supporting_units),
            "evaluations_used_b": self.evaluations_used_b,
            "keystones": [
                {
                    "unit": k.unit,
                    "label": k.label,
                    "retention_b": k.retention_b,
                    "drop_retention_b": k.drop_retention_b,
                    "raw_drop_b": k.raw_drop_b,
                    "raw_unit": k.raw_unit,
                    "metrics_b": k.metrics_b,
                    "z_vs_noise": k.z_vs_noise,
                    "z_vs_random_1": k.z_vs_random_1,
                    "wins_vs_random_1": k.wins_vs_random_1,
                    "verified": k.verified,
                }
                for k in self.keystones
            ],
            "guilds": [
                {
                    "guild_id": g.guild_id,
                    "units": list(g.units),
                    "labels": list(g.labels),
                    "size": g.size,
                    "raw_unit": g.raw_unit,
                    "essential_members": list(g.essential_members),
                    "min_solo_retention_b": g.min_solo_retention_b,
                    "solo_retentions_b": {str(u): v for u, v in g.solo_retentions_b.items()},
                    "solo_raw_drops_b": {str(u): v for u, v in g.solo_raw_drops_b.items()},
                    "joint_retention_b": g.joint_retention_b,
                    "joint_drop_b": g.joint_drop_b,
                    "joint_raw_drop_b": g.joint_raw_drop_b,
                    "synergy_b": g.synergy_b,
                    "synergy_raw_b": g.synergy_raw_b,
                    "joint_metrics_b": g.joint_metrics_b,
                    "random_k_mean_drop_b": g.random_k_mean_drop_b,
                    "random_k_sd_drop_b": g.random_k_sd_drop_b,
                    "z_vs_random_k": g.z_vs_random_k,
                    "wins_vs_random_k": g.wins_vs_random_k,
                    "keep_one_retentions_b": {
                        str(u): v for u, v in g.keep_one_retentions_b.items()
                    },
                    "keep_one_recoveries_b": {
                        str(u): v for u, v in g.keep_one_recoveries_b.items()
                    },
                    "keep_one_raw_recoveries_b": {
                        str(u): v for u, v in g.keep_one_raw_recoveries_b.items()
                    },
                    "min_keep_one_recovery_b": g.min_keep_one_recovery_b,
                    "mean_keep_one_recovery_b": g.mean_keep_one_recovery_b,
                    "random_k_minus_1_mean_retention_b": g.random_k_minus_1_mean_retention_b,
                    "pass_solo_survival": g.pass_solo_survival,
                    "pass_joint_break_and_control": g.pass_joint_break_and_control,
                    "pass_single_recovery": g.pass_single_recovery,
                    "verified": g.verified,
                    "conditional_control": (
                        None if g.conditional_control is None else g.conditional_control.to_dict()
                    ),
                    "matched_control": (
                        None if g.matched_control is None else g.matched_control.to_dict()
                    ),
                }
                for g in self.guilds
            ],
            "role_by_unit": {str(u): role for u, role in sorted(self.role_by_unit.items())},
        }


def run_conditional_guild_control(
    evaluator_b: MaskEvaluator,
    calibration_b: CalibrationStats,
    guild_units: tuple[int, ...] | list[int],
    *,
    anchor_unit: int | None = None,
    excluded_units: set[int] | list[int] | tuple[int, ...] | None = None,
    num_random_controls: int = 20,
    rng: np.random.Generator,
    precomputed_solo_drops_b: dict[int, float] | None = None,
    precomputed_joint_drop_b: float | None = None,
) -> ConditionalGuildControl:
    """Measure pure backup drop of ``guild_units \\ {anchor}`` conditioned on ``anchor`` being OFF.

    Draws ``num_random_controls`` random subsets of size ``len(guild_units) - 1`` from units
    outside ``guild_units`` and ``excluded_units``, ablates ``anchor + random_(k-1)``, and
    compares against the full guild drop ``drop(guild_units)`` on Batch B.
    """
    units = tuple(int(u) for u in guild_units)
    if len(units) < 2:
        raise ValueError(f"Conditional guild control requires guild size >= 2, got {units}")
    topo = evaluator_b.topology
    num_units = evaluator_b.num_units

    # Resolve solo drops & joint drop on Batch B if not already provided
    solo_drops_b: dict[int, float] = {}
    need_masks: list[np.ndarray] = []
    need_tags: list[tuple[str, int]] = []
    if precomputed_solo_drops_b is not None:
        for u in units:
            if u in precomputed_solo_drops_b:
                solo_drops_b[u] = float(precomputed_solo_drops_b[u])
            else:
                m = evaluator_b.all_on_mask()
                m[u] = 0
                need_masks.append(m)
                need_tags.append(("solo", u))
    else:
        for u in units:
            m = evaluator_b.all_on_mask()
            m[u] = 0
            need_masks.append(m)
            need_tags.append(("solo", u))

    joint_drop_b = precomputed_joint_drop_b
    if joint_drop_b is None:
        jm = evaluator_b.all_on_mask()
        jm[list(units)] = 0
        need_masks.append(jm)
        need_tags.append(("joint", -1))

    if need_masks:
        scores = evaluator_b.evaluate_batch(np.stack(need_masks, axis=0))
        for (kind, u), ms in zip(need_tags, scores, strict=True):
            drop_val = 1.0 - calibration_b.normalize(ms.score)
            if kind == "solo":
                solo_drops_b[u] = drop_val
            else:
                joint_drop_b = drop_val
    assert joint_drop_b is not None

    if anchor_unit is None:
        anchor = max(units, key=lambda u: (solo_drops_b[u], -u))
    else:
        anchor = int(anchor_unit)
        if anchor not in units:
            raise ValueError(f"anchor_unit={anchor} must be in guild_units={units}")

    partners = tuple(u for u in units if u != anchor)
    k_partners = len(partners)
    excl_set = set(units) | {int(u) for u in (excluded_units or ())}
    pool = np.asarray([u for u in range(num_units) if u not in excl_set], dtype=np.int64)
    if pool.size < k_partners:
        # Fallback: exclude only the guild itself if extra exclusions shrink the pool too far
        pool = np.asarray([u for u in range(num_units) if u not in set(units)], dtype=np.int64)
    if pool.size < k_partners:
        raise ValueError(
            f"Control pool size ({pool.size}) < number of partners ({k_partners}) for guild {units}"
        )

    rand_partner_subs = DirectGuildVerifier._draw_random_k_subsets(
        pool, k_partners, num_random_controls, rng
    )
    cond_masks: list[np.ndarray] = []
    for sub in rand_partner_subs:
        m = evaluator_b.all_on_mask()
        m[anchor] = 0
        m[sub] = 0
        cond_masks.append(m)
    cond_scores = evaluator_b.evaluate_batch(np.stack(cond_masks, axis=0))
    cond_drops = np.asarray(
        [1.0 - calibration_b.normalize(ms.score) for ms in cond_scores], dtype=np.float64
    )

    anchor_drop = float(solo_drops_b[anchor])
    partner_solo = {u: float(solo_drops_b[u]) for u in partners}
    pure_backup_marginal = float(joint_drop_b - anchor_drop)
    cond_mean = float(np.mean(cond_drops))
    cond_sd = float(np.std(cond_drops, ddof=1)) if cond_drops.size > 1 else 0.0
    cond_marginal_mean = float(np.mean(cond_drops - anchor_drop))
    cond_synergy = float(joint_drop_b - cond_mean)
    cond_superadd = float(pure_backup_marginal - sum(partner_solo.values()))
    wins = int(np.sum(joint_drop_b > cond_drops))
    z_cond = z_score_against_control(joint_drop_b, cond_drops)

    return ConditionalGuildControl(
        guild_units=units,
        anchor_unit=anchor,
        anchor_label=topo.label(anchor),
        partner_units=partners,
        partner_labels=tuple(topo.label(u) for u in partners),
        excluded_units=tuple(sorted(excl_set)),
        anchor_solo_drop_b=anchor_drop,
        partner_solo_drops_b=partner_solo,
        joint_drop_b=float(joint_drop_b),
        pure_backup_marginal_drop_b=pure_backup_marginal,
        random_cond_drops_b=tuple(float(x) for x in cond_drops),
        random_cond_mean_drop_b=cond_mean,
        random_cond_sd_drop_b=cond_sd,
        random_cond_marginal_mean_b=cond_marginal_mean,
        conditional_synergy_b=cond_synergy,
        conditional_superadditive_synergy_b=cond_superadd,
        wins_vs_conditional=wins,
        num_random_controls=len(cond_drops),
        z_vs_conditional=z_cond,
    )


def run_matched_solo_drop_control(
    evaluator_b: MaskEvaluator,
    guild_units: tuple[int, ...] | list[int],
    all_solo_scores_b: list[MaskScore],
    intact_b: MaskScore,
    *,
    num_controls: int = 20,
    neighbor_window: int = 8,
    rng: np.random.Generator,
    joint_score_b: MaskScore | None = None,
) -> MatchedSoloDropControl:
    """Compare a candidate backup group against active heads with matched solo drops.

    For each member ``g_i`` in ``guild_units``, samples a distinct non-group head from the
    ``neighbor_window`` closest heads by raw solo drop on Batch B (guaranteeing control sets
    have matched individual importance rather than drawing mostly inactive heads). Evaluates
    joint drop and super-additive synergy in both raw primary units and logit-margin scale.
    """
    units = tuple(int(u) for u in guild_units)
    k = len(units)
    if k < 2:
        raise ValueError(f"Matched solo-drop control requires group size >= 2, got {units}")
    num_units = evaluator_b.num_units
    if len(all_solo_scores_b) != num_units:
        raise ValueError(
            f"Expected all_solo_scores_b length {num_units}, got {len(all_solo_scores_b)}"
        )

    topo = evaluator_b.topology
    raw_unit = raw_unit_for_task(evaluator_b.task_name)
    solo_raw_drops = np.asarray(
        [intact_b.score - ms.score for ms in all_solo_scores_b], dtype=np.float64
    )

    has_logit_margin = "logit_margin" in intact_b.metrics and all(
        "logit_margin" in ms.metrics for ms in all_solo_scores_b
    )
    if has_logit_margin:
        intact_lm = float(intact_b.metrics["logit_margin"])
        solo_lm_drops = np.asarray(
            [intact_lm - float(ms.metrics["logit_margin"]) for ms in all_solo_scores_b],
            dtype=np.float64,
        )
    else:
        intact_lm = 0.0
        solo_lm_drops = None

    if joint_score_b is None:
        jm = evaluator_b.all_on_mask()
        jm[list(units)] = 0
        joint_score_b = evaluator_b.evaluate(jm)

    joint_raw_drop = float(intact_b.score - joint_score_b.score)
    group_syn_raw = guild_synergy(joint_raw_drop, solo_raw_drops[list(units)])

    if has_logit_margin and solo_lm_drops is not None and "logit_margin" in joint_score_b.metrics:
        joint_lm_drop: float | None = float(intact_lm - float(joint_score_b.metrics["logit_margin"]))
        group_syn_lm: float | None = guild_synergy(joint_lm_drop, solo_lm_drops[list(units)])
    else:
        joint_lm_drop = None
        group_syn_lm = None

    guild_set = set(units)
    non_guild = [u for u in range(num_units) if u not in guild_set]
    if len(non_guild) < k:
        raise ValueError(f"Not enough non-group units ({len(non_guild)}) to sample size {k}")

    # For each member g_i, rank non-group heads by closeness of solo_raw_drop to solo_raw_drops[g_i]
    eff_window = max(k + 2, min(int(neighbor_window), len(non_guild)))
    member_pools: list[list[int]] = []
    for g in units:
        target_drop = float(solo_raw_drops[g])
        ordered = sorted(non_guild, key=lambda u: (abs(float(solo_raw_drops[u]) - target_drop), u))
        member_pools.append(ordered[:eff_window])

    ctrl_subsets: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for _ in range(num_controls):
        chosen_tup: tuple[int, ...] | None = None
        for _attempt in range(50):
            picked: list[int] = []
            used: set[int] = set()
            ok = True
            for pool in member_pools:
                avail = [u for u in pool if u not in used]
                if not avail:
                    avail = [u for u in non_guild if u not in used]
                if not avail:
                    ok = False
                    break
                pick = int(avail[int(rng.integers(0, len(avail)))])
                picked.append(pick)
                used.add(pick)
            if not ok:
                continue
            tup = tuple(sorted(picked))
            if tup not in seen:
                seen.add(tup)
                chosen_tup = tup
                break
        if chosen_tup is None:
            # Deterministic fallback if combinatorial pool is tiny
            avail_fallback = tuple(
                int(x) for x in np.sort(rng.choice(non_guild, size=k, replace=False))
            )
            chosen_tup = avail_fallback
        ctrl_subsets.append(chosen_tup)

    ctrl_masks: list[np.ndarray] = []
    for sub in ctrl_subsets:
        m = evaluator_b.all_on_mask()
        m[list(sub)] = 0
        ctrl_masks.append(m)
    ctrl_scores = evaluator_b.evaluate_batch(np.stack(ctrl_masks, axis=0))

    ctrl_joint_raw = np.asarray(
        [intact_b.score - ms.score for ms in ctrl_scores], dtype=np.float64
    )
    ctrl_syn_raw = np.asarray(
        [
            guild_synergy(float(ctrl_joint_raw[i]), solo_raw_drops[list(ctrl_subsets[i])])
            for i in range(len(ctrl_subsets))
        ],
        dtype=np.float64,
    )

    wins_j = int(np.sum(joint_raw_drop > ctrl_joint_raw))
    wins_s = int(np.sum(group_syn_raw > ctrl_syn_raw))
    z_j = z_score_against_control(joint_raw_drop, ctrl_joint_raw)
    z_s = z_score_against_control(group_syn_raw, ctrl_syn_raw)

    ctrl_mean_syn_lm: float | None = None
    ctrl_sd_syn_lm: float | None = None
    wins_syn_lm: int | None = None
    z_syn_lm: float | None = None
    if (
        group_syn_lm is not None
        and solo_lm_drops is not None
        and all("logit_margin" in ms.metrics for ms in ctrl_scores)
    ):
        ctrl_joint_lm = np.asarray(
            [intact_lm - float(ms.metrics["logit_margin"]) for ms in ctrl_scores], dtype=np.float64
        )
        ctrl_syn_lm = np.asarray(
            [
                guild_synergy(float(ctrl_joint_lm[i]), solo_lm_drops[list(ctrl_subsets[i])])
                for i in range(len(ctrl_subsets))
            ],
            dtype=np.float64,
        )
        ctrl_mean_syn_lm = float(np.mean(ctrl_syn_lm))
        ctrl_sd_syn_lm = float(np.std(ctrl_syn_lm, ddof=1)) if ctrl_syn_lm.size > 1 else 0.0
        wins_syn_lm = int(np.sum(group_syn_lm > ctrl_syn_lm))
        z_syn_lm = z_score_against_control(group_syn_lm, ctrl_syn_lm)

    return MatchedSoloDropControl(
        guild_units=units,
        labels=tuple(topo.label(u) for u in units),
        raw_unit=raw_unit,
        joint_raw_drop_b=joint_raw_drop,
        synergy_raw_b=group_syn_raw,
        control_joint_raw_drops_b=tuple(float(x) for x in ctrl_joint_raw),
        control_synergy_raw_b=tuple(float(x) for x in ctrl_syn_raw),
        control_mean_joint_raw_b=float(np.mean(ctrl_joint_raw)),
        control_sd_joint_raw_b=float(np.std(ctrl_joint_raw, ddof=1))
        if ctrl_joint_raw.size > 1
        else 0.0,
        control_mean_synergy_raw_b=float(np.mean(ctrl_syn_raw)),
        control_sd_synergy_raw_b=float(np.std(ctrl_syn_raw, ddof=1))
        if ctrl_syn_raw.size > 1
        else 0.0,
        wins_joint_raw=wins_j,
        wins_synergy_raw=wins_s,
        z_joint_raw=z_j,
        z_synergy_raw=z_s,
        num_controls=len(ctrl_subsets),
        joint_logit_drop_b=joint_lm_drop,
        synergy_logit_b=group_syn_lm,
        control_mean_synergy_logit_b=ctrl_mean_syn_lm,
        control_sd_synergy_logit_b=ctrl_sd_syn_lm,
        wins_synergy_logit=wins_syn_lm,
        z_synergy_logit=z_syn_lm,
    )


class DirectGuildVerifier:
    """Strictly out-of-sample (Batch B) verifier for Keystones, Unused sets, and Backup Guilds."""

    def __init__(
        self,
        evaluator_b: MaskEvaluator,
        *,
        step0_noise_sd: float,
        step0_floor_sd: float = 0.0,
        num_random_controls: int = 20,
        survive_retention: float = 0.70,
        keystone_min_drop: float = 0.08,
        guild_break_min_drop: float = 0.15,
        guild_min_synergy: float = 0.03,
        guild_min_solo_recovery: float = 0.025,
        guild_min_recovery_fraction: float = 0.20,
        unused_min_retention: float = 0.90,
        run_conditional_controls: bool = True,
    ) -> None:
        self.evaluator = evaluator_b
        self.step0_noise_sd = float(step0_noise_sd)
        self.step0_floor_sd = float(step0_floor_sd)
        self.num_random_controls = int(num_random_controls)
        self.survive_retention = float(survive_retention)
        self.keystone_min_drop = float(keystone_min_drop)
        self.guild_break_min_drop = float(guild_break_min_drop)
        self.guild_min_synergy = float(guild_min_synergy)
        self.guild_min_solo_recovery = float(guild_min_solo_recovery)
        self.guild_min_recovery_fraction = float(guild_min_recovery_fraction)
        self.unused_min_retention = float(unused_min_retention)
        self.run_conditional_controls = bool(run_conditional_controls)

    @staticmethod
    def _draw_random_k_subsets(
        pool: np.ndarray,
        k: int,
        n_draws: int,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        if k <= 0 or pool.size == 0:
            return [np.empty(0, dtype=np.int64) for _ in range(n_draws)]
        eff_k = min(int(k), int(pool.size))
        subsets: list[np.ndarray] = []
        seen: set[tuple[int, ...]] = set()
        for _ in range(n_draws):
            for _attempt in range(30):
                chosen = np.sort(rng.choice(pool, size=eff_k, replace=False))
                tup = tuple(int(x) for x in chosen)
                if tup not in seen:
                    seen.add(tup)
                    break
            subsets.append(chosen)
        return subsets

    def verify(
        self,
        candidates: Stage1Candidates,
        rng: np.random.Generator,
    ) -> Stage2VerificationReport:
        """Run one-shot verification of all Stage 1 candidates on unseen Batch B."""
        num_units = self.evaluator.num_units
        topo = self.evaluator.topology
        evals_used = 0

        def eval_batch(masks: list[np.ndarray]) -> list[MaskScore]:
            nonlocal evals_used
            if not masks:
                return []
            evals_used += len(masks)
            return self.evaluator.evaluate_batch(np.stack(masks, axis=0))

        # 0. Batch B intact ceiling and all-off floor
        raw_unit = raw_unit_for_task(self.evaluator.task_name)
        intact_b, floor_b = eval_batch(
            [self.evaluator.all_on_mask(), self.evaluator.all_off_mask()]
        )
        cal_b = CalibrationStats(
            intact_score=intact_b.score,
            floor_score=floor_b.score,
            noise_sd=self.step0_noise_sd,
            floor_sd=self.step0_floor_sd,
        )
        norm_noise = cal_b.normalized_noise_sd if np.isfinite(cal_b.normalized_noise_sd) else 0.0

        all_guild_units = {u for g in candidates.candidate_guilds for u in g}
        # Stage A1 single-bar rule: EVERY unit in candidate_keystones OR in candidate_guilds
        # is evaluated against the EXACT SAME single essentiality bar (no dual 8pp vs 30pp rule!).
        all_essential_candidates = sorted(set(candidates.candidate_keystones) | all_guild_units)
        non_special_pool = np.asarray(
            [
                u
                for u in range(num_units)
                if u not in all_guild_units and u not in set(candidates.candidate_keystones)
            ],
            dtype=np.int64,
        )

        # 1. Verify Essential heads alone on Batch B (+ 20 random single-unit controls)
        rand1_pool = (
            non_special_pool if non_special_pool.size >= 1 else np.arange(num_units, dtype=np.int64)
        )
        rand1_subsets = self._draw_random_k_subsets(rand1_pool, 1, self.num_random_controls, rng)
        rand1_masks: list[np.ndarray] = []
        for sub in rand1_subsets:
            m = self.evaluator.all_on_mask()
            m[sub] = 0
            rand1_masks.append(m)
        rand1_scores = eval_batch(rand1_masks)
        rand1_drops = np.asarray(
            [1.0 - cal_b.normalize(ms.score) for ms in rand1_scores], dtype=np.float64
        )

        ks_masks: list[np.ndarray] = []
        for u in all_essential_candidates:
            m = self.evaluator.all_on_mask()
            m[u] = 0
            ks_masks.append(m)
        ks_scores = eval_batch(ks_masks)

        keystones_out: list[KeystoneVerification] = []
        explicit_ks_set = set(candidates.candidate_keystones)
        for u, ms in zip(all_essential_candidates, ks_scores, strict=True):
            ret_b = cal_b.normalize(ms.score)
            drop_ret = 1.0 - ret_b
            raw_drop = intact_b.score - ms.score
            z_noise = raw_drop / max(self.step0_noise_sd, 1e-9)
            z_r1 = z_score_against_control(drop_ret, rand1_drops)
            wins_r1 = int(np.sum(drop_ret > rand1_drops))
            is_verified = (
                raw_drop >= 3.0 * self.step0_noise_sd
                and drop_ret >= max(self.keystone_min_drop, 3.0 * norm_noise)
                and wins_r1 >= max(1, int(0.90 * len(rand1_drops)))
            )
            # Always record explicit essential candidates; also record any backup-group member that
            # crosses the single essentiality bar so it can never be hidden by group membership!
            if u in explicit_ks_set or is_verified:
                keystones_out.append(
                    KeystoneVerification(
                        unit=u,
                        label=topo.label(u),
                        raw_score=ms.score,
                        retention_b=ret_b,
                        drop_retention_b=drop_ret,
                        raw_drop_b=raw_drop,
                        z_vs_noise=z_noise,
                        z_vs_random_1=z_r1,
                        wins_vs_random_1=wins_r1,
                        num_random_controls=len(rand1_drops),
                        verified=is_verified,
                        raw_unit=raw_unit,
                        metrics_b=dict(ms.metrics),
                    )
                )

        # 2. Verify Unused set simultaneously on Batch B (always reporting raw accuracy/top1/PPL)
        unused_mask = self.evaluator.all_on_mask()
        if candidates.candidate_unused:
            unused_mask[candidates.candidate_unused] = 0
        unused_score = eval_batch([unused_mask])[0]
        unused_ret_b = cal_b.normalize(unused_score.score)
        unused_verified = unused_ret_b >= self.unused_min_retention
        unused_out = UnusedVerification(
            units=tuple(candidates.candidate_unused),
            num_unused=len(candidates.candidate_unused),
            raw_score=unused_score.score,
            retention_b=unused_ret_b,
            drop_retention_b=1.0 - unused_ret_b,
            metrics=dict(unused_score.metrics),
            min_retention_required=self.unused_min_retention,
            verified=unused_verified,
            raw_drop_b=float(intact_b.score - unused_score.score),
            raw_unit=raw_unit,
            intact_metrics=dict(intact_b.metrics),
            accuracy_b=(
                None
                if "accuracy" not in unused_score.metrics
                else float(unused_score.metrics["accuracy"])
            ),
            intact_accuracy_b=(
                None if "accuracy" not in intact_b.metrics else float(intact_b.metrics["accuracy"])
            ),
            top1_agreement_b=(
                None
                if "top1_agreement" not in unused_score.metrics
                else float(unused_score.metrics["top1_agreement"])
            ),
            ppl_b=(
                None if "ppl" not in unused_score.metrics else float(unused_score.metrics["ppl"])
            ),
            intact_ppl_b=(
                None if "ppl" not in intact_b.metrics else float(intact_b.metrics["ppl"])
            ),
        )

        # 3. Verify Backup Guilds via 3-way test + 20 matched-size random-k & random-(k-1) controls
        guilds_out: list[GuildVerification] = []
        verified_ks_set = {k.unit for k in keystones_out if k.verified}

        for g_idx, guild_units in enumerate(candidates.candidate_guilds, start=1):
            k = len(guild_units)
            guild_set = set(guild_units)

            # (a) Drop each g in G alone
            solo_masks: list[np.ndarray] = []
            for g in guild_units:
                m = self.evaluator.all_on_mask()
                m[g] = 0
                solo_masks.append(m)

            # (b) Drop all of G together
            joint_mask = self.evaluator.all_on_mask()
            joint_mask[list(guild_units)] = 0

            # (c) Keep 1 member g in G (drop the other k - 1)
            keep1_masks: list[np.ndarray] = []
            for g in guild_units:
                m = joint_mask.copy()
                m[g] = 1
                keep1_masks.append(m)

            # Controls: 20 random draws of k and (k - 1) non-guild units
            ctrl_pool = np.asarray(
                [
                    u
                    for u in range(num_units)
                    if u not in all_guild_units and u not in verified_ks_set
                ],
                dtype=np.int64,
            )
            if ctrl_pool.size < k:
                ctrl_pool = np.asarray(
                    [
                        u
                        for u in range(num_units)
                        if u not in guild_set and u not in verified_ks_set
                    ],
                    dtype=np.int64,
                )
            if ctrl_pool.size < k:
                ctrl_pool = np.asarray(
                    [u for u in range(num_units) if u not in guild_set], dtype=np.int64
                )

            rand_k_subs = self._draw_random_k_subsets(ctrl_pool, k, self.num_random_controls, rng)
            rand_k_masks: list[np.ndarray] = []
            for sub in rand_k_subs:
                m = self.evaluator.all_on_mask()
                m[sub] = 0
                rand_k_masks.append(m)

            rand_km1_subs = self._draw_random_k_subsets(
                ctrl_pool, k - 1, self.num_random_controls, rng
            )
            rand_km1_masks: list[np.ndarray] = []
            for sub in rand_km1_subs:
                m = self.evaluator.all_on_mask()
                m[sub] = 0
                rand_km1_masks.append(m)

            combined_masks = solo_masks + [joint_mask] + keep1_masks + rand_k_masks + rand_km1_masks
            combined_scores = eval_batch(combined_masks)

            c0 = 0
            solo_sc = combined_scores[c0 : c0 + k]
            c0 += k
            joint_sc = combined_scores[c0]
            c0 += 1
            keep1_sc = combined_scores[c0 : c0 + k]
            c0 += k
            rand_k_sc = combined_scores[c0 : c0 + self.num_random_controls]
            c0 += self.num_random_controls
            rand_km1_sc = combined_scores[c0 : c0 + self.num_random_controls]

            solo_rets = {
                g: cal_b.normalize(ms.score) for g, ms in zip(guild_units, solo_sc, strict=True)
            }
            solo_drops = {g: 1.0 - solo_rets[g] for g in guild_units}
            solo_raw_drops = {
                g: float(intact_b.score - ms.score)
                for g, ms in zip(guild_units, solo_sc, strict=True)
            }
            min_solo_ret = float(min(solo_rets.values()))

            joint_ret = cal_b.normalize(joint_sc.score)
            joint_drop = 1.0 - joint_ret
            joint_raw_drop = float(intact_b.score - joint_sc.score)
            syn_b = guild_synergy(
                joint_drop,
                np.asarray([solo_drops[g] for g in guild_units], dtype=np.float64),
            )
            syn_raw_b = guild_synergy(
                joint_raw_drop,
                np.asarray([solo_raw_drops[g] for g in guild_units], dtype=np.float64),
            )

            rk_drops = np.asarray(
                [1.0 - cal_b.normalize(ms.score) for ms in rand_k_sc], dtype=np.float64
            )
            z_rk = z_score_against_control(joint_drop, rk_drops)
            wins_rk = int(np.sum(joint_drop > rk_drops))

            keep1_rets = {
                g: cal_b.normalize(ms.score) for g, ms in zip(guild_units, keep1_sc, strict=True)
            }
            keep1_recs = {g: keep1_rets[g] - joint_ret for g in guild_units}
            keep1_raw_recs = {
                g: float(ms.score - joint_sc.score)
                for g, ms in zip(guild_units, keep1_sc, strict=True)
            }
            min_rec = float(min(keep1_recs.values()))
            mean_rec = float(np.mean(list(keep1_recs.values())))

            rkm1_rets = np.asarray(
                [cal_b.normalize(ms.score) for ms in rand_km1_sc], dtype=np.float64
            )

            # Note: joint_drop, synergy_b, and keep_one_recoveries are PAIRED comparisons on the
            # exact same Batch B prompts (cross-batch prompt-difficulty variance cancels out),
            # while statistical significance against ablation noise on Batch B is enforced directly
            # via the 20 matched-size random-k controls (wins >= 19/20 and z >= 3.0).
            min_wins_required = max(1, int(np.ceil(0.95 * len(rk_drops))))  # >= 19 / 20 (p <= 0.05)
            pass_1 = min_solo_ret >= self.survive_retention
            pass_2 = (
                joint_drop >= self.guild_break_min_drop
                and syn_b >= self.guild_min_synergy
                and wins_rk >= min_wins_required
                and z_rk >= 3.0
            )
            pass_3 = (
                min_rec >= self.guild_min_solo_recovery
                and mean_rec >= self.guild_min_recovery_fraction * joint_drop
            )

            cond_ctrl: ConditionalGuildControl | None = None
            if self.run_conditional_controls and k >= 2:
                cond_ctrl = run_conditional_guild_control(
                    self.evaluator,
                    cal_b,
                    guild_units,
                    excluded_units=all_guild_units | verified_ks_set,
                    num_random_controls=self.num_random_controls,
                    rng=rng,
                    precomputed_solo_drops_b=solo_drops,
                    precomputed_joint_drop_b=joint_drop,
                )
                evals_used += self.num_random_controls

            ess_in_guild = tuple(u for u in guild_units if u in verified_ks_set)
            guilds_out.append(
                GuildVerification(
                    guild_id=g_idx,
                    units=guild_units,
                    labels=tuple(topo.label(u) for u in guild_units),
                    size=k,
                    solo_retentions_b=solo_rets,
                    solo_drops_b=solo_drops,
                    min_solo_retention_b=min_solo_ret,
                    joint_raw_score_b=joint_sc.score,
                    joint_retention_b=joint_ret,
                    joint_drop_b=joint_drop,
                    synergy_b=syn_b,
                    random_k_drops_b=tuple(float(x) for x in rk_drops),
                    random_k_mean_drop_b=float(np.mean(rk_drops)),
                    random_k_sd_drop_b=float(np.std(rk_drops, ddof=1))
                    if rk_drops.size > 1
                    else 0.0,
                    z_vs_random_k=z_rk,
                    wins_vs_random_k=wins_rk,
                    keep_one_retentions_b=keep1_rets,
                    keep_one_recoveries_b=keep1_recs,
                    min_keep_one_recovery_b=min_rec,
                    mean_keep_one_recovery_b=mean_rec,
                    random_k_minus_1_retentions_b=tuple(float(x) for x in rkm1_rets),
                    random_k_minus_1_mean_retention_b=float(np.mean(rkm1_rets)),
                    pass_solo_survival=pass_1,
                    pass_joint_break_and_control=pass_2,
                    pass_single_recovery=pass_3,
                    verified=(pass_1 and pass_2 and pass_3),
                    conditional_control=cond_ctrl,
                    raw_unit=raw_unit,
                    solo_raw_drops_b=solo_raw_drops,
                    joint_raw_drop_b=joint_raw_drop,
                    synergy_raw_b=syn_raw_b,
                    keep_one_raw_recoveries_b=keep1_raw_recs,
                    joint_metrics_b=dict(joint_sc.metrics),
                    essential_members=ess_in_guild,
                )
            )

        # Build role table with single-bar essentiality taking strict precedence over backup_guild
        # (backup-group membership is ALWAYS preserved separately in guild_id_by_unit so an
        # essential anchor like L0H1 or L0H5 is never relabeled out of essential!).
        role_by_unit: dict[int, str] = {}
        guild_id_by_unit: dict[int, int] = {}

        for k_ver in keystones_out:
            if k_ver.verified:
                role_by_unit[k_ver.unit] = "keystone"

        verified_guild_counter = 0
        size_counts: Counter[int] = Counter()
        for g_ver in guilds_out:
            if g_ver.verified:
                verified_guild_counter += 1
                size_counts[g_ver.size] += 1
                for u in g_ver.units:
                    guild_id_by_unit[u] = verified_guild_counter
                    if u not in role_by_unit:
                        role_by_unit[u] = "backup_guild"

        if unused_out.verified:
            for u in unused_out.units:
                if u not in role_by_unit:
                    role_by_unit[u] = "unused"

        supporting_final: list[int] = []
        for u in range(num_units):
            if u not in role_by_unit:
                role_by_unit[u] = "supporting"
                supporting_final.append(u)

        return Stage2VerificationReport(
            task_name=self.evaluator.task_name,
            batch_b_intact=intact_b,
            batch_b_floor=floor_b,
            batch_b_calibration=cal_b,
            keystones=keystones_out,
            guilds=guilds_out,
            unused=unused_out,
            supporting_units=tuple(supporting_final),
            role_by_unit=role_by_unit,
            guild_id_by_unit=guild_id_by_unit,
            guild_size_distribution=dict(sorted(size_counts.items())),
            evaluations_used_b=evals_used,
        )
