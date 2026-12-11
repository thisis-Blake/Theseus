"""Exact all-pairs top-k synergy maps, bounded clique/hierarchical clustering, and group diagnostics.

Stage A2 microscope module:
  - Runs exact all-pairs ablation (C(k, 2) = 190 passes for k = 20) on both raw nats/CE scale
    and logit-margin scale.
  - Clusters pairwise synergy via complete-linkage (clique-bounded) hierarchical clustering
    with a hard size cap (k <= 6) so groups cannot snowball into serial chains.
  - Evaluates candidate backup groups with matched-solo-drop active-head controls and per-member
    keep-1 recovery on both raw nats and logit scales to distinguish parallel backups from
    serial pipelines or catastrophic Layer-0 distortion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from head_census.core.interfaces import CalibrationStats, MaskEvaluator, MaskScore
from head_census.science import guild_synergy
from head_census.verifier.guild_verifier import (
    MatchedSoloDropControl,
    raw_unit_for_task,
    run_matched_solo_drop_control,
)


def _extract_nats_score(ms: MaskScore, task_name: str) -> float:
    """Higher-is-better log-probability score in nats (e.g. -ce_loss or io_log_prob)."""
    if "mean_log_prob" in ms.metrics:
        return float(ms.metrics["mean_log_prob"])
    if "io_log_prob" in ms.metrics:
        return float(ms.metrics["io_log_prob"])
    if "ce_loss" in ms.metrics:
        return -float(ms.metrics["ce_loss"])
    return float(ms.score)


def _extract_logit_score(ms: MaskScore) -> float:
    """Higher-is-better logit-margin score in logits."""
    if "logit_margin" in ms.metrics:
        return float(ms.metrics["logit_margin"])
    if "logit_diff" in ms.metrics:
        return float(ms.metrics["logit_diff"])
    return float(ms.score)


@dataclass(frozen=True)
class BoundedCluster:
    """One clique-bounded synergy cluster (size <= max_group_size)."""

    units: tuple[int, ...]
    labels: tuple[str, ...]
    min_pair_synergy: float
    mean_pair_synergy: float
    max_pair_synergy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "units": list(self.units),
            "labels": list(self.labels),
            "size": len(self.units),
            "min_pair_synergy": self.min_pair_synergy,
            "mean_pair_synergy": self.mean_pair_synergy,
            "max_pair_synergy": self.max_pair_synergy,
        }


def bounded_hierarchical_synergy_clustering(
    units: Sequence[int],
    synergy_matrix: np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    max_group_size: int = 6,
    min_pair_synergy: float = 0.05,
) -> list[BoundedCluster]:
    """Complete-linkage (clique-bounded) hierarchical clustering on a pairwise synergy matrix.

    Merges the pair of clusters with highest complete-linkage (minimum cross-pair) synergy
    subject to:
      1. ``min_{i in A, j in B} synergy[i, j] >= min_pair_synergy`` (clique cohesion — prevents
         serial chains from snowballing via transitive connected components), AND
      2. ``len(A) + len(B) <= max_group_size`` (hard size cap, default ``k <= 6``).

    Returns only non-singleton clusters (size >= 2), sorted by descending mean pairwise synergy.
    """
    k = len(units)
    mat = np.asarray(synergy_matrix, dtype=np.float64)
    if mat.shape != (k, k):
        raise ValueError(f"Expected synergy_matrix shape ({k}, {k}), got {mat.shape}")
    if max_group_size < 2:
        raise ValueError(f"max_group_size must be >= 2, got {max_group_size}")

    unit_list = [int(u) for u in units]
    label_list = [str(u) for u in unit_list] if labels is None else [str(lbl) for lbl in labels]

    # Maintain clusters as lists of local indices 0..k-1
    clusters: list[list[int]] = [[i] for i in range(k)]

    while len(clusters) >= 2:
        best_merge: tuple[float, float, int, int] | None = None
        for ci in range(len(clusters)):
            for cj in range(ci + 1, len(clusters)):
                if len(clusters[ci]) + len(clusters[cj]) > max_group_size:
                    continue
                cross_vals = [mat[a, b] for a in clusters[ci] for b in clusters[cj]]
                link_min = float(min(cross_vals))
                if link_min < min_pair_synergy:
                    continue
                link_mean = float(np.mean(cross_vals))
                cand = (link_min, link_mean, ci, cj)
                if best_merge is None or cand[:2] > best_merge[:2]:
                    best_merge = cand
        if best_merge is None:
            break
        _, _, bi, bj = best_merge
        clusters[bi] = sorted(clusters[bi] + clusters[bj])
        clusters.pop(bj)

    out: list[BoundedCluster] = []
    for cl in clusters:
        if len(cl) < 2:
            continue
        pair_vals = [
            float(mat[cl[p], cl[q]]) for p in range(len(cl)) for q in range(p + 1, len(cl))
        ]
        out.append(
            BoundedCluster(
                units=tuple(unit_list[i] for i in cl),
                labels=tuple(label_list[i] for i in cl),
                min_pair_synergy=float(min(pair_vals)),
                mean_pair_synergy=float(np.mean(pair_vals)),
                max_pair_synergy=float(max(pair_vals)),
            )
        )

    out.sort(key=lambda c: (-c.mean_pair_synergy, -c.min_pair_synergy, c.units[0]))
    return out


@dataclass
class AllPairsSynergyReport:
    """Exact all-pairs ablation matrix on the top-k heads in both raw nats and logit scales."""

    task_name: str
    raw_unit: str
    top_units: tuple[int, ...]
    labels: tuple[str, ...]
    solo_drops_primary: np.ndarray
    solo_drops_nats: np.ndarray
    solo_drops_logits: np.ndarray
    solo_drops_ret: np.ndarray
    pair_drops_primary: np.ndarray
    pair_synergy_primary: np.ndarray
    pair_drops_nats: np.ndarray
    pair_synergy_nats: np.ndarray
    pair_drops_logits: np.ndarray
    pair_synergy_logits: np.ndarray
    pair_synergy_ret: np.ndarray
    clusters_nats: list[BoundedCluster]
    clusters_logits: list[BoundedCluster]
    num_pair_evals: int

    def top_pairs(self, scale: str = "nats", n: int = 12) -> list[dict[str, Any]]:
        mat = (
            self.pair_synergy_nats
            if scale == "nats"
            else (self.pair_synergy_logits if scale == "logits" else self.pair_synergy_ret)
        )
        drops = (
            self.pair_drops_nats
            if scale == "nats"
            else (self.pair_drops_logits if scale == "logits" else self.pair_drops_primary)
        )
        solos = (
            self.solo_drops_nats
            if scale == "nats"
            else (self.solo_drops_logits if scale == "logits" else self.solo_drops_ret)
        )
        rows: list[dict[str, Any]] = []
        k = len(self.top_units)
        for i in range(k):
            for j in range(i + 1, k):
                rows.append(
                    {
                        "pair": [self.labels[i], self.labels[j]],
                        "units": [self.top_units[i], self.top_units[j]],
                        "solo_i": float(solos[i]),
                        "solo_j": float(solos[j]),
                        "joint_drop": float(drops[i, j]),
                        "synergy": float(mat[i, j]),
                    }
                )
        rows.sort(key=lambda r: -r["synergy"])
        return rows[:n]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "raw_unit": self.raw_unit,
            "num_top_units": len(self.top_units),
            "num_pair_evals": self.num_pair_evals,
            "top_units": list(self.top_units),
            "labels": list(self.labels),
            "solo_drops_nats": [round(float(x), 5) for x in self.solo_drops_nats],
            "solo_drops_logits": [round(float(x), 5) for x in self.solo_drops_logits],
            "solo_drops_ret": [round(float(x), 5) for x in self.solo_drops_ret],
            "top_pairs_nats": self.top_pairs("nats", n=15),
            "top_pairs_logits": self.top_pairs("logits", n=15),
            "clusters_nats": [c.to_dict() for c in self.clusters_nats],
            "clusters_logits": [c.to_dict() for c in self.clusters_logits],
            "pair_synergy_nats": np.round(self.pair_synergy_nats, 5).tolist(),
            "pair_synergy_logits": np.round(self.pair_synergy_logits, 5).tolist(),
        }


def compute_all_pairs_top_k(
    evaluator: MaskEvaluator,
    calibration: CalibrationStats,
    intact_score: MaskScore,
    all_solo_scores: list[MaskScore],
    *,
    top_k: int = 20,
    forced_units: Sequence[int] | None = None,
    max_group_size: int = 6,
    min_pair_synergy_nats: float = 0.05,
    min_pair_synergy_logits: float = 0.15,
) -> AllPairsSynergyReport:
    """Select top-k heads by solo drop and run exact C(k, 2) pairwise ablations on nats & logits.

    If ``forced_units`` is provided (e.g. to inspect a previously reported candidate group whose
    members have near-zero solo drops like GPT-2 Prose L1H10/L1H11), those units are included
    first and the remaining slots up to ``top_k`` are filled by highest solo drop.
    """
    num_units = evaluator.num_units
    if len(all_solo_scores) != num_units:
        raise ValueError(
            f"Expected {num_units} solo scores, got {len(all_solo_scores)}"
        )
    topo = evaluator.topology
    raw_unit = raw_unit_for_task(evaluator.task_name)

    all_solo_primary = np.asarray(
        [intact_score.score - ms.score for ms in all_solo_scores], dtype=np.float64
    )
    ranked = np.lexsort((np.arange(num_units, dtype=np.int64), -all_solo_primary)).tolist()

    k = min(int(top_k), num_units)
    selected: list[int] = []
    if forced_units:
        for u in forced_units:
            iu = int(u)
            if 0 <= iu < num_units and iu not in selected and len(selected) < k:
                selected.append(iu)
    for u in ranked:
        if u not in selected and len(selected) < k:
            selected.append(int(u))
    # Sort selected by descending primary solo drop for clean matrix ordering
    selected.sort(key=lambda u: (-float(all_solo_primary[u]), u))
    top_units = tuple(selected)
    labels = tuple(topo.label(u) for u in top_units)

    intact_nats = _extract_nats_score(intact_score, evaluator.task_name)
    intact_logits = _extract_logit_score(intact_score)

    solo_primary = np.asarray(
        [intact_score.score - all_solo_scores[u].score for u in top_units], dtype=np.float64
    )
    solo_nats = np.asarray(
        [intact_nats - _extract_nats_score(all_solo_scores[u], evaluator.task_name) for u in top_units],
        dtype=np.float64,
    )
    solo_logits = np.asarray(
        [intact_logits - _extract_logit_score(all_solo_scores[u]) for u in top_units],
        dtype=np.float64,
    )
    solo_ret = np.asarray(
        [1.0 - calibration.normalize(all_solo_scores[u].score) for u in top_units],
        dtype=np.float64,
    )

    pair_idx: list[tuple[int, int]] = []
    pair_masks: list[np.ndarray] = []
    for i in range(k):
        for j in range(i + 1, k):
            m = evaluator.all_on_mask()
            m[top_units[i]] = 0
            m[top_units[j]] = 0
            pair_idx.append((i, j))
            pair_masks.append(m)

    pair_scores = evaluator.evaluate_batch(np.stack(pair_masks, axis=0)) if pair_masks else []

    pair_drops_primary = np.zeros((k, k), dtype=np.float64)
    pair_syn_primary = np.zeros((k, k), dtype=np.float64)
    pair_drops_nats = np.zeros((k, k), dtype=np.float64)
    pair_syn_nats = np.zeros((k, k), dtype=np.float64)
    pair_drops_logits = np.zeros((k, k), dtype=np.float64)
    pair_syn_logits = np.zeros((k, k), dtype=np.float64)
    pair_syn_ret = np.zeros((k, k), dtype=np.float64)

    for (i, j), ms in zip(pair_idx, pair_scores, strict=True):
        dp = float(intact_score.score - ms.score)
        dn = float(intact_nats - _extract_nats_score(ms, evaluator.task_name))
        dl = float(intact_logits - _extract_logit_score(ms))
        dr = float(1.0 - calibration.normalize(ms.score))

        sp = dp - float(solo_primary[i]) - float(solo_primary[j])
        sn = dn - float(solo_nats[i]) - float(solo_nats[j])
        sl = dl - float(solo_logits[i]) - float(solo_logits[j])
        sr = dr - float(solo_ret[i]) - float(solo_ret[j])

        pair_drops_primary[i, j] = pair_drops_primary[j, i] = dp
        pair_syn_primary[i, j] = pair_syn_primary[j, i] = sp
        pair_drops_nats[i, j] = pair_drops_nats[j, i] = dn
        pair_syn_nats[i, j] = pair_syn_nats[j, i] = sn
        pair_drops_logits[i, j] = pair_drops_logits[j, i] = dl
        pair_syn_logits[i, j] = pair_syn_logits[j, i] = sl
        pair_syn_ret[i, j] = pair_syn_ret[j, i] = sr

    clusters_nats = bounded_hierarchical_synergy_clustering(
        top_units,
        pair_syn_nats,
        labels=labels,
        max_group_size=max_group_size,
        min_pair_synergy=min_pair_synergy_nats,
    )
    clusters_logits = bounded_hierarchical_synergy_clustering(
        top_units,
        pair_syn_logits,
        labels=labels,
        max_group_size=max_group_size,
        min_pair_synergy=min_pair_synergy_logits,
    )

    return AllPairsSynergyReport(
        task_name=evaluator.task_name,
        raw_unit=raw_unit,
        top_units=top_units,
        labels=labels,
        solo_drops_primary=solo_primary,
        solo_drops_nats=solo_nats,
        solo_drops_logits=solo_logits,
        solo_drops_ret=solo_ret,
        pair_drops_primary=pair_drops_primary,
        pair_synergy_primary=pair_syn_primary,
        pair_drops_nats=pair_drops_nats,
        pair_synergy_nats=pair_syn_nats,
        pair_drops_logits=pair_drops_logits,
        pair_synergy_logits=pair_syn_logits,
        pair_synergy_ret=pair_syn_ret,
        clusters_nats=clusters_nats,
        clusters_logits=clusters_logits,
        num_pair_evals=len(pair_masks),
    )


def diagnose_candidate_backup_group(
    evaluator_b: MaskEvaluator,
    calibration_b: CalibrationStats,
    intact_b: MaskScore,
    all_solo_scores_b: list[MaskScore],
    group_units: Sequence[int],
    *,
    num_controls: int = 20,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Full Stage A2 diagnostic for one candidate backup group on Batch B.

    Measures:
      - Per-member solo drop in raw nats, raw logits, and retention.
      - Joint drop & super-additive synergy in raw nats, raw logits, and retention.
      - Per-member keep-1 recovery (keeping ONLY member g active while dropping the other k-1)
        in raw nats, raw logits, retention, and fraction of joint drop.
      - Matched-solo-drop active-head controls (20 draws) on raw nats and logit scales.
      - Heuristic mechanism classification:
          * ``catastrophic_l0_distortion``: joint drop > 100% of intact-to-floor range (worse
            than ablating all heads) and group lies primarily in Layer 0.
          * ``parallel_backup``: beats matched-solo-drop controls on synergy (>= 18/20 wins on
            primary OR logit scale) AND has balanced keep-1 recovery across members
            (min/max recovery ratio >= 0.30, or strong conditional backup beyond anchor).
          * ``serial_or_asymmetric_chain``: positive synergy but spans > 3 layers with highly
            asymmetric keep-1 recovery or fails logit-scale matched controls.
          * ``non_synergistic``: fails matched-solo-drop synergy controls.
    """
    units = tuple(int(u) for u in group_units)
    topo = evaluator_b.topology
    labels = [topo.label(u) for u in units]
    layers = [int(topo.to_layer_unit(u)[0]) for u in units]

    intact_nats = _extract_nats_score(intact_b, evaluator_b.task_name)
    intact_logits = _extract_logit_score(intact_b)

    # Joint mask + keep-1 masks
    joint_m = evaluator_b.all_on_mask()
    joint_m[list(units)] = 0
    keep1_masks: list[np.ndarray] = []
    for u in units:
        m = joint_m.copy()
        m[u] = 1
        keep1_masks.append(m)

    scored = evaluator_b.evaluate_batch(np.stack([joint_m, *keep1_masks], axis=0))
    joint_ms = scored[0]
    keep1_ms = scored[1:]

    joint_ret = calibration_b.normalize(joint_ms.score)
    joint_drop_ret = 1.0 - joint_ret
    joint_drop_nats = intact_nats - _extract_nats_score(joint_ms, evaluator_b.task_name)
    joint_drop_logits = intact_logits - _extract_logit_score(joint_ms)

    solo_nats = {
        u: float(intact_nats - _extract_nats_score(all_solo_scores_b[u], evaluator_b.task_name))
        for u in units
    }
    solo_logits = {
        u: float(intact_logits - _extract_logit_score(all_solo_scores_b[u])) for u in units
    }
    solo_ret = {u: float(1.0 - calibration_b.normalize(all_solo_scores_b[u].score)) for u in units}

    syn_nats = guild_synergy(joint_drop_nats, np.asarray([solo_nats[u] for u in units]))
    syn_logits = guild_synergy(joint_drop_logits, np.asarray([solo_logits[u] for u in units]))
    syn_ret = guild_synergy(joint_drop_ret, np.asarray([solo_ret[u] for u in units]))

    per_member_keep1: list[dict[str, Any]] = []
    rec_nats_vals: list[float] = []
    rec_logits_vals: list[float] = []
    rec_ret_vals: list[float] = []
    for u, ms in zip(units, keep1_ms, strict=True):
        rn = float(_extract_nats_score(ms, evaluator_b.task_name) - _extract_nats_score(joint_ms, evaluator_b.task_name))
        rl = float(_extract_logit_score(ms) - _extract_logit_score(joint_ms))
        rr = float(calibration_b.normalize(ms.score) - joint_ret)
        rec_nats_vals.append(rn)
        rec_logits_vals.append(rl)
        rec_ret_vals.append(rr)
        per_member_keep1.append(
            {
                "unit": u,
                "label": topo.label(u),
                "layer": int(topo.to_layer_unit(u)[0]),
                "solo_drop_nats": round(solo_nats[u], 5),
                "solo_drop_logits": round(solo_logits[u], 5),
                "solo_drop_ret": round(solo_ret[u], 5),
                "keep1_recovery_nats": round(rn, 5),
                "keep1_recovery_logits": round(rl, 5),
                "keep1_recovery_ret": round(rr, 5),
                "keep1_frac_of_joint_ret": round(rr / max(abs(joint_drop_ret), 1e-9), 4),
                "keep1_frac_of_joint_logits": round(rl / max(abs(joint_drop_logits), 1e-9), 4),
            }
        )

    matched: MatchedSoloDropControl = run_matched_solo_drop_control(
        evaluator_b,
        units,
        all_solo_scores_b,
        intact_b,
        num_controls=num_controls,
        rng=rng,
        joint_score_b=joint_ms,
    )

    layer_span = max(layers) - min(layers)
    max_rec_ret = max(rec_ret_vals) if rec_ret_vals else 0.0
    min_rec_ret = min(rec_ret_vals) if rec_ret_vals else 0.0
    rec_symmetry = (min_rec_ret / max_rec_ret) if max_rec_ret > 1e-9 else 0.0
    l0_frac = sum(1 for l in layers if l == 0) / float(len(layers))

    wins_primary_ok = matched.wins_synergy_raw >= max(1, int(0.90 * num_controls))
    wins_logit_ok = (
        matched.wins_synergy_logit is not None
        and matched.wins_synergy_logit >= max(1, int(0.90 * num_controls))
    )

    if joint_drop_ret > 1.0 and l0_frac >= 0.5:
        classification = "catastrophic_l0_distortion"
    elif not (wins_primary_ok or wins_logit_ok):
        classification = "non_synergistic"
    elif layer_span >= 4 and (rec_symmetry < 0.25 or not wins_logit_ok):
        classification = "serial_or_asymmetric_chain"
    else:
        classification = "parallel_backup"

    return {
        "units": list(units),
        "labels": labels,
        "layers": layers,
        "layer_span": layer_span,
        "size": len(units),
        "joint_drop_nats": round(joint_drop_nats, 5),
        "joint_drop_logits": round(joint_drop_logits, 5),
        "joint_drop_ret": round(joint_drop_ret, 5),
        "joint_metrics_b": joint_ms.metrics,
        "synergy_nats": round(syn_nats, 5),
        "synergy_logits": round(syn_logits, 5),
        "synergy_ret": round(syn_ret, 5),
        "synergy_ratio_nats": round(
            joint_drop_nats / max(abs(sum(solo_nats.values())), 1e-9), 3
        ),
        "synergy_ratio_logits": round(
            joint_drop_logits / max(abs(sum(solo_logits.values())), 1e-9), 3
        ),
        "keep1_recovery_symmetry": round(rec_symmetry, 4),
        "per_member_keep1": per_member_keep1,
        "matched_solo_drop_control": matched.to_dict(),
        "classification": classification,
    }
