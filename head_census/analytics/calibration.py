"""Published GPT-2 small circuits for IOI (Wang et al., 2022) and Induction (Olsson et al.)."""

from __future__ import annotations

from typing import Any

from scipy.stats import hypergeom

from head_census.core.interfaces import UnitTopology
from head_census.core.search import Stage1Candidates
from head_census.verifier.guild_verifier import Stage2VerificationReport

# Canonical GPT-2 small IOI circuit heads from Wang et al. (2022), Figure 2 / Section 3.
PUBLISHED_IOI_HEADS: dict[str, tuple[tuple[int, int], ...]] = {
    "name_movers": ((9, 9), (9, 6), (10, 0)),
    "backup_name_movers": ((10, 10), (10, 6), (10, 2), (11, 2), (9, 0), (11, 9), (10, 1), (9, 7)),
    "negative_name_movers": ((10, 7), (11, 10)),
    "s_inhibition": ((7, 3), (7, 9), (8, 6), (8, 10)),
    "induction": ((5, 5), (5, 8), (5, 9), (6, 9)),
    "previous_token": ((2, 2), (4, 11)),
    "duplicate_token": ((0, 1), (0, 10), (3, 0)),
}

# Canonical GPT-2 small Induction & Previous-Token heads (Olsson et al., 2022; ACDC).
PUBLISHED_INDUCTION_HEADS: dict[str, tuple[tuple[int, int], ...]] = {
    "induction_heads": ((5, 5), (5, 1), (5, 8), (5, 9), (6, 9), (7, 10), (7, 2)),
    "previous_token_heads": ((2, 2), (4, 11), (0, 1)),
}


def _pairs_to_indices(topology: UnitTopology, pairs: tuple[tuple[int, int], ...]) -> set[int]:
    return {topology.to_flat_index(layer, head) for layer, head in pairs}


def evaluate_gpt2_calibration(
    topology: UnitTopology,
    induction_s1: Stage1Candidates,
    induction_s2: Stage2VerificationReport,
    ioi_s1: Stage1Candidates,
    ioi_s2: Stage2VerificationReport,
) -> dict[str, Any]:
    """Compare discovered ecological roles against published GPT-2 Induction and IOI circuits."""
    num_units = topology.num_units

    def active_ecology_set(s2: Stage2VerificationReport) -> set[int]:
        return {u for u, role in s2.role_by_unit.items() if role != "unused"}

    def keystone_or_guild_set(s2: Stage2VerificationReport) -> set[int]:
        return {u for u, role in s2.role_by_unit.items() if role in ("keystone", "backup_guild")}

    # 1. Induction calibration
    ind_active = active_ecology_set(induction_s2)
    ind_kg = keystone_or_guild_set(induction_s2)
    ind_pub_core = _pairs_to_indices(topology, PUBLISHED_INDUCTION_HEADS["induction_heads"])
    ind_pub_prev = _pairs_to_indices(topology, PUBLISHED_INDUCTION_HEADS["previous_token_heads"])
    ind_pub_all = ind_pub_core | ind_pub_prev

    ind_overlap_active = sorted(ind_active & ind_pub_all)
    ind_overlap_kg = sorted(ind_kg & ind_pub_all)
    # Hypergeometric p-value: P(X >= k) drawing |ind_active| from N=144 with |ind_pub_all| positives
    ind_pval = float(
        hypergeom.sf(len(ind_overlap_active) - 1, num_units, len(ind_pub_all), len(ind_active))
    )

    induction_breakdown: dict[str, Any] = {}
    for group_name, pairs in PUBLISHED_INDUCTION_HEADS.items():
        idxs = sorted(_pairs_to_indices(topology, pairs))
        induction_breakdown[group_name] = [
            {
                "head": topology.label(u),
                "role": induction_s2.role_by_unit[u],
                "guild_id": induction_s2.guild_id_by_unit.get(u),
                "in_minimal_skeleton": bool(induction_s1.minimal_working_mask[u] == 1),
                "solo_retention_a": float(induction_s1.solo_full_retentions[u]),
            }
            for u in idxs
        ]

    # 2. IOI calibration (positive circuit = all Wang et al. classes except negative_name_movers)
    ioi_active = active_ecology_set(ioi_s2)
    ioi_kg = keystone_or_guild_set(ioi_s2)
    ioi_positive_pairs: list[tuple[int, int]] = []
    for k_name, pairs in PUBLISHED_IOI_HEADS.items():
        if k_name != "negative_name_movers":
            ioi_positive_pairs.extend(pairs)
    ioi_pub_pos = _pairs_to_indices(topology, tuple(ioi_positive_pairs))
    ioi_pub_neg = _pairs_to_indices(topology, PUBLISHED_IOI_HEADS["negative_name_movers"])

    ioi_overlap_active = sorted(ioi_active & ioi_pub_pos)
    ioi_overlap_kg = sorted(ioi_kg & ioi_pub_pos)
    ioi_pval = float(
        hypergeom.sf(len(ioi_overlap_active) - 1, num_units, len(ioi_pub_pos), len(ioi_active))
    )

    ioi_breakdown: dict[str, Any] = {}
    for group_name, pairs in PUBLISHED_IOI_HEADS.items():
        idxs = sorted(_pairs_to_indices(topology, pairs))
        ioi_breakdown[group_name] = [
            {
                "head": topology.label(u),
                "role": ioi_s2.role_by_unit[u],
                "guild_id": ioi_s2.guild_id_by_unit.get(u),
                "in_minimal_skeleton": bool(ioi_s1.minimal_working_mask[u] == 1),
                "solo_retention_a": float(ioi_s1.solo_full_retentions[u]),
            }
            for u in idxs
        ]

    return {
        "induction": {
            "published_count": len(ind_pub_all),
            "discovered_non_unused_count": len(ind_active),
            "discovered_keystone_or_guild_count": len(ind_kg),
            "recovered_in_non_unused": [topology.label(u) for u in ind_overlap_active],
            "recovered_in_keystone_or_guild": [topology.label(u) for u in ind_overlap_kg],
            "recall_non_unused": len(ind_overlap_active) / max(1, len(ind_pub_all)),
            "hypergeom_p_value": ind_pval,
            "by_published_class": induction_breakdown,
        },
        "ioi": {
            "published_positive_count": len(ioi_pub_pos),
            "discovered_non_unused_count": len(ioi_active),
            "discovered_keystone_or_guild_count": len(ioi_kg),
            "recovered_positive_in_non_unused": [topology.label(u) for u in ioi_overlap_active],
            "recovered_positive_in_keystone_or_guild": [topology.label(u) for u in ioi_overlap_kg],
            "negative_name_movers_roles": {
                topology.label(u): ioi_s2.role_by_unit[u] for u in sorted(ioi_pub_neg)
            },
            "recall_positive_non_unused": len(ioi_overlap_active) / max(1, len(ioi_pub_pos)),
            "hypergeom_p_value": ioi_pval,
            "by_published_class": ioi_breakdown,
        },
    }
