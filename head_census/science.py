"""Pure NumPy mathematical operators for mask descriptors, genetic operators, and guild statistics.

Follows evorlab's conventions: pure NumPy functions, explicit ``rng: np.random.Generator``
wherever randomness is used, zero global random state.
"""

from __future__ import annotations

import numpy as np


def validate_binary_mask(mask: np.ndarray, num_units: int) -> np.ndarray:
    """Validate and return a 1D ``int8`` binary mask of length ``num_units`` in {0, 1}."""
    arr = np.asarray(mask)
    if arr.ndim != 1 or arr.shape[0] != num_units:
        raise ValueError(f"Expected 1D mask of length {num_units}, got shape {arr.shape}.")
    if arr.dtype == np.bool_:
        return arr.astype(np.int8)
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("Mask entries must be strictly binary (0 or 1).")
    return arr.astype(np.int8, copy=False)


def active_count(mask: np.ndarray) -> int:
    """Number of active units: ``sum_i m_i``."""
    return int(np.sum(mask))


def depth_center(mask: np.ndarray, unit_layers: np.ndarray, num_layers: int) -> float:
    """Normalized mean layer index of active units in ``[0, 1]`` (``0.5`` when no unit is active).

    Formula:
        ``depth_center(m) = (1 / |m|) * sum_{i : m_i = 1} layer(i) / max(L - 1, 1)``
    """
    total = int(np.sum(mask))
    if total == 0 or num_layers <= 1:
        return 0.5 if total == 0 else 0.0
    denom = float(num_layers - 1)
    active_layers = unit_layers[mask.astype(bool)]
    return float(np.mean(active_layers) / denom)


def layer_entropy(mask: np.ndarray, unit_layers: np.ndarray, num_layers: int) -> float:
    """Normalized Shannon entropy across layers in ``[0, 1]`` for active units."""
    total = int(np.sum(mask))
    if total == 0 or num_layers <= 1:
        return 0.0
    counts = np.bincount(unit_layers[mask.astype(bool)], minlength=num_layers).astype(np.float64)
    probs = counts[counts > 0] / float(total)
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(entropy / np.log(float(num_layers)))


def count_bin_index(count: int, num_units: int, num_count_bins: int) -> int:
    """Map active count ``0..num_units`` to bin ``0..num_count_bins - 1``."""
    if not 0 <= count <= num_units:
        raise ValueError(f"count {count} outside [0, {num_units}]")
    if num_count_bins <= 0:
        raise ValueError(f"num_count_bins must be >= 1, got {num_count_bins}")
    if num_count_bins == num_units + 1:
        return int(count)
    scaled = int(np.floor((count / float(num_units + 1)) * num_count_bins))
    return min(max(scaled, 0), num_count_bins - 1)


def depth_bin_index(depth: float, num_depth_bins: int) -> int:
    """Map normalized depth center ``[0.0, 1.0]`` to bin ``0..num_depth_bins - 1``."""
    if num_depth_bins <= 0:
        raise ValueError(f"num_depth_bins must be >= 1, got {num_depth_bins}")
    clipped = min(max(float(depth), 0.0), 1.0)
    if clipped >= 1.0:
        return num_depth_bins - 1
    return int(np.floor(clipped * num_depth_bins))


def sample_stratified_random_masks(
    num_masks: int,
    num_units: int,
    rng: np.random.Generator,
    *,
    min_active: int = 0,
    max_active: int | None = None,
    clamped_off: np.ndarray | None = None,
) -> np.ndarray:
    """Sample binary masks with active counts drawn uniformly over ``[min_active, max_active]``.

    Unlike fixed ``p=0.5`` Bernoulli sampling (which concentrates tightly around ``N/2``),
    stratified active-count sampling explores every sparsity level fairly.
    """
    clamp_mask = np.zeros(num_units, dtype=bool)
    if clamped_off is not None:
        clamp_mask[np.asarray(clamped_off, dtype=np.int64)] = True
    available = np.flatnonzero(~clamp_mask)
    hi = len(available) if max_active is None else min(int(max_active), len(available))
    lo = min(max(int(min_active), 0), hi)

    out = np.zeros((num_masks, num_units), dtype=np.int8)
    counts = rng.integers(lo, hi + 1, size=num_masks)
    for row_idx, k in enumerate(counts):
        if k > 0:
            chosen = rng.choice(available, size=int(k), replace=False)
            out[row_idx, chosen] = 1
    return out


def uniform_crossover_binary(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    *,
    clamped_off: np.ndarray | None = None,
) -> np.ndarray:
    """Bitwise uniform crossover between two binary masks, enforcing any ``clamped_off`` indices."""
    choose_a = rng.random(parent_a.shape[0]) < 0.5
    child = np.where(choose_a, parent_a, parent_b).astype(np.int8)
    if clamped_off is not None and len(clamped_off) > 0:
        child[np.asarray(clamped_off, dtype=np.int64)] = 0
    return child


def asymmetric_bitflip_mutate(
    mask: np.ndarray,
    p_off: float,
    p_on: float,
    rng: np.random.Generator,
    *,
    clamped_off: np.ndarray | None = None,
) -> np.ndarray:
    """Mutate active bits ``1 -> 0`` with ``p_off`` and inactive bits ``0 -> 1`` with ``p_on``.

    Guarantees at least 1 bit flips whenever ``p_off > 0`` or ``p_on > 0`` and mutable units exist,
    so evolutionary evaluations are never wasted on duplicate unmutated clones.
    """
    child = np.asarray(mask, dtype=np.int8).copy()
    num_units = child.shape[0]
    clamp_bool = np.zeros(num_units, dtype=bool)
    if clamped_off is not None and len(clamped_off) > 0:
        clamp_bool[np.asarray(clamped_off, dtype=np.int64)] = True
        child[clamp_bool] = 0

    draws = rng.random(num_units)
    active = (child == 1) & (~clamp_bool)
    inactive = (child == 0) & (~clamp_bool)
    flip_off = active & (draws < p_off)
    flip_on = inactive & (draws < p_on)
    flipped = flip_off | flip_on

    if not np.any(flipped) and (p_off > 0.0 or p_on > 0.0):
        candidates = np.flatnonzero(
            (active if p_off > 0 else False) | (inactive if p_on > 0 else False)
        )
        if candidates.size > 0:
            idx = int(rng.choice(candidates))
            child[idx] = np.int8(1 - child[idx])
    else:
        child[flip_off] = 0
        child[flip_on] = 1

    if np.any(clamp_bool):
        child[clamp_bool] = 0
    return child


def guild_synergy(joint_drop: float, solo_drops: np.ndarray) -> float:
    """Super-additive ablation synergy: ``Delta(G) - sum_{g in G} Delta({g})``.

    Positive values mean guild members cushion one another when dropped individually,
    collapsing far beyond linear additivity only when the full guild is knocked out together.
    """
    return float(joint_drop - float(np.sum(solo_drops)))


def z_score_against_control(effect: float, controls: np.ndarray) -> float:
    """Standardized effect size ``(effect - mean(controls)) / std(controls, ddof=1)``."""
    arr = np.asarray(controls, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    return float((effect - mean) / max(sd, 1e-9))
