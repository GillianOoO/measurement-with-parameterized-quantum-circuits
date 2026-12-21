"""Fc Grouping. Extracted from traditional_cm_error_eval.py."""

from __future__ import annotations


import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence
import numpy as np

VERSION = "full-commuting-fc-ima-nature-2023-v3"

COEFFICIENT_TOLERANCE = 1.0e-14

RANGE_TOLERANCE = 1.0e-14

AMPLITUDE_TOLERANCE = 1.0e-12

DEFAULT_BUDGETS = (1300, 1600, 2000, 2400, 3000)

DEFAULT_IMA_CYCLES = 10

IMA_VARIANCE_FLOOR = 1.0e-8

@dataclass(frozen=True)
class PauliTerm:
    source_row: int
    label: str
    coefficient: float
    xmask: int
    zmask: int
    y_count: int

def stable_seed(*parts: Any) -> int:
    raw = "|".join([VERSION, *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % (2**32)

def label_to_masks(label: str) -> tuple[int, int, int]:
    """Map site0-to-siteN-1 label to little-endian integer masks.

    Dense MPS flattening uses site 0 as the most-significant tensor-product
    index, hence site q maps to integer bit n - 1 - q.
    """
    n = len(label)
    xmask = 0
    zmask = 0
    y_count = 0
    for site, letter in enumerate(label):
        bit = 1 << (n - 1 - site)
        if letter in ("X", "Y"):
            xmask |= bit
        if letter in ("Z", "Y"):
            zmask |= bit
        if letter == "Y":
            y_count += 1
        if letter not in "IXYZ":
            raise ValueError(f"Invalid Pauli letter {letter!r} in {label!r}")
    return xmask, zmask, y_count

def fully_commutes(left: PauliTerm, right: PauliTerm) -> bool:
    parity = (
        (left.xmask & right.zmask).bit_count()
        + (left.zmask & right.xmask).bit_count()
    ) & 1
    return parity == 0

def load_pauli_terms(path: Path) -> tuple[list[PauliTerm], float, dict[str, Any]]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    if not rows:
        raise ValueError(f"Empty Pauli CSV: {path}")
    label_key = "full_label_site0_to_siteNminus1"
    identity = 0.0
    terms: list[PauliTerm] = []
    imaginary_values: list[float] = []
    discarded = 0
    n = len(rows[0][label_key])
    for source_row, row in enumerate(rows, start=2):
        label = row[label_key].strip()
        if len(label) != n:
            raise ValueError(f"Inconsistent Pauli length at row {source_row}")
        real = float(row["coefficient_real_hartree"])
        imag = float(row["coefficient_imag_hartree"])
        imaginary_values.append(imag)
        if set(label) <= {"I"}:
            identity += real
            continue
        if abs(real) <= COEFFICIENT_TOLERANCE:
            discarded += 1
            continue
        xmask, zmask, y_count = label_to_masks(label)
        terms.append(PauliTerm(source_row, label, real, xmask, zmask, y_count))
    audit = {
        "csv_rows": len(rows),
        "number_qubits": n,
        "retained_nonidentity_terms": len(terms),
        "discarded_nonidentity_real_below_tolerance": discarded,
        "coefficient_tolerance_hartree": COEFFICIENT_TOLERANCE,
        "identity_offset_hartree": identity,
        "discarded_imaginary_coefficient_max_abs_hartree": float(
            np.max(np.abs(imaginary_values))
        ),
        "discarded_imaginary_coefficient_l2_hartree": float(
            np.linalg.norm(imaginary_values)
        ),
        "hermitian_projection": "retain real coefficients, matching existing s-RCDF input loader",
    }
    return terms, identity, audit

def sorted_insertion_fc(terms: Sequence[PauliTerm]) -> list[list[PauliTerm]]:
    """Coefficient-sorted non-overlapping SI used only to initialize IMA."""
    ordered = sorted(terms, key=lambda item: (-abs(item.coefficient), item.source_row))
    groups: list[list[PauliTerm]] = []
    for term in ordered:
        for group in groups:
            if all(fully_commutes(term, other) for other in group):
                group.append(term)
                break
        else:
            groups.append([term])
    if sum(map(len, groups)) != len(terms):
        raise AssertionError("Disjoint grouping lost or duplicated terms")
    if len({term.source_row for group in groups for term in group}) != len(terms):
        raise AssertionError("A Pauli CSV row appears in more than one group")
    for index, group in enumerate(groups):
        for i, left in enumerate(group):
            if not all(fully_commutes(left, right) for right in group[i + 1 :]):
                raise AssertionError(f"Group {index} is not fully commuting")
    return groups

def extended_sorted_insertion_fc(
    terms: Sequence[PauliTerm],
) -> tuple[list[list[PauliTerm]], list[set[int]]]:
    """Nature-2023 extended SI with overlap (``order='pi'`` semantics).

    This is a dependency-free, row-stable mirror of
    ``ToBW/utils/grouping_utils.py::greedy_grouping_with_overlap``.  Each
    iteration first builds the next maximal SI group from unassigned terms,
    then inserts every previously assigned term that commutes with the whole
    new group.  ``seed_rows[g]`` records the newly assigned (ordinary-SI)
    members of group ``g`` for provenance.
    """
    remaining = sorted(
        terms, key=lambda item: (-abs(item.coefficient), item.source_row)
    )
    previously_grouped: list[PauliTerm] = []
    groups: list[list[PauliTerm]] = []
    seed_rows: list[set[int]] = []
    while remaining:
        group: list[PauliTerm] = []
        selected_indices: list[int] = []
        for index, term in enumerate(remaining):
            if all(fully_commutes(term, other) for other in group):
                group.append(term)
                selected_indices.append(index)
        seeds = {remaining[index].source_row for index in selected_indices}
        for term in previously_grouped:
            if all(fully_commutes(term, other) for other in group):
                group.append(term)
        groups.append(group)
        seed_rows.append(seeds)
        # Supplementary Note 1 appends P* in the order in which the new P_alpha
        # was assembled.  The historical ToBW code accidentally reversed this
        # order while popping list indices; preserve the paper order here.
        selected_terms = [remaining[index] for index in selected_indices]
        selected_set = set(selected_indices)
        remaining = [
            term for index, term in enumerate(remaining) if index not in selected_set
        ]
        previously_grouped.extend(selected_terms)

    expected_rows = {term.source_row for term in terms}
    seeded_rows = set().union(*seed_rows)
    if seeded_rows != expected_rows or sum(map(len, seed_rows)) != len(terms):
        raise AssertionError("Extended SI seeds did not partition the Hamiltonian")
    for group_index, group in enumerate(groups):
        if len({term.source_row for term in group}) != len(group):
            raise AssertionError(f"Extended SI group {group_index} has a duplicate")
        for index, left in enumerate(group):
            if not all(fully_commutes(left, right) for right in group[index + 1 :]):
                raise AssertionError(f"Extended SI group {group_index} is not FC")
    return groups, seed_rows

def pauli_memberships(
    groups: Sequence[Sequence[PauliTerm]],
) -> dict[int, tuple[int, ...]]:
    memberships: dict[int, list[int]] = {}
    for group_index, group in enumerate(groups):
        for term in group:
            memberships.setdefault(term.source_row, []).append(group_index)
    return {row: tuple(indices) for row, indices in memberships.items()}

def load_dense_mps(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as payload:
        arrays = [np.asarray(payload[key]) for key in sorted(payload.files)]
    value = arrays[0][0, :, :]
    for array in arrays[1:]:
        value = np.tensordot(value, array, axes=(-1, 0))
    state = np.asarray(value[..., 0], dtype=np.complex128).reshape(-1)
    raw_norm = float(np.linalg.norm(state))
    state /= raw_norm
    support = np.flatnonzero(np.abs(state) > AMPLITUDE_TOLERANCE)
    discarded_probability = max(
        float(1.0 - np.sum(np.abs(state[support]) ** 2)), 0.0
    )
    sparse = np.zeros_like(state)
    sparse[support] = state[support]
    sparse /= np.linalg.norm(sparse)
    audit = {
        "tensor_count": len(arrays),
        "tensor_shapes": [list(array.shape) for array in arrays],
        "max_mps_bond": max(max(array.shape[0], array.shape[2]) for array in arrays),
        "dense_dimension": len(state),
        "raw_mps_norm": raw_norm,
        "amplitude_support_tolerance": AMPLITUDE_TOLERANCE,
        "retained_support_size": len(support),
        "discarded_probability_before_sparse_renormalization": discarded_probability,
    }
    if discarded_probability > 1.0e-18:
        raise RuntimeError(
            f"Sparse support cutoff discards probability {discarded_probability:.3e}"
        )
    return sparse, audit

def parity_table(n: int) -> np.ndarray:
    table = np.zeros(1 << n, dtype=np.int8)
    for value in range(1, 1 << n):
        table[value] = table[value >> 1] ^ (value & 1)
    return table

def group_moments_sparse(
    group: Sequence[PauliTerm],
    state: np.ndarray,
    support: np.ndarray,
    parity: np.ndarray,
) -> tuple[float, float, float]:
    """Return exact mean, variance and ||H_g psi||^2.

    The state is sparse in a fixed particle/spin sector (1,225 amplitudes for
    BeH2 and 14,400 for N2).  Every Pauli maps that support bijectively, so the
    exact group action costs O(group_size * support_size), not O(2^n) per term.
    """
    amplitudes = state[support]
    acted = np.zeros_like(state)
    for term in group:
        signs = 1 - 2 * parity[np.bitwise_and(support, term.zmask)]
        targets = np.bitwise_xor(support, term.xmask)
        acted[targets] += (
            term.coefficient * (1j ** term.y_count) * signs * amplitudes
        )
    mean_complex = np.vdot(amplitudes, acted[support])
    norm_squared = float(np.vdot(acted, acted).real)
    if abs(mean_complex.imag) > 5.0e-10:
        raise RuntimeError(f"Non-real group mean {mean_complex}")
    mean = float(mean_complex.real)
    raw_variance = norm_squared - mean * mean
    if raw_variance < -5.0e-10:
        raise RuntimeError(f"Negative group variance {raw_variance}")
    return mean, max(raw_variance, 0.0), norm_squared

def largest_remainder_allocation(
    total_shots: int, weights: Sequence[float], active_mask: np.ndarray | None = None
) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    active = weights > RANGE_TOLERANCE if active_mask is None else np.asarray(active_mask, dtype=bool)
    active_indices = np.flatnonzero(active)
    if total_shots < len(active_indices):
        raise ValueError(
            f"T={total_shots} is smaller than {len(active_indices)} nonconstant groups"
        )
    allocation = np.zeros(len(weights), dtype=np.int64)
    if not len(active_indices):
        return allocation
    allocation[active_indices] = 1
    remaining = total_shots - len(active_indices)
    if remaining:
        active_weights = weights[active]
        if float(np.sum(active_weights)) <= 0.0:
            active_weights = np.ones_like(active_weights)
        quotas = remaining * active_weights / float(np.sum(active_weights))
        floors = np.floor(quotas).astype(np.int64)
        allocation[active_indices] += floors
        leftover = remaining - int(np.sum(floors))
        order = np.lexsort((active_indices, -(quotas - floors)))
        allocation[active_indices[order[:leftover]]] += 1
    if int(np.sum(allocation)) != total_shots:
        raise AssertionError("Integer allocation did not conserve shots")
    if np.any(allocation[active] < 1):
        raise AssertionError("An active group received no shot")
    return allocation

def redistributed_fragments(
    groups: Sequence[Sequence[PauliTerm]],
    group_measurements: Sequence[float],
    memberships: dict[int, tuple[int, ...]],
) -> tuple[list[list[PauliTerm]], dict[int, float]]:
    """Eq. (22) fragments and Eq. (16) pooled counts/proportions ``M_j``."""
    measurement = np.asarray(group_measurements, dtype=float)
    if measurement.shape != (len(groups),) or np.any(measurement <= 0.0):
        raise ValueError("Every overlapping FC group needs a positive allocation")
    pooled = {
        row: float(np.sum(measurement[list(group_indices)]))
        for row, group_indices in memberships.items()
    }
    fragments: list[list[PauliTerm]] = []
    for group_index, group in enumerate(groups):
        fragment: list[PauliTerm] = []
        for term in group:
            split = term.coefficient * measurement[group_index] / pooled[term.source_row]
            fragment.append(
                PauliTerm(
                    term.source_row,
                    term.label,
                    split,
                    term.xmask,
                    term.zmask,
                    term.y_count,
                )
            )
        fragments.append(fragment)
    return fragments, pooled

def pooled_estimator_variance(
    groups: Sequence[Sequence[PauliTerm]],
    group_measurements: Sequence[float],
    memberships: dict[int, tuple[int, ...]],
    state: np.ndarray,
    support: np.ndarray,
    parity: np.ndarray,
) -> tuple[float, np.ndarray, dict[int, float], float]:
    """Exact Eq. (17) variance using the equivalent Eq. (22) fragments."""
    measurement = np.asarray(group_measurements, dtype=float)
    fragments, pooled = redistributed_fragments(groups, measurement, memberships)
    fragment_variances = np.zeros(len(groups), dtype=float)
    reconstructed_mean = 0.0
    for group_index, fragment in enumerate(fragments):
        mean, variance, _ = group_moments_sparse(fragment, state, support, parity)
        reconstructed_mean += mean
        fragment_variances[group_index] = variance
    total = float(np.sum(fragment_variances / measurement))
    if total < -5.0e-10:
        raise RuntimeError(f"Negative pooled estimator variance {total}")
    return max(total, 0.0), fragment_variances, pooled, reconstructed_mean

def variance_proportions(
    variances: Sequence[float], variance_floor: float = IMA_VARIANCE_FLOOR
) -> np.ndarray:
    """Nature/ToBW allocation ``m_g proportional sqrt(Var(A_g))``.

    ``run_ima.py`` initializes from ``measurement_utils``, which uses the
    exact nonnegative SI variances without a floor.  Subsequent IMA updates
    use ``cov_dict_utils`` and its ``1e-8`` numerical variance floor.
    """
    values = np.asarray(variances, dtype=float)
    weights = np.sqrt(np.maximum(values, variance_floor))
    if not float(np.sum(weights)) > 0.0:
        raise RuntimeError("All FC fragment allocation weights vanished")
    return weights / float(np.sum(weights))

def optimize_fc_ima(
    nonoverlap_groups: Sequence[Sequence[PauliTerm]],
    overlap_groups: Sequence[Sequence[PauliTerm]],
    state: np.ndarray,
    support: np.ndarray,
    parity: np.ndarray,
    cycles: int = DEFAULT_IMA_CYCLES,
) -> tuple[
    np.ndarray,
    list[dict[str, Any]],
    list[np.ndarray],
    dict[int, tuple[int, ...]],
]:
    """Eqs. (19)--(22), selecting the lowest exact variance over all cycles."""
    if len(nonoverlap_groups) != len(overlap_groups):
        raise AssertionError("Extended SI must preserve the ordinary-SI group count")
    initial_variances = []
    for group in nonoverlap_groups:
        _, variance, _ = group_moments_sparse(group, state, support, parity)
        initial_variances.append(variance)
    allocation = variance_proportions(initial_variances, variance_floor=0.0)
    memberships = pauli_memberships(overlap_groups)
    cycle_rows: list[dict[str, Any]] = []
    allocations: list[np.ndarray] = []
    for cycle in range(cycles + 1):
        variance, fragment_variances, pooled, reconstructed_mean = (
            pooled_estimator_variance(
                overlap_groups,
                allocation,
                memberships,
                state,
                support,
                parity,
            )
        )
        allocations.append(allocation.copy())
        cycle_rows.append(
            {
                "cycle": cycle,
                "continuous_variance_coefficient_hartree2_shots": variance,
                "continuous_rmse_coefficient_hartree_sqrt_shots": math.sqrt(variance),
                "minimum_group_fraction": float(np.min(allocation)),
                "maximum_group_fraction": float(np.max(allocation)),
                "sum_group_fractions": float(np.sum(allocation)),
                "minimum_pooled_pauli_fraction": float(min(pooled.values())),
                "maximum_pooled_pauli_fraction": float(max(pooled.values())),
                "reconstructed_nonidentity_mean_hartree": reconstructed_mean,
            }
        )
        if cycle < cycles:
            allocation = variance_proportions(fragment_variances)
    selected_cycle = min(
        range(len(cycle_rows)),
        key=lambda index: cycle_rows[index][
            "continuous_variance_coefficient_hartree2_shots"
        ],
    )
    for row in cycle_rows:
        row["selected_lowest_variance_cycle"] = row["cycle"] == selected_cycle
    return allocations[selected_cycle], cycle_rows, allocations, memberships
