"""Covariance. Extracted from build_state_dependent_variance.py."""

from __future__ import annotations

FULLSPACE_CASES={'BeH2':{'electrons':6}, 'N2':{'electrons':14}}
SELECTED_ROOT=None

from collections import Counter
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Iterable
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize

FULLSPACE_BUDGETS = (1300, 1600, 2000, 2400, 3000)

GEOMETRIES = {
    "H4": "linear R=1.20 A, STO-3G CAS(4e,4o), 8 qubits",
    "H6": "linear R=3.40 A, STO-3G CAS(4e,4o), 8 qubits",
    "LiH": "R=1.50 A, STO-3G CAS(2e,4o), 8 qubits",
    "BeH2": "linear Be-H=1.33376 A, full STO-3G (6e,7o), 14 qubits",
    "N2": "R=2.25 A, full STO-3G (14e,10o), 20 qubits",
}

PAULI_CODE = {"I": 0, "X": 1, "Y": 2, "Z": 3}

OGM_ITERATION_GUARD = 100_000

DERAND_ALGORITHM_ID = "qwc-seeded-huang2021-appendix-c-c8-c11-stable-delta-v1"

def dense_mps(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        arrays = [np.asarray(payload[key]) for key in sorted(payload.files)]
    value = arrays[0][0, :, :]
    for array in arrays[1:]:
        value = np.tensordot(value, array, axes=(-1, 0))
    state = np.asarray(value[..., 0], dtype=np.complex128).reshape(-1)
    state /= np.linalg.norm(state)
    pivot = state[int(np.argmax(np.abs(state)))]
    if abs(pivot):
        state *= np.exp(-1.0j * np.angle(pivot))
    return state

def particle_sector_indices(n: int, electrons: int) -> np.ndarray:
    if n % 2 or electrons % 2:
        raise ValueError("Blocked-spin sector requires even n and electron count")
    m = n // 2
    nalpha = electrons // 2
    low_mask = (1 << m) - 1
    return np.fromiter(
        (
            index
            for index in range(1 << n)
            if (index >> m).bit_count() == nalpha
            and (index & low_mask).bit_count() == nalpha
        ),
        dtype=np.int64,
    )

def project_state(state: np.ndarray, sector_indices: np.ndarray) -> tuple[np.ndarray, float]:
    outside = np.ones(len(state), dtype=bool)
    outside[sector_indices] = False
    leakage_norm = float(np.linalg.norm(state[outside]))
    projected = np.zeros_like(state)
    projected[sector_indices] = state[sector_indices]
    retained = float(np.vdot(projected, projected).real)
    if retained <= 0:
        raise ValueError("State has zero norm in the declared physical sector")
    projected /= math.sqrt(retained)
    return projected, leakage_norm

def load_fullspace_case(molecule: str) -> dict[str, Any]:
    spec = FULLSPACE_CASES[molecule]
    directory = SELECTED_ROOT / str(spec["directory"])
    pauli_path = directory / "hamiltonian_pauli_blocked_spin.csv"
    metadata_path = directory / "metadata.json"
    state_path = directory / "ground_state_mps_blocked_spin.npz"
    # Match the archived full-space runner byte-for-byte here.  Its schedules
    # are sensitive to floating-point tie breaking in SG/Derand, and pandas'
    # CSV parser can differ by one ulp from Python's scalar ``float`` parser.
    # Reusing the original parser is therefore part of exact schedule replay.
    frame = pd.read_csv(pauli_path)
    labels = frame["full_label_site0_to_siteNminus1"].astype(str).tolist()
    observables_all = np.asarray(
        [[PAULI_CODE[item] for item in label] for label in labels], dtype=np.int8
    )
    weights_all = frame["coefficient_real_hartree"].to_numpy(dtype=float)
    identity = np.all(observables_all == 0, axis=1)
    if int(identity.sum()) != 1:
        raise ValueError(f"{molecule}: expected exactly one identity term")
    keep = (~identity) & (np.abs(weights_all) > 1.0e-14)
    observables = observables_all[keep]
    weights = weights_all[keep]
    offset = float(weights_all[identity][0])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    state = dense_mps(state_path)
    sector = particle_sector_indices(observables.shape[1], int(spec["electrons"]))
    state, leakage = project_state(state, sector)
    return {
        "name": molecule,
        "n": observables.shape[1],
        "observables": observables,
        "weights": weights,
        "offset": offset,
        "state": state,
        "sector_indices": sector,
        "sector_leakage_norm": leakage,
        "exact_energy": float(metadata["fci_ground_energy_hartree"]),
        "saved_term_means": None,
        "input_paths": [pauli_path, metadata_path, state_path],
    }

def counter_from_rows(rows: np.ndarray) -> Counter[tuple[int, ...]]:
    return Counter(tuple(map(int, row)) for row in np.asarray(rows, dtype=np.int8))

def sorted_insertion_cover(
    observables: np.ndarray, weights: np.ndarray, legacy
) -> np.ndarray:
    groups: list[np.ndarray] = []
    for index in np.argsort(-np.abs(weights), kind="stable"):
        term = observables[index]
        for setting in groups:
            if np.all((term == 0) | (setting == 0) | (term == setting)):
                mask = (setting == 0) & (term != 0)
                setting[mask] = term[mask]
                break
        else:
            groups.append(term.copy())
    result = np.asarray(groups, dtype=np.int8)
    result[result == 0] = 3
    hits = legacy.hit_matrix(observables, result)
    if np.any(hits.sum(axis=1) == 0):
        raise RuntimeError("Sorted-insertion QWC cover is incomplete")
    return result

def unique_settings(rows: Iterable[np.ndarray]) -> np.ndarray:
    seen: dict[tuple[int, ...], np.ndarray] = {}
    for row in rows:
        key = tuple(map(int, row))
        seen.setdefault(key, np.asarray(row, dtype=np.int8))
    return np.asarray(list(seen.values()), dtype=np.int8)

def sparse_hit_matrix(observables: np.ndarray, settings: np.ndarray, legacy) -> sp.csc_matrix:
    row_indices: list[int] = []
    column_indices: list[int] = []
    for column, setting in enumerate(settings):
        hit = np.flatnonzero(legacy.setting_hits(observables, setting))
        row_indices.extend(hit.tolist())
        column_indices.extend([column] * len(hit))
    matrix = sp.csc_matrix(
        (np.ones(len(row_indices)), (row_indices, column_indices)),
        shape=(len(observables), len(settings)),
    )
    if np.any(np.asarray(matrix.sum(axis=1)).reshape(-1) == 0):
        raise RuntimeError("OGM candidate bank is incomplete")
    return matrix

def optimize_ogm(weights: np.ndarray, coverage: sp.csc_matrix) -> tuple[np.ndarray, dict[str, Any]]:
    weights_sq = weights**2
    initial = np.asarray(np.abs(weights) @ coverage).reshape(-1)
    initial = np.maximum(initial, 1.0e-12)
    initial /= initial.sum()

    def value_gradient(logits: np.ndarray):
        shifted = logits - np.max(logits)
        exponential = np.exp(shifted)
        probabilities = exponential / exponential.sum()
        chi = np.maximum(np.asarray(coverage @ probabilities).reshape(-1), 1.0e-14)
        value = float(np.sum(weights_sq / chi))
        gradient_probability = -np.asarray(
            coverage.T @ (weights_sq / chi**2)
        ).reshape(-1)
        gradient = probabilities * (
            gradient_probability - float(gradient_probability @ probabilities)
        )
        return value, gradient

    result = minimize(
        value_gradient,
        np.log(initial),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": OGM_ITERATION_GUARD,
            "maxfun": 500_000,
            "ftol": 1.0e-13,
            "gtol": 1.0e-8,
            "maxls": 100,
        },
    )
    shifted = np.asarray(result.x) - np.max(result.x)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum()
    audit = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "objective": float(result.fun),
        "candidate_count": int(coverage.shape[1]),
        "nonzero_probability_count": int(np.count_nonzero(probabilities > 1.0e-12)),
    }
    if not result.success:
        raise RuntimeError(f"OGM optimization failed: {audit}")
    return probabilities, audit

def largest_remainder_counts(total: int, probabilities: np.ndarray) -> np.ndarray:
    quotas = total * probabilities
    counts = np.floor(quotas).astype(np.int64)
    missing = total - int(counts.sum())
    if missing:
        order = np.argsort(-(quotas - counts), kind="stable")
        counts[order[:missing]] += 1
    return counts

def generate_fullspace_schedules(
    case: dict[str, Any], legacy
) -> tuple[dict[str, dict[int, Counter]], dict[str, Any]]:
    observables = case["observables"]
    weights = case["weights"]
    maximum = max(FULLSPACE_BUDGETS)
    core = sorted_insertion_cover(observables, weights, legacy)
    sg_raw = legacy.vectorized_shadow_grouping_schedule(observables, weights, maximum)
    core_hits = legacy.hit_matrix(observables, core).sum(axis=1).astype(np.int64)
    derand_raw, derand_generator_audit = legacy.vectorized_derandomization_schedule(
        observables,
        weights,
        maximum,
        initial_hits=core_hits,
        return_audit=True,
    )
    sg_raw[sg_raw == 0] = 3
    derand_raw[derand_raw == 0] = 3
    bank = unique_settings(itertools.chain(core, sg_raw, derand_raw))
    coverage = sparse_hit_matrix(observables, bank, legacy)
    probabilities, optimizer_audit = optimize_ogm(weights, coverage)
    index = {tuple(map(int, row)): i for i, row in enumerate(bank)}
    core_indices = np.asarray(
        [index[tuple(map(int, row))] for row in core], dtype=np.int64
    )
    output: dict[str, dict[int, Counter]] = {"OGM": {}, "SG": {}, "Derand": {}}
    for total in FULLSPACE_BUDGETS:
        remainder = total - len(core)
        if remainder < 0:
            raise ValueError(f"T={total} is smaller than the common QWC cover")
        for method, raw in (("SG", sg_raw), ("Derand", derand_raw)):
            counter = counter_from_rows(core)
            counter.update(tuple(map(int, row)) for row in raw[:remainder])
            output[method][total] = counter
        counts = largest_remainder_counts(remainder, probabilities)
        counts[core_indices] += 1
        output["OGM"][total] = Counter(
            {
                tuple(map(int, bank[i])): int(count)
                for i, count in enumerate(counts)
                if count
            }
        )
    audit = {
        "common_QWC_cover_size": len(core),
        "SG_raw_unique_at_max_T": len(np.unique(sg_raw, axis=0)),
        "Derand_raw_unique_at_max_T": len(np.unique(derand_raw, axis=0)),
        "Derand_algorithm_id": DERAND_ALGORITHM_ID,
        "Derand_cover_seed_min_hits": int(np.min(core_hits)),
        "Derand_cover_seed_max_hits": int(np.max(core_hits)),
        "Derand_generator_audit": derand_generator_audit.as_dict(),
        "OGM_candidate_bank_size": len(bank),
        "OGM_optimization": optimizer_audit,
    }
    return output, audit

def encode_paulis(observables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = observables.shape[1]
    powers = np.asarray([1 << (n - 1 - site) for site in range(n)], dtype=np.uint64)
    x_masks = np.sum(
        (((observables == 1) | (observables == 2)).astype(np.uint64) * powers),
        axis=1,
        dtype=np.uint64,
    )
    z_masks = np.sum(
        (((observables == 2) | (observables == 3)).astype(np.uint64) * powers),
        axis=1,
        dtype=np.uint64,
    )
    return x_masks, z_masks

def all_unique_settings(schedules: dict[str, dict[int, Counter]]) -> list[tuple[int, ...]]:
    return sorted(
        set().union(
            *(set(counter) for method in schedules.values() for counter in method.values())
        )
    )

def setting_hit_cache(
    observables: np.ndarray,
    settings: Iterable[tuple[int, ...]],
    legacy,
) -> dict[tuple[int, ...], np.ndarray]:
    return {
        setting: np.flatnonzero(
            legacy.setting_hits(observables, np.asarray(setting, dtype=np.int8))
        )
        for setting in settings
    }

def collect_moment_keys(
    x_masks: np.ndarray,
    z_masks: np.ndarray,
    hit_cache: dict[tuple[int, ...], np.ndarray],
    n: int,
) -> np.ndarray:
    keys = set(
        map(
            int,
            (x_masks << np.uint64(n)) | z_masks,
        )
    )
    for hit in hit_cache.values():
        for position, left in enumerate(hit):
            right = hit[position:]
            products = (
                ((x_masks[left] ^ x_masks[right]) << np.uint64(n))
                | (z_masks[left] ^ z_masks[right])
            )
            keys.update(map(int, products))
    output = np.fromiter(keys, dtype=np.uint64, count=len(keys))
    output.sort()
    return output

def fwht(values: np.ndarray) -> np.ndarray:
    output = np.asarray(values).copy()
    width = 1
    while width < output.size:
        view = output.reshape(-1, 2, width)
        left = view[:, 0, :].copy()
        right = view[:, 1, :].copy()
        view[:, 0, :] = left + right
        view[:, 1, :] = left - right
        width *= 2
    return output

def evaluate_moments(
    state: np.ndarray,
    sector_indices: np.ndarray,
    keys: np.ndarray,
    n: int,
    label: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    start_time = time.time()
    dimension = 1 << n
    if state.size != dimension:
        raise ValueError(f"{label}: state dimension mismatch")
    state = np.asarray(state, dtype=np.complex128)
    state /= np.linalg.norm(state)
    use_real = float(np.max(np.abs(state.imag))) < 2.0e-11
    working_state = state.real if use_real else state
    parity = np.fromiter(
        ((index.bit_count() & 1) for index in range(dimension)),
        dtype=np.int8,
        count=dimension,
    )
    x_values = keys >> np.uint64(n)
    z_values = keys & np.uint64(dimension - 1)
    unique_x, starts, counts = np.unique(
        x_values, return_index=True, return_counts=True
    )
    moments = np.empty(len(keys), dtype=float)
    max_direct_elements = 4_000_000
    fwht_threshold = 16 * dimension
    fwht_groups = 0
    direct_groups = 0
    maximum_imaginary = 0.0
    support = np.asarray(sector_indices, dtype=np.uint64)
    for group_number, (x_value, begin, count) in enumerate(
        zip(unique_x, starts, counts), 1
    ):
        end = int(begin + count)
        z_group = z_values[begin:end]
        targets = support ^ x_value
        base = np.conjugate(working_state[targets]) * working_state[support]
        valid = np.abs(base) > 1.0e-30
        indices = support[valid]
        base = base[valid]
        if len(indices) == 0:
            raw = np.zeros(len(z_group), dtype=np.complex128)
        elif len(indices) * len(z_group) > fwht_threshold:
            vector = np.zeros(dimension, dtype=base.dtype)
            vector[indices] = base
            raw = fwht(vector)[z_group.astype(np.int64)]
            fwht_groups += 1
        else:
            raw = np.empty(len(z_group), dtype=np.result_type(base.dtype, np.float64))
            block = max(1, min(len(z_group), max_direct_elements // len(indices)))
            for first in range(0, len(z_group), block):
                selected = z_group[first : first + block]
                masked = np.bitwise_and(indices[:, None], selected[None, :])
                signs = 1.0 - 2.0 * parity[masked]
                raw[first : first + len(selected)] = base @ signs
            direct_groups += 1
        phases = np.fromiter(
            (1.0j ** (int(x_value & z).bit_count()) for z in z_group),
            dtype=np.complex128,
            count=len(z_group),
        )
        complex_moments = np.asarray(raw, dtype=np.complex128) * phases
        if len(complex_moments):
            maximum_imaginary = max(
                maximum_imaginary, float(np.max(np.abs(complex_moments.imag)))
            )
        moments[begin:end] = complex_moments.real
        if group_number % 500 == 0 or group_number == len(unique_x):
            print(
                f"[{label}] state moments {group_number}/{len(unique_x)} x-masks "
                f"({time.time() - start_time:.1f}s)",
                flush=True,
            )
    if maximum_imaginary > 2.0e-7:
        raise RuntimeError(
            f"{label}: material imaginary Pauli expectation {maximum_imaginary}"
        )
    return moments, {
        "requested_Pauli_moments": len(keys),
        "unique_x_masks": len(unique_x),
        "FWHT_groups": fwht_groups,
        "direct_groups": direct_groups,
        "maximum_discarded_imaginary_expectation": maximum_imaginary,
        "state_treated_as_real_after_global_phase": use_real,
        "elapsed_seconds": time.time() - start_time,
    }

def lookup_moments(
    table_keys: np.ndarray, table_values: np.ndarray, query: np.ndarray
) -> np.ndarray:
    positions = np.searchsorted(table_keys, query)
    in_range = positions < len(table_keys)
    if not np.all(in_range):
        raise KeyError("Moment table is missing a requested Pauli product")
    if np.any(table_keys[positions] != query):
        raise KeyError("Moment table is missing a requested Pauli product")
    return table_values[positions]

def build_covariance(
    case: dict[str, Any],
    x_masks: np.ndarray,
    z_masks: np.ndarray,
    hit_cache: dict[tuple[int, ...], np.ndarray],
    moment_keys: np.ndarray,
    moment_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    start_time = time.time()
    n = case["n"]
    observable_keys = (x_masks << np.uint64(n)) | z_masks
    means = lookup_moments(moment_keys, moment_values, observable_keys)
    number_terms = len(means)
    covariance = np.zeros((number_terms, number_terms), dtype=float)
    covariance[np.diag_indices(number_terms)] = np.maximum(1.0 - means**2, 0.0)
    settings = list(hit_cache.items())
    for setting_number, (_, hit) in enumerate(settings, 1):
        for position, left in enumerate(hit[:-1]):
            right = hit[position + 1 :]
            product_keys = (
                ((x_masks[left] ^ x_masks[right]) << np.uint64(n))
                | (z_masks[left] ^ z_masks[right])
            )
            products = lookup_moments(moment_keys, moment_values, product_keys)
            values = products - means[left] * means[right]
            covariance[left, right] = values
            covariance[right, left] = values
        if setting_number % 500 == 0 or setting_number == len(settings):
            print(
                f"[{case['name']}] covariance blocks {setting_number}/{len(settings)} "
                f"({time.time() - start_time:.1f}s)",
                flush=True,
            )
    saved = case.get("saved_term_means")
    saved_error = None
    if saved is not None:
        saved_error = float(np.max(np.abs(means - saved)))
        if saved_error > 5.0e-10:
            raise RuntimeError(
                f"{case['name']}: Pauli means differ from saved means by {saved_error}"
            )
    energy = float(case["offset"] + np.dot(case["weights"], means))
    energy_error = energy - float(case["exact_energy"])
    if abs(energy_error) > 8.0e-7:
        raise RuntimeError(
            f"{case['name']}: Pauli/state energy mismatch {energy_error} Ha"
        )
    return means, covariance, {
        "maximum_saved_term_mean_error": saved_error,
        "reconstructed_energy_hartree": energy,
        "energy_error_hartree": energy_error,
        "elapsed_seconds": time.time() - start_time,
    }

def analyze_fixed_schedule(
    case: dict[str, Any],
    counter: Counter,
    hit_cache: dict[tuple[int, ...], np.ndarray],
    means: np.ndarray,
    covariance: np.ndarray,
) -> dict[str, Any]:
    total = int(sum(counter.values()))
    hit_counts = np.zeros(len(means), dtype=np.int64)
    for setting, count in counter.items():
        hit_counts[hit_cache[setting]] += int(count)
    if np.any(hit_counts <= 0):
        raise RuntimeError(f"{case['name']}: fixed schedule has uncovered terms")
    coefficients = case["weights"] / hit_counts
    fixed_variance = 0.0
    conditional_mean_second = 0.0
    for setting, count in counter.items():
        hit = hit_cache[setting]
        local = coefficients[hit]
        block = covariance[np.ix_(hit, hit)]
        local_variance = float(local @ block @ local)
        if local_variance < -2.0e-9:
            raise RuntimeError(
                f"{case['name']}: negative conditional variance {local_variance}"
            )
        fixed_variance += int(count) * max(local_variance, 0.0)
        iid_conditional_mean = total * float(local @ means[hit])
        conditional_mean_second += int(count) / total * iid_conditional_mean**2
    target_nonidentity_mean = float(np.dot(case["weights"], means))
    between_basis = conditional_mean_second - target_nonidentity_mean**2
    if between_basis < -2.0e-7:
        raise RuntimeError(
            f"{case['name']}: negative iid between-basis variance {between_basis}"
        )
    between_basis = max(between_basis, 0.0)
    normalized_fixed = total * fixed_variance
    return {
        "estimator_variance_hartree2": fixed_variance,
        "T_times_fixed_variance_hartree2": normalized_fixed,
        "iid_between_basis_variance_hartree2": between_basis,
        "iid_empirical_distribution_one_shot_variance_hartree2": (
            normalized_fixed + between_basis
        ),
        "analytic_sampling_SE_hartree": math.sqrt(max(fixed_variance, 0.0)),
        "minimum_term_hits": int(hit_counts.min()),
        "covered_pauli_terms": int(np.count_nonzero(hit_counts)),
        "measurement_settings": len(counter),
    }

def analyze_pauli_case(
    case: dict[str, Any],
    schedules: dict[str, dict[int, Counter]],
    legacy,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.time()
    settings = all_unique_settings(schedules)
    hit_cache = setting_hit_cache(case["observables"], settings, legacy)
    x_masks, z_masks = encode_paulis(case["observables"])
    moment_keys = collect_moment_keys(x_masks, z_masks, hit_cache, case["n"])
    print(
        f"[{case['name']}] {len(settings)} bases, {len(moment_keys)} unique "
        "Pauli moments",
        flush=True,
    )
    moment_values, moment_audit = evaluate_moments(
        case["state"],
        case["sector_indices"],
        moment_keys,
        case["n"],
        case["name"],
    )
    means, covariance, covariance_audit = build_covariance(
        case, x_masks, z_masks, hit_cache, moment_keys, moment_values
    )
    rows: list[dict[str, Any]] = []
    for method in ("Derand", "OGM", "SG"):
        for total, counter in sorted(schedules[method].items()):
            result = analyze_fixed_schedule(case, counter, hit_cache, means, covariance)
            rows.append(
                {
                    "molecule": case["name"],
                    "geometry_and_representation": GEOMETRIES[case["name"]],
                    "qubits": case["n"],
                    "method": method,
                    "T_total_shots": total,
                    **result,
                    "signed_approximation_bias_hartree": 0.0,
                    "analytic_MSE_hartree2": result["estimator_variance_hartree2"],
                    "variance_protocol": "fixed Pauli schedule, pooled-hit estimator, conditioned on basis counts",
                    "source_status": "exact state-conditioned replay",
                }
            )
    return rows, {
        "molecule": case["name"],
        "qubits": case["n"],
        "nonidentity_Pauli_terms": len(case["weights"]),
        "unique_measurement_bases_across_methods_and_budgets": len(settings),
        "sector_state_leakage_norm_before_projection": case["sector_leakage_norm"],
        "moment_evaluation": moment_audit,
        "covariance_evaluation": covariance_audit,
        "elapsed_seconds": time.time() - started,
    }
