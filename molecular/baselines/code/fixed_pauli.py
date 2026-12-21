"""Fixed Pauli. Extracted from compare_fixed_shot_lih_baselines.py."""

from __future__ import annotations


import math
from typing import Any
import numpy as np

def dense_to_pauli(dense: np.ndarray, threshold: float):
    dense = np.asarray(dense, dtype=np.complex128)
    hermiticity_error = float(np.linalg.norm(dense - dense.conj().T, "fro"))
    if hermiticity_error > 1.0e-10:
        raise RuntimeError(
            f"Dense Hamiltonian is not Hermitian: Frobenius error {hermiticity_error}"
        )
    dense = 0.5 * (dense + dense.conj().T)
    num_qubits = int(round(math.log2(dense.shape[0])))
    if dense.shape != (1 << num_qubits, 1 << num_qubits):
        raise ValueError(f"Invalid dense Hamiltonian shape {dense.shape}")
    local_paulis = np.asarray(
        [
            [[1, 0], [0, 1]],
            [[0, 1], [1, 0]],
            [[0, -1j], [1j, 0]],
            [[1, 0], [0, -1]],
        ],
        dtype=np.complex128,
    )
    local_transform = np.transpose(local_paulis, (0, 2, 1)) / 2.0
    dense_tensor = dense.reshape((2,) * (2 * num_qubits))
    dense_subscripts = list(range(2 * num_qubits))
    arguments: list[Any] = [dense_tensor, dense_subscripts]
    output_subscripts = []
    for site in range(num_qubits):
        pauli_axis = 2 * num_qubits + site
        arguments.extend(
            [local_transform, [pauli_axis, site, num_qubits + site]]
        )
        output_subscripts.append(pauli_axis)
    coefficients = np.einsum(*arguments, output_subscripts, optimize="greedy")
    max_imaginary = float(np.max(np.abs(coefficients.imag)))
    if max_imaginary > 1.0e-9:
        raise RuntimeError(f"Pauli coefficients are complex: {max_imaginary}")
    coefficients = coefficients.real
    full_pauli_norm_sq = float((1 << num_qubits) * np.sum(coefficients**2))
    dense_norm_sq = float(np.linalg.norm(dense, "fro") ** 2)
    active_indices = np.argwhere(np.abs(coefficients) > threshold)
    observables = np.asarray(active_indices, dtype=np.int8)
    weights = np.asarray(
        [coefficients[tuple(index)] for index in active_indices], dtype=float
    )
    identity = np.all(observables == 0, axis=1)
    if np.count_nonzero(identity) != 1:
        raise RuntimeError("Expected exactly one retained identity Pauli term")
    reconstructed = np.zeros_like(dense)
    for observable, weight in zip(observables, weights):
        matrix = local_paulis[int(observable[0])]
        for pauli in observable[1:]:
            matrix = np.kron(matrix, local_paulis[int(pauli)])
        reconstructed += weight * matrix
    reconstruction_error = float(np.linalg.norm(dense - reconstructed, "fro"))
    audit = {
        "number_qubits": num_qubits,
        "threshold_hartree": threshold,
        "retained_terms_including_identity": int(len(observables)),
        "maximum_imaginary_coefficient": max_imaginary,
        "input_hermiticity_frobenius_error_hartree": hermiticity_error,
        "retained_pauli_dense_reconstruction_frobenius_error_hartree": reconstruction_error,
        "dense_frobenius_norm_squared": dense_norm_sq,
        "complete_pauli_frobenius_norm_squared": full_pauli_norm_sq,
        "norm_squared_difference_before_threshold": full_pauli_norm_sq
        - dense_norm_sq,
    }
    return observables[~identity], weights[~identity], float(weights[identity][0]), audit

def minimum_one_probability_schedule(
    settings: np.ndarray, probabilities: np.ndarray, shots: int
) -> tuple[np.ndarray, np.ndarray]:
    """Use every positive-probability OGM basis once, then largest remainder."""
    active = np.flatnonzero(probabilities > 1.0e-15)
    if shots < len(active):
        raise ValueError(
            f"OGM needs at least {len(active)} shots for minimum-one allocation, got {shots}"
        )
    normalized = probabilities[active] / np.sum(probabilities[active])
    remaining = shots - len(active)
    raw = remaining * normalized
    extra = np.floor(raw).astype(np.int64)
    deficit = int(remaining - np.sum(extra))
    if deficit:
        order = np.argsort(-(raw - extra), kind="stable")
        extra[order[:deficit]] += 1
    counts = np.zeros(len(settings), dtype=np.int64)
    counts[active] = 1 + extra
    schedule = np.repeat(settings, counts, axis=0).astype(np.int8, copy=False)
    if len(schedule) != shots:
        raise RuntimeError(f"OGM allocation produced {len(schedule)} of {shots} shots")
    schedule[schedule == 0] = 3
    return schedule, counts

def analytic_fixed_schedule(
    legacy,
    schedule: np.ndarray,
    observables: np.ndarray,
    weights: np.ndarray,
    offset: float,
    cache,
) -> dict[str, Any]:
    pattern_counts = legacy.packed_hit_patterns(schedule, observables)
    hit_counts = np.zeros(len(observables), dtype=np.int64)
    selected_by_pattern: dict[bytes, np.ndarray] = {}
    for key, count in pattern_counts.items():
        selected = legacy.unpack_pattern(key, len(observables))
        selected_by_pattern[key] = selected
        hit_counts[selected] += count

    mean = float(offset)
    variance = 0.0
    for key, count in pattern_counts.items():
        if not np.any(selected_by_pattern[key]):
            continue
        indices, probabilities, signs = cache.get(key)
        coefficients = weights[indices] / hit_counts[indices]
        category_energy = signs @ coefficients
        pattern_mean = float(probabilities @ category_energy)
        pattern_second = float(probabilities @ (category_energy**2))
        mean += count * pattern_mean
        variance += count * max(pattern_second - pattern_mean**2, 0.0)
    return {
        "mean_energy": mean,
        "sampling_variance": float(variance),
        "hit_counts": hit_counts,
        "distinct_hit_patterns": int(len(pattern_counts)),
    }
