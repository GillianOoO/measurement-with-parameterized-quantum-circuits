"""Validated greedy exact-fill shallow one-body completion used by SRDD."""

from __future__ import annotations

import numpy as np
from .srdd_tensor import rotation_and_derivatives


def symmetric_vector(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    i, j = np.triu_indices(values.shape[0])
    return values[i, j] * np.where(i == j, 1.0, np.sqrt(2.0))


def collector_dictionary(rotations: np.ndarray) -> np.ndarray:
    bank = np.asarray(rotations, dtype=float)
    columns = []
    for rotation in bank:
        for orbital in range(rotation.shape[1]):
            vector = rotation[:, orbital]
            columns.append(symmetric_vector(np.outer(vector, vector)))
    dimension = bank.shape[1] * (bank.shape[1] + 1) // 2
    return np.column_stack(columns) if columns else np.empty((dimension, 0))


def collector_matrix(rotations: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Materialize ``sum_t R_t diag(eta_t) R_t.T`` for equality audits."""
    bank = np.asarray(rotations, dtype=float)
    eta = np.asarray(coefficients, dtype=float)
    if bank.ndim != 3 or eta.shape != (len(bank), bank.shape[1]):
        raise ValueError("collector coefficients do not match the rotation bank")
    return np.einsum("tpi,ti,tqi->pq", bank, eta, bank, optimize=True)


def dictionary_diagnostics(
    design: np.ndarray, rcond: float
) -> tuple[int, float, np.ndarray]:
    """Return numerical rank, retained condition number, and singular values."""
    if rcond <= 0.0:
        raise ValueError("rcond must be positive")
    singular_values = np.linalg.svd(
        np.asarray(design, dtype=float), compute_uv=False
    )
    if singular_values.size == 0 or singular_values[0] == 0.0:
        return 0, float("inf"), singular_values
    threshold = float(rcond) * singular_values[0]
    rank = int(np.count_nonzero(singular_values > threshold))
    condition = (
        float(singular_values[0] / singular_values[rank - 1])
        if rank
        else float("inf")
    )
    return rank, condition, singular_values


def equality_project(
    vector: np.ndarray,
    design: np.ndarray,
    target: np.ndarray,
    rcond: float = 1.0e-13,
) -> np.ndarray:
    """Project coefficients onto ``design @ vector = target``."""
    values = np.asarray(vector, dtype=float)
    residual = np.asarray(target, dtype=float) - design @ values
    if not np.any(residual):
        return values.copy()
    correction = np.linalg.lstsq(design, residual, rcond=rcond)[0]
    return np.asarray(values + correction)


def greedy_exact_fill(
    design: np.ndarray,
    target: np.ndarray,
    source_columns: int,
    greedy_extra_coefficients: np.ndarray,
    equality_tolerance: float,
) -> tuple[np.ndarray, float]:
    """Keep greedy extra coefficients and fill the remainder with source columns."""
    if source_columns < 0 or source_columns > design.shape[1]:
        raise ValueError("invalid source-column boundary")
    vector = np.zeros(design.shape[1], dtype=float)
    extra = np.asarray(greedy_extra_coefficients, dtype=float).reshape(-1)
    if len(extra) != design.shape[1] - source_columns:
        raise ValueError("greedy extra coefficients do not match dictionary columns")
    vector[source_columns:] = extra
    remaining = target - design[:, source_columns:] @ extra
    source_fill = np.linalg.lstsq(
        design[:, :source_columns], remaining, rcond=equality_tolerance
    )[0]
    source_residual = float(
        np.linalg.norm(design[:, :source_columns] @ source_fill - remaining)
        / max(float(np.linalg.norm(target)), 1.0)
    )
    vector[:source_columns] = source_fill
    if source_residual > equality_tolerance:
        vector = equality_project(vector, design, target, equality_tolerance)
    return vector, source_residual



def exact_shallow_collector(source_rotations, collector, depth, *, tolerance=1e-10):
    """SI VII.E for two spatial orbitals. A single Givens can diagonalize C."""
    c = (collector + collector.T) / 2
    if c.shape != (2, 2) or depth not in (1, 2):
        raise ValueError("This specialization is for the random benchmark only")
    # A Jacobi angle maximizes the diagonal Frobenius norm. No iteration
    # or full-row-rank condition is necessary. For diagonal C use identity.
    angle = 0.0 if c[0, 1] == 0 else 0.5 * np.arctan2(2*c[0, 1], c[0, 0]-c[1, 1])
    angles = np.zeros(depth)
    angles[0] = angle
    extra, _ = rotation_and_derivatives(angles, 2, depth)
    bank = np.concatenate((source_rotations, extra[None]), axis=0)
    a, b = collector_dictionary(bank), symmetric_vector(c)
    rank, condition, singular = dictionary_diagnostics(a, tolerance)
    best = np.linalg.lstsq(a, b, rcond=tolerance)[0]
    norm = max(1.0, np.linalg.norm(b))
    residual = np.linalg.norm(a @ best - b) / norm
    if residual > tolerance:
        raise RuntimeError("Numerically infeasible single Jacobi cover")
    greedy = np.diag(extra.T @ c @ extra)
    coeff, _ = greedy_exact_fill(a, b, 2*len(source_rotations), greedy, tolerance)
    coeff = equality_project(coeff, a, b, tolerance).reshape(len(bank), 2)
    error = np.linalg.norm(collector_matrix(bank, coeff)-c, 'fro') / norm
    if error > tolerance:
        raise RuntimeError("Failed to materialize Jacobi cover")
    return bank, coeff, dict(extra_rotation_count=1, depth=depth,
        angles=angles.tolist(), coefficients=coeff.tolist(), dictionary_rank=rank,
        singular_values=singular.tolist(), least_squares_residual=float(residual),
        matrix_relative_reconstruction_residual=float(error),
        exact_zero_target=bool(np.count_nonzero(c)==0))
