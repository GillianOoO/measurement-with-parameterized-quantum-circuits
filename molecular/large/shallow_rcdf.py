#!/usr/bin/env python3
"""Tensor-native optimizer for the standalone shallow-RC-DF algorithm.

Each spatial orbital rotation is parameterized directly as ``depth`` nearest-
neighbour Givens macro-layers.  A macro-layer applies its even bonds first and
its odd bonds second.  For every angle objective evaluation the complete set
of symmetric Z tensors is ridge-refitted exactly.  This variable-
projection implementation therefore optimizes the constrained shallow
objective itself; it never fits unrestricted RC-DF and truncates its circuit.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize


VERSION = "shallow-rcdf-even-odd-variable-projection-v2-overcomplete"


def givens_layout(m: int, depth: int) -> list[tuple[int, str, int, int]]:
    if m < 2 or depth < 1:
        raise ValueError("m >= 2 and depth >= 1 are required")
    layout: list[tuple[int, str, int, int]] = []
    for layer in range(depth):
        layout.extend((layer, "even", p, p + 1) for p in range(0, m - 1, 2))
        layout.extend((layer, "odd", p, p + 1) for p in range(1, m - 1, 2))
    if len(layout) != depth * (m - 1):
        raise RuntimeError("Nearest-neighbour even/odd layout has wrong size")
    return layout


def _givens(m: int, p: int, q: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    cosine = math.cos(theta)
    sine = math.sin(theta)
    gate = np.eye(m)
    derivative = np.zeros((m, m))
    gate[p, p] = cosine
    gate[p, q] = -sine
    gate[q, p] = sine
    gate[q, q] = cosine
    derivative[p, p] = -sine
    derivative[p, q] = -cosine
    derivative[q, p] = cosine
    derivative[q, q] = -sine
    return gate, derivative


def rotation_and_derivatives(
    angles: np.ndarray, m: int, depth: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return U and dU/dtheta for U=U_O^d U_E^d ... U_O^1 U_E^1."""
    values = np.asarray(angles, dtype=float).reshape(-1)
    layout = givens_layout(m, depth)
    if len(values) != len(layout):
        raise ValueError(f"Expected {len(layout)} angles, received {len(values)}")
    gates: list[np.ndarray] = []
    gate_derivatives: list[np.ndarray] = []
    for theta, (_, _, p, q) in zip(values, layout):
        gate, derivative = _givens(m, p, q, float(theta))
        gates.append(gate)
        gate_derivatives.append(derivative)

    prefixes = [np.eye(m)]
    for gate in gates:
        prefixes.append(gate @ prefixes[-1])
    rotation = prefixes[-1]

    derivatives: list[np.ndarray] = [np.empty_like(rotation) for _ in gates]
    left = np.eye(m)
    for index in range(len(gates) - 1, -1, -1):
        derivatives[index] = left @ gate_derivatives[index] @ prefixes[index]
        left = left @ gates[index]
    return rotation, np.asarray(derivatives)


def _xdf_initial(
    eri: np.ndarray, leaves: int, seed_key: str
) -> tuple[np.ndarray, np.ndarray]:
    m = eri.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(eri.reshape(m * m, m * m))
    nonzero_order = [
        int(index)
        for index in np.argsort(np.abs(eigenvalues))[::-1]
        if abs(eigenvalues[index]) > 1.0e-12
    ]
    # Use near-zero modes only for initialization of overcomplete ranks.
    remaining_order = [
        int(index)
        for index in np.argsort(np.abs(eigenvalues))[::-1]
        if int(index) not in set(nonzero_order)
    ]
    order = nonzero_order + remaining_order
    rotations = []
    outer_values = []
    for index in order[: min(leaves, len(order))]:
        matrix = eigenvectors[:, index].reshape(m, m)
        matrix = 0.5 * (matrix + matrix.T)
        _, unitary = np.linalg.eigh(matrix)
        for column in range(m):
            pivot = int(np.argmax(np.abs(unitary[:, column])))
            if unitary[pivot, column] < 0.0:
                unitary[:, column] *= - 1.0
        if np.linalg.det(unitary) < 0.0:
            unitary[:, -1] *= - 1.0
        rotations.append(unitary)
        outer_values.append(float(eigenvalues[index]))

    # Use the available DF modes cyclically for the single m=7, K=50 overflow.
    while len(rotations) < leaves:
        rotations.append(rotations[len(rotations) % len(order)].copy())
        outer_values.append(0.0)
    return np.asarray(rotations), np.asarray(outer_values)


def _stable_seed(seed_key: str, depth: int, leaf: int, start: int) -> int:
    payload = f"{VERSION}|{seed_key}|d{depth}|leaf{leaf}|start{start}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32)


def _fit_target_rotation(
    target: np.ndarray,
    depth: int,
    seed_key: str,
    leaf: int,
    maximum_iterations: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    m = target.shape[0]
    count = depth * (m - 1)

    def objective(values: np.ndarray):
        rotation, derivatives = rotation_and_derivatives(values, m, depth)
        delta = rotation - target
        value = 0.5 * float(np.vdot(delta, delta).real)
        gradient = np.asarray(
            [float(np.vdot(delta, derivative).real) for derivative in derivatives]
        )
        return value, gradient

    starts = [np.zeros(count)]
    rng = np.random.default_rng(_stable_seed(seed_key, depth, leaf, 1))
    starts.append(rng.uniform(-math.pi, math.pi, size=count))
    trials = []
    best = None
    for start_index, initial in enumerate(starts):
        result = minimize(
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-math.pi, math.pi)] * count,
            options={"maxiter": maximum_iterations, "ftol": 1.0e-13, "gtol": 1.0e-9},
        )
        record = {
            "start": start_index,
            "initial_objective": float(objective(initial)[0]),
            "final_objective": float(result.fun),
            "iterations": int(result.nit),
            "evaluations": int(result.nfev),
            "success": bool(result.success),
        }
        trials.append(record)
        key = (float(result.fun), start_index)
        if best is None or key < best[0]:
            best = (key, np.asarray(result.x), start_index)
    if best is None:
        raise RuntimeError("No shallow rotation initializer was produced")
    return best[1], {"winner_start": best[2], "trials": trials}


def optimize_shallow_rcdf(
    eri: np.ndarray,
    leaves: int,
    depth: int,
    rho: float,
    cycles: int,
    angle_steps: int,
    gradient_tolerance: float,
    seed_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit a depth-constrained shallow-RC-DF bank by variable projection."""
    tensor = np.asarray(eri, dtype=float)
    if tensor.ndim != 4 or len(set(tensor.shape)) != 1:
        raise ValueError("ERI must be a real m x m x m x m tensor")
    if leaves < 1 or depth not in (1, 2, 3):
        raise ValueError("leaves must be positive and depth must be 1, 2, or 3")
    if rho < 0.0 or cycles < 1 or angle_steps < 1:
        raise ValueError("rho must be nonnegative; cycles and angle_steps positive")
    m = tensor.shape[0]
    xdf_rotations, outer_values = _xdf_initial(tensor, leaves, seed_key)
    initializer_records = []
    angle_rows = []
    for leaf, target in enumerate(xdf_rotations):
        angles, record = _fit_target_rotation(
            target,
            depth,
            seed_key,
            leaf,
            maximum_iterations=max(20, 8 * angle_steps),
        )
        angle_rows.append(angles)
        initializer_records.append(record)
    angles = np.asarray(angle_rows, dtype=float)

    def evaluate(flat: np.ndarray):
        matrix = np.asarray(flat, dtype=float).reshape(leaves, depth * (m - 1))
        rotations = []
        derivative_banks = []
        for row in matrix:
            rotation, derivatives = rotation_and_derivatives(row, m, depth)
            rotations.append(rotation)
            derivative_banks.append(derivatives)
        rotations_array = np.asarray(rotations)
        tensors, fitted, objective, residual_sq, regularizer, solver = _solve_z(
            rotations_array, tensor, rho
        )
        residual = fitted - tensor
        gradient_rows = []
        for rotation, z, derivatives in zip(
            rotations_array, tensors, derivative_banks
        ):
            euclidean = 4.0 * np.einsum(
                "pqrs,qk,kl,rl,sl->pk",
                residual,
                rotation,
                z,
                rotation,
                rotation,
                optimize=True,
            )
            gradient_rows.append(
                [float(np.vdot(euclidean, derivative).real) for derivative in derivatives]
            )
        return (
            objective,
            np.asarray(gradient_rows).reshape(-1),
            rotations_array,
            tensors,
            fitted,
            residual_sq,
            regularizer,
            solver,
        )

    initial = evaluate(angles.reshape(-1))
    initial_objective = float(initial[0])
    history = []
    for cycle in range(cycles):
        def value_gradient(flat: np.ndarray):
            result = evaluate(flat)
            return float(result[0]), np.asarray(result[1])

        result = minimize(
            value_gradient,
            angles.reshape(-1),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-math.pi, math.pi)] * angles.size,
            options={
                "maxiter": angle_steps,
                "ftol": 1.0e-13,
                "gtol": gradient_tolerance,
                "maxls": 20,
            },
        )
        angles = np.asarray(result.x).reshape(angles.shape)
        current = evaluate(angles.reshape(-1))
        history.append(
            {
                "cycle": cycle + 1,
                "objective": float(current[0]),
                "eri_residual_frobenius": math.sqrt(max(float(current[5]), 0.0)),
                "regularizer": float(current[6]),
                "angle_gradient_norm": float(np.linalg.norm(current[1])),
                "optimizer_iterations": int(result.nit),
                "objective_evaluations": int(result.nfev),
                "success": bool(result.success),
                "message": str(result.message),
            }
        )
        if float(np.linalg.norm(current[1])) <= gradient_tolerance:
            break

    final = evaluate(angles.reshape(-1))
    rotations, tensors, fitted = final[2], final[3], final[4]
    layout = givens_layout(m, depth)
    angle_records = []
    for leaf, row in enumerate(angles):
        angle_records.append(
            {
                "leaf": leaf,
                "flat_angles": row.tolist(),
                "gates": [
                    {
                        "layer": layer + 1,
                        "sublayer": sublayer,
                        "p": p,
                        "q": q,
                        "theta": float(theta),
                    }
                    for theta, (layer, sublayer, p, q) in zip(row, layout)
                ],
            }
        )
    audit = {
        "version": VERSION,
        "method": "joint shallow-angle/Z variable projection",
        "depth": depth,
        "leaves": leaves,
        "rho": rho,
        "cycles_requested": cycles,
        "angle_steps_per_cycle": angle_steps,
        "cycles_completed": len(history),
        "initial_objective": initial_objective,
        "final_objective": float(final[0]),
        "final_eri_residual_frobenius": math.sqrt(max(float(final[5]), 0.0)),
        "final_regularizer": float(final[6]),
        "final_angle_gradient_norm": float(np.linalg.norm(final[1])),
        "z_solver": final[7],
        "gradient_tolerance": gradient_tolerance,
        "spatial_angles_per_leaf": depth * (m - 1),
        "logical_spin_givens_per_leaf": 2 * depth * (m - 1),
        "native_givens_depth_per_leaf": 2 * depth,
        # A real fermionic Givens rotation is exactly an XX+YY rotation up to
        # one-qubit phases and has a two-CNOT decomposition.  The alpha and
        # beta spin chains therefore contain 4*d_R*(m-1) CNOTs in total, while
        # their disjoint gates run in parallel at CNOT depth 4*d_R.
        "logical_cnot_count_per_leaf": 4 * depth * (m - 1),
        "logical_cnot_depth_per_leaf": 4 * depth,
        "outer_xdf_eigenvalues": outer_values.tolist(),
        "xdf_used_only_for_shallow_angle_initialization": True,
        "unrestricted_rotation_truncation_used": False,
        "initializer_records": initializer_records,
        "angle_records": angle_records,
        "history": history,
    }
    return rotations, tensors, fitted, audit


def _solve_z(rotations, eri, rho):
    # Compress the eightfold-symmetric ERI with isometric svec(svec) maps.
    # Preserve *both* the tensor Frobenius distance and the Z regularizer.
    k, m, _ = rotations.shape
    i, j = np.triu_indices(m)
    scale = np.where(i == j, 1., np.sqrt(2.))
    a, b = np.triu_indices(len(i))
    w = np.where(a == b, 1., np.sqrt(2.))
    g = eri[i[a], j[a], i[b], j[b]] * scale[a] * scale[b] * w
    p = rotations[:, i, :] * rotations[:, j, :] * scale[None, :, None]
    # The input and output tensor spaces each carry a symmetric index pair.
    v = np.einsum('tak,tal->takl', p[:, a], p[:, b], optimize=True)
    v += v.swapaxes(-1, -2).copy()
    A = ((v[:, :, i, j] * scale[None, None, :] * 0.5).transpose(1, 0, 2).reshape(len(a), -1) * w[:, None])
    dual = A.shape[0] < A.shape[1]
    matrix = A @ A.T if dual else A.T @ A
    matrix.flat[::len(matrix) + 1] += 2 * rho
    sol = la.solve(matrix, g if dual else A.T @ g, assume_a='pos', check_finite=False)
    coef = A.T @ sol if dual else sol
    z = np.zeros((k, m, m))
    z[:, i, j] = z[:, j, i] = coef.reshape(k, -1) / scale
    fitted = np.einsum('tpk,tqk,tkl,trl,tsl->pqrs', rotations, rotations, z, rotations, rotations, optimize=True)
    sq = float(np.sum((fitted - eri)**2))
    reg = float(rho * np.sum(z * z))
    return z, fitted, .5 * sq + reg, sq, reg, 'svec-dual' if dual else 'svec-primal'
