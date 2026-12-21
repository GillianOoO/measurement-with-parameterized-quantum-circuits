"""Fc Circuit. Extracted from traditional_cm_depth.py."""

from __future__ import annotations


from typing import Sequence
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Clifford, Pauli

BASIS_GATES = ("rz", "sx", "x", "cx")

DEFAULT_SEED = 20260828

def label_to_masks(label: str) -> tuple[int, int]:
    """Return X/Z masks; bit i corresponds to label character i."""
    x_mask = 0
    z_mask = 0
    for i, char in enumerate(label):
        bit = 1 << i
        if char in "XY":
            x_mask |= bit
        if char in "YZ":
            z_mask |= bit
    return x_mask, z_mask

def label_to_vec(label: str) -> np.ndarray:
    """Private-repository convention: [x(label order), z(label order)]."""
    x_mask, z_mask = label_to_masks(label)
    n_qubits = len(label)
    x = np.fromiter(((x_mask >> i) & 1 for i in range(n_qubits)), np.uint8)
    z = np.fromiter(((z_mask >> i) & 1 for i in range(n_qubits)), np.uint8)
    return np.concatenate((x, z))

def vec_to_label(vec: np.ndarray) -> str:
    n_qubits = len(vec) // 2
    chars: list[str] = []
    for x, z in zip(vec[:n_qubits], vec[n_qubits:]):
        chars.append({(0, 0): "I", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}[(int(x), int(z))])
    return "".join(chars)

def symplectic_product_vec(vec1: np.ndarray, vec2: np.ndarray) -> int:
    n_qubits = len(vec1) // 2
    x1, z1 = vec1[:n_qubits], vec1[n_qubits:]
    x2, z2 = vec2[:n_qubits], vec2[n_qubits:]
    return int((np.dot(x1, z2) + np.dot(z1, x2)) & 1)

def column_echelon(matrix: np.ndarray) -> np.ndarray:
    """Exact port of the private branch's GF(2) column-echelon helper."""
    if matrix.size == 0 or matrix.shape[1] == 0:
        return np.zeros((matrix.shape[0], 0), dtype=np.uint8)
    work = matrix.copy().astype(np.uint8)
    n_rows, n_cols = work.shape
    pivot_rows: list[int] = []
    independent_cols: list[int] = []
    for col in range(n_cols):
        pivot = next(
            (row for row in range(n_rows) if row not in pivot_rows and work[row, col]),
            None,
        )
        if pivot is None:
            continue
        for other_col in range(n_cols):
            if other_col != col and work[pivot, other_col]:
                work[:, other_col] ^= work[:, col]
        pivot_rows.append(pivot)
        independent_cols.append(col)
    if not independent_cols:
        return np.zeros((n_rows, 0), dtype=np.uint8)
    return work[:, independent_cols]

def kernel_basis(matrix: np.ndarray) -> np.ndarray:
    """Exact port of the private branch's GF(2) kernel helper."""
    m, n = matrix.shape
    augmented = np.vstack((matrix, np.eye(n, dtype=np.uint8)))
    pivots: set[int] = set()
    for row in range(m):
        pivot_col = next(
            (col for col in range(n) if col not in pivots and augmented[row, col]),
            None,
        )
        if pivot_col is not None:
            pivots.add(pivot_col)
            for col in range(n):
                if col != pivot_col and augmented[row, col]:
                    augmented[:, col] ^= augmented[:, pivot_col]
    kernel_cols = [col for col in range(n) if col not in pivots]
    return augmented[m:, kernel_cols]

def complete_commuting_basis(labels: Sequence[str]) -> list[str]:
    """Port of private ``find_basis``: retain inputs then complete to n."""
    if not labels:
        return []
    n_qubits = len(labels[0])
    input_vecs = [label_to_vec(label) for label in labels]
    current: list[np.ndarray] = []
    for vec in input_vecs:
        if len(current) >= n_qubits:
            break
        if all(symplectic_product_vec(vec, basis_vec) == 0 for basis_vec in current):
            if not current:
                if np.any(vec):
                    current.append(vec)
            else:
                test = np.column_stack(current + [vec])
                if column_echelon(test).shape[1] > len(current):
                    current.append(vec)
    actual_rank = len(current)
    while len(current) < n_qubits:
        constraint = np.zeros((len(current), 2 * n_qubits), dtype=np.uint8)
        for row, basis_vec in enumerate(current):
            constraint[row, :n_qubits] = basis_vec[n_qubits:]
            constraint[row, n_qubits:] = basis_vec[:n_qubits]
        candidates = kernel_basis(constraint)
        found = False
        for col in range(candidates.shape[1]):
            candidate = candidates[:, col]
            test = np.column_stack(current + [candidate])
            if column_echelon(test).shape[1] > len(current):
                current.append(candidate)
                found = True
                break
        if not found:
            raise RuntimeError(
                f"Could not complete commuting basis (rank {actual_rank}, size {len(current)})"
            )
    for i, first in enumerate(current):
        for second in current[i + 1 :]:
            if symplectic_product_vec(first, second):
                raise AssertionError("Completed measurement basis is not commuting")
    if column_echelon(np.column_stack(current)).shape[1] != n_qubits:
        raise AssertionError("Completed measurement basis is not full rank")
    return [vec_to_label(vec) for vec in current]

def tau_sigma(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Port of private ``TauSigma``; returns adjusted Tau and Sigma."""
    tau = matrix.copy().astype(np.uint8)
    sigma = np.zeros_like(tau)
    n_qubits = tau.shape[0] // 2
    n_cols = tau.shape[1]
    for target in range(n_cols):
        found = False
        for qubit in range(n_qubits):
            x = int(tau[qubit, target])
            z = int(tau[qubit + n_qubits, target])
            if not (x or z):
                continue
            if sigma[qubit, :target].any() or sigma[qubit + n_qubits, :target].any():
                continue
            if (x, z) == (1, 0):
                sigma[qubit + n_qubits, target] = 1
            else:  # Z or Y is paired with X.
                sigma[qubit, target] = 1
            found = True
            break
        if not found:
            raise RuntimeError(f"TauSigma could not choose sigma column {target}")
        for previous in range(target):
            if symplectic_product_vec(sigma[:, target], tau[:, previous]):
                sigma[:, target] ^= sigma[:, previous]
        for later in range(target + 1, n_cols):
            if symplectic_product_vec(sigma[:, target], tau[:, later]):
                tau[:, later] ^= tau[:, target]
    for i in range(n_cols):
        for j in range(n_cols):
            expected = int(i == j)
            actual = symplectic_product_vec(sigma[:, i], tau[:, j])
            if actual != expected:
                raise AssertionError(
                    f"TauSigma duality failure at ({i}, {j}): {actual} != {expected}"
                )
            if symplectic_product_vec(tau[:, i], tau[:, j]):
                raise AssertionError("Tau columns do not commute")
            if symplectic_product_vec(sigma[:, i], sigma[:, j]):
                raise AssertionError("Sigma columns do not commute")
    return tau, sigma

def append_pauli_exponential(circuit: QuantumCircuit, label: str) -> None:
    """Append exp(+i*pi*P/4), matching private ``constructVi``."""
    n_qubits = len(label)
    active: list[int] = []
    for index, char in enumerate(label):
        qubit = n_qubits - 1 - index
        if char == "I":
            continue
        active.append(qubit)
        if char == "X":
            circuit.h(qubit)
        elif char == "Y":
            circuit.sdg(qubit)
            circuit.h(qubit)
    if not active:
        return
    target = active[-1]
    controls = active[:-1]
    for control in controls:
        circuit.cx(control, target)
    circuit.sdg(target)
    for control in reversed(controls):
        circuit.cx(control, target)
    for index, char in enumerate(label):
        qubit = n_qubits - 1 - index
        if char == "X":
            circuit.h(qubit)
        elif char == "Y":
            circuit.h(qubit)
            circuit.s(qubit)

def build_expanded_yen_circuit(complete_basis: Sequence[str]) -> QuantumCircuit:
    n_qubits = len(complete_basis[0])
    matrix = np.column_stack([label_to_vec(label) for label in complete_basis])
    tau, sigma = tau_sigma(matrix)
    circuit = QuantumCircuit(n_qubits)
    for column in range(matrix.shape[1]):
        tau_label = vec_to_label(tau[:, column])
        sigma_label = vec_to_label(sigma[:, column])
        # Right-to-left operator order: sigma, tau, sigma in circuit time.
        append_pauli_exponential(circuit, sigma_label)
        append_pauli_exponential(circuit, tau_label)
        append_pauli_exponential(circuit, sigma_label)
    return circuit

def pauli_axis(pauli: Pauli, qubit: int) -> str:
    x = bool(pauli.x[qubit])
    z = bool(pauli.z[qubit])
    return {(False, False): "I", (True, False): "X", (True, True): "Y", (False, True): "Z"}[(x, z)]

def local_qwc_diagonalizer(
    core_clifford: Clifford, complete_basis: Sequence[str]
) -> QuantumCircuit:
    """Rotate the QWC Sigma image to Z; this adds no two-qubit gates."""
    n_qubits = len(complete_basis[0])
    images = [Pauli(label).evolve(core_clifford, frame="s") for label in complete_basis]
    axes: list[str] = []
    for qubit in range(n_qubits):
        nonidentity = {pauli_axis(image, qubit) for image in images} - {"I"}
        if len(nonidentity) > 1:
            raise AssertionError(
                f"TauSigma image is not qubit-wise commuting at qubit {qubit}: {nonidentity}"
            )
        axes.append(next(iter(nonidentity), "I"))
    local = QuantumCircuit(n_qubits)
    for qubit, axis in enumerate(axes):
        if axis == "X":
            local.h(qubit)
        elif axis == "Y":
            local.sdg(qubit)
            local.h(qubit)
    return local

def two_qubit_depth(circuit: QuantumCircuit) -> int:
    value = circuit.depth(
        filter_function=lambda instruction: instruction.operation.num_qubits == 2
    )
    return int(value or 0)

def two_qubit_count(circuit: QuantumCircuit) -> int:
    return sum(
        1 for instruction in circuit.data if instruction.operation.num_qubits == 2
    )

def circuit_metrics(circuit: QuantumCircuit) -> dict[str, int]:
    return {
        "total_depth": int(circuit.depth() or 0),
        "two_qubit_depth": two_qubit_depth(circuit),
        "two_qubit_count": two_qubit_count(circuit),
        "gate_count": int(circuit.size()),
    }
