"""Fc Noise. Extracted from traditional_cm_noise_eval.py."""

from __future__ import annotations
import fc_grouping as error
import fc_circuit as depth
import math
from typing import Any, Iterable, Sequence
import numpy as np
import scipy.sparse as sp
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Clifford, Pauli

P_GRID = tuple(float(value) for value in np.linspace(0.0, 0.003, 10))

MOMENT_TOLERANCE = 2.0e-8

ANGLE_TOLERANCE = 2.0e-8

def qiskit_mask(pauli: Pauli, component: str) -> int:
    values = getattr(pauli, component)
    result = 0
    for qubit, value in enumerate(values):
        if bool(value):
            result |= 1 << qubit
    return result

def pauli_sign(pauli: Pauli) -> int:
    label = pauli.to_label()
    if label.startswith("-i") or label.startswith("i"):
        raise AssertionError(f"Hermitian Pauli acquired imaginary phase: {label}")
    return -1 if label.startswith("-") else 1

def compiled_operations(circuit: QuantumCircuit) -> list[tuple[str, tuple[int, ...], tuple[float, ...]]]:
    result: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = []
    for instruction in circuit.data:
        name = instruction.operation.name
        qubits = tuple(circuit.find_bit(bit).index for bit in instruction.qubits)
        params = tuple(float(value) for value in instruction.operation.params)
        result.append((name, qubits, params))
    return result

def attenuation_exponents(
    output_z_masks: np.ndarray,
    operations: Sequence[tuple[str, tuple[int, ...], tuple[float, ...]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reverse-propagate output Z Paulis and count active 2q channels.

    ``output_z_masks`` uses Qiskit's little-endian qubit bit order.  The
    returned X/Z masks describe U^dagger Z U.  Clifford phases are irrelevant
    to attenuation and are independently fixed by the verified output signs.
    """
    z = np.asarray(output_z_masks, dtype=np.uint64).copy()
    x = np.zeros_like(z)
    counts = np.zeros(len(z), dtype=np.int32)
    for name, qubits, params in reversed(operations):
        if name == "cx":
            if len(qubits) != 2:
                raise AssertionError("CX does not have two qubits")
            control, target = qubits
            support = np.uint64((1 << control) | (1 << target))
            counts += (((x | z) & support) != 0).astype(np.int32)
            # CX is self-adjoint: x_t <- x_t xor x_c, z_c <- z_c xor z_t.
            x ^= ((x >> np.uint64(control)) & np.uint64(1)) << np.uint64(target)
            z ^= ((z >> np.uint64(target)) & np.uint64(1)) << np.uint64(control)
        elif name == "rz":
            if len(qubits) != 1 or len(params) != 1:
                raise AssertionError("Unexpected RZ signature")
            quarter_turns = int(round(params[0] / (math.pi / 2.0)))
            residual = params[0] - quarter_turns * (math.pi / 2.0)
            if abs(residual) > ANGLE_TOLERANCE:
                raise RuntimeError(
                    f"Non-Clifford RZ angle {params[0]:.17g}; residual {residual:.3e}"
                )
            if quarter_turns & 1:
                qubit = qubits[0]
                z ^= ((x >> np.uint64(qubit)) & np.uint64(1)) << np.uint64(qubit)
        elif name in {"sx", "sxdg"}:
            if len(qubits) != 1:
                raise AssertionError(f"Unexpected {name} signature")
            qubit = qubits[0]
            x ^= ((z >> np.uint64(qubit)) & np.uint64(1)) << np.uint64(qubit)
        elif name in {"x", "y", "z", "id", "barrier"}:
            # Pauli gates only change phase.  Barriers and identity do nothing.
            continue
        elif name == "h":
            qubit = qubits[0]
            xb = (x >> np.uint64(qubit)) & np.uint64(1)
            zb = (z >> np.uint64(qubit)) & np.uint64(1)
            changed = xb ^ zb
            x ^= changed << np.uint64(qubit)
            z ^= changed << np.uint64(qubit)
        elif name in {"s", "sdg"}:
            qubit = qubits[0]
            z ^= ((x >> np.uint64(qubit)) & np.uint64(1)) << np.uint64(qubit)
        else:
            raise RuntimeError(
                f"Unsupported compiled operation {name!r}; exact Clifford audit stopped"
            )
    return counts, x, z

def action_gram_matrix(
    group: Sequence[Any],
    state: np.ndarray,
    support: np.ndarray,
    parity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return <P_i> and <P_i P_j> using sparse Pauli-action columns."""
    amplitudes = state[support]
    column_size = len(support)
    term_count = len(group)
    indices = np.empty(column_size * term_count, dtype=np.int32)
    values = np.empty(column_size * term_count, dtype=np.complex128)
    means = np.empty(term_count, dtype=float)
    for index, term in enumerate(group):
        start = index * column_size
        stop = start + column_size
        targets = np.bitwise_xor(support, np.uint32(term.xmask))
        signs = 1 - 2 * parity[np.bitwise_and(support, np.uint32(term.zmask))]
        acted = (1j ** term.y_count) * signs * amplitudes
        indices[start:stop] = targets.astype(np.int32, copy=False)
        values[start:stop] = acted
        mean = np.vdot(state[targets], acted)
        if abs(mean.imag) > MOMENT_TOLERANCE:
            raise RuntimeError(f"Non-real Pauli mean {mean} for {term.label}")
        means[index] = float(mean.real)
    indptr = np.arange(term_count + 1, dtype=np.int64) * column_size
    actions = sp.csc_matrix(
        (values, indices, indptr), shape=(len(state), term_count), copy=False
    )
    actions.sort_indices()
    gram_complex = (actions.conjugate().T @ actions).toarray()
    max_imaginary = float(np.max(np.abs(gram_complex.imag)))
    if max_imaginary > MOMENT_TOLERANCE:
        raise RuntimeError(f"Non-real commuting Pauli Gram matrix: {max_imaginary:.3e}")
    gram = np.asarray(gram_complex.real, dtype=float)
    asymmetry = float(np.max(np.abs(gram - gram.T)))
    if asymmetry > MOMENT_TOLERANCE:
        raise RuntimeError(f"Asymmetric Pauli Gram matrix: {asymmetry:.3e}")
    diagonal_error = float(np.max(np.abs(np.diag(gram) - 1.0)))
    if diagonal_error > MOMENT_TOLERANCE:
        raise RuntimeError(f"Pauli action norm error: {diagonal_error:.3e}")
    return means, gram
