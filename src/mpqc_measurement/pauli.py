"""Conversions for explicit small GPD inputs."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence

import numpy as np




I2 = np.eye(2, dtype=np.complex128)
X = np.asarray([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.asarray([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.asarray([[1, 0], [0, -1]], dtype=np.complex128)
HADAMARD = np.asarray([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)
S_DAGGER = np.diag([1.0, -1j]).astype(np.complex128)
PAULI_MATRIX = {"I": I2, "X": X, "Y": Y, "Z": Z}


def kron_all(factors: Sequence[np.ndarray]) -> np.ndarray:
    output = np.asarray([[1.0 + 0.0j]])
    for factor in factors:
        output = np.kron(output, factor)
    return output


def pauli_matrix(word: str) -> np.ndarray:
    normalized = str(word).upper()
    if not normalized or any(symbol not in PAULI_MATRIX for symbol in normalized):
        raise ValueError(f"invalid Pauli word {word!r}")
    return kron_all([PAULI_MATRIX[symbol] for symbol in normalized])


def pauli_terms_to_dense(
    n_qubits: int, terms: Iterable[tuple[str, complex]]
) -> np.ndarray:
    if int(n_qubits) < 1:
        raise ValueError("n_qubits must be positive")
    dimension = 2 ** int(n_qubits)
    output = np.zeros((dimension, dimension), dtype=np.complex128)
    for word, coefficient in terms:
        normalized = str(word).upper()
        if len(normalized) != int(n_qubits):
            raise ValueError(
                f"Pauli word {word!r} has length {len(normalized)}, expected {n_qubits}"
            )
        value = complex(coefficient)
        if abs(value.imag) > 1.0e-10:
            raise ValueError("Hermitian Pauli coefficients must be real")
        output += value.real * pauli_matrix(normalized)
    return (output + output.conj().T) / 2.0


def dense_to_pauli(
    matrix: np.ndarray, *, coefficient_tolerance: float = 1.0e-12
) -> list[tuple[str, float]]:
    values = np.asarray(matrix, dtype=np.complex128)
    dimension = values.shape[0]
    n_qubits = int(round(math.log2(dimension)))
    if values.shape != (dimension, dimension) or 2**n_qubits != dimension:
        raise ValueError("matrix must have dimension 2**n")
    terms: list[tuple[str, float]] = []
    for symbols in itertools.product("IXYZ", repeat=n_qubits):
        word = "".join(symbols)
        coefficient = np.trace(pauli_matrix(word) @ values) / dimension
        if abs(coefficient.imag) > 2.0e-9:
            raise ValueError("dense Hermitian matrix produced a complex Pauli coefficient")
        if abs(coefficient.real) > coefficient_tolerance:
            terms.append((word, float(coefficient.real)))
    return terms
