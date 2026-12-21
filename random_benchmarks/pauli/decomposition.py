"""Explicit Pauli decomposition of the four-qubit matrices."""
import itertools
import math
import numpy as np
import general

def exact_pauli_decomposition(hamiltonian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate the lexicographically ordered Hermitian Pauli basis."""
    dimension = len(hamiltonian)
    n = int(round(math.log2(dimension)))
    observables, weights = [], []
    for code in itertools.product(range(4), repeat=n):
        matrix = np.asarray([[1.0]], dtype=complex)
        for item in code:
            matrix = np.kron(matrix, general.PAULI[item])
        # Preserve the original generator's arithmetic order.  Different
        # floating-point reductions can change deterministic schedule ties.
        value = np.trace(matrix @ hamiltonian) / dimension
        if abs(value.imag) > 1e-12:
            raise ValueError("Pauli coefficient is not real")
        if abs(value.real) > 1e-12:
            observables.append(code)
            weights.append(float(value.real))
    if not observables:
        raise ValueError("The benchmark Hamiltonian has no nonzero Pauli terms")
    return np.asarray(observables, dtype=np.int8), np.asarray(weights, dtype=float)


def validate_schedule(bases: np.ndarray, counts: np.ndarray, shots: int) -> None:
    if len(bases) != len(counts) or np.any(counts <= 0) or int(np.sum(counts)) != shots:
        raise RuntimeError(f"Invalid schedule at T={shots}")
    if not np.all(np.isin(bases, (1, 2, 3))):
        raise RuntimeError("A schedule contains an unexecutable local-Pauli basis")
