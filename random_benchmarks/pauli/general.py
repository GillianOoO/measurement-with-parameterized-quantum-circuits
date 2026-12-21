"""Exact small-system expectations, schedule generators and conditional variances."""
from __future__ import annotations
import hashlib
import math
import itertools
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
import numpy as np
import design as measurement_tools

BASE_SEED = 20260826


HERMITIAN_TOL = 3.0e-9


PAULI = (
    np.eye(2, dtype=np.complex128),
    np.array([[0, 1], [1, 0]], dtype=np.complex128),
    np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    np.array([[1, 0], [0, -1]], dtype=np.complex128),
)


HADAMARD = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)


S_DAGGER = np.diag([1.0, -1j]).astype(np.complex128)


MEASUREMENT_ROTATION = {
    0: np.eye(2, dtype=np.complex128),
    1: HADAMARD,
    2: HADAMARD @ S_DAGGER,
    3: np.eye(2, dtype=np.complex128),
}


def array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    digest.update(value.view(np.uint8))
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    text = "|".join(str(item) for item in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def real_scalar(value: complex, *, name: str, tolerance: float = 2.0e-8) -> float:
    scalar = complex(value)
    if abs(scalar.imag) > tolerance:
        raise ValueError(f"{name} has a material imaginary part: {scalar}")
    return float(scalar.real)


def pauli_dense(observables: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n = observables.shape[1]
    output = np.zeros((2**n, 2**n), dtype=np.complex128)
    for code, coefficient in zip(observables, weights):
        term = np.array([[1.0]], dtype=np.complex128)
        for item in code:
            term = np.kron(term, PAULI[int(item)])
        output += float(coefficient) * term
    return (output + output.conj().T) / 2.0


def pure_state_from_saved(path: Path) -> np.ndarray:
    saved = np.asarray(np.load(path), dtype=np.complex128)
    if saved.ndim == 1:
        state = saved.copy()
    elif saved.ndim == 2 and saved.shape[0] == saved.shape[1]:
        anti = float(np.linalg.norm(saved - saved.conj().T))
        if anti > 2.0e-10:
            raise ValueError(f"Saved density matrix is not Hermitian: {anti}, {path}")
        density = (saved + saved.conj().T) / 2.0
        trace = real_scalar(np.trace(density), name=f"trace({path})")
        if not np.isclose(trace, 1.0, atol=2.0e-10):
            raise ValueError(f"Saved density matrix trace is {trace}: {path}")
        values, vectors = np.linalg.eigh(density)
        if float(np.min(values)) < -2.0e-10:
            raise ValueError(f"Saved density matrix is not PSD: {np.min(values)}, {path}")
        index = int(np.argmax(values))
        if float(values[index].real) < 1.0 - 2.0e-8:
            raise ValueError(f"Saved random state is not rank one: {path}")
        state = vectors[:, index]
        projector_error = float(np.linalg.norm(density - np.outer(state, state.conj())))
        purity = real_scalar(np.trace(density @ density), name=f"purity({path})")
        if projector_error > 2.0e-8 or abs(purity - 1.0) > 2.0e-8:
            raise ValueError(
                f"Saved state fails projector audit: error={projector_error}, purity={purity}"
            )
    else:
        raise ValueError(f"Unsupported state shape {saved.shape}: {path}")
    state /= np.linalg.norm(state)
    pivot = int(np.argmax(np.abs(state)))
    state *= np.exp(-1j * np.angle(state[pivot]))
    return state


@dataclass
class BenchmarkCase:
    benchmark: str
    slug: str
    instance: int
    label: str
    hamiltonian: np.ndarray
    state: np.ndarray
    observables: np.ndarray
    weights: np.ndarray
    shots: tuple[int, ...]
    source_paths: tuple[Path, ...]
    source_hashes: dict[str, str]
    target_expectation: float = field(init=False)

    def __post_init__(self) -> None:
        self.hamiltonian = np.asarray(self.hamiltonian, dtype=np.complex128)
        self.state = np.asarray(self.state, dtype=np.complex128).reshape(-1)
        self.state /= np.linalg.norm(self.state)
        anti = np.linalg.norm(self.hamiltonian - self.hamiltonian.conj().T)
        if anti > HERMITIAN_TOL:
            raise ValueError(f"{self.slug}: non-Hermitian target, ||H-H^dag||={anti}")
        self.hamiltonian = (self.hamiltonian + self.hamiltonian.conj().T) / 2.0
        reconstructed = pauli_dense(self.observables, self.weights)
        mismatch = float(np.linalg.norm(reconstructed - self.hamiltonian))
        if mismatch > 2.0e-8:
            raise ValueError(f"{self.slug}: Pauli/dense mismatch {mismatch}")
        if len(self.state) != len(self.hamiltonian):
            raise ValueError(f"{self.slug}: state/H dimension mismatch")
        self.target_expectation = real_scalar(
            np.vdot(self.state, self.hamiltonian @ self.state),
            name=f"{self.slug} target expectation",
        )

    @property
    def n_qubits(self) -> int:
        return int(round(math.log2(len(self.state))))

    @property
    def target_hash(self) -> str:
        return array_sha256(self.hamiltonian)


class StateEvaluator:
    def __init__(self, state: np.ndarray):
        self.state = np.asarray(state, dtype=np.complex128).reshape(-1)
        self.state /= np.linalg.norm(self.state)
        self.dimension = len(self.state)
        self.n_qubits = int(round(math.log2(self.dimension)))
        self.indices = np.arange(self.dimension, dtype=np.int64)
        self._probability_cache: dict[tuple[int, ...], np.ndarray] = {}
        self._sign_cache: dict[int, np.ndarray] = {}
        self._expectation_cache: dict[tuple[int, ...], float] = {}

    def sign_for_mask(self, mask: int) -> np.ndarray:
        if mask not in self._sign_cache:
            self._sign_cache[mask] = np.fromiter(
                (
                    1.0 if (int(index) & int(mask)).bit_count() % 2 == 0 else -1.0
                    for index in self.indices
                ),
                dtype=float,
                count=self.dimension,
            )
        return self._sign_cache[mask]

    def term_sign(self, code: Sequence[int]) -> np.ndarray:
        mask = 0
        for qubit, item in enumerate(code):
            if int(item) != 0:
                mask |= 1 << (self.n_qubits - 1 - qubit)
        return self.sign_for_mask(mask)

    def basis_probabilities(self, basis: Sequence[int]) -> np.ndarray:
        key = tuple(int(item) for item in basis)
        if key not in self._probability_cache:
            tensor = self.state.reshape((2,) * self.n_qubits)
            for qubit, item in enumerate(key):
                rotation = MEASUREMENT_ROTATION[int(item)]
                tensor = np.tensordot(rotation, tensor, axes=(1, qubit))
                tensor = np.moveaxis(tensor, 0, qubit)
            probabilities = np.abs(tensor.reshape(-1)) ** 2
            probabilities /= np.sum(probabilities)
            self._probability_cache[key] = probabilities
        return self._probability_cache[key]

    def apply_pauli(self, code: Sequence[int]) -> np.ndarray:
        output = np.zeros(self.dimension, dtype=np.complex128)
        for source in range(self.dimension):
            destination = source
            phase = 1.0 + 0.0j
            for qubit, item in enumerate(code):
                bit_mask = 1 << (self.n_qubits - 1 - qubit)
                bit = 1 if source & bit_mask else 0
                item = int(item)
                if item == 1:
                    destination ^= bit_mask
                elif item == 2:
                    destination ^= bit_mask
                    phase *= 1j if bit == 0 else -1j
                elif item == 3 and bit:
                    phase *= -1.0
            output[destination] += phase * self.state[source]
        return output

    def expectation(self, code: Sequence[int]) -> float:
        key = tuple(int(item) for item in code)
        if key not in self._expectation_cache:
            self._expectation_cache[key] = real_scalar(
                np.vdot(self.state, self.apply_pauli(key)),
                name=f"Pauli expectation {key}",
            )
        return self._expectation_cache[key]


def split_identity(
    observables: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    identity = ~np.any(observables != 0, axis=1)
    offset = float(np.sum(weights[identity]))
    keep = (~identity) & (np.abs(weights) > 1.0e-15)
    return observables[keep], weights[keep], offset


def coverage_matrix(observables: np.ndarray, bases: np.ndarray) -> np.ndarray:
    # This reproduces the retained hit_by/IfCommute convention.  A zero in an
    # OGM setting is an unspecified basis and is physically sampled as Z by
    # the archived MATLAB code.  The audit records whether a wildcard is ever
    # used to cover a nonidentity factor.
    return np.all(
        (observables[None, :, :] == 0)
        | (bases[:, None, :] == 0)
        | (observables[None, :, :] == bases[:, None, :]),
        axis=2,
    )


def combine_count_schedule(
    bases: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    merged: Counter[tuple[int, ...]] = Counter()
    for basis, count in zip(np.asarray(bases, dtype=int), np.asarray(counts, dtype=int)):
        if int(count) > 0:
            merged[tuple(int(item) for item in basis)] += int(count)
    items = sorted(merged.items())
    return (
        np.asarray([key for key, _ in items], dtype=np.int8),
        np.asarray([value for _, value in items], dtype=int),
    )


def fixed_schedule_mse(
    evaluator: StateEvaluator,
    observables: np.ndarray,
    weights: np.ndarray,
    offset: float,
    bases: np.ndarray,
    counts: np.ndarray,
    exact_expectation: float,
) -> dict[str, float | int]:
    bases, counts = combine_count_schedule(bases, counts)
    shots = int(np.sum(counts))
    if shots <= 0:
        raise ValueError("A fixed schedule must contain at least one shot")
    coverage = coverage_matrix(observables, bases)
    hits = coverage.T @ counts
    covered = hits > 0
    term_means = np.asarray([evaluator.expectation(row) for row in observables])
    expected = offset + float(np.dot(weights[covered], term_means[covered]))
    bias = expected - exact_expectation
    variance = 0.0
    wildcard_hits = 0
    for basis_index, (basis, count) in enumerate(zip(bases, counts)):
        indices = np.flatnonzero(coverage[basis_index] & covered)
        if len(indices) == 0:
            continue
        diagonal = np.zeros(evaluator.dimension, dtype=float)
        for term_index in indices:
            diagonal += (
                weights[term_index]
                / hits[term_index]
                * evaluator.term_sign(observables[term_index])
            )
            wildcard_hits += int(
                np.any((basis == 0) & (observables[term_index] != 0))
            )
        probabilities = evaluator.basis_probabilities(basis)
        mean = float(probabilities @ diagonal)
        second = float(probabilities @ (diagonal * diagonal))
        conditional = second - mean * mean
        if conditional < -1.0e-10:
            raise ValueError(
                f"Materially negative fixed-schedule variance {conditional}"
            )
        variance += int(count) * max(conditional, 0.0)
    mse = variance + bias * bias
    return {
        "mse": float(max(mse, 0.0)),
        "rmse": math.sqrt(max(mse, 0.0)),
        "bias": float(bias),
        "bias_squared": float(bias * bias),
        "variance": float(variance),
        "covered_terms": int(np.count_nonzero(covered)),
        "total_terms": int(len(observables)),
        "distinct_bases": int(len(bases)),
        "wildcard_hit_pairs": int(wildcard_hits),
    }


def prefixes(method, observables, weights, shots, seed):
    np.random.seed(seed)
    scheme = measurement_tools.tutorial_scheme(method, observables, weights)
    counter: Counter[tuple[int, ...]] = Counter()
    snapshots: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    targets = set(shots)
    for step in range(1, max(shots) + 1):
        setting, _ = scheme.find_setting()
        counter[tuple(int(item) for item in setting)] += 1
        if step in targets:
            items = sorted(counter.items())
            snapshots[step] = (
                np.asarray([key for key, _ in items], dtype=np.int8),
                np.asarray([value for _, value in items], dtype=int),
            )
    return snapshots


def ap_exact_setting_distribution(
    observables: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate the retained AdaptiveShadows one-setting law for n<=4."""
    n = observables.shape[1]
    if n > 4:
        raise ValueError("Exact AP setting enumeration is restricted to n<=4")
    settings = np.asarray(list(itertools.product((1, 2, 3), repeat=n)), dtype=np.int8)
    probabilities = np.zeros(len(settings), dtype=float)
    squared = np.square(weights)
    permutations = list(itertools.permutations(range(n)))
    for index, setting in enumerate(settings):
        total = 0.0
        for permutation in permutations:
            compatible = np.ones(len(observables), dtype=bool)
            probability = 1.0
            for qubit in permutation:
                constants = np.asarray(
                    [
                        float(np.sum(squared[compatible & (observables[:, qubit] == axis)]))
                        for axis in (1, 2, 3)
                    ]
                )
                beta = np.sqrt(constants)
                if float(np.sum(beta)) == 0.0:
                    beta[:] = 1.0 / 3.0
                else:
                    beta /= np.sum(beta)
                chosen = int(setting[qubit])
                probability *= float(beta[chosen - 1])
                compatible &= (observables[:, qubit] == 0) | (
                    observables[:, qubit] == chosen
                )
            total += probability
        probabilities[index] = total / len(permutations)
    probabilities = np.clip(probabilities, 0.0, None)
    probabilities /= np.sum(probabilities)
    return settings, probabilities


def sampled_prefixes_from_distribution(
    settings: np.ndarray,
    probabilities: np.ndarray,
    shots: Sequence[int],
    seed: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(settings), size=max(shots), p=probabilities)
    output: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for point in shots:
        counts = np.bincount(indices[:point], minlength=len(settings))
        active = counts > 0
        output[int(point)] = (settings[active], counts[active].astype(int))
    return output


def combine_ogm_distribution(
    settings: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    merged: dict[tuple[int, ...], float] = {}
    for setting, probability in zip(settings, probabilities):
        if float(probability) > 1.0e-15:
            key = tuple(int(item) for item in setting)
            merged[key] = merged.get(key, 0.0) + float(probability)
    bases = np.asarray(list(merged), dtype=np.int8)
    values = np.asarray(list(merged.values()), dtype=float)
    values /= np.sum(values)
    return bases, values


def allocate_ogm_schedule(
    settings: np.ndarray, probabilities: np.ndarray, shots: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Literal finite-T allocation in gen_errors_all_algs/Sample_main.m."""
    order = np.argsort(-probabilities, kind="stable")
    rng = np.random.RandomState(seed)
    selected_bases: list[np.ndarray] = []
    selected_counts: list[int] = []
    allocated = 0
    for index in order:
        amount = shots * probabilities[index]
        if amount > 1:
            number = int(np.floor(amount))
            if rng.rand() < np.mod(amount, number):
                number += 1
        else:
            number = 1
        number = min(number, shots - allocated)
        if number > 0:
            selected_bases.append(settings[index])
            selected_counts.append(number)
            allocated += number
        if allocated >= shots:
            break
    if allocated < shots:
        if not selected_counts:
            raise RuntimeError("OGM allocation has empty support")
        selected_counts[0] += shots - allocated
    return np.asarray(selected_bases, dtype=np.int8), np.asarray(selected_counts, dtype=int)
