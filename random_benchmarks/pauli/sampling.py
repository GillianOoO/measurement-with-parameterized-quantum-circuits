"""Seeded joint Born simulation of four-qubit Pauli measurements."""
from __future__ import annotations
import hashlib
import itertools
import numpy as np

PROFILE = "random-sparse-dense-all-methods-empirical50-v1"


SHOT_BUDGETS = (12, 45, 160, 572, 2038, 7259, 25848)


BASE_SEED = 20260902


def stable_seed(*parts: object) -> int:
    payload = "|".join(str(item) for item in parts).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def fixed_schedule_replay(
    general,
    evaluator,
    observables: np.ndarray,
    weights: np.ndarray,
    offset: float,
    bases: np.ndarray,
    counts: np.ndarray,
    seed: int,
) -> float:
    bases, counts = general.combine_count_schedule(bases, counts)
    coverage = general.coverage_matrix(observables, bases)
    hits = coverage.T @ counts
    covered = hits > 0
    rng = np.random.default_rng(int(seed))
    estimate = float(offset)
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
        probabilities = evaluator.basis_probabilities(basis)
        draws = rng.multinomial(int(count), probabilities)
        estimate += float(draws @ diagonal)
    return estimate


def lcs_joint_law(general, evaluator, observables: np.ndarray, weights: np.ndarray):
    settings = np.asarray(
        list(itertools.product((1, 2, 3), repeat=evaluator.n_qubits)), dtype=np.int8
    )
    probabilities: list[float] = []
    scores: list[float] = []
    setting_probability = 1.0 / len(settings)
    supports = np.count_nonzero(observables, axis=1)
    for basis in settings:
        covered = np.all(
            (observables == 0) | (observables == basis[None, :]), axis=1
        )
        diagonal = np.zeros(evaluator.dimension, dtype=float)
        for index in np.flatnonzero(covered):
            diagonal += (
                weights[index]
                * (3.0 ** int(supports[index]))
                * evaluator.term_sign(observables[index])
            )
        born = evaluator.basis_probabilities(basis)
        probabilities.extend((setting_probability * born).tolist())
        scores.extend(diagonal.tolist())
    joint = np.asarray(probabilities, dtype=float)
    joint /= float(np.sum(joint))
    return settings, joint, np.asarray(scores, dtype=float)


def lcs_replay(joint: np.ndarray, scores: np.ndarray, offset: float, shots: int, seed: int) -> float:
    rng = np.random.default_rng(int(seed))
    counts = rng.multinomial(int(shots), joint)
    return float(offset + counts @ scores / int(shots))
