"""Product-Pauli distribution and setting selection for four-qubit random benchmarks."""
from __future__ import annotations
import numpy as np
from shadowgrouping.measurement_schemes import AdaptiveShadows, Derandomization, Shadow_Grouping
from shadowgrouping.weight_functions import Bernstein_bound

def qwc_compatible(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(np.all((left == right) | (left == 0) | (right == 0)))


def qwc_merge(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.where(left == 0, right, left)


def greedy_ogm_candidates(
    observables: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Translate the grouping loop in OGM_optimization/main_CutOGM.m."""
    order = np.argsort(-np.abs(weights), kind="stable")
    obs = observables[order]
    coeff = weights[order]
    added = np.zeros(len(obs), dtype=bool)
    candidates: list[np.ndarray] = []
    initial_weights: list[float] = []

    while not np.all(added):
        start = int(np.flatnonzero(~added)[0])
        basis = obs[start].copy()
        added[start] = True
        initial_weight = abs(coeff[start])
        for index in range(start + 1, len(obs)):
            if qwc_compatible(basis, obs[index]):
                basis = qwc_merge(basis, obs[index])
                if not added[index]:
                    added[index] = True
                    initial_weight += abs(coeff[index])
        for index in range(start):
            if qwc_compatible(basis, obs[index]):
                basis = qwc_merge(basis, obs[index])
        candidates.append(basis)
        initial_weights.append(initial_weight)

    return np.asarray(candidates), np.asarray(initial_weights, dtype=float)


def optimize_ogm_distribution(
    observables: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Recompute OGM probabilities with the same diagonal-variance objective."""
    from scipy.optimize import minimize

    settings, initial_weights = greedy_ogm_candidates(observables, weights)
    coverage = np.asarray(
        [
            [qwc_compatible(observable, setting) for setting in settings]
            for observable in observables
        ],
        dtype=float,
    )
    squared_weights = np.square(weights)

    def objective(probabilities: np.ndarray) -> float:
        covered_probability = coverage @ probabilities
        if np.any(covered_probability <= 0):
            return 1e100
        return float(np.sum(squared_weights / covered_probability))

    initial = initial_weights / np.sum(initial_weights)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(settings),
        constraints={"type": "eq", "fun": lambda probabilities: np.sum(probabilities) - 1},
        options={"maxiter": 2000, "ftol": 1e-12, "disp": False},
    )
    probabilities = np.clip(result.x, 0.0, None)
    probabilities /= np.sum(probabilities)
    return settings, probabilities, objective(probabilities), bool(result.success)


def tutorial_scheme(name: str, observables: np.ndarray, weights: np.ndarray):
    epsilon = 0.1
    if name == "SG":
        abs_weights = np.abs(weights)
        alpha = np.max(abs_weights) / np.min(abs_weights) + np.min(abs_weights)
        return Shadow_Grouping(
            observables,
            weights,
            epsilon,
            Bernstein_bound(alpha=alpha)(),
        )
    if name == "Derand":
        return Derandomization(
            observables,
            weights,
            np.sqrt(0.9),
            use_one_norm=True,
        )
    if name == "AP":
        return AdaptiveShadows(observables, weights)
    if name == "LCS":
        # ``RandomPaulis`` in tutorial.ipynb is local classical shadows.
        return Derandomization(observables, weights, epsilon, delta=1)
    raise ValueError(f"Unknown method: {name}")
