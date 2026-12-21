"""Stream. Extracted from run_same_hamiltonian_pauli_methods.py."""

from __future__ import annotations
from derand_huang2021 import appendix_c_schedule
import numpy as np

def hit_matrix(observables: np.ndarray, settings: np.ndarray) -> np.ndarray:
    return np.all(
        (observables[:, None, :] == 0)
        | (observables[:, None, :] == settings[None, :, :]),
        axis=2,
    )

def setting_hits(observables: np.ndarray, setting: np.ndarray) -> np.ndarray:
    return np.all((observables == 0) | (observables == setting), axis=1)

def vectorized_shadow_grouping_schedule(
    observables: np.ndarray, weights: np.ndarray, max_shots: int
) -> np.ndarray:
    alpha = float(np.max(np.abs(weights)) / np.min(np.abs(weights)) + np.min(np.abs(weights)))
    hits = np.zeros(weights.size, dtype=np.int64)
    base = alpha * np.abs(weights)
    rows = np.empty((max_shots, observables.shape[1]), dtype=np.int8)
    for shot in range(max_shots):
        scores = base.copy()
        measured = hits != 0
        if np.any(measured):
            root_n = np.sqrt(hits[measured])
            root_next = np.sqrt(hits[measured] + 1)
            divisor = alpha * root_n * root_next / (root_next - root_n)
            scores[measured] /= divisor
        # Match the reviewed implementation's default np.argsort tie order.
        order = np.argsort(scores)
        setting = np.zeros(observables.shape[1], dtype=np.int8)
        for term_index in order[::-1]:
            term = observables[term_index]
            if np.all((term == 0) | (setting == 0) | (term == setting)):
                mask = term != 0
                setting[mask] = term[mask]
                if np.all(setting != 0):
                    break
        hits += setting_hits(observables, setting)
        rows[shot] = setting
    return rows

def vectorized_derandomization_schedule(
    observables: np.ndarray,
    weights: np.ndarray,
    max_shots: int,
    *,
    initial_hits: np.ndarray | None = None,
    return_audit: bool = False,
):
    """Compatibility wrapper for the paper-C8/C11 fixed-budget stream.

    ``initial_hits`` is used when a separately constructed QWC coverage prefix
    has already been measured.  It prevents the historical error of prepending
    a cover while restarting Huang's multiplicative-weight state from zero.
    """

    return appendix_c_schedule(
        observables,
        weights,
        max_shots,
        initial_hits=initial_hits,
        return_audit=return_audit,
    )
