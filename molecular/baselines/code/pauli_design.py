"""Pauli Design. Extracted from run_lih_r1p50_sampling_comparison.py."""

from __future__ import annotations


import math
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from derand_huang2021 import appendix_c_schedule

def pauli_expectation(state: np.ndarray, observable: np.ndarray) -> float:
    """Return <state|P|state>; observable site 0 is the most-significant bit."""
    n = len(observable)
    indices = np.arange(len(state), dtype=np.uint64)
    flip = 0
    phase_mask = 0
    num_y = 0
    for site, pauli in enumerate(observable):
        bit = 1 << (n - 1 - site)
        if pauli in (1, 2):
            flip |= bit
        if pauli in (2, 3):
            phase_mask |= bit
        if pauli == 2:
            num_y += 1
    parity = np.zeros(len(state), dtype=np.uint8)
    masked = indices & np.uint64(phase_mask)
    while np.any(masked):
        parity ^= (masked & 1).astype(np.uint8)
        masked >>= np.uint64(1)
    phase = (1j**num_y) * (1 - 2 * parity.astype(np.int8))
    value = np.vdot(state[indices ^ np.uint64(flip)], phase * state)
    return float(np.real_if_close(value, tol=1000).real)

def audit_energy(observables, weights, offset, state):
    expectations = np.asarray(
        [pauli_expectation(state, observable) for observable in observables]
    )
    return float(offset + weights @ expectations), expectations

def qwc_compatible(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(np.all((left == right) | (left == 0) | (right == 0)))

def greedy_ogm_candidates(observables, weights):
    order = np.argsort(-np.abs(weights), kind="stable")
    obs = observables[order]
    coeff = weights[order]
    added = np.zeros(len(obs), dtype=bool)
    candidates = []
    initial_weights = []
    while not np.all(added):
        start = int(np.flatnonzero(~added)[0])
        basis = obs[start].copy()
        added[start] = True
        initial_weight = abs(coeff[start])
        for index in range(start + 1, len(obs)):
            if qwc_compatible(basis, obs[index]):
                basis = np.where(basis == 0, obs[index], basis)
                if not added[index]:
                    added[index] = True
                    initial_weight += abs(coeff[index])
        for index in range(start):
            if qwc_compatible(basis, obs[index]):
                basis = np.where(basis == 0, obs[index], basis)
        candidates.append(basis)
        initial_weights.append(initial_weight)
    return np.asarray(candidates, dtype=np.int8), np.asarray(initial_weights)

def optimize_ogm(observables, weights):
    settings, initial_weights = greedy_ogm_candidates(observables, weights)
    coverage = np.asarray(
        [
            [qwc_compatible(observable, setting) for setting in settings]
            for observable in observables
        ],
        dtype=float,
    )
    squared_weights = weights**2

    def objective(probabilities):
        beta = coverage @ probabilities
        if np.any(beta <= 0):
            return 1e100
        return float(np.sum(squared_weights / beta))

    initial = initial_weights / initial_weights.sum()
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(settings),
        constraints={"type": "eq", "fun": lambda p: np.sum(p) - 1.0},
        options={"maxiter": 2000, "ftol": 1e-12, "disp": False},
    )
    probabilities = np.clip(result.x, 0.0, None)
    probabilities /= probabilities.sum()
    return settings, probabilities, {
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "objective": objective(probabilities),
        "candidate_count": int(len(settings)),
    }

def shadow_grouping_schedule(observables, weights, shots):
    """Vectorized equivalent of Shadow_Grouping + Bernstein_bound."""
    m, n = observables.shape
    hits = np.zeros(m, dtype=np.int64)
    alpha = np.max(np.abs(weights)) / np.min(np.abs(weights)) + np.min(
        np.abs(weights)
    )
    schedule = np.empty((shots, n), dtype=np.int8)
    for shot in range(shots):
        score = alpha * np.abs(weights)
        nonzero = hits != 0
        roots = np.sqrt(hits[nonzero])
        roots_plus_one = np.sqrt(hits[nonzero] + 1)
        # Keep the retained Shadow_Grouping/Bernstein_bound arithmetic exactly,
        # rather than using its algebraically simplified form.  The two forms
        # differ by roundoff for symmetry-related coefficients (notably F2),
        # which can change np.argsort tie order and thus the greedy QWC basis.
        score[nonzero] /= (
            alpha * roots * roots_plus_one / (roots_plus_one - roots)
        )
        order = np.argsort(score)
        setting = np.zeros(n, dtype=np.int8)
        for index in order[::-1]:
            observable = observables[index]
            if qwc_compatible(observable, setting):
                setting = np.where(setting == 0, observable, setting)
                if np.min(setting) > 0:
                    break
        setting[setting == 0] = 3
        schedule[shot] = setting
        hits += np.all(
            (observables == 0) | (observables == setting), axis=1
        )
    return schedule

def derandomized_schedule(
    observables,
    weights,
    shots,
    epsilon=math.sqrt(0.9),
    *,
    initial_hits=None,
    return_audit=False,
):
    """Paper-C8/C11 Derandomization with stable affected-term scoring."""

    return appendix_c_schedule(
        observables,
        weights,
        shots,
        initial_hits=initial_hits,
        eta=float(epsilon) ** 2,
        return_audit=return_audit,
    )

def packed_hit_patterns(schedule, observables, batch_size=256):
    """Count identical sets of Hamiltonian terms hit by schedule settings."""
    counts = Counter()
    for start in range(0, len(schedule), batch_size):
        batch = schedule[start : start + batch_size]
        hit = np.all(
            (observables[None, :, :] == 0)
            | (observables[None, :, :] == batch[:, None, :]),
            axis=2,
        )
        packed = np.packbits(hit, axis=1, bitorder="little")
        unique, repetitions = np.unique(packed, axis=0, return_counts=True)
        for row, number in zip(unique, repetitions):
            counts[row.tobytes()] += int(number)
    return counts

def unpack_pattern(key: bytes, num_observables: int):
    packed = np.frombuffer(key, dtype=np.uint8)
    return np.unpackbits(packed, bitorder="little")[:num_observables].astype(bool)

def fwht(values):
    out = np.asarray(values, dtype=float).copy()
    step = 1
    while step < len(out):
        for start in range(0, len(out), 2 * step):
            left = out[start : start + step].copy()
            right = out[start + step : start + 2 * step].copy()
            out[start : start + step] = left + right
            out[start + step : start + 2 * step] = left - right
        step *= 2
    return out

class JointPatternCache:
    def __init__(self, observables, state):
        self.observables = observables
        self.state = state
        self.expectation_cache = {tuple([0] * observables.shape[1]): 1.0}
        self.pattern_cache = {}

    def expectation(self, observable):
        key = tuple(int(value) for value in observable)
        if key not in self.expectation_cache:
            self.expectation_cache[key] = pauli_expectation(self.state, observable)
        return self.expectation_cache[key]

    def get(self, packed_key):
        if packed_key in self.pattern_cache:
            return self.pattern_cache[packed_key]
        selected = unpack_pattern(packed_key, len(self.observables))
        indices = np.flatnonzero(selected)
        if len(indices) == 0:
            value = (indices, np.ones(1), np.ones((1, 0), dtype=np.int8))
            self.pattern_cache[packed_key] = value
            return value

        selected_obs = self.observables[indices]
        axes = np.max(selected_obs, axis=0)
        masks = []
        for observable in selected_obs:
            mask = 0
            for site in np.flatnonzero(observable):
                mask |= 1 << int(site)
            masks.append(mask)

        span = {0: 0}
        generators = []
        for mask in masks:
            if mask in span:
                continue
            generator_index = len(generators)
            additions = {
                old_mask ^ mask: subset | (1 << generator_index)
                for old_mask, subset in list(span.items())
            }
            span.update(additions)
            generators.append(mask)
        rank = len(generators)
        xor_by_subset = np.empty(1 << rank, dtype=np.int64)
        for xor_mask, subset in span.items():
            xor_by_subset[subset] = xor_mask

        moments = np.empty(1 << rank)
        for subset, xor_mask in enumerate(xor_by_subset):
            observable = np.zeros(self.observables.shape[1], dtype=np.int8)
            for site in range(self.observables.shape[1]):
                if int(xor_mask) & (1 << site):
                    observable[site] = axes[site]
            moments[subset] = self.expectation(observable)
        probabilities = fwht(moments) / (1 << rank)
        probabilities[np.abs(probabilities) < 1e-14] = 0
        if probabilities.min() < -1e-9:
            raise RuntimeError(
                f"Invalid joint Pauli probability: minimum {probabilities.min()}"
            )
        probabilities = np.clip(probabilities, 0, None)
        probabilities /= probabilities.sum()

        categories = np.arange(1 << rank, dtype=np.int64)
        parity = np.asarray([int(value).bit_count() & 1 for value in categories])
        signs = np.empty((1 << rank, len(indices)), dtype=np.int8)
        for column, mask in enumerate(masks):
            coordinate = span[mask]
            signs[:, column] = 1 - 2 * parity[categories & coordinate]
        value = (indices, probabilities, signs)
        self.pattern_cache[packed_key] = value
        return value

def sample_fixed_schedule(
    schedule,
    observables,
    weights,
    offset,
    repeats,
    seed,
    cache,
):
    pattern_counts = packed_hit_patterns(schedule, observables)
    num_hits = np.zeros(len(observables), dtype=np.int64)
    unpacked = {}
    for key, count in pattern_counts.items():
        selected = unpack_pattern(key, len(observables))
        unpacked[key] = selected
        num_hits[selected] += count

    rng = np.random.default_rng(seed)
    energies = np.full(repeats, offset, dtype=float)
    for key, count in pattern_counts.items():
        if not np.any(unpacked[key]):
            continue
        indices, probabilities, signs = cache.get(key)
        coefficients = weights[indices] / num_hits[indices]
        category_energy = signs @ coefficients
        draws = rng.multinomial(count, probabilities, size=repeats)
        energies += draws @ category_energy
    return energies, num_hits, len(pattern_counts)
