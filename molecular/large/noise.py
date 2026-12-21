"""Simulate independent Pauli trajectories for a frozen measurement design.

The simulation is separate from certified preprocessing. Shared random draws
couple rates p at the same shot, with independent draws across repetitions.
"""
from pathlib import Path
import hashlib, math, os, time
ROOT = Path(__file__).resolve().parent
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['NUMBA_CACHE_DIR'] = str(ROOT / 'runs' / 'jit_cache')
os.environ['NUMBA_NUM_THREADS'] = '1'
import numpy as np
from numba import njit, prange
REPEATS = 50
P_GRID = np.linspace(0., .003, 10)
VERSION = 'fig3-exact-pauli-trajectories-empirical50-v1'


def seed(*parts):
    return int.from_bytes(hashlib.sha256((VERSION + "|" + "|".join(map(str, parts))).encode()).digest()[:8], "little")


@njit(cache=True)
def gate_matrix(a, bit0, bit1, theta):
    c, s = math.cos(theta), math.sin(theta)
    mask0, mask1 = 1 << bit0, 1 << bit1
    for row in range(a.shape[0]):
        if row & mask0 and not row & mask1:
            other = row ^ mask0 ^ mask1
            for column in range(a.shape[1]):
                x, y = a[row, column], a[other, column]
                a[row, column] = c * x + s * y
                a[other, column] = -s * x + c * y


@njit(cache=True)
def pauli_matrix(a, bit0, bit1, code):
    xmask = ((code & 1) << bit0) | (((code >> 1) & 1) << bit1)
    zmask = (((code >> 2) & 1) << bit0) | (((code >> 3) & 1) << bit1)
    out = np.empty_like(a)
    for row in range(a.shape[0]):
        parity = ((row & zmask) >> bit0 & 1) ^ ((row & zmask) >> bit1 & 1)
        sign = 1. - 2. * parity
        for col in range(a.shape[1]):
            out[row ^ xmask, col] = sign * a[row, col]
    return out


@njit(cache=True)
def evolved_alpha(initial, layout, angles, pattern):
    a = initial.copy()
    for g in range(len(angles)):
        gate_matrix(a, layout[g, 0], layout[g, 1], angles[g])
        if pattern[g]:
            a = pauli_matrix(a, layout[g, 0], layout[g, 1], pattern[g])
    return a


@njit(cache=True, parallel=False)
def sample_beta_pairs(conditions, patterns, pairs, order, offsets, uniforms, masks, layout, angles, dimension):
    output = np.empty(len(uniforms), dtype=np.int64)
    norm_error = np.zeros(len(pairs))
    for group in prange(len(pairs)):
        conditional, pattern_index = pairs[group]
        a = np.zeros((dimension, 1), dtype=conditions.dtype)
        for k in range(len(masks)):
            a[masks[k], 0] = conditions[conditional, k]
        a = evolved_alpha(a, layout, angles, patterns[pattern_index])
        cumulative = np.empty(dimension)
        total = 0.
        for k in range(dimension):
            total += a[k, 0].real**2 + a[k, 0].imag**2
            cumulative[k] = total
        norm_error[group] = abs(total - 1.)
        for j in range(offsets[group], offsets[group + 1]):
            index = order[j]
            u = uniforms[index] * total
            lo, hi = 0, dimension - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if u < cumulative[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            output[index] = lo
    return output, np.max(norm_error)


def patterns_for_rates(rng, shots, gate_count):
    draws = rng.random((shots, gate_count))
    paulis = rng.integers(1, 16, size=(shots, gate_count), dtype=np.uint8)
    threshold = (15. / 16.) * (1. - (1. - P_GRID[1:])**2)
    table = np.where(draws[None, :, :] < threshold[:, None, None], paulis[None, :, :], 0).astype(np.uint8)
    patterns, inverse = np.unique(table.reshape(-1, gate_count), axis=0, return_inverse=True)
    return patterns, inverse


def replay_srdd_setting(job):
    molecule, setting, root = job
    OUT = root / molecule / 'evaluation'
    destination = OUT / "settings" / f"{molecule}_{setting:03d}.npz"
    started = time.perf_counter()
    with np.load(OUT / "settings.npz") as f:
        ci, masks, layout = f["ci"], f["masks"], f["layout"]
        angles, count = f["angles"][setting], int(f["shots"][setting])
        linear, z, m = f["linear"][setting], f["zbank"][setting], int(f["m"])
    rng = np.random.default_rng(seed(molecule, setting))
    n = REPEATS * count
    apatterns, ainverse = patterns_for_rates(rng, n, len(angles))
    bpatterns, binverse = patterns_for_rates(rng, n, len(angles))
    # Reusing each shot's uniforms across p couples curves, never repetitions.
    ua = np.tile(rng.random(n), len(P_GRID) - 1)
    ub = np.tile(rng.random(n), len(P_GRID) - 1)
    initial = np.zeros((2**m, len(masks)), dtype=ci.dtype)
    initial[masks] = ci
    alpha_bits = np.empty(len(ainverse), dtype=np.int64)
    condition_ids = np.empty_like(alpha_bits)
    conditions = []
    order = np.argsort(ainverse, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(ainverse, minlength=len(apatterns)))]
    max_norm_error = 0.
    for pattern_id, pattern in enumerate(apatterns):
        a = evolved_alpha(initial, layout, angles, pattern)
        probabilities = np.sum(np.abs(a)**2, axis=1)
        max_norm_error = max(max_norm_error, abs(float(probabilities.sum()) - 1))
        indices = order[offsets[pattern_id]:offsets[pattern_id + 1]]
        samples = np.searchsorted(np.cumsum(probabilities), ua[indices] * probabilities.sum(), side="right")
        alpha_bits[indices] = samples
        unique, inverse = np.unique(samples, return_inverse=True)
        condition_ids[indices] = len(conditions) + inverse
        conditions.extend(a[unique] / np.sqrt(probabilities[unique, None]))
    pairs, pinverse = np.unique(np.column_stack((condition_ids, binverse)), axis=0, return_inverse=True)
    order = np.argsort(pinverse, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(pinverse, minlength=len(pairs)))]
    beta_bits, beta_norm_error = sample_beta_pairs(np.asarray(conditions), bpatterns, pairs,
        order, offsets, ub, masks, layout, angles, 2**m)
    if max(max_norm_error, beta_norm_error) > 1e-10:
        raise RuntimeError("Trajectory norm was not preserved")
    shifts = np.arange(m - 1, -1, -1)
    occ = ((alpha_bits[:, None] >> shifts) & 1) + ((beta_bits[:, None] >> shifts) & 1)
    scores = .5 * np.einsum("ni,ij,nj->n", occ, z, occ, optimize=True) + occ @ linear
    scores = scores.reshape(len(P_GRID) - 1, REPEATS, count)
    contributions = scores.mean(axis=2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, contributions=contributions,
        alpha_outcomes=alpha_bits.reshape(len(P_GRID) - 1, REPEATS, count).astype(np.uint16),
        beta_outcomes=beta_bits.reshape(len(P_GRID) - 1, REPEATS, count).astype(np.uint16),
        seed=np.uint64(seed(molecule, setting)), count=count,
        maximum_norm_error=max(max_norm_error, beta_norm_error))
    print(f"[SRDD] {molecule} setting {setting + 1}, shots {count}, alpha patterns {len(apatterns)}, beta pairs {len(pairs)}, {time.perf_counter() - started:.1f}s", flush=True)
    return str(destination)
