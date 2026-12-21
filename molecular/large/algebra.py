"""Polynomial Fock-space formulas in blocked spin order. No ground-state data."""
import numpy as np
import itertools, math
from scipy.sparse import csr_matrix


def amplitudes_masks(m, particles, rank):
    """Unrank lexicographic determinant without enumerating the sector."""
    mask = 0
    for i in range(m):
        if not particles: break
        count = math.comb(m - i - 1, particles - 1)
        if rank < count:
            mask |= 1 << i
            particles -= 1
        else:
            rank -= count
    assert rank == 0 and particles == 0
    return mask


def params(h, g):
    return np.r_[h.ravel(), g.ravel()]


def leaf_params(rot, z, linear):
    # Normal-ordered Z term plus linear coefficients (exclusive of -diag(Z)/2).
    p = np.einsum('tpk,tqk->tpqk', rot, rot).reshape(len(z), len(z[0])**2, -1)
    return np.concatenate((np.einsum('tik,tk->ti', p, linear),
          ((p @ z) @ p.transpose(0, 2, 1)).reshape(len(z), -1)), axis=1)


def op_indices(i, j, k, l, m):
    if i // m == k // m and j // m == l // m:
        yield m * m + (((i % m) * m + k % m) * m + j % m) * m + l % m, 1.
    if i // m == l // m and j // m == k // m:
        yield m * m + (((i % m) * m + l % m) * m + j % m) * m + k % m, -1.


def spin_v(i, j, k, l, g):
    m = len(g)
    return ((i // m == k // m) * (j // m == l // m) * g[i % m, k % m, j % m, l % m]
            - (i // m == l // m) * (j // m == k // m) * g[i % m, l % m, j % m, k % m])


def frobenius(h, g, ne=None):
    """Sum squared Slater-Condon elements by excitation order using spectator counts."""
    m = len(h)
    n = 2 * m
    def count(a, b=0):
        # Require a fixed occupied and b fixed empty sites.
        if ne is None: return float(2**(n - a - b))
        return float(math.comb(n - a - b, ne - a)) if a <= ne <= n - b else 0.
    i, j = np.triu_indices(n, 1)
    k, l = i[:, None], j[:, None]
    V = spin_v(i, j, k, l, g)
    diag = np.r_[np.tile(np.diag(h), 2), np.diag(V)]
    masks = [1 << a for a in range(n)] + [(1 << int(a)) | (1 << int(b)) for a, b in zip(i, j)]
    d = sum(count((a | b).bit_count()) * x * y for a, x in zip(masks, diag) for b, y in zip(masks, diag))
    s = 0.
    for a in range(n):
        for b in range(n):
            if a == b or a // m != b // m: continue
            t = h[a % m, b % m]
            r = np.arange(n)
            v = spin_v(a, r, b, r, g)
            v[[a, b]] = 0.
            v2 = float(v @ v)
            v1 = float(v.sum())
            s += count(1, 1) * t * t + count(2, 1) * (2 * t * v1 + v2) + count(3, 1) * (v1 * v1 - v2)
    mask = (i != k) & (j != k) & (i != l) & (j != l)
    u = count(2, 2) * float(np.sum(V[mask]**2))
    return math.sqrt(max(d + s + u, 0.))


def sign(mask, i):
    return 1. if (mask & ((1 << i) - 1)).bit_count() % 2 == 0 else - 1.


def determinant_actions(mask, m):
    """Group all one- and two-body actions by resulting occupation mask and input coefficient."""
    occupied = [i for i in range(2 * m) if mask >> i & 1]
    for k in occupied:
        mid = mask^(1 << k)
        for i in range(2 * m):
            if i // m == k // m and not mid >> i & 1:
                yield mid | (1 << i), (i % m) * m + k % m, sign(mask, k) * sign(mid, i)
    for k, l in itertools.combinations(occupied, 2):
        mid = mask^(1 << k)^(1 << l)
        factor = sign(mask, k) * sign(mask^(1 << k), l)
        for i, j in itertools.combinations([a for a in range(2 * m) if not mid >> a & 1], 2):
            if i // m + j // m != k // m + l // m: continue
            value = factor * sign(mid, j) * sign(mid^(1 << j), i)
            for key, coeff in op_indices(i, j, k, l, m):
                yield mid | (1 << i) | (1 << j), key, value * coeff


class Action:
    """All moments for one- or two-determinant probes via sparse Fock actions."""
    def __init__(self, m, supports):
        cache = {}
        ids = []
        indices = []
        values = []
        phi = []
        base = 0
        offsets = []
        for probe in supports:
            rows = dict.fromkeys((det for det, _ in probe))
            rows = {k:i for i, k in enumerate(rows)}
            offsets.append(base)
            for determinant, amplitude in probe:
                if determinant not in cache:
                    cache[determinant] = list(determinant_actions(determinant, m))
                for result, key, coefficient in cache[determinant]:
                    ids.append(base + rows.setdefault(result, len(rows)))
                    indices.append(key)
                    values.append(amplitude * coefficient)
            p = np.zeros(len(rows), complex)
            for det, amplitude in probe: p[rows[det]] = amplitude
            phi.extend(p)
            base += len(rows)
        self.op = csr_matrix((values, (ids, indices)), shape=(base, m * m + m**4))
        self.phi = np.asarray(phi)[:, None]
        self.offsets = np.asarray(offsets)
    def action(self, bank):
        return self.op @ bank.T
    def moments(self, bank):
        means = []
        variances = []
        for start in range(0, len(bank), 6):
            y = self.action(bank[start:start + 6])
            mu = np.add.reduceat((self.phi.conj() * y).real, self.offsets, axis=0)
            # <M^2> - <M>^2, with cancellation avoided by subtracting the mean in amplitude space.
            means.append(mu)
            centered = y - self.phi * np.repeat(mu, np.diff(np.r_[self.offsets, len(y)]), axis=0)
            variances.append(np.add.reduceat(abs(centered)**2, self.offsets, axis=0))
        return np.hstack(means), np.hstack(variances)


def certified(z, linear):
    """Z-only Pauli expansion. Linear excludes the normal-order correction.
    For spin pair (a,b) the ZZ coefficient is Z_ab/4 and the local Z
    coefficient is -(linear_a + sum_b Z_ab - Z_aa/2)/2.
    """
    diag = np.diagonal(z, axis1=-1, axis2=-2)
    d = z.sum(axis=-1) - .5 * diag
    return np.sum(np.abs(linear + d), axis=-1) + .5 * np.abs(z).sum(axis=(-2, -1)) - .25 * np.abs(diag).sum(axis=-1)
