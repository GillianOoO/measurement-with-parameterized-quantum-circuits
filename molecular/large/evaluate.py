"""Only this stage reads benchmark states, after candidate/shot choices are frozen."""
import csv
import hashlib
import itertools
import json
import math

import numpy as np

from .fit import BASE, digest, save_json
from .shallow_rcdf import rotation_and_derivatives, givens_layout


def write(path, records):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def read_frozen(frozen):
    manifest = json.loads((frozen / 'manifest.json').read_text())
    for name, expected in manifest["files"].items():
        if digest(frozen / name) != expected:
            raise ValueError(f"Changed frozen file: {name}")
    return manifest


def values(occ, z, linear):
    return .5 * np.sum((occ @ z) * occ, axis=-1) + occ @ (linear - .5 * np.diag(z))


def reference(name):
    """Benchmark only. MPS expansion may be exponential in orbital count."""
    root = BASE / 'benchmark' / name
    meta = json.loads((root / 'metadata.json').read_text())
    m = meta['number_spatial_orbitals']
    with np.load(root / 'ground_state_mps_blocked_spin.npz') as saved:
        arrays = [saved[k] for k in sorted(saved.files)]
    x = arrays[0][0, :, :]
    for b in arrays[1:]:
        x = np.tensordot(x, b, axes=(-1, 0))
    x = x.reshape(2**m, 2**m)
    x = x / np.linalg.norm(x)
    configs = np.array(list(itertools.combinations(range(m), meta['number_electrons'] // 2)), int)
    masks = (1 << (m - 1 - configs)).sum(axis=1)
    ci = x[np.ix_(masks, masks)]
    assert abs(np.linalg.norm(ci) - 1) < 1.e-10
    return ci / np.linalg.norm(ci), masks, configs, m, meta['fci_ground_energy_hartree']


def wedge(u, configs):
    return np.linalg.det(u[configs[:, None, :, None], configs[None, :, None, :]])


def evaluate(name, frozen, dest):
    """Only frozen settings and benchmark data are visible to this step."""
    manifest = read_frozen(frozen)
    if manifest["molecule"] != name:
        raise ValueError("Frozen settings belong to a different molecule.")
    info = json.loads((frozen / 'weight_fit.json').read_text())
    with (frozen / 'selected.csv').open() as fp:
        selected = list(csv.DictReader(fp))
    if max(int(row['Kdd']) for row in selected) >= info['max_rank']:
        raise ValueError("The chosen rank reaches the end of the grid.")
    dest.mkdir(parents=True, exist_ok=True)
    ci, masks, configs, m, target = reference(name)
    if manifest['spatial_orbitals'] != m:
        raise ValueError("Inconsistent orbital count.")
    def seed(name, *parts):
        key = '|'.join([manifest['seed_namespace'], name, *map(str, parts)])
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little') % (2**32)
    occ = ((masks[:, None] >> np.arange(m - 1, -1, -1)) & 1).astype(float)
    pair = occ[:, None, :] + occ[None, :, :]
    constant = manifest['constant']
    result = []
    replicates = []
    models = {}
    for row in selected:
        k, d, T = int(row['Kdd']), int(row['depth']), int(row['T'])
        shots = np.array(json.loads(row['shots']), int)
        assert len(shots) == k + 1 and shots.sum() == T
        with np.load(frozen / f'K{k:02d}.npz') as design:
            u, z, linear, angles = map(design.__getitem__, ('u', 'z', 'linear', 'angles'))
        if k not in models:
            model = []
            for rot, coeff, lin, theta in zip(u, z, linear, angles):
                assert np.linalg.norm(rotation_and_derivatives(theta, m, d)[0] - rot) < 1.e-12
                w = wedge(rot, configs)
                prob = np.abs(w.T @ ci @ w)**2
                assert abs(prob.sum() - 1) < 1.e-10
                prob /= prob.sum()
                vals = values(pair, coeff, lin).ravel()
                mean = prob.ravel() @ vals
                var = prob.ravel() @ (vals - mean)**2
                cdf = prob.ravel().cumsum()
                cdf[-1] = 1.
                model.append((cdf, vals, mean, var))
            models[k] = model
        model = models[k]
        bias = math.fsum([constant, -target] + [r[2] for r in model])
        variance = sum(r[3] / n for r, n in zip(model, shots) if n > 0)
        rng = np.random.default_rng(seed(name, "s-RCDF", T))
        estimates = np.full(50, constant)
        for (cdf, vals, mu, var), n in zip(model, shots):
            if n == 0:
                estimates += mu
                continue
            outcomes = np.searchsorted(cdf, rng.random((50, n)), side='right')
            estimates += vals[outcomes].mean(axis=1)
        for i, v in enumerate(estimates):
            replicates.append(dict(molecule=name, method='SRDD', T=T, repeat=i, estimate=v,
                                   target=target, seed=seed(name, "s-RCDF", T)))
        rmse = np.sqrt(np.mean((estimates - target)**2))
        required = lambda eps: max(int(np.count_nonzero(shots)), T * variance / (eps**2 - bias**2)) if eps > abs(bias) else float('inf')
        summary = dict(molecule=name, method='SRDD', mode="certified", T=T, rmse=rmse,
          analytic_rmse=math.hypot(bias, math.sqrt(variance)), variance=variance, bias=bias, Kdd=k,
          K_set=k + 1, active=int(np.count_nonzero(shots)), depth=d, cnot_count=4 * d * (m - 1), cnot_depth=4 * d,
          required_001=math.ceil(required(.01)), K_eps=info['K_eps'], target=target, loss=float(row['loss']))
        result.append(summary)
        if T == 3000:
            save_json(dest / 'summary.json', summary)
            inverse = [dict(epsilon=e, T_cont=required(e), T_required=math.ceil(required(e))) for e in np.geomspace(.01, .5, 121)]
            write(dest / 'inverse.csv', inverse)
            # Measurement action is O^T, hence reverse angle and pair order.
            layout = np.asarray([(m - 1 - i, m - 1 - j) for _, _, i, j in reversed(givens_layout(m, d))], int)
            np.savez_compressed(dest / 'settings.npz', angles=angles[:, ::-1], ci=ci, masks=masks,
                layout=layout, shots=shots, m=m, zbank=z, linear=linear - .5 * np.diagonal(z, axis1=1, axis2=2),
                constant=constant, exact_energy=target)
            print(summary, flush=True)
    write(dest / 'curve.csv', result)
    write(dest / 'replicates.csv', replicates)
