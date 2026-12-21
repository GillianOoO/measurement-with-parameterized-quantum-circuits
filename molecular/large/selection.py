"""SI VII C-F and IX. Only integrals, determinant probes and fitted coefficients enter."""
import csv
import hashlib
import json
import math
import random
import shutil

import numpy as np
from scipy.optimize import minimize

from .fit import Case, save_json, digest
from .algebra import Action, amplitudes_masks, params, leaf_params, frobenius, certified
from . import collector as cc


def seed(case, *parts):
    key = '|'.join([case.seed_namespace, case.name, *map(str, parts)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little') % (2**32)


def write(path, records):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader()
        w.writerows(records)


def probes(case, m):
    """Unrank a bounded sample without constructing a determinant basis."""
    ne = case.electrons // 2
    count = math.comb(m, ne)
    def mask(i):
        a, b = divmod(int(i), count)
        return amplitudes_masks(m, ne, a) | (amplitudes_masks(m, ne, b) << m)
    rng = np.random.default_rng(seed(case, 'stabilizer-catalog'))
    size = count**2
    if size <= np.iinfo(np.int64).max:
        def draw(n):
            return rng.choice(size, size=n, replace=False).tolist()
    else:
        # Python integers also cover sectors larger than 2**63.
        wide = random.Random(seed(case, 'stabilizer-catalog'))
        def draw(n):
            ordered = {}
            while len(ordered) < n:
                ordered[wide.randrange(size)] = None
            return list(ordered)
    unique = sorted({0, *draw(min(size, 39))})
    records = [(f'det:{mask(x)}', [(mask(x), 1.)]) for x in unique]
    pairs = set()
    while len(pairs) < min((120 - len(records)) // 4, size * (size - 1) // 2):
        pairs.add(tuple(sorted(draw(2))))
    for a, b in sorted(pairs):
        for phase in [1., -1., 1j, -1j]:
            records.append((f'pair:{mask(a)}|{mask(b)}', [(mask(a), 1 / math.sqrt(2)), (mask(b), phase / math.sqrt(2))]))
    return [(g, ('train' if seed(case, g) % 10 < 6 else 'validation' if seed(case, g) % 10 < 8 else 'test'), supp)
            for g, supp in records]


def allocation(T, scales):
    """Give each active setting one shot, then use largest remainders."""
    active = np.flatnonzero(scales > 0)
    if T < len(active): raise ValueError(T)
    shots = np.zeros(len(scales), dtype=int)
    if not len(active): return shots
    q = (T - len(active)) * scales[active] / sum(scales[active])
    shots[active] = 1 + np.floor(q).astype(int)
    order = np.lexsort((active, -(q - np.floor(q))))
    shots[active[order[:T - shots.sum()]]] += 1
    assert shots.sum() == T
    return shots


def f3(h, u, z, hf):
    """HF initialization and certified F^3-R2 transfer refinement."""
    k, m = len(z), len(h)
    d = z.sum(axis=2) - .5 * np.diagonal(z, axis1=1, axis2=2)
    q = np.einsum('tpk,tk,tqk->tpq', u, d, u)
    # Subtract the scalar HF projection by dropping its first output row.
    h0 = hf.action(params(h, np.zeros((m,) * 4))[None])[1:, 0]
    leaves = hf.action(leaf_params(u, z, np.zeros_like(d)))[1:]
    transfer = hf.action(leaf_params(u, np.zeros_like(z), d))[1:]
    # Preserve precision with real rectangular LS. Each leaf depends on its
    # own transfer only, so compress those columns orthogonally before solving.
    norm = np.linalg.norm(transfer, axis=0)
    dot = np.sum(transfer * leaves, axis=0)
    proj = np.divide(dot, norm, out=np.zeros_like(dot), where=norm != 0)
    alpha = np.zeros(k)
    for _ in range(6):
        v0 = np.linalg.norm(h0 + transfer @ alpha)**2
        v = np.sum((leaves - transfer * alpha)**2, axis=0)
        w = np.sqrt(np.maximum(np.r_[v0, v], 1e-16))
        w = np.sqrt(w / w.sum())
        mat = np.vstack((transfer / w[0], np.diag(norm / w[1:])))
        rhs = np.r_[-h0 / w[0], proj / w[1:]]
        alpha = np.linalg.lstsq(mat, rhs, rcond=None)[0]
    def objective(a):
        c = h + np.einsum('t,tij->ij', a, q)
        width = np.sum(np.abs(np.linalg.eigvalsh(c)))
        return float(width + certified(z, -a[:, None] * d).sum())
    opt = minimize(objective, alpha, method='Powell', options=dict(maxiter=3, maxfev=40, xtol=.002, ftol=.00002))
    candidates = [np.zeros(k), alpha, opt.x]
    scores = [objective(v) for v in candidates]
    branch = int(np.argmin(scores))
    chosen = candidates[branch]
    return h + np.einsum('t,tij->ij', chosen, q), d, chosen, dict(
        proxy_alpha=alpha, alpha=chosen, scores=scores, powell_evals=int(opt.nfev),
        chosen=['zero', 'proxy', 'Powell'][branch])


def materialize(name, h, u, z, angles, depth, hf):
    """Test a single extra shallow rotation and pack the executable settings."""
    k, m = len(u), len(h)
    c, d, alpha, audit = f3(h, u, z, hf)
    c = .5 * (c + c.T)
    extra, diag, details = cc.collector_tailored_extra_shallow_rotations(
        u, c, depth, 1, f'{name}|K{k}|dR{depth}', 400)
    bank = np.concatenate((u, extra))
    a, b = cc.collector_dictionary(bank), cc.symmetric_vector(c)
    x, _, rank, _ = np.linalg.lstsq(a, b, rcond=1.e-10)
    norm = max(1., np.linalg.norm(b))
    err = np.linalg.norm(a @ x - b) / norm
    audit.update(rank=int(rank), best_residual=err, extra=details)
    if err > 1.e-10: return None, audit
    eta, _ = cc.greedy_exact_fill(a, b, k * m, diag, 1.e-10)
    eta = cc.equality_project(eta, a, b, rcond=1.e-10).reshape(k + 1, m)
    if np.linalg.norm(a @ eta.ravel() - b) / norm > 1.e-10:
        return None, audit
    dh = c - cc.collector_matrix(bank, eta)
    err_real = np.linalg.norm(dh) / norm
    audit.update(residual=err_real)
    if err_real > 5.e-10: return None, audit
    zbank = np.concatenate((z, np.zeros((1, m, m))))
    linear = eta.copy()
    linear[:k] -= alpha[:, None] * d
    scales = certified(zbank, linear)
    angles = np.vstack((angles, details['selected_flat_angles']))
    return dict(u=bank, z=zbank, linear=linear, ranges=scales, dh=dh, angles=angles), audit


def select(case: Case):
    """Run certified redistribution, calibration and selection using MO data only."""
    name, ne, dest = case.name, case.electrons, case.output
    (dest / 'designs').mkdir(parents=True, exist_ok=True)
    constant, h, g = case.read()
    source_hash = digest(case.integral_file)
    m = len(h)
    hfmask = (1 << (ne // 2)) - 1
    hf = Action(m, [[(hfmask | (hfmask << m), 1.)]])
    catalogue = probes(case, m)
    calibration = Action(m, [s for _, _, s in catalogue])
    fits = []
    trials = []
    labels = []
    candidates = []
    features = []
    grid_ranks = case.ranks
    for k in grid_ranks:
        grid = []
        for depth in (1, 2, 3):
            path = dest / 'fits' / f'K{k:02d}_dR{depth}'
            with np.load(path.with_suffix('.npz')) as f:
                u, z, tensor = f['rotations'], f['tensors'], f['fitted_eri']
            audit = json.loads(path.with_suffix('.json').read_text())
            if audit['input_sha256'] != source_hash:
                raise ValueError(f'Input changed since fitting {path.name}')
            angles = np.asarray([r['flat_angles'] for r in audit['angle_records']])
            before = frobenius(np.zeros_like(h), g - tensor, ne)
            row = dict(Kdd=k, depth=depth, fit_F=before, selected=False)
            trials.append(row)
            grid.append((before, depth, u, z, tensor, angles, row))
        minimum = min(r[0] for r in grid)
        before, depth, u, z, tensor, angles, row = next(r for r in grid if r[0] <= minimum + 1.e-12)
        row['selected'] = True
        result, audit = materialize(name, h, u, z, angles, depth, hf)
        save_json(dest / 'designs' / f'K{k:02d}.json', audit)
        row.update(feasible=result is not None, minimum_error=audit['best_residual'])
        if result is None: continue
        # Account for the residual of the physical cover and finite-precision coefficients.
        bank = leaf_params(result['u'], result['z'], result['linear'])
        actual = bank.sum(axis=0)
        delta = params(h, g) - actual
        dh, dg = delta[:m * m].reshape(m, m), delta[m * m:].reshape(g.shape)
        f = frobenius(dh, dg, ne)
        full = frobenius(dh, dg)
        row.update(F=f, full_F=full, cover_error=audit['residual'])
        np.savez_compressed(dest / 'designs' / f'K{k:02d}.npz', **result)
        # Evaluate each training/holdout expectation and variance by grouping amplitudes.
        mu, var = calibration.moments(np.vstack((delta, bank)))
        label = mu[:, 0]**2
        scales = result['ranges']
        for T in case.budgets:
            shots = allocation(T, scales)
            active = shots > 0
            xs2 = float(np.sum(scales[active]**2 / shots[active]))
            ys = np.sum(var[:, 1:][:, active] / shots[active], axis=1)
            features.append((T, k, depth, f, full, xs2, shots))
            for index, (group, split, _) in enumerate(catalogue):
                labels.append(dict(Kdd=k, T=T, index=index, group=group, split=split,
                              xa2=f * f, ya2=label[index], xs2=xs2, ys2=ys[index]))
        fits.append((k, depth, f, full))
    records = [r for r in labels if r['split'] == 'train']
    if not records:
        raise ValueError("No feasible rank with training probes. Increase the rank grid.")
    def ratio(x, y):
        a = np.asarray([r[x] for r in records])
        b = np.asarray([r[y] for r in records])
        return math.sqrt(max(0., float(a @ b / (a @ a)))) if np.any(a) else 0.
    wa, ws = ratio('xa2', 'ya2'), ratio('xs2', 'ys2')
    for T, k, depth, f, full, xs2, shots in features:
        loss = math.hypot(wa * f, ws * math.sqrt(xs2))
        candidates.append(dict(T=T, Kdd=k, depth=depth, F=f, full_F=full, xs2=xs2, loss=loss, shots=json.dumps(shots.tolist())))
    selected = [min((r for r in candidates if r['T'] == T), key=lambda r:(r['loss'], r['Kdd'])) for T in case.budgets]
    write(dest / 'trials.csv', trials)
    write(dest / 'calibration.csv', labels)
    write(dest / 'candidates.csv', candidates)
    write(dest / 'selected.csv', selected)
    eps = min((k + 1 for k, d, f, full in fits if full <= .01), default=None)
    save_json(dest / 'weight_fit.json', dict(method='SRDD', mode='certified', weights=[wa, ws], train_rows=len(records),
          catalog_size=len(catalogue), K_eps=eps, feasible=[k for k, *_ in fits], max_rank=max(grid_ranks)))
    print(name, 'wa,ws', wa, ws, 'eps', eps, 'selected', [x['Kdd'] for x in selected], flush=True)
    if case.require_interior and max(x['Kdd'] for x in selected) == max(grid_ranks):
        raise RuntimeError('Selection reached endpoint. Extend the fitted grid before publication.')

    # Transfer only the measured designs, budgets and the scalar term.
    # Benchmark states and target energies are absent from this interface.
    frozen = dest / 'frozen'
    frozen.mkdir(exist_ok=True)
    paths = ['selected.csv', 'weight_fit.json']
    for path in paths:
        shutil.copyfile(dest / path, frozen / path)
    for rank in sorted({row['Kdd'] for row in selected}):
        filename = f'K{rank:02d}.npz'
        shutil.copyfile(dest / 'designs' / filename, frozen / filename)
        paths.append(filename)
    manifest = dict(molecule=name, electrons=ne, spatial_orbitals=m,
                    constant=constant, input_sha256=source_hash, seed_namespace=case.seed_namespace,
                    files={filename:digest(frozen / filename) for filename in paths})
    save_json(frozen / 'manifest.json', manifest)
    return frozen
