"""Independent trajectory noise with one common draw per shot across p, distinct across repetitions."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from .noise import P_GRID, evolved_alpha, replay_srdd_setting, seed


def write(path, records):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def assemble(name, root):
    out = root / name / 'evaluation'
    summary = json.loads((out / 'summary.json').read_text())
    with (out / 'replicates.csv').open() as stream:
        zero = np.array([float(r['estimate']) for r in csv.DictReader(stream) if r['T'] == '3000'])
    with np.load(out / 'settings.npz') as data:
        ci, masks, layout = data['ci'], data['masks'], data['layout']
        m = int(data['m'])
        target = float(data['exact_energy'])
        mean = float(data['constant'])
        variance = 0.
        totals = np.full((9, 50), mean)
        bits = ((masks[:, None] >> np.arange(m - 1, -1, -1)) & 1).astype(float)
        occ = bits[:, None, :] + bits[None, :, :]
        norm_error = 0.
        for i, count in enumerate(data['shots']):
            with np.load(out / 'settings' / f'{name}_{i:03d}.npz') as samples:
                assert count == int(samples['count']) and int(samples['seed']) == seed(name, i)
                totals += samples['contributions']
                norm_error = max(norm_error, float(samples['maximum_norm_error']))
            initial = np.zeros((2**m, len(masks)), dtype=ci.dtype)
            initial[masks] = ci
            angles = data['angles'][i]
            pattern = np.zeros(len(angles), np.uint8)
            alpha = evolved_alpha(initial, layout, angles, pattern)[masks]
            initial[masks] = alpha.T
            both = evolved_alpha(initial, layout, angles, pattern)[masks].T
            probabilities = np.abs(both)**2
            vals = .5 * np.einsum('...i,ij,...j->...', occ, data['zbank'][i], occ) + occ @ data['linear'][i]
            mu = np.sum(probabilities * vals)
            mean += mu
            variance += np.sum(probabilities * (vals - mu)**2) / count
    assert abs(mean - target - summary['bias']) < 1.e-10
    assert abs(variance - summary['variance']) < 1.e-10
    rows = []
    replicates = []
    for p, estimates in zip(P_GRID, np.vstack((zero, totals))):
        rmse = float(np.sqrt(np.mean((estimates - target)**2)))
        rows.append(dict(molecule=name, method='SRDD', p=p, rmse=rmse, T=3000, repeat_count=50))
        for i, e in enumerate(estimates):
            replicates.append(dict(molecule=name, method='SRDD', p=p, repeat=i, estimate=e, target=target))
    write(out / 'noise.csv', rows)
    write(out / 'noise_replicates.csv', replicates)
    report = dict(noiseless_mean_error=abs(mean - target - summary['bias']),
            noiseless_variance_error=abs(variance - summary['variance']), maximum_norm_error=norm_error,
            nonzero_rates=9, settings=summary['K_set'], shots_per_rate=3000 * 50, empirical_estimates=500)
    (out / 'noise_check.json').write_text(json.dumps(report, indent=2))
    print('PASS', name, report, flush=True)


def simulate(names, workers, root):
    jobs = []
    for name in names:
        with np.load(root / name / 'evaluation' / 'settings.npz') as data:
            for i, count in enumerate(data['shots']):
                jobs.append((int(count), (name, i, root)))
    jobs = [x[1] for x in sorted(jobs, reverse=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(replay_srdd_setting, jobs))
    for name in names:
        assemble(name, root)
