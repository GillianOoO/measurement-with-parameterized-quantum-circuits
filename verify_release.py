"""Check the public results using only files in this checkout."""
from collections import defaultdict
from pathlib import Path
import math
import subprocess
import sys
import tempfile

from manuscript_data_gen.tables import BIG, ROOT, index, read, prepare


def check_molecular():
    refs = ROOT / 'manuscript_data_gen/reference'
    base = ROOT / 'molecular'
    with tempfile.TemporaryDirectory() as tmp:
        prepare(Path(tmp))
        for path in Path(tmp).glob("*.csv"):
            a, b = read(refs / path.name), read(path)
            assert len(a) == len(b)
            for x, y in zip(a, b):
                assert x.keys() == y.keys()
                for key in x:
                    if x[key] != y[key]:
                        assert math.isclose(float(x[key]), float(y[key]), rel_tol=1e-12, abs_tol=1e-14)
    points = read(refs / 'molecular.csv')
    by_key = {index(r['molecule'], r['method'], r['series'], r['x']): r for r in points}
    estimates = defaultdict(dict)

    def add(r, k, series, x):
        key = index(r['molecule'], k, series, x)
        target = r.get('target', r.get('exact', by_key[key]['target']))
        error = float(r['estimate']) - float(target)
        if 'error' in r:
            assert abs(error-float(r['error'])) < 2e-12
        i = int(r['repeat'])
        assert i not in estimates[key]
        estimates[key][i] = error

    for r in read(base / 'small/results/replicates.csv'):
        assert r['mode'] == 'cert'
        s = {'bond': 'scan', 'main': 'budget', 'si': 'si_h4'}[r['experiment']]
        add(r, 'SRDD', s, r['bond'] if s == 'scan' else r['shots'])
    for mol in BIG:
        folder = base / 'large/reference' / mol
        for r in read(folder / 'replicates.csv'):
            add(r, 'SRDD', 'budget', r['T'])
        for r in read(folder / 'noise_replicates.csv'):
            add(r, 'SRDD', 'noise', r['p'])
    for r in read(base / 'gpd/results/empirical_replicates.csv'):
        add(r, 'GPD', 'si_h4', r['shots'])
    for r in read(base / 'baselines/results/replicates.csv'):
        add(r, r['method'], r['series'], r[{'noise':'p', 'scan':'R'}.get(r['series'],'shots')])
    assert estimates.keys() == by_key.keys()
    for key, errors in estimates.items():
        n = len(errors)
        assert n == int(by_key[key]['repeats'])
        rmse = math.sqrt(math.fsum(x*x for x in errors.values()) / n)
        assert abs(rmse - float(by_key[key]['rmse'])) < 1e-11, key
    assert sum(map(len, estimates.values())) == 32500
    print('Verified 338 molecular points, 32,500 labelled estimates and all table joins.', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use normal Python without -O to enable numerical assertions.')
    check_molecular()
    subprocess.run([sys.executable, '-B', 'verify.py'], cwd=ROOT/'random_benchmarks', check=True)
