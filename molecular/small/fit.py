"""Refit the 30 positive-factor tensor models per electronic input."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .catalog import INPUTS, digest, dump, integrals
from .shallow_rcdf import optimize_shallow_rcdf


def fit_one(job):
    case, rank, depth, output = job
    _, _, tensor = integrals(case)
    folder = Path(output) / "fits" / case
    folder.mkdir(exist_ok=True, parents=True)
    rot, z, fitted, audit = optimize_shallow_rcdf(
        tensor, rank, depth, 1.e-6, 6, 40, 1.e-7, case
    )
    stem = f"K{rank:02d}_d{depth}"
    np.savez_compressed(folder / f"{stem}.npz", rotations=rot, Z=z, tensor=fitted)
    dump(folder / f"{stem}.json", audit)


def fit(cases, output, workers=1):
    """Recompute independent angular fits without accessing states or saved results."""
    jobs = [(case, k, d, output) for case in cases for k in range(1, 11) for d in (1, 2, 3)]
    if workers == 1:
        for job in jobs:
            fit_one(job)
    else:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(fit_one, jobs))
    for case in cases:
        folder = Path(output) / "fits" / case
        dump(folder / "manifest.json", {
            "integrals": digest(INPUTS / "integrals.npz"),
            "fits": {f.name: digest(f) for f in sorted(folder.glob("K*_d*.npz"))},
        })
