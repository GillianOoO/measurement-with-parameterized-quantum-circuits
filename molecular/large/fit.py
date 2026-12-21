"""Input contract and independent shallow fits for each rank and depth."""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

# Establish these before importing BLAS. The command-line entry point also
# sets them for spawned workers.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
from .shallow_rcdf import optimize_shallow_rcdf

BASE = Path(__file__).resolve().parent
RANKS = (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 45, 50)
BUDGETS = (1300, 1600, 2000, 2400, 3000)


@dataclass(frozen=True)
class Case:
    """Real, closed-shell input with orbitals in occupied-first order."""
    name: str
    integral_file: Path
    electrons: int
    output: Path
    ranks: tuple[int, ...] = RANKS
    budgets: tuple[int, ...] = BUDGETS
    seed_namespace: str = "molecular-srdd-v1"
    require_interior: bool = True

    def read(self):
        with np.load(self.integral_file, allow_pickle=False) as data:
            h = data["one_body_integrals"]
            c = float(data["nuclear_repulsion_hartree"])
            raw = data["two_body_integrals_openfermion_order"].transpose(0, 3, 1, 2)
        m = len(h)
        if h.shape != (m, m) or raw.shape != (m,) * 4 or m < 2:
            raise ValueError("Expected square h and a matching four-index repulsion tensor.")
        if np.iscomplexobj(h) or np.iscomplexobj(raw):
            raise ValueError("Only real spatial integrals are supported.")
        if not np.isfinite(c) or not np.isfinite(h).all() or not np.isfinite(raw).all():
            raise ValueError("Inputs must be finite.")
        if not isinstance(self.electrons, (int, np.integer)) or self.electrons % 2 or not 0 < self.electrons < 2 * m:
            raise ValueError("Specify a positive even electron count below 2m.")
        if any(not isinstance(v, (int, np.integer)) for v in (*self.ranks, *self.budgets)):
            raise ValueError("Rank and budget grids must use integer entries.")
        if not self.ranks or tuple(sorted(set(self.ranks))) != self.ranks or min(self.ranks) < 1:
            raise ValueError("Specify increasing positive distinct integer ranks.")
        if not self.budgets or min(self.budgets) < max(self.ranks) + 1:
            raise ValueError("Each budget must cover the largest rank plus one setting.")
        axes = ((0, 1, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2),
                (2, 3, 0, 1), (3, 2, 0, 1), (2, 3, 1, 0), (3, 2, 1, 0))
        g = sum(raw.transpose(ax) for ax in axes) / 8
        if not np.allclose(raw, g, atol=1.e-10, rtol=1.e-10) or not np.allclose(
                h, h.T, atol=1.e-10, rtol=1.e-10):
            raise ValueError("Check integral symmetry and the specified OpenFermion ordering.")
        return c, .5 * (h + h.T), g


def benchmark_case(name):
    # Preserve the random seed namespaces used for the published probe splits.
    if name == "N2":
        ne = 14
        ranks = RANKS + (55, 60)
        namespace = "h2o-n2-fullspace-srcdf-vs-pauli-shallow-collector-v5-huang2021"
    elif name == "BeH2":
        ne = 6
        ranks = RANKS
        namespace = "beh2-archived-jw-fullspace-srcdf-vs-pauli-shallow-collector-v3"
    else:
        raise ValueError("Use BeH2, N2 or supply a custom Case.")
    return Case(name, BASE / "inputs" / f"{name}.npz", ne,
                BASE / "runs" / name, ranks=ranks, seed_namespace=namespace)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist(), allow_nan=False)
                    + "\n", encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit(job):
    case, k, depth = job
    _, _, g = case.read()
    u, z, fitted, audit = optimize_shallow_rcdf(
        g, k, depth, 1e-6, 4, 20, 1e-7, f"{case.name}|K{k}")
    path = case.output / "fits" / f"K{k:02d}_dR{depth}"
    np.savez_compressed(path.with_suffix(".npz"), rotations=u, tensors=z, fitted_eri=fitted)
    audit.update(name=case.name, input_sha256=digest(case.integral_file))
    save_json(path.with_suffix(".json"), audit)
    print(case.name, f"K={k} d={depth} ERI residual={np.linalg.norm(g - fitted):.8g}", flush=True)


def fit_all(case, workers=1):
    """Compute all fits afresh. Do not reuse results from another input."""
    case.read()
    (case.output / "fits").mkdir(parents=True, exist_ok=True)
    jobs = [(case, k, d) for k in reversed(case.ranks) for d in (3, 2, 1)]
    if workers == 1:
        for job in jobs:
            _fit(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_fit, jobs))
