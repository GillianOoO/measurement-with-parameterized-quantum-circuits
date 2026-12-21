"""Post-selection simulation. This module is never imported by the fit or freeze stages."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import hashlib
import json
import math

import numpy as np

from .catalog import CASES, INPUTS, digest, read_csv, save_csv


def sample_seed(case, shots, k):
    """Stable stream names for the two measurement protocols."""
    if case.startswith("H4_R"):
        stream = f"h4-all-bond-figure3a-srcdf-shallow-collector-v2|{case[3:-1]}"
    else:
        stream = f"standalone-shallow-rcdf-v5-shallow-collector-calibration-resample|{case}"
    key = f"{stream}|T{shots}|K{k}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


@lru_cache(maxsize=1)
def minor_indices():
    sectors = []
    for size in range(1, 5):
        occupied = list(combinations(range(4), size))
        masks = [sum(1 << (3 - i) for i in row) for row in occupied]
        sectors.append((np.asarray(masks), np.asarray(occupied)))
    return sectors


def transform(rotation):
    """Determinant minors give the single-spin rotation on the benchmark register."""
    spin = np.zeros((16, 16))
    spin[0, 0] = 1.
    for sector, occ in minor_indices():
        minors = rotation[occ[:, None, :, None], occ[None, :, None, :]]
        spin[np.ix_(sector, sector)] = np.linalg.det(minors)
    return np.kron(spin, spin)


def probabilities_and_scores(model, state):
    """Only score Born outcomes with positive probability. No range search is performed."""
    rotations = np.array([transform(r) for r in model["rotations"]])
    prob = abs(rotations.transpose(0, 2, 1) @ state)**2
    totals = prob.sum(axis=1)
    if np.max(abs(totals - 1)) > 1.e-11:
        raise ValueError("A measurement basis is not normalized.")
    prob /= totals[:, None]
    scores = np.zeros_like(prob)
    for p, d, z, x in zip(prob, scores, model["Z"], model["x"]):
        support = np.flatnonzero(p)
        bits = (support[:, None] >> np.arange(7, -1, -1)) & 1
        occ = bits[:, :4] + bits[:, 4:]
        d[support] = .5 * np.einsum("bi,ij,bj->b", occ, z, occ) + occ @ (x - .5 * np.diag(z))
    mu = (prob * scores).sum(axis=1)
    variance = (prob * (scores - mu[:, None])**2).sum(axis=1)
    return prob, scores, float(model["constant"]) + mu.sum(), variance


def load_frozen(case, output):
    """Reject missing or changed settings before accessing any benchmark states."""
    if case not in CASES:
        raise ValueError(f"Unknown case {case!r}")
    folder = output / "frozen" / case
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    names = ["selection.csv", "calibration.json"] + [f"K{k:02d}.npz" for k in range(11)]
    if manifest["case"] != case or any(
        digest(folder / name) != manifest["files"][name] for name in names
    ):
        raise ValueError(f"Frozen design changed for {case}")
    models = []
    for name in names[2:]:
        with np.load(folder / name, allow_pickle=False) as z:
            model = {k: z[k] for k in ("rotations", "Z", "x", "constant", "depth", "full", "xa")}
        models.append(model)
    weights = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    return models, weights, read_csv(folder / "selection.csv")


def benchmark(case, output):
    """Evaluate a frozen case. No model fitting or selection occurs here."""
    models, weights, selected = load_frozen(case, output)
    i = CASES.index(case)
    with np.load(INPUTS / "states.npz", allow_pickle=False) as f:
        if f["cases"][i] != case:
            raise ValueError("Unexpected state order.")
        energy = float(f["energies"][i])
        state = f["states"][i]
    eligible = [len(c["Z"]) for c in models if float(c["full"]) <= .01]
    geometry = float(case[4:-1]) if case.startswith("H4_R") else (1.2 if case == "H4" else 3.4)
    curves, repeats, resources = [], [], []
    cache = {}
    for row in selected:
        exp, shots, k = row["experiment"], int(row["shots"]), int(row["Kdd"])
        c = models[k]
        count = len(c["Z"])
        depth = int(c["depth"])
        counts = np.array(json.loads(row["counts"]))
        if (row["case"] != case or len(counts) != count or np.any(counts < 1)
                or counts.sum() != shots or int(row["depth"]) != depth):
            raise ValueError(f"Invalid frozen allocation for {case}, T={shots}")
        if k not in cache:
            cache[k] = probabilities_and_scores(c, state)
        probs, scores, mean, variances = cache[k]
        n = 50 if case.startswith("H4_R") else 200
        seed = sample_seed(case, shots, k)
        rng = np.random.default_rng(seed)
        draws = np.full(n, float(c["constant"]))
        for p, d, t in zip(probs, scores, counts):
            draws += rng.multinomial(int(t), p, size=n) @ d / t
        emp = np.sqrt(np.mean((draws - energy)**2))
        bias = mean - energy
        var = (variances / counts).sum()
        meta = dict(mode="cert", molecule=case[:2], case=case, bond=geometry, experiment=exp, shots=shots)
        curve = dict(**meta, repeats=n, empirical_rmse=emp, analytic_rmse=math.sqrt(bias*bias + var),
                     analytic_bias=bias, analytic_variance=var, Kdd=k, Kset=count, L=count-k,
                     depth=depth, cnot_count=12*depth, cnot_depth=4*depth,
                     allocation_json=row["counts"], loss=float(row["loss"]),
                     eps_frobenius=float(c["full"]), projected_frobenius=float(c["xa"]),
                     wa=weights["wa"], ws=weights["ws"], seed=seed, target=energy)
        curves.append(curve)
        repeats.extend(dict(**meta, repeat=j, estimate=value, error=value-energy)
                       for j, value in enumerate(draws))
        if shots == 3000:
            req = max(count, shots*var/(.01**2 - bias*bias)) if abs(bias) < .01 else None
            resources.append(dict(**curve, k_eps=min(eligible) if eligible else "n.r.",
                                  required_continuous=req if req is not None else "n.r.",
                                  required_measurements=math.ceil(req) if req is not None else "n.r."))
    return curves, repeats, resources


def benchmark_all(cases, output, workers):
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(benchmark, cases, [output] * len(cases)))
    for idx, name in enumerate(("curves", "replicates", "resources")):
        rows = sorted(
            [r for result in results for r in result[idx]],
            key=lambda r: (r["experiment"], r["molecule"], r["bond"], r["shots"], r.get("repeat", 0)),
        )
        save_csv(output / "results" / f"{name}.csv", rows)
