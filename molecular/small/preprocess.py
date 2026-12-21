"""State-independent selection, starting from electronic integrals and tensor fits."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import numpy as np

from .algebra import Action, certified, frobenius, leaf_params, params
from .catalog import INPUTS, digest, dump, integrals, read_csv, save_csv, workload
from .protocol import calibrate, cover, redistribute, select


@lru_cache(maxsize=1)
def probes():
    """Build a sparse action from the one- and two-determinant probe supports."""
    rows = read_csv(INPUTS / "probes.csv")
    records, groups = [], {}
    for row in rows:
        if groups.setdefault(row["group_id"], row["split"]) != row["split"]:
            raise ValueError("A calibration group crosses dataset splits.")
        # Leftmost bit in the archive refers to the first spin orbital.
        a = int(row["basis_a"][::-1], 2)
        if not row["basis_b"]:
            records.append([(a, 1.)])
        else:
            b = int(row["basis_b"][::-1], 2)
            phase = np.exp(1j * float(row["relative_phase_radians"]))
            records.append([(a, 1. / np.sqrt(2)), (b, phase / np.sqrt(2))])
    train = np.array([p["split"] == "train" for p in rows])
    if len(rows) != 500 or train.sum() != 300:
        raise ValueError("Expected 300 training states among 500 grouped probes.")
    return Action(4, records), train


def depth_choice(folder, manifest, k, h, g):
    if not k:
        return 1, np.empty((0, 4, 4)), np.empty((0, 4, 4)), []
    trials = []
    for d in (1, 2, 3):
        path = folder / f"K{k:02d}_d{d}.npz"
        if manifest["fits"][path.name] != digest(path):
            raise ValueError(f"Fit checksum mismatch for {path.name}")
        with np.load(path, allow_pickle=False) as z:
            score = frobenius(np.zeros_like(h), g - z["tensor"], 4)
            trials.append((score, d, z["rotations"], z["Z"]))
    minimum = min(x[0] for x in trials)
    _, depth, rot, z = next(x for x in trials if x[0] <= minimum + 1.e-12)
    return depth, rot, z, [x[0] for x in trials]


def freeze(case, output, grid=None):
    """Freeze coefficients, active rotations, allocations and budget choices."""
    if grid is None:
        grid = workload(case)
    folder = output / "frozen" / case
    folder.mkdir(parents=True, exist_ok=True)
    fits = output / "fits" / case
    source = json.loads((fits / "manifest.json").read_text(encoding="utf8"))
    if source["integrals"] != digest(INPUTS / "integrals.npz"):
        raise ValueError("Fit and electronic input do not match.")
    constant, h, g = integrals(case)
    action, train = probes()
    choices, files = [], []
    for k in range(11):
        depth, rot, tensor, scores = depth_choice(fits, source, k, h, g)
        collector, shares, f3 = redistribute(h, rot, tensor)
        depth, bases, eta, info = cover(case, collector, rot, depth)
        linear = eta.copy()
        linear[:k] += shares
        z = np.zeros((len(bases), 4, 4))
        z[:k] = tensor
        coeff = leaf_params(bases, z, linear)
        residual = params(h, g) - coeff.sum(axis=0)
        dh, dg = residual[:16].reshape(h.shape), residual[16:].reshape(g.shape)
        xa = frobenius(dh, dg, 4)
        full = frobenius(dh, dg, None)
        scale = certified(z, linear)
        if not np.all(scale > 0):
            raise ValueError(f"Unexpected constant setting for {case}, rank {k}.")
        # The target and the approximation have the same scalar term.
        mu, var = action.moments(np.vstack((coeff, -residual)))
        rec = dict(Kdd=k, Kset=len(bases), depth=depth, xa=xa, scale=scale,
                   var=var[:, :-1].T, bias=mu[:, -1])
        choices.append(rec)
        path = folder / f"K{k:02d}.npz"
        np.savez_compressed(path, rotations=bases, x=linear, Z=z, full=full,
                            constant=constant, **rec)
        files.append(path)
        dump(path.with_suffix(".json"), dict(cover=info, f3=f3, depth_scores=scores))
    weights = calibrate(choices, train)
    dump(folder / "calibration.json", weights)
    selected, frontier = [], []
    for exp, shots in grid:
        winner, candidates = select(shots, choices, weights)
        for cand in candidates:
            c = choices[cand["Kdd"]]
            row = dict(case=case, experiment=exp, shots=shots, Kdd=c["Kdd"], Kset=c["Kset"],
                       depth=c["depth"], loss=cand["loss"], counts=json.dumps(cand["counts"].tolist()))
            active = cand["Kdd"] == winner["Kdd"]
            frontier.append(dict(**row, selected=active, xa=cand["xa"], xs=cand["xs"]))
            if active:
                selected.append(row)
    save_csv(folder / "selection.csv", selected)
    save_csv(folder / "frontier.csv", frontier)
    files.extend([folder / "selection.csv", folder / "calibration.json"])
    dump(folder / "manifest.json", {
        "case": case, "integrals": source["integrals"], "probes": digest(INPUTS / "probes.csv"),
        "files": {p.name: digest(p) for p in files},
    })
    return selected


def freeze_all(cases, output, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(freeze, cases, [output] * len(cases)))
    save_csv(output / "results" / "selection.csv", [r for case in rows for r in case])
