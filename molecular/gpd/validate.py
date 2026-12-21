"""Independent CPU reconstruction of H4 GPD from the fitted angles.

No CUDA, JAX or optimization modules are imported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
T_EVAL = (500, 965, 1864, 3598, 6947, 13413, 25897, 50000)
T_CAL = (100, 200, 300, 500, 800, 1200, 2000, 3000)


def matrix(angles):
    """Unitary assembled directly from tensor products and periodic iSWAPs."""
    def rotate(axis, theta):
        return np.eye(2)*np.cos(theta/2) - 1j*axis*np.sin(theta/2)
    u = np.eye(256, dtype=complex)
    for layer, triples in enumerate(angles):
        if layer:
            for a in range(layer % 2, 8, 2):
                b = (a + 1) % 8
                ix = np.arange(256)
                swap = ((ix >> (7-a)) ^ (ix >> (7-b))) & 1
                src = ix ^ (swap * ((128 >> a) | (128 >> b)))
                u = u[src] * np.where(swap, 1j, 1.)[:, None]
        w = np.eye(1)
        for alpha, beta, gamma in triples:
            w = np.kron(w, rotate(X, gamma) @ rotate(Y, beta) @ rotate(X, alpha))
        u = w @ u
    return u


def allocate(hw, shots):
    if not hw:
        return [], 0.
    if min(hw) <= 0 or len(hw) > shots:
        raise ValueError("Expected active, feasible H4 fragments")
    scale = np.asarray(hw)
    q = (shots - len(hw))*scale/scale.sum()
    n = 1 + np.floor(q).astype(int)
    order = sorted(range(len(n)), key=lambda i: (-(q[i] % 1), i))
    for i in order[:shots - n.sum()]:
        n[i] += 1
    if n.sum() != shots:
        raise ValueError("Measurement count mismatch")
    return n.tolist(), np.sum(scale**2/n)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verify(folder, resample=False):
    errors = {}

    def compare(field, value, reference):
        err = float(np.max(abs(np.asarray(value) - reference)))
        errors[field] = max(err, errors.get(field, 0.))
        if not err < 1.e-10:
            raise ArithmeticError(f"{field} mismatch of {err:g}")

    with np.load(ROOT / "inputs" / "H4_target_state.npz", allow_pickle=False) as z:
        state, h = z["ground_state"], z["target"]
        idx = np.array([i for i in range(256) if i.bit_count() == 4])
        compare("sector", idx, z["sector_indices"])
    with np.load(ROOT / "inputs" / "calibration_states.npz", allow_pickle=False) as z:
        p = z["states"][:, z["split"] == 0]
    if p.shape != (256, 300):
        raise ValueError("Invalid training split")
    compare("probe support", np.sum(abs(p[idx])**2, axis=0), 1.)
    target = np.vdot(state, h @ state).real
    compare("ground state", h @ state, target*state)
    compare("ground energy", target, np.linalg.eigvalsh(h[np.ix_(idx, idx)])[0])
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        parameters, saved, norm2 = z["parameters"], z["diagonals"], z["residual_squared"]
    terminal = int(manifest["terminal_k"])
    if terminal > 100 or parameters.shape != (terminal, 13, 8, 3):
        raise ValueError("Incorrect trajectory length or circuit depth")
    c = np.trace(h).real / 256
    r = h - c * np.eye(256)
    xa = [np.linalg.norm(r[np.ix_(idx, idx)])]
    hw, va, ba, prob, scales = [], [], [], [], []
    for k, theta in enumerate(parameters, 1):
        u = matrix(theta)
        compare("unitarity", u @ u.conj().T, np.eye(256))
        d = (u @ r @ u.conj().T).diagonal().real
        compare("diagonal", d, saved[k-1])
        r = r - u.conj().T @ (d[:, None]*u)
        compare("squared residual", np.linalg.norm(r)**2, norm2[k-1])
        xa.append(np.linalg.norm(r[np.ix_(idx, idx)]))
        hw.append(np.ptp(d)/2)
        q = abs(u @ state)**2
        compare("normalization", q.sum(), 1.)
        prob.append(q / q.sum())
        scales.append(d)
        if k <= 10:
            bias = np.sum(p.conj() * (r @ p), axis=0).real
            ba.append(np.mean((bias/xa[k])**2))
            pr = abs(u @ p)**2
            va.append(float(np.mean(d**2 @ pr - (d @ pr)**2)))

    calibration = []
    strata = {(int(r["k"]), int(r["shots"])): r for r in read(folder / "calibration_strata.csv")}
    if len(strata) != 80:
        raise ValueError("Incomplete calibration grid")
    for k in range(1, 11):
        for t in T_CAL:
            counts, q = allocate(hw[:k], t)
            variance = np.sum(np.asarray(va[:k])/counts)
            s = strata[k, t]
            compare("stratum squared bias", ba[k-1]*xa[k]**2, float(s["mean_train_squared_bias"]))
            compare("stratum variance", variance, float(s["mean_train_variance"]))
            compare("stratum sampling feature", q, float(s["sampling_feature_squared"]))
            calibration.append((q, variance/q))
    threshold = max(1.e-30, 1.e-12*np.median([x for x, _ in calibration]))
    wa = math.sqrt(np.mean(ba))
    ws = math.sqrt(np.mean([v for x, v in calibration if x > threshold]))
    compare("weights", [wa, ws], manifest["weights"])
    frontier = {(int(r["k"]), int(r["shots"])): r for r in read(folder / "frontier.csv")}
    if len(frontier) != len(T_EVAL)*len(xa):
        raise ValueError("Incomplete evaluation grid")
    best, anchors, stalled = {}, {}, 0
    for k, x in enumerate(xa):
        updates = []
        for t in T_EVAL:
            counts, q = allocate(hw[:k], t)
            loss = math.hypot(wa*x, ws*math.sqrt(q))
            point = frontier[k, t]
            if counts != json.loads(point["allocation"]):
                raise ValueError(f"Incorrect allocation at K={k}, T={t}")
            compare("loss", loss, float(point["loss"]))
            compare("projection", x, float(point["approximation_feature"]))
            if loss < .998 * anchors.get(t, math.inf):
                anchors[t] = loss
                updates.append(str(t))
            best[t] = min(best.get(t, (math.inf, 0)), (loss, k))
        stalled = 0 if k <= 10 or updates else stalled + 1
        event = manifest["events"][k]
        if stalled != event["stalled"] or set(updates) != set(event["anchor_updates"]):
            raise ValueError(f"Stopping diagnostics disagree at prefix {k}")
        if stalled == 5 and k != terminal:
            raise ValueError("Trajectory continued beyond the stopping rule")
    if stalled != 5:
        raise ValueError("Trajectory stopped too early")

    rows = read(folder / "selected_results.csv")
    samples = read(folder / "empirical_replicates.csv")
    if tuple(int(r["shots"]) for r in rows) != T_EVAL or len(samples) != 1600:
        raise ValueError("Incomplete measurement grid")
    for row in rows:
        t = int(row["shots"])
        k = best[t][1]
        counts, _ = allocate(hw[:k], t)
        if k != int(row["selected_k"]) or counts != json.loads(row["allocation"]):
            raise ValueError(f"Incorrect selected design at T={t}")
        seed = int.from_bytes(hashlib.sha256(f"20261207|H4|{t}|{k}".encode()).digest()[:4], "little")
        if seed != int(row["empirical_seed"]):
            raise ValueError("Sampling seed mismatch")
        rng = np.random.default_rng(seed)
        est, mean, variance = np.full(200, c), c, 0.
        for i, count in enumerate(counts):
            q, d = prob[i], scales[i]
            mean += q @ d
            variance += q @ ((d - q @ d)**2) / count
            if resample:
                est += rng.multinomial(count, q, size=200) @ saved[i] / count
        recorded = [v for v in samples if int(v["shots"]) == t]
        if [int(v["repeat"]) for v in recorded] != list(range(200)):
            raise ValueError("Incorrect repetition indices")
        actual = np.array([float(v["estimate"]) for v in recorded])
        if resample:
            compare("resampling", est, actual)
        compare("sample errors", actual - target, np.array([float(v["error"]) for v in recorded]))
        compare("signed bias", mean - target, float(row["signed_bias"]))
        compare("variance", variance, float(row["variance"]))
        compare("analytic error", math.hypot(mean - target, math.sqrt(variance)), float(row["analytic_error"]))
        compare("empirical error", np.mean((actual - target)**2)**.5, float(row["empirical_error"]))
    return dict(status="PASS", fragments=terminal, points=len(rows), replicates=len(samples),
                resampled=resample, max_errors=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--resample", action="store_true", help="Replay the pinned NumPy random stream")
    args = parser.parse_args()
    print(json.dumps(verify(args.results, args.resample), indent=2))
