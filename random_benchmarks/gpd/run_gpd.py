"""Fresh four-qubit GPD runs. Use only ../inputs and write an isolated result folder."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from circuit import DIM, STEPS, LEARNING_RATE, BASE_SEED, adj, initial_stream, fit

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "inputs"
BUDGETS = (12, 45, 160, 572, 2038, 7259, 25848)
CAL_BUDGETS = (100, 200, 300, 500, 800, 1200, 2000, 3000)
K_FIT, GUARD, PATIENCE = 10, 100, 5
ETA, EPS, REPEATS = .002, .01, 50
SAMPLE_VERSION = "periodic-iswap-gpd-stabilizer-balanced-v2"
SAMPLE_SEED = 20260902


def sample_seed(slug, budget):
    message = f"{SAMPLE_VERSION}|{slug}|{budget}|{SAMPLE_SEED}".encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:4], "little")


def allocate(total, widths):
    """Minimum-one/largest-remainder allocation. Return None for an infeasible K."""
    active = np.flatnonzero(widths > 0)
    if len(active) > total:
        return None
    counts = np.zeros(len(widths), np.int64)
    if not len(active):
        return counts, 0.
    w = widths[active]
    q = (total-len(active)) * w / np.sum(w)
    floor = np.floor(q).astype(np.int64)
    counts[active] = 1 + floor
    order = np.lexsort((active, -(q-floor)))
    counts[active[order[:total-counts.sum()]]] += 1
    assert counts.sum() == total
    return counts, float(np.sum(w**2 / counts[active]))


def calibrate(probes, u, d, residuals, widths):
    """Freeze the two weights from training states only, before any stopping test."""
    k_values = range(1, K_FIT + 1)
    probs = np.abs(u @ probes) ** 2
    mean = np.einsum("ki,kij->kj", d, probs)
    second = np.einsum("ki,kij->kj", d**2, probs)
    variance = np.maximum(0., second - mean**2).mean(axis=1)
    ratios, sampling = [], []
    for k in k_values:
        r = residuals[k]
        xa = np.linalg.norm(r)
        if xa > 0:
            signed_bias = np.sum(probes.conj() * (r @ probes), axis=0).real
            ratios.append(np.mean((signed_bias/xa)**2))
        for total in CAL_BUDGETS:
            counts, q = allocate(total, widths[:k])
            if q <= 0:
                continue
            active = counts > 0
            actual = np.sum(variance[:k][active] / counts[active])
            sampling.append((q, actual/q))
    q_min = max(1e-30, 1e-12*np.median([q for q, _ in sampling]))
    selected = [ratio for q, ratio in sampling if q > q_min]
    if not ratios or not selected:
        raise ValueError("Missing eligible calibration strata")
    return math.sqrt(np.mean(ratios)), math.sqrt(np.mean(selected))


class Trajectory:
    def __init__(self, benchmark, instance):
        self.ids = dict(benchmark=benchmark, instance=instance)
        self.slug = f"{benchmark}4_seed0_{instance}"
        self.h = np.load(INPUT / f"{benchmark}_hamiltonian_4_{instance}.npy")
        self.constant = float(np.trace(self.h).real / DIM)
        r0 = self.h - self.constant * np.eye(DIM)
        self.residuals = [r0.astype(complex)]
        self.xa = [float(np.linalg.norm(r0))]
        self.angles, self.u, self.d, self.widths = [], [], [], []
        self.anchors = {t: math.inf for t in BUDGETS}
        self.frontier, self.selected, self.events = [], {}, []
        self.stall = 0

    def score(self, k):
        updates = []
        for total in BUDGETS:
            allocation = allocate(total, np.asarray(self.widths[:k]))
            if allocation is None:
                continue
            counts, q = allocation
            loss = math.hypot(self.wa * self.xa[k], self.ws * math.sqrt(q))
            row = dict(**self.ids, shots=total, k=k, approximation_frobenius=self.xa[k],
                       sampling_feature=math.sqrt(q), loss=loss, wa=self.wa, ws=self.ws,
                       allocation_json=json.dumps(counts.tolist()))
            self.frontier.append(row)
            # Strict comparison in ascending K order breaks exact ties toward smaller K.
            if total not in self.selected or loss < self.selected[total]["loss"]:
                self.selected[total] = row
            if loss < (1-ETA) * self.anchors[total]:
                self.anchors[total] = loss
                updates.append(total)
        self.stall = 0 if k <= K_FIT or updates else self.stall + 1
        self.events.append(dict(**self.ids, k=k, stall=self.stall, updates=json.dumps(updates)))

    def append(self, theta, u, d, r, probes):
        k = len(self.residuals)
        if not np.allclose(u @ adj(u), np.eye(DIM), rtol=0., atol=1e-12):
            raise ArithmeticError("Circuit lost unitarity")
        self.angles.append(theta.copy())
        self.u.append(u.copy())
        self.d.append(d.copy())
        self.residuals.append(r.copy())
        self.widths.append(float(np.ptp(d) / 2))
        self.xa.append(float(np.linalg.norm(r)))
        if abs(self.xa[-2]**2 - self.xa[-1]**2 - np.dot(d, d)) > 1.e-11:
            raise ArithmeticError("Pythagorean residual check failed")
        if k == K_FIT:
            self.wa, self.ws = calibrate(probes, np.asarray(self.u), np.asarray(self.d),
                                         self.residuals, np.asarray(self.widths))
            for j in range(K_FIT+1):
                self.score(j)
        elif k > K_FIT:
            self.score(k)
        return self.stall >= PATIENCE

    def measure(self, rho, folder):
        """Only called once all instances are stopped and all budgets fixed."""
        u, d = np.asarray(self.u), np.asarray(self.d)
        target = float(np.trace(rho @ self.h).real)
        probs = (u @ rho @ adj(u)).diagonal(axis1=-2, axis2=-1).real
        if probs.min() < -1.e-13 or np.max(np.abs(probs.sum(axis=1) - 1.)) > 1.e-12:
            raise ArithmeticError("Invalid Born probabilities")
        probs = np.maximum(0., probs)
        probs /= probs.sum(axis=1, keepdims=True)
        mean = (probs*d).sum(axis=1)
        variances = (probs*(d-mean[:, None])**2).sum(axis=1)
        np.savez_compressed(folder / f"{self.slug}.npz", angles=self.angles, unitaries=u,
                            diagonals=d, probabilities=probs, constant=self.constant,
                            full_residual_frobenius=self.xa, wa=self.wa, ws=self.ws)
        k_eps = next((k for k, x in enumerate(self.xa) if x <= EPS), "")
        instances, repeats = [], []
        for t in BUDGETS:
            row = self.selected[t]
            k = row["k"]
            ids = dict(**self.ids, shots=t)
            counts = json.loads(row["allocation_json"])
            seed = sample_seed(self.slug, t)
            rng = np.random.default_rng(seed)
            estimates = np.full(REPEATS, self.constant)
            variance = 0.
            for i, count in enumerate(counts):
                if count:
                    variance += variances[i]/count
                    estimates += rng.multinomial(count, probs[i], size=REPEATS) @ d[i] / count
                else:
                    assert np.ptp(d[i]) == 0.
                    estimates += d[i, 0]
            bias = float(self.constant + mean[:k].sum() - target)
            if abs(bias + np.trace(rho @ self.residuals[k]).real) > 1e-12:
                raise ArithmeticError("Bias from Born probabilities disagrees with residual")
            instances.append(dict(**ids, empirical_rmse=math.sqrt(np.mean((estimates-target)**2)),
                                  analytic_bias=bias, analytic_variance=variance, selected_k=k,
                                  used_measurements=sum(counts), loss=row["loss"],
                                  approximation_frobenius=self.xa[k], allocation_json=row["allocation_json"],
                                  target_expectation=target, effective_terminal_k=len(d), k_eps=k_eps,
                                  empirical_seed=seed, analytic_rmse=math.sqrt(bias**2+variance),
                                  wa=self.wa, ws=self.ws))
            repeats.extend(dict(**ids, repeat=j, estimate=x) for j, x in enumerate(estimates, 1))
        return instances, repeats


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "build/gpd")
    args = parser.parse_args()
    start = time.perf_counter()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a fresh --output directory, found existing files at {out}")
    (out / "cases").mkdir(parents=True)
    with np.load(INPUT / "calibration_states.npz") as z:
        probes = z["states"][:, z["split"] == 0]
    assert probes.shape == (16, 298)
    cases = [Trajectory(b, i) for b in ("sparse", "dense") for i in range(1, 51)]
    active = cases[:]
    keys, inits = [], []
    stream = initial_stream()
    progress = []
    for k in range(1, GUARD+1):
        key, theta0 = next(stream)
        keys.append(key)
        inits.append(theta0)
        batch = np.stack([s.residuals[-1] for s in active])
        results = fit(batch, theta0)
        remaining = []
        for state, record in zip(active, zip(*results)):
            if not state.append(*record, probes):
                remaining.append(state)
        msg = f"K={k}, generated={len(active)}, continuing={len(remaining)}, elapsed={time.perf_counter()-start:.2f}s"
        print(msg, flush=True)
        progress.append(msg)
        active = remaining
        if not active:
            break
    if active:
        raise RuntimeError("100-fragment guard reached before the prescribed stopping condition")
    np.savez(out / "initializations.npz", keys=keys, angles=inits)
    write_csv(out / "frontier.csv", [r for s in cases for r in s.frontier])
    write_csv(out / "stopping.csv", [r for s in cases for r in s.events])
    rho = np.load(INPUT / "common_input_state.npy")
    instances, repeats = [], []
    for s in cases:
        rows, draws = s.measure(rho, out / "cases")
        instances.extend(rows)
        repeats.extend(draws)
    assert len(instances) == 700 and len(repeats) == 35000
    write_csv(out / "instances.csv", instances)
    write_csv(out / "replicates.csv", repeats)
    manifest = dict(
        method="GPD", implementation="online, double precision", python=platform.python_version(),
        numpy=np.__version__, platform=platform.platform(), optimizer_steps=STEPS, lr=LEARNING_RATE,
        base_seed=BASE_SEED, sampling_version=SAMPLE_VERSION, sample_seed=SAMPLE_SEED,
        calibration_seed=918273, calibration_shots=CAL_BUDGETS, train_size=probes.shape[1],
        shots=BUDGETS, K_fit=K_FIT, guard=GUARD, patience=PATIENCE, eta=ETA, eps=EPS,
        cases=len(cases), selections=len(instances), estimates=len(repeats),
        fragments=sum(len(s.d) for s in cases),
        missing_eps=sum(r["k_eps"] == "" for r in instances) // len(BUDGETS),
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [Path(__file__), HERE / "circuit.py"]},
        elapsed_s=time.perf_counter()-start, progress=progress)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done: {manifest['fragments']} fragments, {manifest['estimates']} estimates.", flush=True)


if __name__ == "__main__":
    main()
