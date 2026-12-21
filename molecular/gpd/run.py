"""Fresh full-matrix GPD, using a CUDA optimizer and CPU evaluation."""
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

from .design import (
    Fragment, FrontierPoint, CALIBRATION_SHOTS, CALIBRATION_SIZES, integer_range_allocation,
)

ROOT = Path(__file__).resolve().parent
SHOTS = (500, 965, 1864, 3598, 6947, 13413, 25897, 50000)
CONFIG = dict(paper_depth=12, steps=600, starts=1, learning_rate=0.01,
              base_seed=20260808, calibration_seed=918273,
              relative_improvement=0.002, stall_patience=5, guard=100,
              repeats=200, empirical_seed=20261207)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def calibration(target, indices, frontier, folder):
    """Fit and freeze weights on the 300 training probes."""
    with np.load(ROOT / "inputs" / "calibration_states.npz", allow_pickle=False) as f:
        probes = f["states"]
        train = f["split"] == 0
    if probes.shape != (256, 500) or train.sum() != 300:
        raise ValueError("Unexpected calibration archive")
    exact = np.sum(probes.conj() * (target @ probes), axis=0).real
    approximation_ratios, sampling_strata, records = [], [], []
    for point in frontier:
        if point.size not in CALIBRATION_SIZES:
            continue
        xa = float(np.linalg.norm(point.residual[np.ix_(indices, indices)], "fro"))
        predicted = np.sum(probes.conj() * (point.approximate @ probes), axis=0).real
        bias = predicted - exact
        if xa > 0:
            approximation_ratios.append(float(np.mean(bias[train]**2)) / xa**2)
        variances = []
        for fragment in point.fragments:
            acted = fragment.matrix @ probes
            means = np.sum(probes.conj() * acted, axis=0).real
            variances.append(np.maximum(np.sum(abs(acted)**2, axis=0) - means**2, 0))
        ranges = np.array([f.half_range for f in point.fragments])
        for shots in CALIBRATION_SHOTS:
            allocation = integer_range_allocation(ranges, shots)
            q = float(sum(r*r/int(t) for r,t in zip(ranges,allocation) if t > 0))
            actual = sum(v / int(t) for v,t in zip(variances,allocation) if t > 0)
            response = float(np.mean(actual[train]))
            sampling_strata.append((point.size, shots, q, response))
            records.append(dict(k=point.size, shots=shots, approximation_feature=xa,
                                mean_train_squared_bias=float(np.mean(bias[train]**2)),
                                sampling_feature_squared=q, mean_train_variance=response))
    if len(approximation_ratios) != 10 or len(sampling_strata) != 80:
        raise RuntimeError("Incomplete molecular calibration grid")
    threshold = max(1e-30, 1e-12 * float(np.median([r[2] for r in sampling_strata if r[2] > 0])))
    eligible = [actual / q for _,_,q,actual in sampling_strata if q > threshold]
    wa = math.sqrt(max(float(np.mean(approximation_ratios)), 0))
    ws = math.sqrt(max(float(np.mean(eligible)), 0))
    write_csv(folder / "calibration_strata.csv", records)
    write_json(folder / "calibration.json", dict(weight_approximation=wa, weight_sampling=ws,
        calibration_sizes=list(CALIBRATION_SIZES), calibration_shots=list(CALIBRATION_SHOTS),
        sampling_ratio_threshold=threshold, target_state_used=False, training_states=int(train.sum())))
    return wa, ws


def score(point, shots, indices, weights):
    ranges = [fragment.half_range for fragment in point.fragments]
    allocation = integer_range_allocation(ranges, shots)
    xa = float(np.linalg.norm(point.residual[np.ix_(indices, indices)], "fro"))
    xs = math.sqrt(sum(r*r/int(t) for r,t in zip(ranges, allocation) if t > 0))
    return math.hypot(weights[0] * xa, weights[1] * xs), allocation, xa, xs


def freeze(frontier, weights, indices, folder):
    selected, candidate_rows = [], []
    for shots in SHOTS:
        choices = []
        for point in frontier:
            if sum(f.half_range > 0 for f in point.fragments) > shots:
                continue
            loss, allocation, xa, xs = score(point, shots, indices, weights)
            choices.append((loss, point.size, point, allocation))
            candidate_rows.append(dict(molecule="H4", shots=shots, k=point.size, loss=loss,
                                       approximation_feature=xa, sampling_feature=xs,
                                       allocation=json.dumps(allocation.tolist())))
        loss,k,point,allocation = min(choices, key=lambda row: (row[0], row[1]))
        selected.append((shots, k, point, allocation, loss))
    write_csv(folder / "frontier.csv", candidate_rows)
    return selected


def evaluate(target, selected, folder, terminal):
    with np.load(ROOT / "inputs" / "H4_target_state.npz", allow_pickle=False) as f:
        raw = f["ground_state"]
    state = raw / np.linalg.norm(raw)
    exact = float(np.vdot(state, target @ state).real)
    selected_rows, repeat_rows = [], []
    molecule = "H4"
    for shots, k, point, allocation, loss in selected:
        seed = int.from_bytes(hashlib.sha256(f"{CONFIG['empirical_seed']}|{molecule}|{shots}|{k}".encode()).digest()[:4], "little")
        rng = np.random.default_rng(seed)
        estimates = np.full(CONFIG["repeats"], point.constant, dtype=float)
        variance, means_sum, norm_deviation = 0.0, point.constant, 0.0
        operator_variance = 0.0
        for fragment,count in zip(point.fragments,allocation):
            if count <= 0:
                estimates += fragment.diagonal[0]
                means_sum += fragment.diagonal[0]
                continue
            probability = np.abs(fragment.unitary @ state)**2
            norm_deviation = max(norm_deviation, abs(float(probability.sum()) - 1))
            probability /= probability.sum()
            mean = float(probability @ fragment.diagonal)
            single_variance = max(float(probability @ (fragment.diagonal-mean)**2), 0)
            means_sum += mean
            variance += single_variance / int(count)
            acted = fragment.matrix @ state
            op_mean = float(np.vdot(state, acted).real)
            operator_variance += max(float(np.vdot(acted, acted).real)-op_mean**2,0)/int(count)
            counts = rng.multinomial(int(count), probability, size=CONFIG["repeats"])
            estimates += (counts @ fragment.diagonal) / int(count)
        bias = means_sum - exact
        analytic_error = math.sqrt(bias*bias + variance)
        empirical_error = float(np.sqrt(np.mean((estimates-exact)**2)))
        operator_mean = float(np.vdot(state, point.approximate @ state).real)
        row = dict(molecule=molecule, method="GPD", shots=shots, empirical_error=empirical_error,
                   analytic_error=analytic_error, bias=abs(bias), signed_bias=bias, variance=variance,
                   selected_k=k, repeats=CONFIG["repeats"], exact_expectation=exact,
                   approximate_expectation=means_sum, loss=loss, allocation=json.dumps(allocation.tolist()),
                   terminal_k=terminal, empirical_seed=seed,
                   max_probability_normalization_deviation=norm_deviation,
                   operator_absolute_bias=abs(operator_mean-exact),
                   normalized_Born_minus_operator_mean=means_sum-operator_mean,
                   normalized_Born_minus_operator_variance=variance-operator_variance)
        selected_rows.append(row)
        for repeat,estimate in enumerate(estimates):
            repeat_rows.append(dict(molecule=molecule,shots=shots,k=k,repeat=repeat,
                                    estimate=float(estimate),exact=exact,error=float(estimate-exact)))
    write_csv(folder / "selected_results.csv", selected_rows)
    write_csv(folder / "empirical_replicates.csv", repeat_rows)
    return selected_rows


def run(folder):
    from .optimizer import Solver

    folder.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "inputs" / "H4_target_state.npz", allow_pickle=False) as f:
        raw = f["target"]
        indices = np.array([i for i in range(256) if i.bit_count() == 4])
        if not np.array_equal(indices, f["sector_indices"]):
            raise ValueError("Unexpected particle number sector.")
        target = (raw + raw.conj().T) / 2.
    with np.load(ROOT / "inputs" / "initial_angles.npz", allow_pickle=False) as f:
        starts = f["angles"]
    if starts.shape != (CONFIG["guard"], 13, 8, 3):
        raise ValueError("Wrong number of starts or circuit angles.")
    solver = Solver()
    constant = float(np.trace(target).real / 256)
    approximate = constant * np.eye(256, dtype=complex)
    residual = target - approximate
    frontier = [FrontierPoint(0, constant, [], approximate.copy(), residual.copy())]
    fragments, angles, history = [], [], []
    weights, anchors, events, stalled = None, {}, [], 0

    def update(point):
        nonlocal stalled
        updates = {}
        for shots in SHOTS:
            loss, _, _, _ = score(point, shots, indices, weights)
            if loss < (1 - CONFIG["relative_improvement"]) * anchors.get(shots, math.inf):
                anchors[shots] = loss
                updates[str(shots)] = loss
        stalled = 0 if point.size <= 10 or updates else stalled + 1
        events.append(dict(k=point.size, anchor_updates=updates, stalled=stalled))

    for k, initial in enumerate(starts, 1):
        theta, u, d, next_residual = solver.fit(residual, initial.astype(float))
        check_diagonal = np.diag(u @ residual @ u.conj().T)
        if not np.allclose(d, check_diagonal, atol=1.e-12, rtol=0):
            raise ArithmeticError("GPU diagonal differs from CPU projection.")
        norm2 = float(np.linalg.norm(next_residual)**2)
        if abs(np.linalg.norm(residual)**2 - norm2 - d @ d) > 1.e-10:
            raise ArithmeticError("Projection identity failed.")
        residual = next_residual
        fragment = Fragment(u, d)
        fragments.append(fragment)
        angles.append(theta)
        history.append(norm2)
        approximate += fragment.matrix
        hermitian = (approximate + approximate.conj().T) / 2.
        point = FrontierPoint(k, constant, fragments.copy(), hermitian, target - hermitian)
        frontier.append(point)
        if k == 10:
            weights = calibration(target, indices, frontier, folder)
            for old in frontier:
                update(old)
        elif k > 10:
            update(point)
        print(f"Fragment {k}, squared residual {norm2:.9f}, stall count {stalled}", flush=True)
        if k > 10 and stalled >= CONFIG["stall_patience"]:
            break
    else:
        raise RuntimeError("The global stopping condition was not reached in 100 fragments.")
    selected = freeze(frontier, weights, indices, folder)
    evaluate(target, selected, folder, k)
    np.savez_compressed(folder / "trajectory.npz", parameters=angles, residual_squared=history,
                        diagonals=np.array([f.diagonal for f in fragments]))
    write_json(folder / "manifest.json", dict(
        config=CONFIG, measurement_counts=list(SHOTS), terminal_k=k, events=events,
        weights=weights, numpy=np.__version__, precision="double",
        stop_reason="No material improvement at any tracked count for five consecutive prefixes.",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work")
    run(parser.parse_args().output)
