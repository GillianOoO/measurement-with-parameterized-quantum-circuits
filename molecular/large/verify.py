"""Check fresh outputs against certified references. No fit reads this module."""

import csv
import json
import math

import numpy as np

from .evaluate import read_frozen
from .fit import BASE, digest, save_json


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare_rows(actual, reference):
    """Require matching grids, integer choices, strings and numerical values."""
    left, right = rows(actual), rows(reference)
    if len(left) != len(right):
        raise AssertionError(f"{actual.name}: expected {len(right)} rows, found {len(left)}")
    largest = 0.
    for line, (a, b) in enumerate(zip(left, right), start=2):
        if a.keys() != b.keys():
            raise AssertionError(f"{actual.name}: changed columns")
        for key in b:
            if a[key] == b[key]:
                continue
            try:
                x, y = float(a[key]), float(b[key])
                largest = max(largest, abs(x - y))
                if math.isclose(x, y, abs_tol=1e-11, rel_tol=1e-10):
                    continue
            except ValueError:
                pass
            raise AssertionError(
                f"{actual.name}:{line} {key}: expected {b[key]}, found {a[key]}")
    return {"rows": len(left), "max_abs_error": largest}


def check_design(case, output, reference):
    frozen = output / "frozen"
    manifest = read_frozen(frozen)
    if digest(case.integral_file) != manifest["input_sha256"]:
        raise AssertionError("Input file changed since selection.")
    if manifest["input_sha256"] != read_frozen(reference / "frozen")["input_sha256"]:
        raise AssertionError("Unexpected input for this benchmark.")
    report = {}
    for filename in ("trials.csv", "candidates.csv", "frozen/selected.csv"):
        report[filename] = compare_rows(output / filename, reference / filename)
    fitted = json.loads((frozen / "weight_fit.json").read_text())
    recorded = json.loads((reference / "frozen" / "weight_fit.json").read_text())
    np.testing.assert_allclose(fitted.pop("weights"), recorded.pop("weights"),
                               atol=1.e-11, rtol=1.e-10)
    if fitted != recorded:
        raise AssertionError("Calibration split, feasible grid or accuracy count changed.")
    selected = rows(frozen / "selected.csv")
    for row in selected:
        shots = np.array(json.loads(row["shots"]))
        if len(shots) != int(row["Kdd"]) + 1 or sum(shots) != int(row["T"]) or min(shots) < 1:
            raise AssertionError(f"Invalid allocation at T={row['T']}")
    for name in manifest["files"]:
        if not name.endswith(".npz"):
            continue
        with np.load(frozen / name) as a, np.load(reference / "frozen" / name) as b:
            if set(a.files) != set(b.files):
                raise AssertionError("Frozen arrays changed.")
            for key in b.files:
                np.testing.assert_allclose(a[key], b[key], atol=1.e-10, rtol=1.e-10)
    _, _, g = case.read()
    max_error = 0.
    for k in case.ranks:
        for d in (1, 2, 3):
            path = output / "fits" / f"K{k:02d}_dR{d}"
            audit = json.loads(path.with_suffix(".json").read_text())
            if audit["input_sha256"] != manifest["input_sha256"]:
                raise AssertionError(f"Fit {path.name} used different input.")
            with np.load(path.with_suffix(".npz")) as fit:
                u, z, model = fit["rotations"], fit["tensors"], fit["fitted_eri"]
            direct = np.einsum("tpk,tqk,tkl,trl,tsl->pqrs", u, u, z, u, u, optimize=True)
            np.testing.assert_allclose(direct, model, atol=1.e-11, rtol=1.e-10)
            obj = .5 * np.sum((direct - g)**2) + audit["rho"] * np.sum(z**2)
            max_error = max(max_error, abs(float(obj) - audit["final_objective"]))
    if max_error > 1.e-10:
        raise AssertionError("Inconsistent fitted tensor objective.")
    report["fit_count"] = len(case.ranks) * 3
    report["max_fit_objective_error"] = max_error
    return report


def verify(case, output, replay=False):
    """Check both the frozen-design interface and the independent evaluation."""
    reference = BASE / "reference" / case.name
    report = {"molecule": case.name, "replay": replay}
    if replay:
        read_frozen(reference / "frozen")
    else:
        report["preprocessing"] = check_design(case, output, reference)
    evaluation = output / "evaluation"
    for name in ("curve.csv", "inverse.csv", "noise.csv", "replicates.csv", "noise_replicates.csv"):
        report[name] = compare_rows(evaluation / name, reference / name)
    for axis, curve, reps in (("T", "curve.csv", "replicates.csv"),
                              ("p", "noise.csv", "noise_replicates.csv")):
        records = rows(evaluation / reps)
        for row in rows(evaluation / curve):
            residuals = [float(x["estimate"]) - float(x["target"])
                         for x in records if x[axis] == row[axis]]
            if len(residuals) != 50:
                raise AssertionError("Expected 50 independent repetitions per point.")
            computed = math.sqrt(math.fsum(r * r for r in residuals) / len(residuals))
            np.testing.assert_allclose(computed, float(row["rmse"]), atol=1.e-12, rtol=0.)
    summary = json.loads((evaluation / "summary.json").read_text())
    if summary["required_001"] != int(rows(evaluation / "inverse.csv")[0]["T_required"]):
        raise AssertionError("Inconsistent inverse shot requirement.")
    report["status"] = "pass"
    save_json(output / "verification.json", report)
    print(case.name, "verified", "(frozen replay)" if replay else "(fresh fits)", flush=True)
