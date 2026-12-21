"""Compare a complete regenerated molecular run with the four published tables."""
from __future__ import annotations

from collections import defaultdict
import json
import math

from .catalog import ROOT, read_csv


def check(output):
    worst = 0.
    for name, count in {"selection": 45, "curves": 45, "replicates": 5850, "resources": 2}.items():
        ref = read_csv(ROOT / "results" / f"{name}.csv")
        new = read_csv(output / "results" / f"{name}.csv")
        if len(ref) != count or len(new) != count or ref[0].keys() != new[0].keys():
            raise ValueError(f"Unexpected row count or columns in {name}")
        for i, (x, y) in enumerate(zip(ref, new), 1):
            for key, expected in x.items():
                actual = y[key]
                if actual == expected:
                    continue
                try:
                    delta = abs(float(actual) - float(expected))
                except ValueError:
                    delta = math.inf
                if not delta < 1.e-10:
                    raise ValueError(f"{name} row {i}, {key} differs: {actual} vs {expected}")
                worst = max(worst, delta)
    errors = defaultdict(list)
    for r in read_csv(output / "results" / "replicates.csv"):
        key = (r["case"], r["experiment"], r["shots"])
        errors[key].append(float(r["error"]))
    for r in read_csv(output / "results" / "curves.csv"):
        key = (r["case"], r["experiment"], r["shots"])
        n = json.loads(r["allocation_json"])
        if min(n) < 1 or sum(n) != int(r["shots"]) or len(n) != int(r["Kset"]):
            raise ValueError(f"Invalid allocation for {key}")
        values = errors[key]
        rmse = math.sqrt(sum(x*x for x in values) / len(values))
        if len(values) != int(r["repeats"]) or abs(rmse - float(r["empirical_rmse"])) > 1.e-12:
            raise ValueError(f"Inconsistent repetitions for {key}")
    print(f"Matched 45 curve rows, 5,850 estimates and 2 resource rows. Maximum difference {worst:g}.")
