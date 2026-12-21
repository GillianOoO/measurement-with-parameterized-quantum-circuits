"""Input and output conventions shared by the two isolated SRDD stages."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
WORK = ROOT / "work"
CASES = ("H4", "H6") + tuple(f"H4_R{i / 10:.1f}A" for i in range(4, 45, 2))
MAIN = (100, 200, 300, 500, 800, 1200, 2000, 3000)
SUPPLEMENT = (500, 965, 1864, 3598, 6947, 13413, 25897, 50000)


def workload(case, shots=None):
    if case not in CASES:
        raise ValueError(f"Unknown case {case!r}. See molecular.small.catalog.CASES.")
    if shots is not None:
        budgets = list(shots)
        if not budgets or any(isinstance(x, bool) or not isinstance(x, (int, np.integer))
                              or x < 1 for x in budgets):
            raise ValueError("Supply a nonempty sequence of positive integer shot counts.")
        return [("custom", int(n)) for n in dict.fromkeys(budgets)]
    if case.startswith("H4_R"):
        return [("bond", 2038)]
    grid = [("main", n) for n in MAIN]
    if case == "H4":
        grid.extend(("si", n) for n in SUPPLEMENT)
    return grid


def integrals(case):
    i = CASES.index(case)
    with np.load(INPUTS / "integrals.npz", allow_pickle=False) as z:
        if z["cases"][i] != case:
            raise ValueError("Integral archive order does not match case labels.")
        return float(z["constant"][i]), z["h"][i], z["G"][i]


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def dump(path, record):
    text = json.dumps(record, indent=2, allow_nan=False, default=lambda v: v.tolist())
    path.write_text(text + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
