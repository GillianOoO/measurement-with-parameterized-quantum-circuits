"""State-independent SRDD. Return orbital rotations and score coefficients on disk."""
from dataclasses import dataclass, replace
from pathlib import Path
import csv
import json

import numpy as np

from .allocation import require_positive_integer
from .models import ElectronicIntegrals


@dataclass(frozen=True)
class SRDDConfig:
    rank_grid: tuple[int, ...] | None = None
    workers: int = 1


@dataclass(frozen=True)
class SRDDResult:
    directory: Path
    shots: int
    rank: int
    depth: int
    allocation: tuple[int, ...]
    loss: float

    @property
    def design(self):
        return self.directory / f"K{self.rank:02d}.npz"


def load_integrals(source, particle_number=None):
    """Read real spatial integrals without constructing a Fock-space matrix."""
    if isinstance(source, ElectronicIntegrals):
        result = source
    elif isinstance(source, (str, Path)) and Path(source).suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as z:
            if "one_body_integrals" in z:
                h = z["one_body_integrals"]
                g = z["two_body_integrals_openfermion_order"].transpose(0, 3, 1, 2)
                constant = z["nuclear_repulsion_hartree"]
            elif "one_body" in z and ("two_body_chemist" in z or "eri_chemist" in z):
                h = z["one_body"]
                g = z["two_body_chemist"] if "two_body_chemist" in z else z["eri_chemist"]
                constant = z.get("constant", 0.)
            else:
                raise ValueError("Expected spatial one- and two-electron integrals")
            electrons = z.get("n_electrons", particle_number)
            if electrons is None:
                raise ValueError("Specify particle_number or include n_electrons in the NPZ")
            result = ElectronicIntegrals(constant, h, g, electrons)
    else:
        raise TypeError("SRDD requires molecular integrals or a benchmark name. "
                        "Use random_benchmarks for the four-qubit general inputs.")
    if particle_number is not None and result.n_electrons != particle_number:
        raise ValueError("Inconsistent electron count")
    return result


def fit_srdd(source, shots, config=None, *, output, particle_number=None):
    """Freeze an executable design from integrals or a named benchmark."""
    from molecular.large import Case, benchmark_case, preprocess
    from molecular.small import prepare
    from molecular.small.catalog import CASES
    total = require_positive_integer(shots, name="shots")
    config = config or SRDDConfig()
    workers = require_positive_integer(config.workers, name="workers")
    dest = Path(output).resolve()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"Choose an empty output directory: {dest}")
    if isinstance(source, str) and source in CASES:
        if particle_number not in (None, 4) or config.rank_grid is not None:
            raise ValueError("Small presets use four active electrons and the fixed ranks 1..10")
        prepare(source, [total], output=dest, workers=workers)
        frozen = dest / "frozen" / source
        table, budget, counts = "selection.csv", "shots", "counts"
    else:
        if isinstance(source, str) and source in ("BeH2", "N2"):
            case = benchmark_case(source)
            if particle_number not in (None, case.electrons):
                raise ValueError("Inconsistent electron count for preset")
            case = replace(case, output=dest, budgets=tuple(sorted(set(case.budgets) | {total})))
        else:
            data = load_integrals(source, particle_number)
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / "integrals.npz"
            np.savez_compressed(path, one_body_integrals=data.one_body,
                                two_body_integrals_openfermion_order=data.two_body_chemist.transpose(0,2,3,1),
                                nuclear_repulsion_hartree=data.constant)
            ranks = tuple(range(1, min(10, total-1)+1))
            case = Case("custom", path, data.n_electrons, dest, ranks=ranks,
                        budgets=(total,), require_interior=False)
        if config.rank_grid is not None:
            ranks = tuple(require_positive_integer(k, name="rank") for k in config.rank_grid)
            case = replace(case, ranks=ranks, require_interior=False)
        frozen = preprocess(case=case, workers=workers)
        table, budget, counts = "selected.csv", "T", "shots"
    with (frozen / table).open(encoding="utf-8", newline="") as stream:
        row, = [r for r in csv.DictReader(stream) if int(r[budget]) == total]
    result = SRDDResult(frozen, total, int(row["Kdd"]), int(row["depth"]),
                        tuple(json.loads(row[counts])), float(row["loss"]))
    if not result.design.is_file() or sum(result.allocation) not in (0, total):
        raise RuntimeError("Invalid frozen design or integer allocation")
    return result
