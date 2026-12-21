"""Reproduce the small-molecule SRDD tables from the repository root."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "fit", "select", "benchmark", "check"),
                        default="all")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "work")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from .catalog import CASES

    out = args.output.resolve()
    if args.stage in ("all", "fit"):
        from .fit import fit
        fit(CASES, out, args.workers)
        print(f"Fitted {len(CASES) * 30} tensor models.", flush=True)
    if args.stage in ("all", "select"):
        from .preprocess import freeze_all
        freeze_all(CASES, out, args.workers)
        print("Frozen all allocations.", flush=True)
    if args.stage in ("all", "benchmark"):
        from .benchmark import benchmark_all
        benchmark_all(CASES, out, args.workers)
        print("Evaluated frozen designs.", flush=True)
    if args.stage in ("all", "check"):
        from .check import check
        check(out)


if __name__ == "__main__":
    main()
