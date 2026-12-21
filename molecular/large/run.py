"""Run the BeH2/N2 certified SRDD workflow from a source checkout."""

import argparse
import os
from pathlib import Path
import sys

# Limit each worker to one BLAS thread. Set this before importing NumPy.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from molecular.large import benchmark_case, preprocess
from molecular.large.fit import BASE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("preprocess", "evaluate", "noise", "verify", "all"))
    parser.add_argument("--workers", type=int, default=1, help="parallel fit or noise jobs")
    parser.add_argument("--molecule", choices=("BeH2", "N2"), help="default: both")
    parser.add_argument("--replay", action="store_true",
                        help="use the published frozen settings in a separate runs/replay tree")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.replay and args.step == "preprocess":
        parser.error("--replay is an evaluation option, not a new fit")

    names = [args.molecule] if args.molecule else ["BeH2", "N2"]
    steps = ("preprocess", "evaluate", "noise", "verify") if args.step == "all" else [args.step]
    output = BASE / "runs"
    if args.replay:
        output /= "replay"

    if "preprocess" in steps and not args.replay:
        for name in names:
            frozen = preprocess(name, workers=args.workers)
            print(f"Frozen {name} design at {frozen}", flush=True)
    if "evaluate" in steps:
        from molecular.large.evaluate import evaluate
        for name in names:
            source = BASE / "reference" / name if args.replay else benchmark_case(name).output
            evaluate(name, source / "frozen", output / name / "evaluation")
    if "noise" in steps:
        from molecular.large.run_noise import simulate
        simulate(names, args.workers, output)
    if "verify" in steps:
        from molecular.large.verify import verify
        for name in names:
            verify(benchmark_case(name), output / name, args.replay)


if __name__ == "__main__":
    main()
