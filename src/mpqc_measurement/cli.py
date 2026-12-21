"""Command-line interface for validating and decomposing Hamiltonians."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import run_srdd
from .srdd import SRDDConfig, load_integrals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mpqc-measure",
        description="Certified molecular SRDD preprocessing",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate electronic integrals in an NPZ file")
    validate.add_argument("input", type=Path)
    validate.add_argument("--particle-number", type=int)

    srdd = subparsers.add_parser("srdd", help="certified molecular preprocessing")
    srdd.add_argument("input", help="H4, H6, BeH2, N2, H4 scan ID or integral NPZ")
    srdd.add_argument("--shots", type=int, required=True)
    srdd.add_argument("--output", type=Path, required=True)
    srdd.add_argument("--rank-grid", type=int, nargs="+")
    srdd.add_argument("--workers", type=int, default=1)
    srdd.add_argument("--particle-number", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "validate":
        data = load_integrals(args.input, args.particle_number)
        print(json.dumps({
            "valid": True,
            "orbitals": data.spatial_orbitals,
            "electrons": data.n_electrons,
            "electronic_integrals": True,
        }))
        return

    cfg = SRDDConfig(tuple(args.rank_grid) if args.rank_grid else None, args.workers)
    result = run_srdd(args.input, args.shots, output=args.output,
                      particle_number=args.particle_number, config=cfg)
    print(json.dumps(dict(method="SRDD", range_policy="certified", rank=result.rank,
                          depth=result.depth, shots=result.shots, allocation=result.allocation,
                          loss=result.loss, design=str(result.design)), indent=2))


if __name__ == "__main__":
    main()
