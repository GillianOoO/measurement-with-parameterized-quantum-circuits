"""Stable public convenience API."""

from __future__ import annotations

from pathlib import Path

from .srdd import SRDDConfig, SRDDResult, fit_srdd


def run_srdd(source, shots: int, *, output: str | Path, particle_number=None,
             config: SRDDConfig | None = None) -> SRDDResult:
    """Freeze a certified design, without reading a benchmark state."""
    return fit_srdd(source, shots, config, output=output, particle_number=particle_number)


def decompose(
    source,
    algorithm: str,
    shots: int,
    **kwargs,
) -> SRDDResult:
    """Accept the algorithm argument used by existing molecular callers."""
    if str(algorithm).strip().lower() != "srdd":
        raise ValueError("algorithm must be 'srdd'")
    return run_srdd(source, shots, **kwargs)
