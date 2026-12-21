"""Certified, state-independent SRDD preprocessing for closed-shell molecules."""

from .fit import Case, benchmark_case, fit_all


def preprocess(name="N2", workers=1, *, case=None):
    """Fit and freeze an SRDD design. No target energy or benchmark state is used.

    Use name="BeH2" or "N2" for the packaged experiments. Alternatively supply
    a Case with an integral file, electron count, grids and a fresh output path.
    """
    from .selection import select
    problem = case if case is not None else benchmark_case(name)
    fit_all(problem, workers=workers)
    return select(problem)


__all__ = ["Case", "benchmark_case", "preprocess"]
