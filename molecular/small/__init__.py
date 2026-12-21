"""Public entry points for four-active-electron SRDD."""
from pathlib import Path

__all__ = ["prepare", "evaluate"]


def prepare(case, shots=None, *, output=None, workers=1):
    """Fit, calibrate and freeze a named molecular case, without reading a state."""
    from .catalog import WORK, workload
    from .fit import fit
    from .preprocess import freeze

    grid = workload(case, shots)
    out = WORK if output is None else Path(output)
    fit([case], out, workers)
    return freeze(case, out, grid)


def evaluate(case, *, output=None):
    """Return the benchmark curve for an already frozen case."""
    from .catalog import WORK
    from .benchmark import benchmark

    out = WORK if output is None else Path(output)
    rows, _, _ = benchmark(case, out)
    return rows
