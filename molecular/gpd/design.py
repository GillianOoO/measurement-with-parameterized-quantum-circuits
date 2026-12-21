"""Full-domain diagonal fragments and integer allocation for the H4 comparison."""
from dataclasses import dataclass
import numpy as np

CALIBRATION_SHOTS = (100, 200, 300, 500, 800, 1200, 2000, 3000)
CALIBRATION_SIZES = tuple(range(1, 11))


@dataclass
class Fragment:
    unitary: np.ndarray
    diagonal: np.ndarray

    def __post_init__(self):
        value = self.unitary.conj().T @ (self.diagonal[:, None] * self.unitary)
        self.matrix = (value + value.conj().T) / 2.
        self.half_range = float(np.ptp(self.diagonal)) / 2.


@dataclass
class FrontierPoint:
    size: int
    constant: float
    fragments: list[Fragment]
    approximate: np.ndarray
    residual: np.ndarray


def integer_range_allocation(ranges, shots):
    """Reserve one per nonconstant term, breaking equal remainders by index."""
    values = np.asarray(ranges, dtype=float)
    active = np.flatnonzero(values > 0.)
    if len(active) > shots:
        raise ValueError("Infeasible measurement count")
    allocation = np.zeros(len(values), dtype=np.int64)
    if not len(active):
        return allocation
    remaining = shots - len(active)
    quota = remaining * values[active] / np.sum(values[active])
    floor = np.floor(quota).astype(np.int64)
    allocation[active] = 1 + floor
    order = np.lexsort((active, floor - quota))
    allocation[active[order[:remaining - int(floor.sum())]]] += 1
    if allocation.sum() != shots:
        raise ArithmeticError("Measurement counts do not sum to the budget")
    return allocation
