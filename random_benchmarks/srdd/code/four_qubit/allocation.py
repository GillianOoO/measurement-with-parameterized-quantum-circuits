"""Exact integer shot allocation and error evaluation."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

import numpy as np




def require_positive_integer(value: object, *, name: str = "total_shots") -> int:
    """Return an integer value without accepting booleans or lossy coercions."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(result)


def integer_range_allocation(ranges: Sequence[float], total_shots: int) -> np.ndarray:
    """Minimum-one, proportional-range, largest-remainder allocation."""
    raw_values = np.asarray(ranges)
    if raw_values.dtype.kind not in "iuf" or np.iscomplexobj(raw_values):
        raise ValueError("ranges must be a finite nonnegative real vector")
    values = np.asarray(raw_values, dtype=float)
    if values.ndim != 1 or np.any(~np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("ranges must be a finite nonnegative vector")
    shots = require_positive_integer(total_shots)
    active = np.flatnonzero(values > 0.0)
    if len(active) > shots:
        raise ValueError(
            f"{len(active)} nonconstant settings cannot receive at least one of T={shots} shots"
        )
    allocation = np.zeros(len(values), dtype=np.int64)
    if not len(active):
        return allocation
    allocation[active] = 1
    remaining = shots - len(active)
    if remaining:
        quotas = remaining * values[active] / float(np.sum(values[active]))
        floors = np.floor(quotas).astype(np.int64)
        allocation[active] += floors
        leftover = remaining - int(np.sum(floors))
        if leftover:
            fractions = quotas - floors
            order = np.lexsort((active, -fractions))
            allocation[active[order[:leftover]]] += 1
    if int(np.sum(allocation)) != shots:
        raise AssertionError("integer allocation failed exact shot conservation")
    return allocation
