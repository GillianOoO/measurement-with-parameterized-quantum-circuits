"""Count compiled CNOT gates and two-qubit depths for molecular measurements."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Iterable

GATE_RESOURCE_CONVENTION = "compiled_cnot_v1"


def _nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


@dataclass(frozen=True)
class GateResources:
    """Two-qubit resources for one executable measurement setting."""

    cnot_count: int = 0
    two_qubit_depth: int = 0
    is_upper_bound: bool = False

    def __post_init__(self) -> None:
        for name in ("cnot_count", "two_qubit_depth"):
            _nonnegative_integer(getattr(self, name), name)

    @property
    def two_qubit_count(self) -> int:
        return self.cnot_count

    def as_dict(self) -> dict:
        return {**asdict(self), "two_qubit_count": self.two_qubit_count,
                "gate_resource_convention": GATE_RESOURCE_CONVENTION}


def summarize_gate_resources(
    resources: Iterable[GateResources], allocation: Iterable[int] | None
) -> dict:
    """Count every executed setting shot.

    allocation=None means that a target is unreachable/unreported, not zero
    gates. An empty setting list with an empty allocation executes no gates.
    """
    settings = list(resources)
    cnot_budget = None
    if allocation is not None:
        shots = [_nonnegative_integer(value, "shots") for value in allocation]
        if len(shots) != len(settings):
            raise ValueError("allocation must contain one entry per setting")
        cnot_budget = sum(t * item.cnot_count for t, item in zip(shots, settings))
    upper = any(item.is_upper_bound for item in settings)
    return {
        "gate_resource_convention": GATE_RESOURCE_CONVENTION,
        "max_two_qubit_depth": max((item.two_qubit_depth for item in settings), default=0),
        "depth_is_upper_bound": upper,
        "two_qubit_gate_budget": cnot_budget,
        "cnot_gate_budget": cnot_budget,
        "gate_budget_is_upper_bound": upper,
    }
