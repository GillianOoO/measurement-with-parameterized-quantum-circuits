"""Validated molecular inputs for SRDD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _strict_integer(value: Any, *, name: str) -> int:
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer")
    return int(raw)


def _finite_real_scalar(value: Any, *, name: str) -> float:
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in "iuf" or np.iscomplexobj(raw):
        raise ValueError(f"{name} must be a finite real scalar")
    result = float(raw)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def _finite_real_array(value: Any, *, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real numeric values")
    values = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    return values


@dataclass(frozen=True)
class ElectronicIntegrals:
    """Real spin-restricted electronic input in chemist tensor order.

    ``two_body_chemist[p,q,r,s]`` multiplies
    ``(E_pq E_rs - delta_qr E_ps)/2``.
    """

    constant: float
    one_body: np.ndarray
    two_body_chemist: np.ndarray
    n_electrons: int

    def __post_init__(self) -> None:
        constant = _finite_real_scalar(self.constant, name="constant")
        one = _finite_real_array(self.one_body, name="one_body")
        two = _finite_real_array(
            self.two_body_chemist, name="two_body_chemist"
        )
        if one.ndim != 2 or one.shape[0] != one.shape[1]:
            raise ValueError("one_body must be a real square matrix")
        m = one.shape[0]
        if two.shape != (m, m, m, m):
            raise ValueError(
                f"two_body_chemist must have shape {(m, m, m, m)}; received {two.shape}"
            )
        n_electrons = _strict_integer(self.n_electrons, name="n_electrons")
        if not 0 <= n_electrons <= 2 * m:
            raise ValueError("n_electrons must lie between 0 and 2*m")
        if n_electrons % 2:
            raise ValueError("n_electrons must be even for a closed-shell input")
        if not np.allclose(one, one.T, atol=1.0e-10, rtol=0.0):
            raise ValueError("one_body must be symmetric")
        if not np.allclose(two, two.swapaxes(0, 1), atol=1.0e-10, rtol=0.0):
            raise ValueError("two_body_chemist must be symmetric under p <-> q")
        if not np.allclose(two, two.swapaxes(2, 3), atol=1.0e-10, rtol=0.0):
            raise ValueError("two_body_chemist must be symmetric under r <-> s")
        if not np.allclose(two, two.transpose(2, 3, 0, 1), atol=1.0e-10, rtol=0.0):
            raise ValueError("two_body_chemist must be symmetric under (pq) <-> (rs)")
        object.__setattr__(self, "one_body", one)
        object.__setattr__(self, "two_body_chemist", two)
        object.__setattr__(self, "constant", constant)
        object.__setattr__(self, "n_electrons", n_electrons)

    @property
    def spatial_orbitals(self) -> int:
        return int(self.one_body.shape[0])
