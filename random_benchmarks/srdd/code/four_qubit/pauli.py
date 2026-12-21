"""Pauli input conversion and the SRDD universal residual completion."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

from .models import Fragment


I2 = np.eye(2, dtype=np.complex128)
HADAMARD = np.asarray([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)
S_DAGGER = np.diag([1.0, -1j]).astype(np.complex128)


def kron_all(factors: Sequence[np.ndarray]) -> np.ndarray:
    output = np.asarray([[1.0 + 0.0j]])
    for factor in factors:
        output = np.kron(output, factor)
    return output


def dense_to_pauli(matrix):
    """Local row/column transform. Packed coefficients take O(4**n) space.
    Converting support to explicit n-character labels costs O(n*N_P) extra.
    """
    h = np.asarray(matrix, dtype=np.complex128)
    n = h.shape[0].bit_length() - 1
    if n < 1 or h.shape != (2**n, 2**n) or not np.allclose(h, h.conj().T, rtol=0, atol=1e-13):
        raise ValueError("Expected a Hermitian qubit matrix")
    axes = tuple(i for q in range(n) for i in (q, n+q))
    a = h.reshape((2,)*(2*n)).transpose(axes).reshape((4,)*n)
    # Order 00,01,10,11 -> I,X,Y,Z. Contract each qubit exactly once.
    for q in range(n):
        aa, ab, ba, bb = np.moveaxis(a, q, 0)
        a = np.stack((aa+bb, ab+ba, 1j*(ab-ba), aa-bb), axis=q) * .5
    if np.max(np.abs(a.imag)) > 1e-13:
        raise ValueError("Imaginary Pauli coefficient")
    return [("".join(word),float(x)) for word,x in
            zip(itertools.product("IXYZ", repeat=n),a.real.flat) if x != 0.0]


def group_product_paulis(terms):
    """SI VIII: deterministic product covering in O(n*N_P) time and space.

    Each bit names a group, with earliest-created groups in the lowest bits.
    For each site and nonidentity letter keep the compatible groups. A fixed
    128-bit bank covers all 3**4 possible settings in this experiment. For
    arbitrary n, unmatched words beyond the bank use a direct Z completion.
    """
    if not terms:
        return []
    n = len(terms[0][0])
    capacity = 128
    masks = [{p: 0 for p in "XYZ"} for _ in range(n)]
    groups = []
    overflow = {}
    # The transform emits IXYZ lexicographic order. Stable magnitude sorting
    # thus reproduces the original tie rule without comparing word strings.
    # log2(N_P) <= 2*n, and a group append is amortized O(1).
    for word, value in sorted(terms, key=lambda entry: -abs(entry[1])):
        if word == "I"*n:
            continue
        compatible = (1 << len(groups)) - 1
        for pos, p in enumerate(word):
            if p != "I":
                compatible &= masks[pos][p]
        if compatible:
            index = (compatible & -compatible).bit_length() - 1
        elif len(groups) < capacity:
            index = len(groups)
            groups.append((["I"]*n, []))
            for allowed in masks:
                for letter in "XYZ":
                    allowed[letter] |= 1 << index
        else:
            overflow.setdefault(word.replace("I","Z"), []).append((word, value))
            continue
        basis, members = groups[index]
        members.append((word, value))
        for pos, p in enumerate(word):
            if p != "I" and basis[pos] == "I":
                basis[pos] = p
                for letter in "XYZ":
                    if letter != p:
                        masks[pos][letter] &= ~(1 << index)
    assigned = [("".join(pattern).replace("I","Z"), members)
                for pattern, members in groups]
    return assigned + list(overflow.items())


def basis_change_unitary(basis: str) -> np.ndarray:
    local = {
        "X": HADAMARD,
        "Y": HADAMARD @ S_DAGGER,
        "Z": I2,
    }
    normalized = str(basis).upper()
    if not normalized or any(symbol not in local for symbol in normalized):
        raise ValueError(f"invalid product-Pauli basis {basis!r}")
    return kron_all([local[symbol] for symbol in normalized])


def group_fragment(
    basis: str, members: Sequence[tuple[str, float]], *, label: str
) -> Fragment:
    n_qubits = len(basis)
    dimension = 2**n_qubits
    diagonal = np.zeros(dimension, dtype=float)
    for index in range(dimension):
        bits = f"{index:0{n_qubits}b}"
        value = 0.0
        for word, coefficient in members:
            eigenvalue = 1.0
            for bit, symbol in zip(bits, word):
                if symbol != "I" and bit == "1":
                    eigenvalue *= -1.0
            value += float(coefficient) * eigenvalue
        diagonal[index] = value
    return Fragment(
        unitary=basis_change_unitary(basis),
        diagonal=diagonal,
        label=label,
        metadata={"basis": basis, "pauli_terms": list(members)},
    )


def universal_completion_frontier(matrix):
    """Return exact floating-point identity coefficient and all product groups."""
    terms = dense_to_pauli(matrix)
    identity_word = "I" * int(round(math.log2(len(matrix))))
    constant = sum(coefficient for word, coefficient in terms if word == identity_word)
    nonidentity = [(word, coefficient) for word, coefficient in terms if word != identity_word]
    groups = group_product_paulis(nonidentity)
    fragments = [
        group_fragment(basis, members, label=f"residual-group-{index:03d}")
        for index, (basis, members) in enumerate(groups, start=1)
    ]
    return float(constant), fragments
