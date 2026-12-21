"""Full-Fock Hilbert--Schmidt projection into real restricted electronic operators.

The encoding is Jordan--Wigner with alpha orbitals followed by beta orbitals,
and qubit zero is the most significant bit.  The projection is performed on
the complete 2**n dimensional input; no particle-number sector is selected.
The coefficient convention is exactly that used by the manuscript SRDD core:

 H_el = c I + sum(h[p,q] E[p,q])
        + 1/2 sum(G[p,q,r,s] (E[p,q]E[r,s] - delta[q,r]E[p,s])).

h is real symmetric and G has the eightfold chemist permutation symmetry.
Neither G positivity nor physically realizable Coulomb integrals is assumed.
The fitted coefficients therefore describe an algebraic electronic operator
subspace, not a claim that the random matrix is a molecular Hamiltonian.
"""
from __future__ import annotations

from functools import lru_cache
from fractions import Fraction
import itertools

import numpy as np

from four_qubit.electronic import spin_free_excitations


def materialize_electronic(constant: float, one_body: np.ndarray,
                          two_body_chemist: np.ndarray) -> np.ndarray:
    """Reconstruct the full operator from the declared coefficient convention."""
    h = np.asarray(one_body, dtype=float)
    g = np.asarray(two_body_chemist, dtype=float)
    m = len(h)
    if h.shape != (m, m) or g.shape != (m, m, m, m):
        raise ValueError('Inconsistent electronic coefficient shapes')
    e = spin_free_excitations(m)
    d = e.shape[-1]
    result = float(constant) * np.eye(d, dtype=np.complex128)
    result += np.einsum('pq,pqab->ab', h, e, optimize=True)
    for p, q, r, s in itertools.product(range(m), repeat=4):
        if g[p, q, r, s] != 0:
            operator = e[p, q] @ e[r, s]
            if q == r:
                operator = operator - e[p, s]
            result += 0.5 * g[p, q, r, s] * operator
    return result


@lru_cache(maxsize=None)
def _basis(m: int):
    """Independent coefficient generators and rank-revealed operator basis."""
    pairs = list(itertools.combinations_with_replacement(range(m), 2))
    coefficients = [(1.0, np.zeros((m, m)), np.zeros((m,) * 4), 'constant')]
    for p, q in pairs:
        h = np.zeros((m, m)); h[p, q] = h[q, p] = 1.0
        coefficients.append((0.0, h, np.zeros((m,) * 4), f'h[{p},{q}]'))
    for i, j in itertools.combinations_with_replacement(range(len(pairs)), 2):
        g = np.zeros((m,) * 4)
        for a, b in {(i, j), (j, i)}:
            p, q = pairs[a]; r, s = pairs[b]
            for pp, qq in {(p, q), (q, p)}:
                for rr, ss in {(r, s), (s, r)}:
                    g[pp, qq, rr, ss] = 1.0
        coefficients.append((0.0, np.zeros((m, m)), g, f'G[{pairs[i]},{pairs[j]}]'))
    operators = np.asarray([materialize_electronic(c, h, g) for c, h, g, _ in coefficients])
    imaginary_error = float(np.max(np.abs(operators.imag)))
    hermitian_error = float(np.max(np.abs(operators - operators.conj().transpose(0, 2, 1))))
    if max(imaginary_error, hermitian_error) > 1.0e-12:
        raise RuntimeError('Electronic generators must be real Hermitian')
    design = operators.real.reshape(len(operators), -1).T
    gram = design.T @ design
    if np.linalg.matrix_rank(gram) != len(coefficients):
        raise ValueError("The electronic basis must be independent")
    return coefficients, operators, design, gram


def project_electronic_subspace(matrix: np.ndarray) -> dict:
    """SI VIII: solve the real Hilbert--Schmidt Gram system."""
    hamiltonian = np.asarray(matrix, dtype=np.complex128)
    if hamiltonian.shape != (16, 16):
        raise ValueError('This benchmark requires a 16 by 16 four-qubit matrix.')
    if not np.all(np.isfinite(hamiltonian)):
        raise ValueError('matrix must contain finite values')
    d = len(hamiltonian)
    n = int(round(np.log2(d))) if d else -1
    if n < 2 or 2 ** n != d or n % 2:
        raise ValueError('The spin-restricted JW projection needs an even number of qubits')
    m = n // 2
    scale = max(1.0, float(np.linalg.norm(hamiltonian, 'fro')))
    if np.linalg.norm(hamiltonian - hamiltonian.conj().T, 'fro') > 1.0e-11 * scale:
        raise ValueError('matrix must be Hermitian')
    generators, operators, design, gram = _basis(m)
    real_target = hamiltonian.real.reshape(-1)
    raw_inner_products = design.T @ real_target
    # Use exact dyadic inner products to certify algebraic zeros.
    exact_zero_projection = False
    if np.count_nonzero(raw_inner_products) == 0:
        exact_zero_projection = all(
            sum((Fraction(float(weight)) * Fraction(float(real_target[index]))
                 for index, weight in enumerate(column) if weight != 0.0), Fraction(0)) == 0
            for column in design.T)
    if np.count_nonzero(raw_inner_products) == 0 and not exact_zero_projection:
        raw_inner_products = np.array([float(sum((Fraction(float(w))*Fraction(float(v))
            for w,v in zip(col, real_target)), Fraction(0))) for col in design.T])
    coefficient_vector = np.linalg.solve(gram, raw_inner_products)
    constant = float(coefficient_vector[0])
    one_body = np.zeros((m, m)); two_body = np.zeros((m,) * 4)
    for coefficient, (_, h, g, _) in zip(coefficient_vector, generators):
        one_body += float(coefficient) * h
        two_body += float(coefficient) * g
    projected = materialize_electronic(constant, one_body, two_body)
    residual = hamiltonian - projected
    expected_projection = (design @ coefficient_vector).reshape(d, d)
    orthogonality = np.real(np.einsum('aij,ij->a', operators.conj(), residual))
    reconstruction_error = float(np.linalg.norm(projected - expected_projection, 'fro'))
    normalized_orthogonality = np.abs(orthogonality) / np.maximum(
        np.linalg.norm(operators.reshape(len(operators), -1), axis=1), 1.0)
    maximum_orthogonality = float(np.max(normalized_orthogonality))
    if reconstruction_error > 1.0e-10 * scale or maximum_orthogonality > 1.0e-10 * scale:
        raise RuntimeError('Hilbert--Schmidt projection certificate failed')
    pythagorean_error = abs(float(np.linalg.norm(hamiltonian, 'fro')**2
                                  - np.linalg.norm(projected, 'fro')**2
                                  - np.linalg.norm(residual, 'fro')**2))
    audit = {
        'domain': 'full_Fock_space', 'dimension': d, 'n_qubits': n, 'spatial_orbitals': m,
        'coefficient_generators': len(generators), 'operator_basis_rank': len(generators),
        'gram_condition_number': float(np.linalg.cond(gram)),
        'solver': 'real Hilbert-Schmidt Gram system',
        'reconstruction_error_frobenius': reconstruction_error,
        'maximum_normalized_basis_inner_product': maximum_orthogonality,
        'pythagorean_error': pythagorean_error,
        'input_frobenius_norm': float(np.linalg.norm(hamiltonian, 'fro')),
        'projection_frobenius_norm': float(np.linalg.norm(projected, 'fro')),
        'residual_frobenius_norm': float(np.linalg.norm(residual, 'fro')),
        'two_body_tensor_frobenius_norm': float(np.linalg.norm(two_body)),
        'projection_is_nonzero': bool(np.linalg.norm(projected, 'fro') > 1.0e-12 * scale),
        'two_body_tensor_is_nonzero': bool(np.linalg.norm(two_body) > 1.0e-12 * scale),
        'coefficient_names': [r[3] for r in generators],
        'coefficient_values': coefficient_vector.tolist(),
        'target_state_used': False, 'particle_sector_restriction': None,
        'positivity_constraint_on_tensor': False,
        'exact_zero_projection_certified': exact_zero_projection,
        'zero_certificate': ('all original-basis Hilbert--Schmidt inner products are exactly zero '
                             'using binary-rational arithmetic' if exact_zero_projection else None),
        'raw_basis_inner_products': raw_inner_products.tolist(),
    }
    return {'constant': constant, 'one_body': one_body, 'two_body_chemist': two_body,
            'projected_H': projected, 'residual': residual, 'audit': audit,
            'encoding': {'name': 'Jordan-Wigner', 'spin_order': 'blocked_alpha_then_beta',
                         'qubit_bit_order': 'q0_is_most_significant_bit',
                         'spatial_orbitals': m}}
