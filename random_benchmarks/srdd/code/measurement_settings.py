"""Exact circuit consolidation and scalar residual completion.

Only array-equal unitaries are consolidated; no approximate basis matching
or phase/permutation equivalence is inferred.
"""
import numpy as np
from four_qubit.models import Fragment, HamiltonianData
from four_qubit.selection import FrontierPoint
from four_qubit.srdd import build_universal_frontier


def consolidate_settings(fragments, constant=0.0):
    groups=[]
    for index,fragment in enumerate(fragments):
        group=next((g for g in groups if np.array_equal(g['unitary'],fragment.unitary)),None)
        if group is None:
            groups.append(dict(unitary=fragment.unitary,diagonal=fragment.diagonal.copy(),indices=[index]))
        else:
            group['diagonal']+=fragment.diagonal
            group['indices'].append(index)
    retained=[];indices=[];folded=[];offset=float(constant)
    for group in groups:
        diagonal=group['diagonal']
        if np.all(diagonal==diagonal[0]):
            offset+=float(diagonal[0]);folded.append(group['indices'])
        else:
            retained.append(Fragment(group['unitary'],diagonal,f'merged-setting-{len(retained):03d}',
                                     metadata={'raw_fragment_indices':group['indices']}))
            indices.append(group['indices'])
    return offset,retained,indices,folded


def residual_completion(residual, total_measurements, config):
    points=build_universal_frontier(HamiltonianData(residual),total_measurements,config)
    if points:
        return points
    dimension=residual.shape[0]
    constant=float(np.trace(residual).real/dimension)
    approximate=constant*np.eye(dimension)
    return [FrontierPoint(size=0,constant=constant,fragments=[],approximate=approximate,
                          residual=residual-approximate,
                          metadata={'completion_exact':True,'empty_nonidentity_completion':True})]
