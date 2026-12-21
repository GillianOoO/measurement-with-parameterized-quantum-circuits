"""General-H SRDD tensor core; all depth comparisons use the full space.

ElectronicIntegrals.n_electrons=2 supplies only the fixed determinant used
by F3's initialization. It is not a target-state symmetry assumption.
The projection and benchmark selection are supplied by the experiment driver.
"""
from dataclasses import replace
import sys
from pathlib import Path
import numpy as np


from four_qubit.models import HamiltonianData
from four_qubit.srdd import (
    SRDDConfig, _fit_electronic_source, _materialize_electronic_point,
    build_electronic_frontier, DEPTH_SELECTION_TOLERANCE,
)


def fitted_cores(integrals, h_parallel, ranks=tuple(range(1,11)), depths=(1,2), config=None):
    """Fit all core ranks, select depth in full D-space, and materialize.

    Returns (point, raw fit source, depth records). No target state is read.
    ``point.size`` remains Kdd, distinct from len(point.fragments).
    """
    config=config or SRDDConfig(rank_grid=tuple(ranks),depth_grid=tuple(depths))
    data=HamiltonianData(h_parallel,electronic=integrals)
    output=[]
    for rank in ranks:
        trials=[]
        for depth in depths:
            source=_fit_electronic_source(data,int(rank),int(depth),config)
            source['full_space_frobenius_residual']=float(np.linalg.norm(source['source_residual'],'fro'))
            trials.append(source)
        minimum=min(r['full_space_frobenius_residual'] for r in trials)
        chosen=min([r for r in trials if r['full_space_frobenius_residual']<=minimum+DEPTH_SELECTION_TOLERANCE],key=lambda r:r['depth'])
        point=_materialize_electronic_point(data,chosen,config)
        checks=dict(full_space_frobenius_before=float(chosen['full_space_frobenius_residual']),
                    full_space_frobenius_after=float(np.linalg.norm(h_parallel-point.approximate,'fro')),
                    f3_cover_preservation_error=float(np.linalg.norm(chosen['source_approximate']-point.approximate,'fro')))
        if checks['f3_cover_preservation_error']>1e-8*max(1,np.linalg.norm(h_parallel,'fro')):
            raise RuntimeError('Redistribution/one-body materialization changed the core')
        depth_records=[dict(depth=r['depth'],full_space_frobenius=r['full_space_frobenius_residual'],fit=r['fit_audit']) for r in trials]
        point.metadata['full_space_depth_selection']=dict(selected_depth=chosen['depth'],trials=depth_records,**checks)
        output.append((point,chosen,depth_records))
    return output


def one_body_core(integrals,h_parallel,depths=(1,2),config=None):
    """Optional one-body-only construction, no positive-factor fit."""
    config=config or SRDDConfig()
    # An empty positive-rank loop requests only the original one-body branch.
    # This call's depth rule is first feasible cover and uses no sector score.
    points=build_electronic_frontier(HamiltonianData(h_parallel,electronic=integrals),3000,
                                    replace(config,rank_grid=(),depth_grid=tuple(depths)))
    return points[0]
