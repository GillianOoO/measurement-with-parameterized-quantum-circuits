"""Independent 2-orbital checks for the SI fit and cover. No refitting."""
from collections import Counter
from pathlib import Path
import argparse
import json
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"code"))
from four_qubit.collector import symmetric_vector
from four_qubit.electronic import hartree_fock_state
from general_projection import _basis


def objective(target, fit):
    # Every two-orbital rotation is a single Jacobi angle. For two layers
    # the angles add. Rebuild the symmetric LS features in an orthonormal basis.
    a = np.asarray(fit['angles']).sum(axis=1)
    co, si = np.cos(a), np.sin(a)
    rot = np.stack([co, -si, si, co], axis=-1).reshape(-1, 2, 2)
    blocks = np.einsum("apk,aqk->akpq", rot, rot).reshape(-1,2,4)
    cols = []
    for u,v in blocks:
        cols.extend([np.outer(u,u), (np.outer(u,v)+np.outer(v,u))/np.sqrt(2), np.outer(v,v)])
    x = np.reshape(cols,(-1,16)).T
    p = np.sqrt(2*fit['rho'])*np.eye(x.shape[1])
    b = np.r_[target.ravel(), np.zeros(len(p))]
    # Solve a rectangular least-squares system rather than normal equations.
    full = np.vstack((x,p))
    coeff = np.linalg.lstsq(full,b,rcond=None)[0]
    return .5*np.linalg.norm(full@coeff-b)**2


def main():
    assert np.flatnonzero(hartree_fock_state(2,2)).tolist() == [10]
    c = np.array([[2.,3.],[3.,-4.]])
    assert abs(np.linalg.norm(c)-np.linalg.norm(symmetric_vector(c)))<1e-14
    stats = Counter()
    errors = Counter()
    design = _basis(2)[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=HERE.parent/'build/srdd')
    results=parser.parse_args().results
    for folder in (results/'cases').iterdir():
        with np.load(folder/'projection.npz') as inp:
            target = inp['two_body_chemist']
            x = np.linalg.lstsq(design,inp['H'].real.ravel(),rcond=None)[0]
            discrepancy = np.linalg.norm(design@x-inp['H_parallel'].ravel())
            errors['projection_vs_rectangular_ls'] = max(errors['projection_vs_rectangular_ls'],discrepancy)
        stats['instances'] += 1
        for f in folder.glob('core_Kdd*_audit.json'):
            a = json.loads(f.read_text(encoding='utf-8'))
            meta = a['metadata']
            cover = meta['collector']
            assert cover['extra_rotation_count']==1
            assert cover['matrix_relative_reconstruction_residual']<=1e-10
            stats['branches'] += 1
            stats['algebraic_zero_collector'] += int(cover['exact_zero_target'])
            stats['rank_deficient_feasible'] += int(cover['dictionary_rank']<3)
            errors['cover_relative'] = max(errors['cover_relative'],cover['matrix_relative_reconstruction_residual'])
            if not a['Kdd']:
                assert meta['depth']==1
                continue
            trials = a['depth_trials']
            assert [t['depth'] for t in trials]==[1,2]
            low = min(t['full_space_frobenius'] for t in trials)
            chosen = min(t['depth'] for t in trials if t['full_space_frobenius']<=low+1e-12)
            assert chosen==meta['depth']
            preservation=meta['full_space_depth_selection']['f3_cover_preservation_error']
            errors['redistribution_cover'] = max(errors['redistribution_cover'],preservation)
            q = meta['f3_r2']
            assert q['range_domain']=='full_fock'
            assert q['selected_centered_range_sum']==min(q[key+'_centered_range_sum'] for key in ('zero','hf_proxy','refined'))
            for t in trials:
                fit=t['fit']
                assert fit['rho']==1e-6
                delta=abs(objective(target,fit)-fit['final_objective'])
                errors['objective'] = max(errors['objective'],delta)
                stats['tensor_fits'] += 1
    assert stats['branches']==820 and stats['instances']==100 and stats['tensor_fits']==1440
    assert max(errors.values()) < 1e-10
    report=dict(status='PASS',counts=dict(stats),max_abs_errors=dict(errors))
    (results/'core_check.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)


if __name__=='__main__':
    main()
