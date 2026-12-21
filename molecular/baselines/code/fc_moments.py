"""Recompute noisy FC-IMA moments by reverse Clifford propagation.

This path uses saved *newly compiled* circuits. No historical FC-IMA mean,
allocation, or variance is used for evaluating a noise point.
"""
from common import *
from fc_ima import fc
import time

def run(mol):
    tic=time.perf_counter()
    depth,error,noise=fc.dependencies()
    inp=DATA/mol/'inputs'
    root=OUT/'fc'/mol
    terms,offset,pauli=error.load_pauli_terms(inp/'hamiltonian_pauli_blocked_spin.csv')
    state,sa=error.load_dense_mps(inp/'ground_state_mps_blocked_spin.npz')
    parity=error.parity_table(int(pauli['number_qubits']))
    support=np.flatnonzero(np.abs(state)>0).astype(np.uint32)
    by_row={term.source_row:term for term in terms}
    pgrid=fc.base.P_GRID
    mean=np.full(len(pgrid),offset)
    var=np.zeros(len(pgrid))
    circuit_rows=read(root/'circuits.csv')
    for row in circuit_rows:
        idx=int(row['index'])
        with np.load(root/f'g{idx:03}.npz') as a:
            masks=a['masks']
            m=int(a['shots'])
            coeff=a['signs']*a['coeff']
            group=[by_row[int(x)] for x in a['source_rows']]
            ops=[(['rz','sx','x','cx'][op],(int(f),int(s)) if op==3 else (int(f),),
                    (float(theta),) if op==0 else ())
                 for op,f,s,theta in zip(a['codes'],a['first'],a['second'],a['angles'])]
        mu,gram=noise.action_gram_matrix(group,state,support,parity)
        counts,x,z=noise.attenuation_exponents(masks,ops)
        assert np.array_equal(x,[t.xmask for t in group]) and np.array_equal(z,[t.zmask for t in group])
        pairs=np.bitwise_xor.outer(masks,masks)
        unique,inv=np.unique(pairs.ravel(),return_inverse=True)
        pair_ct=noise.attenuation_exponents(unique,ops)[0][inv].reshape(pairs.shape)
        for j,p in enumerate(pgrid):
            a=coeff@((1.-p)**counts*mu)
            b=coeff@((1.-p)**pair_ct*gram)@coeff
            assert b-a*a>=-1.e-14
            mean[j]+=m*a
            var[j]+=m*max(0,b-a*a)
        if idx%20==0:print('moments',mol,idx,time.perf_counter()-tic,flush=True)
    path=OUT/f'fc_{mol}_curves.csv'
    curves=read(path)
    noise_rows=[r for r in curves if r['series']=='noise']
    assert len(noise_rows)==len(pgrid)
    for j,(p,r) in enumerate(zip(pgrid,noise_rows)):
        assert abs(float(r['p'])-p)<1.e-14
        bias=mean[j]-float(r['target'])
        if not j:
            assert abs(bias)<1.e-10 and abs(float(r['variance'])-var[j])<1.e-12
        else:
            r['bias']=bias
            r['variance']=var[j]
    write(path,curves)
    write(root/'noise_moments.csv',[dict(p=p,mean=mu,variance=v) for p,mu,v in zip(pgrid,mean,var)])
    (root/'state_audit.json').write_text(json.dumps(sa,indent=2))
    print('done',mol,time.perf_counter()-tic,flush=True)

if __name__=='__main__':run(sys.argv[1])
