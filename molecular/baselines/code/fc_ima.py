"""Re-fit FC-IMA and compile and sample every overlapping FC group."""
from common import *
import time
import fc_sampling as fc

def run(mol):
    t0=time.perf_counter()
    root=OUT/'fc'/mol
    root.mkdir(exist_ok=True,parents=True)
    depth,error,noise=fc.dependencies()
    inp=DATA/mol/'inputs'
    energy=json.loads((inp/'metadata.json').read_text())['fci_ground_energy_hartree']
    terms,offset,pauli=error.load_pauli_terms(inp/'hamiltonian_pauli_blocked_spin.csv')
    state,sa=error.load_dense_mps(inp/'ground_state_mps_blocked_spin.npz')
    parity=error.parity_table(int(pauli['number_qubits']))
    support=np.flatnonzero(np.abs(state)>0).astype(np.uint32)
    nonoverlap=error.sorted_insertion_fc(terms)
    groups,_=error.extended_sorted_insertion_fc(terms)
    print('grouped',mol,len(groups),sum(map(len,groups)),time.perf_counter()-t0,flush=True)
    fractions,cycles,_,members=error.optimize_fc_ima(nonoverlap,groups,state,support,parity,cycles=10)
    write(root/'cycles.csv',cycles)
    print('optimized',mol,time.perf_counter()-t0,flush=True)
    cache={}
    for t in error.DEFAULT_BUDGETS:
        shots=error.largest_remainder_allocation(t,fractions,active_mask=np.ones(len(groups),dtype=bool))
        var,_,pooled,mean=error.pooled_estimator_variance(groups,shots,members,state,support,parity)
        assert abs(mean+offset-energy)<2e-8 and sum(shots)==t
        seed=error.stable_seed(mol,'fc_ima_primary',t)
        cache[t]=(shots,var,pooled,np.random.default_rng(seed),np.full(50,offset),seed)
    print('moments ready',mol,time.perf_counter()-t0,flush=True)
    np.savez_compressed(root/'allocations.npz',fractions=fractions,**{f'T{t}':z[0] for t,z in cache.items()})
    noisy=np.full((9,50),offset)
    circuit_rows=[]
    for idx, group in enumerate(groups):
        circuit,masks,signs=fc.compiled_group(depth,noise,group)
        maps,operations=fc.flip_maps(noise,circuit)
        metrics=depth.circuit_metrics(circuit)
        assert metrics['two_qubit_count']==len(maps)
        opcode={"rz":0,"sx":1,"x":2,"cx":3}
        ops=[item for item in operations if item[0] in opcode]
        codes=np.array([opcode[n] for n,_,_ in ops],dtype=np.int64)
        first=np.array([q[0] for _,q,_ in ops],dtype=np.int64)
        second=np.array([q[1] if len(q)>1 else -1 for _,q,_ in ops],dtype=np.int64)
        angles=np.array([p[0] if p else 0. for _,_,p in ops])
        psi=fc.evolve_compiled(state,codes,first,second,angles)
        prob=np.abs(psi)**2
        assert abs(prob.sum()-1)<2e-10
        cdf=np.cumsum(prob)
        cdf/=cdf[-1]
        for t,(counts,var,pooled,rng,estimates,seed) in cache.items():
            ct=int(counts[idx])
            draws=np.searchsorted(cdf,rng.random(50*ct),side='right').astype(np.uint32)
            coeff=signs*np.asarray([term.coefficient/pooled[term.source_row] for term in group])
            estimates+=fc.scores(draws,masks,coeff).reshape(50,ct).sum(axis=1)
        assert t==3000
        seed=fc.base.seed(mol,'FC-IMA',idx)
        rng=np.random.default_rng(seed)
        n=50*ct
        ideal=np.searchsorted(cdf,rng.random(n),side='right').astype(np.uint32)
        uniforms=rng.random((len(maps),n))
        faults=rng.integers(1,16,(len(maps),n),dtype=np.uint8)
        outcomes=np.tile(ideal,(9,1))
        for pi,p in enumerate(fc.base.P_GRID[1:]):
            for loc,table in enumerate(maps):
                mask=uniforms[loc] < 15*p/16
                outcomes[pi,mask]^=table[faults[loc,mask]]
        contrib=fc.scores(outcomes.ravel(),masks,coeff).reshape(9,50,ct).sum(axis=2)
        noisy+=contrib
        np.savez_compressed(root/f'g{idx:03}.npz',source_rows=[q.source_row for q in group],
            codes=codes,first=first,second=second,angles=angles,masks=masks,signs=signs,shots=ct,seed=np.uint64(seed),coeff=coeff,
            sampled_noisy=outcomes.reshape(9,50,ct),contributions=contrib)
        circuit_rows.append(dict(index=idx,terms=len(group),seed=seed,**metrics))
        if idx%5==0:print('joint samples',mol,idx+1,len(groups),time.perf_counter()-t0,flush=True)
    write(root/'circuits.csv',circuit_rows)
    resources=dict(max_cnot_count=max(r['two_qubit_count'] for r in circuit_rows),max_cnot_depth=max(r['two_qubit_depth'] for r in circuit_rows))
    R=1.33376 if mol=='BeH2' else 2.25
    rows=[];reps=[]
    for t,(_,var,_,_,es,seed) in cache.items():
        point(rows,reps,mol,'FC-IMA','budget',R,t,es,energy,var,len(groups),seed=seed,**resources)
    for j,p in enumerate(fc.base.P_GRID):
        point(rows,reps,mol,'FC-IMA','noise',R,3000,noisy[j-1] if j else es,energy,'' if j else var,
              len(groups),p=p,bias='' if j else 0.,seed='per-group' if j else seed,**resources)
    save_pair('fc_'+mol,rows,reps)
    print('done',mol,resources,time.perf_counter()-t0,flush=True)

if __name__=='__main__':run(sys.argv[1])
