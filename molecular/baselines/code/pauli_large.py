"""Joint product-basis Born samples on a right-canonical MPS.

Each row is sampled left to right. For a given site, all rows use one batched
matrix multiplication. This is exactly conditional Born sampling, without
sampling observables independently or discarding their covariance.
"""
from common import *
import time
from pauli_schedule import pauli_functions, system, schedules_from_csv

VERSIONS={'N2':'h2o-n2-fullspace-srcdf-vs-pauli-shallow-collector-v5-huang2021',
          'BeH2':'beh2-archived-jw-fullspace-srcdf-vs-pauli-shallow-collector-v3'}
def stable_seed(mol,method,setting):
    raw='|'.join([VERSIONS[mol],mol,method,str(setting)]).encode('utf-8')
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],'little')%(2**32)

def get_mps(mol):
    with np.load(DATA/mol/'inputs/ground_state_mps_blocked_spin.npz') as a:
        tensors=[a[k] for k in sorted(a.files)]
    for i in range(len(tensors)-1,0,-1):
        l,_,r=tensors[i].shape
        q,w=np.linalg.qr(tensors[i].reshape(l,-1).T,mode='reduced')
        tensors[i]=q.T.reshape(-1,2,r)
        tensors[i-1]=tensors[i-1]@w.T
        assert np.allclose(q.conj().T@q,np.eye(q.shape[1]),atol=1.e-12)
    tensors[0]/=np.linalg.norm(tensors[0])
    H=np.array([[1,1],[1,-1]])/np.sqrt(2.)
    U={1:H,2:H@np.diag([1.,-1j]),3:np.eye(2)}
    return [{k:np.ascontiguousarray(np.einsum('pq,lqr->lpr',u,a).reshape(a.shape[0],-1),dtype=complex)
             for k,u in U.items()} for a in tensors]

def samples(mps,setting,seed,size):
    rng=np.random.default_rng(seed)
    if size>=1000:
        dense=np.ones((1,1),complex)
        for a,b in zip(mps,setting):
            dense=(dense@a[b]).reshape(2*len(dense),-1)
        prob=np.abs(dense[:,0])**2
        assert abs(prob.sum()-1)<1.e-11
        cdf=np.cumsum(prob/prob.sum())
        cdf[-1]=1.
        samples=np.searchsorted(cdf,rng.random(size),side='right')
        return ((samples[:,None]>>np.arange(len(setting)-1,-1,-1))&1).astype(np.int8)
    u=rng.random((size,len(setting)))
    rows=np.arange(size)
    bits=np.empty(u.shape,np.int8)
    env=np.ones((size,1),complex)
    for j,(a,b) in enumerate(zip(mps,setting)):
        lr=(env@a[b]).reshape(size,2,-1)
        probs=np.sum(np.abs(lr)**2,axis=2)
        bits[:,j]=(u[:,j]>=probs[:,0]/probs.sum(1))
        env=lr[rows,bits[:,j],:]/np.sqrt(probs[rows,bits[:,j],None])
    return bits

def run(mol):
    tic=time.perf_counter()
    R=dict(BeH2=1.33376,N2=2.25)[mol]
    reps=50
    lib=pauli_functions()
    case=system(mol)
    obs,weights=case['observables'],case['weights']
    root=OUT/'pauli'/mol
    mps=get_mps(mol)
    schedules=schedules_from_csv(root/'schedules.csv')
    stats={(s['method'],int(s['T_total_shots'])):s for s in read(root/'variance.csv')}
    rows,replicates,seed_log=[],[],[]
    for method,cs in schedules.items():
        all_settings=sorted(set().union(*cs.values()))
        running={t:np.zeros((reps,len(weights))) for t in cs}
        hits={t:np.zeros(len(weights),int) for t in cs}
        for i,setting in enumerate(all_settings,1):
            cmax=max(c[setting] for c in cs.values())
            seed=stable_seed(mol,method,setting)
            seed_log.append(dict(method=method,setting=''.join(map(str,setting)),seed=seed,n=cmax*reps))
            bits=samples(mps,setting,seed,cmax*reps)
            hit=np.flatnonzero(lib.setting_hits(obs,np.asarray(setting,dtype=np.int8)))
            supports=(obs[hit]!=0).astype(np.int16)
            signs=(1-2*((bits.astype(np.int16)@supports.T)&1)).reshape(reps,cmax,len(hit))
            for t,c in cs.items():
                n=c[setting]
                if not n:continue
                running[t][:,hit]+=signs[:,:n,:].sum(axis=1)
                hits[t][hit]+=n
            if i%500==0 or i==len(all_settings):print(mol,method,i,len(all_settings),time.perf_counter()-tic,flush=True)
        for t,c in sorted(cs.items()):
            check=stats[method,t]
            assert sum(c.values())==t and len(c)==int(check['measurement_settings'])
            assert min(hits[t])==int(check['minimum_term_hits'])>0
            es=case['offset']+(running[t]/hits[t])@weights
            var=float(check['estimator_variance_hartree2'])
            point(rows,replicates,mol,method,'budget',R,t,es,case['exact_energy'],var,len(c),seed='per-setting')
            print(mol,method,t,rows[-1]['rmse'],flush=True)
            if t==3000:
                # The noise channel is applied after CNOTs only. There are no such
                # gates in these product bases, so common random numbers apply.
                for p in np.linspace(0,.003,10):
                    point(rows,replicates,mol,method,'noise',R,t,es,case['exact_energy'],var,len(c),p=p,seed='per-setting')
    write(root/'seeds.csv',seed_log)
    save_pair(f'pauli_{mol}',rows,replicates)
    print('done',mol,time.perf_counter()-tic,flush=True)

if __name__=='__main__':run(sys.argv[1])
