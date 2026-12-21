"""Fresh small-molecule Pauli design, moments, and Monte Carlo results."""
from common import *
from functools import cache
import time
os.environ['MPLCONFIGDIR']=str(HOME/'temp/mpl')
import pauli_design as legacy
import fixed_pauli as helpers
from pauli_audit import IndependentBornAudit,seed_for,TS as LOGGRID
FIXED=(100,200,300,500,800,1200,2000,3000)
SCAN=DATA/'H4'


@cache
def scan_seeds():
    """Preserve the published H4 control streams for each scan geometry."""
    with (SCAN / 'scan_seeds.csv').open(encoding='utf-8', newline='') as f:
        return {(r['geometry'], r['method'], int(r['shots'])): int(r['seed'])
                for r in csv.DictReader(f)}


def stable_seed(mol, label, method, T, series):
    if series == 'si_h4':
        return seed_for(mol, method, T)
    if series == 'scan':
        return scan_seeds()[label, method, T]
    version = 'five-molecule-same-target-state-v7-hybrid-f-vs-pauli-v4'
    raw = '|'.join([version, mol, method, str(T)]).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4],'little')

def run_case(mol,series,folder,R,budgets,reps):
    start=time.perf_counter()
    label=folder.name
    root=OUT/'pauli'/mol/label/series
    root.mkdir(parents=True,exist_ok=True)
    with np.load(folder/'same_target_state_input.npz') as z:
        H=z['target']
        state=z['ground_state']
        E=float(z['exact_energy'])
        old_obs=z['pauli_observables']
        old_w=z['pauli_weights']
        old_off=float(z['pauli_offset'])
    assert abs(np.linalg.norm(state)-1.)<1.e-11
    assert abs(np.vdot(state,H@state)-E)<1.e-11
    obs,w,off,pauli_audit=helpers.dense_to_pauli(H,1.e-10)
    assert np.array_equal(old_obs,obs)
    np.testing.assert_allclose(w,old_w,atol=1.e-13,rtol=1.e-12)
    assert abs(off-old_off)<1.e-12
    pauli_energy,means=legacy.audit_energy(obs,w,off,state)
    assert abs(pauli_energy-E)<1.e-10
    settings,probs,ogm=legacy.optimize_ogm(obs,w)
    assert ogm['success'],ogm
    np.savez_compressed(root/'ogm_fit.npz',settings=settings,probabilities=probs)
    print('optimized',mol,label,series,'n=',len(w),time.perf_counter()-start,flush=True)
    audit={'input':str(folder.relative_to(HOME)),'input_sha256':sha(folder/'same_target_state_input.npz'),
           'pauli':pauli_audit,'ogm':ogm,'rows':[]}
    cache=legacy.JointPatternCache(obs,state)
    independent=IndependentBornAudit(obs,w,state,off)
    rows,replicates=[],[]
    for method in ('OGM','SG','Derand'):
        stream=None
        if method!='OGM':
            fn=legacy.shadow_grouping_schedule if method=='SG' else legacy.derandomized_schedule
            stream=fn(obs,w,max(budgets))
        for T in budgets:
            if method=='OGM':
                schedule,allocation=helpers.minimum_one_probability_schedule(settings,probs,T)
            else:schedule=stream[:T]
            assert schedule.shape==(T,8) and np.all((schedule>=1)&(schedule<=3))
            stats=helpers.analytic_fixed_schedule(legacy,schedule,obs,w,off,cache)
            mu,var,hits,bases,counts=independent.moments(schedule)
            np.testing.assert_allclose([mu,var],[stats['mean_energy'],stats['sampling_variance']],atol=1.e-11,rtol=1.e-9)
            assert counts.sum()==T and np.array_equal(hits,stats['hit_counts']) and hits.min()>=1
            assert abs(mu-E)<1.e-10
            seed=stable_seed(mol,label,method,T,series)
            est,nhit,patterns=legacy.sample_fixed_schedule(schedule,obs,w,off,reps,seed,cache)
            assert np.array_equal(hits,nhit) and np.isfinite(est).all()
            np.savez_compressed(root/f'{method}_T{T}.npz',settings=schedule,hit_counts=hits,
                                unique_settings=bases,counts=counts,estimates=est,seed=seed)
            point(rows,replicates,mol,method,series,R,T,est,E,var,len(bases),seed=seed)
            audit['rows'].append(dict(method=method,shots=T,settings=len(bases),min_hits=int(hits.min()),
                    patterns=int(patterns),mean_residual=mu-E,variance_difference=var-stats['sampling_variance']))
        print('complete',mol,label,series,method,time.perf_counter()-start,flush=True)
    (root/'audit.json').write_text(json.dumps(audit,indent=2,default=float),encoding='utf8')
    return rows,replicates

def run(mode):
    if mode in ['H4','si_h4']:
        rows,reps=run_case('H4','budget' if mode=='H4' else mode,SCAN/'fixed/fixed_R1p2',1.2,
                           FIXED if mode=='H4' else LOGGRID,200)
    elif mode=='H6':
        rows,reps=run_case('H6','budget',DATA/'H6/pauli_schedules',3.4,FIXED,200)
    elif mode.startswith('scan'):
        start,step=map(int,mode.split('_')[1:])
        rows,reps=[],[]
        for folder in sorted((SCAN/'scan').glob('scan_R*'))[start::step]:
            r=float(folder.name.split('R')[1].replace('p','.'))
            rr,pp=run_case('H4','scan',folder,r,[2038],50)
            rows.extend(rr)
            reps.extend(pp)
    else:raise ValueError(mode)
    save_pair(f'pauli_{mode}',rows,reps)

if __name__=='__main__':run(sys.argv[1])
