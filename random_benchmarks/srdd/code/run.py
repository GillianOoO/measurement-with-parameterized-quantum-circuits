"""Actual SRDD tensor optimization plus residual completion on general H.

All benchmark inputs, target states, calibration states, T values and 50
repetitions are frozen. The new wrapper fits weights on its actual design
frontier, with each (Kdd,J) included once. No target-state tuning is used.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,platform,sys,time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
for env_key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env_key]='1'
import numpy as np
import scipy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
INPUTS=ROOT.parent/'inputs'
from four_qubit.models import ElectronicIntegrals
from four_qubit.srdd import SRDDConfig
from four_qubit.allocation import integer_range_allocation

from tensor_core import fitted_cores,one_body_core
from general_projection import project_electronic_subspace
from measurement_settings import consolidate_settings,residual_completion

TS=(12,45,160,572,2038,7259,25848)
TCAL=(100,200,300,500,800,1200,2000,3000)
VERSION='srdd-general-tensor-plus-completion-v1'  # Frozen Born seed convention.
IMPLEMENTATION_VERSION='random-srdd-theory-first-fit-20261219'
REPEATS=50

def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def normalize(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,dict):return {str(k):normalize(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [normalize(v) for v in obj]
    return obj
def wjson(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(normalize(obj),indent=2,sort_keys=True)+'\n',encoding='utf-8')
def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wcsv(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def seed(*parts):return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')
def sampling(ranges,T):
    a=integer_range_allocation(np.asarray(ranges),T);positive=a>0
    return float(np.sum(np.square(np.asarray(ranges)[positive])/a[positive])),a


def construction(case,folder):
    hpath=INPUTS/Path(case['input_path']).name
    if sha(hpath)!=case['file_sha256']:raise RuntimeError('Input H hash mismatch')
    h=np.load(hpath);projection=project_electronic_subspace(h)
    E0=projection['constant'];h1=projection['one_body'];G=projection['two_body_chemist']
    hp=projection['projected_H']
    np.savez_compressed(folder/'projection.npz',H=h,H_parallel=hp,R_perp=projection['residual'],constant=E0,one_body=h1,two_body_chemist=G)
    wjson(folder/'projection_audit.json',projection['audit'])
    integrals=ElectronicIntegrals(E0,h1,G,n_electrons=2)
    config=SRDDConfig(rank_grid=tuple(range(1,11)),depth_grid=(1,2),seed=20260826)
    algebraic_zero = np.count_nonzero(hp)==0 and np.count_nonzero(h1)==0 and np.count_nonzero(G)==0 and E0==0
    records=[] if algebraic_zero else fitted_cores(integrals,hp,config=config)
    projection['audit']['tensor_core_algebraic_zero_skip']=algebraic_zero
    projection['audit']['positive_Kdd_optimized']=[] if algebraic_zero else list(range(1,11))
    cores=[(one_body_core(integrals,hp,config=config),None,[])]+records
    branch_data=[];candidates=[]
    # Scalar-only reference is independently retained, as in the original run.
    scalar=float(np.trace(h).real/16)
    candidates.append(dict(Kdd=-1,J=0,K=0,branch=-1,constant=scalar,fragments=[],approximate=scalar*np.eye(16),
                           residual=h-scalar*np.eye(16),ranges=np.zeros(0),exact=False,kind='scalar-only',
                           raw_fragment_count=0,merge_groups=[],folded_constant_groups=[]))
    for b,(core,source,depth_records) in enumerate(cores):
        kdd=int(core.size)
        if source is not None:
            np.savez_compressed(folder/f'core_Kdd{kdd}.npz',rotations=source['rotations'],z_tensors=source['z_tensors'],
                                fitted_tensor=source['fitted_tensor'],source_approximate=source['source_approximate'],
                                approximate=core.approximate,constant=core.constant,
                                unitaries=np.array([f.unitary for f in core.fragments]),diagonals=np.array([f.diagonal for f in core.fragments]))
        else:
            np.savez_compressed(folder/'core_Kdd0.npz',approximate=core.approximate,constant=core.constant,
                                unitaries=np.array([f.unitary for f in core.fragments]),diagonals=np.array([f.diagonal for f in core.fragments]))
        wjson(folder/f'core_Kdd{kdd}_audit.json',dict(metadata=core.metadata,depth_trials=depth_records,
              raw_core_terms=len(core.fragments),Kdd=kdd,hf_proxy_n_electrons=2,
              benchmark_and_calibration_domain='full 16-dimensional Hilbert space'))
        residual=h-core.approximate
        completion=residual_completion(residual,max(TS),config)
        full=completion[-1]
        endpoint_error=float(np.linalg.norm(h-core.approximate-full.approximate,'fro'))
        rounding_allowance=64*np.finfo(float).eps*max(1.,float(np.linalg.norm(h,'fro')),float(np.linalg.norm(core.approximate,'fro')))
        if endpoint_error > rounding_allowance:
            raise RuntimeError('Full-support residual failed to reconstruct H')
        wjson(folder/f'branch_Kdd{kdd}_completion_certificate.json',dict(
            pauli_coefficient_tolerance=0.0, omitted_nonzero_count=0,
            floating_point_allowance=rounding_allowance,
            actual_endpoint_frobenius=endpoint_error, verified=True,
            full_support=True,chi_comp=1,identity_in_classical_offset=True))
        allfragments=list(core.fragments)+list(full.fragments)
        allU=np.array([f.unitary for f in allfragments]);allD=np.array([f.diagonal for f in allfragments])
        arrays=dict(unitaries=allU,diagonals=allD,core_count=np.array(len(core.fragments)),
                    Kdd=np.array(kdd),Jmax=np.array(full.size),depth=np.array(core.metadata['depth']))
        branch_candidates=[];raw_constants=[];raw_approximations=[];raw_residuals=[]
        for p in completion:
            raw_fragments=list(core.fragments)+list(p.fragments)
            raw_constant=float(core.constant+p.constant)
            raw_approximation=core.approximate+p.approximate
            raw_constants.append(raw_constant);raw_approximations.append(raw_approximation);raw_residuals.append(h-raw_approximation)
            constant,fragment_list,merge_groups,folded=consolidate_settings(raw_fragments,raw_constant)
            approximation=constant*np.eye(h.shape[0],dtype=complex)
            for fragment in fragment_list:approximation+=fragment.matrix
            if np.linalg.norm(approximation-raw_approximation,'fro')>1e-11*max(1,np.linalg.norm(h,'fro')):
                raise RuntimeError('Exact circuit consolidation changed the observable')
            residual_full=h-approximation
            complete=bool(p.metadata.get('completion_exact',False))
            if complete and np.linalg.norm(residual_full,'fro')>1e-10*max(1,np.linalg.norm(h,'fro')):
                raise RuntimeError('Complete residual failed to reconstruct original H')
            candidate=dict(Kdd=kdd,J=int(p.size),K=len(fragment_list),branch=b,
                           constant=constant,fragments=fragment_list,raw_fragment_count=kdd+1+int(p.size),
                           merge_groups=merge_groups,folded_constant_groups=folded,
                           approximate=approximation,residual=residual_full,
                           ranges=np.array([f.half_range for f in fragment_list]),exact=complete,
                           kind='tensor-plus-completion' if kdd>0 else 'one-body-plus-completion')
            candidates.append(candidate);branch_candidates.append(candidate)
        arrays.update(constants=np.array(raw_constants),
                      approximate=np.array(raw_approximations),
                      residual=np.array(raw_residuals),
                      ranges=np.array([f.half_range for f in allfragments]))
        np.savez_compressed(folder/f'branch_Kdd{kdd}.npz',**arrays)
        wjson(folder/f'branch_Kdd{kdd}_groups.json',[f.metadata for f in full.fragments])
        branch_data.append(dict(Kdd=kdd,core_count=len(core.fragments),Jmax=int(full.size),fragments=allfragments,
                                unitaries=allU,diagonals=allD,candidates=branch_candidates))
    # Exact design deduplication: never round nonzero operators to zero.
    # The scalar offset and ordered physical group operators determine the
    # centered-score measurement design; source labels do not.
    unique=[];keys={}
    for c in candidates:
        digest=hashlib.sha256(np.float64(c['constant']).tobytes())
        for f in c['fragments']:
            op=np.array(f.matrix,copy=True);op[op==0]=0
            digest.update(np.ascontiguousarray(op).view(np.uint8))
        key=(c['K'],digest.hexdigest())
        alias=dict(Kdd=c['Kdd'],J=c['J'],kind=c['kind'])
        if key in keys:
            unique[keys[key]]['aliases'].append(alias)
            if algebraic_zero and c['branch']>=0:
                unique[keys[key]]['aliases'].extend(dict(Kdd=k,J=c['J'],kind='algebraically-zero-core') for k in range(1,11))
            continue
        c['aliases']=[alias]
        if algebraic_zero and c['branch']>=0:
            c['aliases'].extend(dict(Kdd=k,J=c['J'],kind='algebraically-zero-core') for k in range(1,11))
        keys[key]=len(unique);unique.append(c)
    unique.sort(key=lambda c:(c['K'],c['Kdd'],c['J']))
    projection['audit']['candidate_count_before_deduplication']=len(candidates)
    projection['audit']['candidate_count_after_deduplication']=len(unique)
    wjson(folder/'projection_audit.json',projection['audit'])
    bank=[];offsets=[0];ids=[];diagonals=[];ranges=[]
    for cid,c in enumerate(unique):
        c['candidate_id']=cid
        for f in c['fragments']:
            uid=next((i for i,u in enumerate(bank) if np.array_equal(u,f.unitary)),None)
            if uid is None:uid=len(bank);bank.append(f.unitary)
            ids.append(uid);diagonals.append(f.diagonal);ranges.append(f.half_range)
        c['settings_slice']=[offsets[-1],len(ids)];offsets.append(len(ids))
    np.savez_compressed(folder/'candidate_settings.npz',offsets=np.array(offsets,dtype=int),
        unitary_bank=np.asarray(bank,dtype=complex).reshape(-1,16,16),unitary_ids=np.asarray(ids,dtype=int),
        diagonals=np.asarray(diagonals,dtype=float).reshape(-1,16),ranges=np.asarray(ranges),
        constants=np.array([c['constant'] for c in unique]),approximate=np.array([c['approximate'] for c in unique]),
        residual=np.array([c['residual'] for c in unique]))
    return h,projection,branch_data,unique


def calibrate(h,branches,candidates,folder):
    saved=np.load(INPUTS/'calibration_states.npz');probes=saved['states'];train=saved['split']==0
    v=probes[:,train]
    packed=np.load(folder/'candidate_settings.npz')
    probability_bank=np.abs(packed['unitary_bank']@v)**2
    training_variances=[]
    for uid,d in zip(packed['unitary_ids'],packed['diagonals']):
        probs=probability_bank[uid];mean=d@probs
        training_variances.append(float(np.mean(np.maximum(d**2@probs-mean**2,0))))
    training_variances=np.array(training_variances)
    approx_rows=[];sampling_rows=[]
    for cid,c in enumerate(candidates):
        c['candidate_id']=cid
        c['xa']=float(np.linalg.norm(c['residual'],'fro'))
        if c['K']==0:continue  # Every actual empty/scalar design is excluded.
        k=c['K'];lo,hi=c['settings_slice'];mean_variances=training_variances[lo:hi]
        if c['xa']>0 and not c['exact']:
            # Algebraically equivalent bias/F ratio without subtracting two
            # nearly equal expectation values for very small true residuals.
            normalized_residual=c['residual']/c['xa']
            normalized_bias=np.einsum('ij,ij->j',v.conj(),normalized_residual@v).real
            ratio=float(np.mean(normalized_bias**2))
            meanbias2=ratio*c['xa']**2
            approx_rows.append(dict(candidate_id=cid,Kdd=c['Kdd'],J=c['J'],K=k,xa=c['xa'],actual_bias_squared=meanbias2,ratio=ratio))
        for T in TCAL:
            try:q,a=sampling(c['ranges'],T)
            except ValueError:continue
            if q<=0:continue
            mask=a>0
            actual=float(np.sum(mean_variances[mask]/a[mask]))
            sampling_rows.append(dict(candidate_id=cid,Kdd=c['Kdd'],J=c['J'],K=k,T=T,q=q,actual_variance=actual,ratio=actual/q))
    threshold=max(1e-30,1e-12*np.median([r['q'] for r in sampling_rows])) if sampling_rows else 1e-30
    eligible=[r for r in sampling_rows if r['q']>threshold]
    wa=math.sqrt(max(0,float(np.mean([r['ratio'] for r in approx_rows])))) if approx_rows else 1.0
    ws=math.sqrt(max(0,float(np.mean([r['ratio'] for r in eligible])))) if eligible else 1.0
    wcsv(folder/'calibration_approximation_strata.csv',approx_rows)
    wcsv(folder/'calibration_sampling_strata.csv',sampling_rows)
    wjson(folder/'calibration.json',dict(w_a=wa,w_s=ws,theta_a=wa**2,theta_s=ws**2,
       rule='equal weight per available complete candidate approximation stratum and candidate/T sampling stratum',
       candidate_domain='all actual nonempty (Kdd,J) designs; certified numerically complete endpoints excluded only from approximation-ratio fit',
       Kdd_values=list(range(11)),T_cal=list(TCAL),candidate_count=len(candidates),
       approximation_strata=len(approx_rows),sampling_strata=len(eligible),sampling_ratio_threshold=threshold,
       calibration_states_sha256=sha(INPUTS/'calibration_states.npz'),target_state_used=False,
       approximation_weight_source='calibrated' if approx_rows else 'conservative Frobenius bound; no eligible approximation strata',
       sampling_weight_source='calibrated' if eligible else 'conservative full-range bound; no eligible sampling strata'))
    return wa,ws


def run_case(case,output):
    started=time.perf_counter();folder=Path(output)/'cases'/case['slug'];folder.mkdir(parents=True, exist_ok=False)
    h,projection,branches,candidates=construction(case,folder)
    wa,ws=calibrate(h,branches,candidates,folder)
    frontier_rows=[];selected=[]
    for T in TS:
        feasible=[]
        for c in candidates:
            row=dict(T=T,candidate_id=c['candidate_id'],Kdd=c['Kdd'],J=c['J'],K=c['K'],kind=c['kind'])
            try:q,a=sampling(c['ranges'],T)
            except ValueError:
                frontier_rows.append(dict(**row,feasible=False));continue
            loss=math.hypot(wa*c['xa'],ws*math.sqrt(q))
            feasible.append((loss,c['K'],c['Kdd'],c['J'],c,a,q))
            frontier_rows.append(dict(**row,feasible=True,loss=loss,xa=c['xa'],xs=math.sqrt(q),allocation_json=json.dumps(a.tolist())))
        if not feasible:raise RuntimeError('No feasible design')
        selected.append((T,min(feasible,key=lambda x:x[:4])))
    wcsv(folder/'frontier_rows.csv',frontier_rows)
    # First target-state access: all weights/designs/allocations are already fixed.
    statepath=INPUTS/'common_input_state.npy'
    if sha(statepath)!=case['state_file_sha256']:raise RuntimeError('Target-state hash mismatch')
    rho=np.load(statepath);target=float(np.trace(rho@h).real)
    if abs(target-case['target_expectation'])>1e-12:raise RuntimeError('Target expectation mismatch')
    packed=np.load(folder/'candidate_settings.npz')
    probability_bank=np.asarray([np.maximum(np.diag(u@rho@u.conj().T).real,0) for u in packed['unitary_bank']]).reshape(-1,16)
    if len(probability_bank):probability_bank/=probability_bank.sum(axis=1)[:,None]
    means=[];variances=[]
    for uid,d in zip(packed['unitary_ids'],packed['diagonals']):
        probabilities=probability_bank[uid];mean=float(d@probabilities)
        means.append(mean);variances.append(max(float(d**2@probabilities-mean**2),0))
    variances=np.array(variances)
    np.savez_compressed(folder/'candidate_state_moments.npz',probability_bank=probability_bank,means=np.array(means),variances=variances)
    instance_rows=[];replicates=[]
    for T,(loss,K,Kdd,J,c,a,q) in selected:
        row_seed=seed(VERSION,case['slug'],T,20260902);rng=np.random.default_rng(row_seed)
        estimates=np.full(REPEATS,c['constant']);variance=0.
        lo,hi=c['settings_slice']
        for local_i,count in enumerate(a):
            if count:
                index=lo+local_i;uid=packed['unitary_ids'][index];diagonal=packed['diagonals'][index]
                estimates+=rng.multinomial(int(count),probability_bank[uid],size=REPEATS)@diagonal/int(count)
                variance+=float(variances[index])/int(count)
        bias=float(np.trace(rho@c['approximate']).real)-target;errors=estimates-target
        common=dict(benchmark=case['benchmark'],instance=case['instance'],slug=case['slug'],method='SRDD',shots=T,
                    target_expectation=target,input_file_sha256=case['file_sha256'],state_file_sha256=case['state_file_sha256'])
        instance_rows.append(dict(**common,selected_Kdd=Kdd,selected_J=J,selected_k=K,selected_kind=c['kind'],
           selected_candidate_id=c['candidate_id'],selected_raw_count=c['raw_fragment_count'],empirical_repeats=REPEATS,empirical_mse=float(np.mean(errors**2)),
           empirical_rmse=float(np.sqrt(np.mean(errors**2))),empirical_mean_error=float(errors.mean()),
           analytic_bias=bias,analytic_bias_squared=bias**2,analytic_variance=variance,analytic_mse=bias**2+variance,
           analytic_rmse=math.sqrt(bias**2+variance),approximation_frobenius=c['xa'],loss=loss,
           allocation_json=json.dumps(a.tolist()),used_measurements=int(a.sum()),outcome_seed=row_seed,
           core_positive=Kdd>0,target_state_used_in_selection=False))
        for rep,(estimate,error) in enumerate(zip(estimates,errors)):
            replicates.append(dict(**common,repeat=rep,estimate=float(estimate),error=float(error),squared_error=float(error**2),
                                   outcome_seed=row_seed,selected_Kdd=Kdd,selected_J=J,selected_k=K))
    wcsv(folder/'instance_results.csv',instance_rows);wcsv(folder/'replicates.csv',replicates)
    wjson(folder/'candidate_inventory.json',[{k:normalize(c[k]) for k in ('candidate_id','Kdd','J','K','branch','constant','exact','kind','xa','aliases','raw_fragment_count','merge_groups','folded_constant_groups','settings_slice')} for c in candidates])
    duration=time.perf_counter()-started
    wjson(folder/'manifest.json',dict(status='COMPLETE',seconds=duration,slug=case['slug'],
       candidate_count=len(candidates),fitted_positive_core_ranks=projection['audit']['positive_Kdd_optimized'],depth_grid=[1,2],
       projection_audit=projection['audit'],core_positive_selected_T=[r['shots'] for r in instance_rows if r['core_positive']],
       source_hamiltonian_sha256=case['file_sha256'],state_file_sha256=case['state_file_sha256'],
       output_sha256={p.name:sha(p) for p in folder.iterdir() if p.name!='manifest.json'}))
    return instance_rows,replicates,duration


def aggregate(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[(r['benchmark'],r['method'],int(r['shots']))].append(r)
    output=[]
    for (regime,method,T),group in grouped.items():
        errs=np.array([float(r['empirical_rmse']) for r in group]);count=len(group)
        output.append(dict(benchmark=regime,method=method,shots=T,instances=count,
          mean_instance_empirical_rmse=float(errs.mean()),sd_instance_empirical_rmse=float(errs.std(ddof=1)),
          se_instance_empirical_rmse=float(errs.std(ddof=1)/math.sqrt(count)),
          mean_instance_analytic_rmse=float(np.mean([float(r['analytic_rmse']) for r in group])),
          mean_variance=float(np.mean([float(r['analytic_variance']) for r in group])),
          mean_abs_bias=float(np.mean([abs(float(r['analytic_bias'])) for r in group])),
          mean_bias_squared=float(np.mean([float(r['analytic_bias'])**2 for r in group])) if method in ('GPD','SRDD') else '',
          mean_selected_k=float(np.mean([float(r['selected_k']) for r in group if r.get('selected_k','')!=''])) if method in ('GPD','SRDD') else '',
          positive_tensor_core_count=sum(int(r.get('selected_Kdd',-1))>0 for r in group) if method=='SRDD' else '',
          scalar_only_count=sum(int(r.get('selected_k',-1))==0 for r in group) if method=='SRDD' else ''))
    return output


def main(action,workers,output=None):
    for key,value in js(ROOT.parent/'input_sha256.json').items():
        if key.startswith('inputs/') and sha(ROOT.parent/key)!=value:
            raise RuntimeError('Frozen input changed: '+key)
    cases=js(INPUTS/'manifest.json')['cases']
    if action=='pilot':cases=[c for c in cases if int(c['instance'])==1]
    out=Path(output).resolve() if output is not None else ROOT.parent/'build'/('pilot' if action=='pilot' else 'srdd')
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Use an empty output folder: {out}')
    started=time.perf_counter();allrows=[];allrep=[];durations=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(run_case,c,out):c['slug'] for c in cases}
        for future in as_completed(futures):
            a,b,sec=future.result();allrows.extend(a);allrep.extend(b);durations.append(sec)
            print(json.dumps(dict(case=futures[future],seconds=sec,completed=len(durations),total=len(cases))),flush=True)
    allrows.sort(key=lambda r:(r['benchmark'],r['instance'],r['shots']))
    allrep.sort(key=lambda r:(r['benchmark'],r['instance'],r['shots'],r['repeat']))
    wcsv(out/'instances.csv',allrows);wcsv(out/'replicates.csv',allrep)
    if action=='run':
        if len(allrows)!=700 or len(allrep)!=35000:raise RuntimeError('Incomplete experiment')
        wcsv(out/'ensemble_summary.csv',aggregate(allrows))
    wjson(out/'manifest.json',dict(status='COMPLETE',implementation_version=IMPLEMENTATION_VERSION,action=action,cases=len(cases),instances_per_regime=len(cases)//2,
        repeats=50,shots=list(TS),elapsed_seconds=time.perf_counter()-started,
        case_seconds=durations,
        workers=workers,input_root='inputs',
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in HERE.rglob('*.py')},
        source_input_manifest_sha256=sha(INPUTS/'manifest.json'),
        output_sha256={p.name:sha(p) for p in out.glob('*.csv')}))



if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('pilot','run'))
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    main(args.action,args.workers,args.output)
