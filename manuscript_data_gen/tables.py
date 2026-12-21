"""Single join for all five manuscript figures, certified molecular inputs only."""
from pathlib import Path
import csv, math

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'build/manuscript/data'
BIG=('BeH2','N2')
MOLS=('H4','H6',*BIG)
METHODS=('SRDD','FC-IMA','OGM','SG','Derand')
INVERSE='estimated_measurements_vs_error'

def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(p,rows):
    rows=list(rows)
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def index(m,k,s,x):
    return (m,k,s,round(float(x),12) if s in ('scan','noise') else int(float(x)))

def collect():
    data={}
    def add(m,k,s,x,y,rep,T,src,b='',v='',a='',required='',count='',depth='',target=''):
        key=index(m,k,s,x)
        assert key not in data,key
        assert float(y)>0 and math.isfinite(float(y))
        assert int(rep)==(50 if m in BIG or s=='scan' else 200)
        assert int(T)==(3000 if s=='noise' else 2038 if s=='scan' else int(x))
        d=dict(molecule=m,method=k,series=s,x=key[3],shots=int(T),repeats=int(rep),rmse=float(y),
               bias=float(b) if b!='' else '',variance=float(v) if v!='' else '',
               settings=int(a) if a!='' else '',required_001=int(required) if required else '',
               cnot_count=count,cnot_depth=depth,target=target,source=src.relative_to(ROOT).as_posix())
        if s=='budget':
            assert d['variance']>0 and 0<d['settings']<=int(T)
            if int(T)==3000: assert d['required_001']==math.ceil(projection(d,.01)),d
        data[key]=d
    small=ROOT/'molecular/small/results'
    resource={r['molecule']:r for r in read(small/'resources.csv')}
    p=small/'curves.csv'
    for r in read(p):
        assert r['mode']=='cert'
        m=r['molecule']
        s={'main':'budget','bond':'scan','si':'si_h4'}[r['experiment']]
        x=r['bond'] if s=='scan' else r['shots']
        req=resource[m]['required_measurements'] if s=='budget' and int(x)==3000 else ''
        add(m,'SRDD',s,x,r['empirical_rmse'],r['repeats'],r['shots'],p,r['analytic_bias'],r['analytic_variance'],
            r['Kset'],req,r['cnot_count'],r['cnot_depth'],r['target'])
    for m in BIG:
        folder=ROOT/'molecular/large/reference'/m
        p=folder/'curve.csv'
        for r in read(p):
            assert r['mode']=='certified'
            assert r['active']==r['K_set']
            add(m,'SRDD','budget',r['T'],r['rmse'],50,r['T'],p,r['bias'],r['variance'],r['K_set'],
                r['required_001'] if int(r['T'])==3000 else '',r['cnot_count'],r['cnot_depth'],r['target'])
        p=folder/'noise.csv'
        for r in read(p):
            add(m,'SRDD','noise',r['p'],r['rmse'],r['repeat_count'],r['T'],p)
    p=ROOT/'molecular/gpd/results/selected_results.csv'
    for r in read(p):
        add('H4','GPD','si_h4',r['shots'],r['empirical_error'],r['repeats'],r['shots'],p,
            r['signed_bias'],r['variance'],r['selected_k'],target=r['exact_expectation'])
    p=ROOT/'molecular/baselines/results/curves.csv'
    for r in read(p):
        s=r['series']
        x=r['p'] if s=='noise' else r['R'] if s=='scan' else r['shots']
        fields=[] if s=='noise' else [r['bias'],r['variance'],r['settings'],r['required_001'],
                                       r['max_cnot_count'],r['max_cnot_depth'],r['target']]
        add(r['molecule'],r['method'],s,x,r['rmse'],r['repeats'],r['shots'],p,*fields)
    for (m,k,s,x),r in data.items():
        if s=='noise' and x==0:
            assert math.isclose(r['rmse'],data[m,k,'budget',3000]['rmse'],abs_tol=1e-12)
        if s!='noise':
            assert abs(float(r['target'])-float(data[m,'SRDD',s,x]['target']))<1e-8,(m,k,s,x)
    return data

def projection(d,eps):
    if eps<=abs(d['bias']):return math.inf
    return max(d['settings'],3000*d['variance']/(eps**2-d['bias']**2))

def variance(data):
    return [dict(molecule=m,method=k,T_total_shots=t,estimator_variance_hartree2=d['variance'],
                 signed_approximation_bias_hartree=d['bias'],analytic_MSE_hartree2=d['variance']+d['bias']**2,
                 measurement_settings=d['settings']) for (m,k,s,t),d in data.items() if s=='budget']

def resources(data):
    return [dict(plot_label=m,method=k,sampling_variance=d['variance'],signed_bias=d['bias'],
             decomposition_items=d['settings'],shots_to_error_0p01=d['required_001'],
             max_CNOT=d['cnot_count'],max_CNOT_depth=d['cnot_depth'])
            for m in MOLS for k in METHODS if (d:=data.get((m,k,'budget',3000)))]


def prepare(out):
    import numpy as np
    data=collect()
    assert len(data)==338 and sum(key[1]=='SRDD' for key in data)==75
    control=read(ROOT/'random_benchmarks/data/ensemble.csv')
    assert len(control)==98
    random=[]
    mix=[]
    for r in control:
        b,k,t=r['benchmark'],r['method'],int(r['shots'])
        random.append(dict(benchmark=b,method=k,shots=t,
          mean_instance_state_dependent_variance_hartree2=r['mean_variance'],
          mean_instance_absolute_approximation_bias=r['mean_absolute_bias']))
        mix.append(dict(benchmark=b,method=k,measurements=t,error=r['mean_empirical_rmse']))
    for (m,k,s,t),r in data.items():
        if s=='si_h4':
            mix.append(dict(benchmark=m,method=k,measurements=t,error=r['rmse']))
    inv=[]
    for m in BIG:
        for k in METHODS:
            for e in np.geomspace(.01,.5,120 if k=='FC-IMA' else 121):
                y=projection(data[m,k,'budget',3000],e)
                inv.append(dict(molecule=m,method=k,curve=INVERSE,x=e,y=y,T_integer=math.ceil(y)))
    res=resources(data)
    var=variance(data)
    assert len(res)==18 and len(var)==114 and len(inv)==1208 and len(mix)==138
    write(out/'molecular.csv',[data[key] for key in sorted(data)])
    write(out/'molecular_variance.csv',var)
    write(out/'resources.csv',res)
    write(out/'inverse.csv',inv)
    write(out/'supplement_error.csv',mix)
    write(out/'settings.csv',[dict(benchmark=r['benchmark'],method=r['method'],settings=r['mean_settings'])
                             for r in control if int(r['shots'])==25848])
    return {i:r['rmse'] for i,r in data.items()},var,res,inv,random,mix
