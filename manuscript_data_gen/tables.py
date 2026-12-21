"""Assemble the molecular tables from certified SRDD and control results."""
from pathlib import Path
import csv, math

ROOT=Path(__file__).resolve().parents[1]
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


def absolute_bias(rows):
    """Return the absolute SRDD bias at the design chosen for each budget."""
    bars = []
    for row in rows:
        if row['method'] != 'SRDD':
            continue
        molecule = row['molecule']
        shots = row['T_total_shots']
        bias = abs(row['signed_approximation_bias_hartree'])
        variance = row['estimator_variance_hartree2']
        if not math.isclose(row['analytic_MSE_hartree2'], variance + bias**2,
                            rel_tol=1e-10, abs_tol=1e-14):
            raise RuntimeError(f"Bias/MSE mismatch for {molecule}/T={shots}")
        bars.append(dict(panel='abcd'[MOLS.index(molecule)], benchmark=molecule,
                         method='SRDD', measurements=shots, absolute_bias=bias,
                         instances=1, aggregation='absolute expectation difference'))
    return sorted(bars, key=lambda r: (r['panel'], r['measurements']))


def prepare(out):
    import numpy as np
    data=collect()
    assert len(data)==330 and sum(key[1]=='SRDD' for key in data)==75
    h4=[dict(benchmark=m,method=k,measurements=t,error=r['rmse'])
        for (m,k,s,t),r in data.items() if m=='H4' and s=='si_h4']
    inv=[]
    for m in BIG:
        for k in METHODS:
            for e in np.geomspace(.01,.5,120 if k=='FC-IMA' else 121):
                y=projection(data[m,k,'budget',3000],e)
                inv.append(dict(molecule=m,method=k,curve=INVERSE,x=e,y=y,T_integer=math.ceil(y)))
    res=resources(data)
    var=variance(data)
    bias=absolute_bias(var)
    assert len(res)==18 and len(var)==114 and len(inv)==1208
    assert len(h4)==32 and len(bias)==26
    write(out/'molecular.csv',[data[key] for key in sorted(data)])
    write(out/'molecular_variance.csv',var)
    write(out/'resources.csv',res)
    write(out/'inverse.csv',inv)
    write(out/'supplement_error.csv',h4)
    write(out/'supp_absolute_bias.csv',bias)
    return {i:r['rmse'] for i,r in data.items()},var,res,inv,bias,h4
