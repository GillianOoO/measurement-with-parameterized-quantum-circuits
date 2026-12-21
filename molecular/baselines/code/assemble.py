"""Verify all independent repeats and collect the baseline tables."""
from common import *
from collections import defaultdict,Counter
SOURCES=['fc_BeH2','fc_N2','pauli_BeH2','pauli_N2','pauli_H4','pauli_H6','pauli_si_h4',
         'pauli_scan_0_3','pauli_scan_1_3','pauli_scan_2_3']
METHODS=['OGM','SG','Derand','FC-IMA']
MOLS=['H4','H6','BeH2','N2']

def key(r):
    return (r['molecule'],r['method'],r['series'],float(r['R']),int(r['shots']),round(float(r['p']),12))

def run():
    curves=[r for name in SOURCES for r in read(OUT/f'{name}_curves.csv')]
    reps=[r for name in SOURCES for r in read(OUT/f'{name}_replicates.csv')]
    grouped=defaultdict(list)
    for r in reps:grouped[key(r)].append(r)
    assert len(curves)==len(grouped)==255
    assert len(reps)==23550
    assert set(grouped)==set(map(key,curves))
    curves.sort(key=key)
    reps.sort(key=lambda r:(key(r),int(r['repeat'])))
    resources=[]
    for r in curves:
        k=key(r)
        es=grouped[k]
        n=int(r['repeats'])
        assert n==len(es) and sorted(int(a['repeat']) for a in es)==list(range(1,n+1))
        errors=np.array([float(a['estimate'])-float(a['target']) for a in es])
        assert abs(np.sqrt(np.mean(errors**2))-float(r['rmse']))<1.e-13
        assert abs(np.var(errors,ddof=1)-float(r['empirical_variance']))<1.e-13
        assert all(a['target']==r['target'] for a in es)
        assert float(r['variance'])>0 and math.isfinite(float(r['bias']))
        if r['method']!='FC-IMA' or not float(r['p']):
            assert float(r['bias'])==0
        if r['series']=='budget' and int(r['shots'])==3000:
            t=math.ceil(max(int(r['settings']),3000*float(r['variance'])/1.e-4))
            assert int(r['required_001'])==t
            resources.append({name:r[name] for name in ['molecule','method','R','shots','settings',
                'variance','bias','required_001','max_cnot_count','max_cnot_depth']})
    assert len(resources)==14
    write(OUT/'resources.csv',resources)
    write(OUT/'curves.csv',curves)
    write(OUT/'replicates.csv',reps)
    print('checked',len(curves),'series points and',len(reps),'repeat rows')

if __name__=='__main__':run()
