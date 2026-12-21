"""Use the released generators directly, without importing unrelated molecular tools."""
from common import *
import time
from collections import Counter
import covariance as ref
import stream

def pauli_functions():
    return stream

def system(mol):
    ref.SELECTED_ROOT=DATA
    ref.FULLSPACE_CASES[mol]['directory']=f'{mol}/inputs'
    return ref.load_fullspace_case(mol)

def schedules_from_csv(path):
    schedules={method:{t:Counter() for t in ref.FULLSPACE_BUDGETS} for method in ('Derand','SG','OGM')}
    for row in read(path):
        schedules[row['method']][int(row['shots'])][tuple(map(int,row['setting']))]=int(row['count'])
    return schedules

def run(mol):
    start=time.perf_counter()
    case=system(mol)
    lib=pauli_functions()
    root=OUT/'pauli'/mol
    root.mkdir(exist_ok=True,parents=True)
    print('begin',mol,len(case['weights']),'terms',flush=True)
    sched,audit=ref.generate_fullspace_schedules(case,lib)
    rows=[dict(method=m,shots=t,setting=''.join(map(str,s)),count=c)
          for m,mt in sched.items() for t,cs in mt.items() for s,c in cs.items()]
    write(root/'schedules.csv',rows)
    print('schedules',mol,time.perf_counter()-start,audit,flush=True)
    (root/'schedule.json').write_text(json.dumps(audit,indent=2,default=float))
    stats,check=ref.analyze_pauli_case(case,sched,lib)
    write(root/'variance.csv',stats)
    (root/'variance.json').write_text(json.dumps(check,indent=2,default=float))
    print('done',mol,time.perf_counter()-start,flush=True)

if __name__=='__main__':run(sys.argv[1])
