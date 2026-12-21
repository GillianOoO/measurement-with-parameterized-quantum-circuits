"""Recompute the molecular control methods, then run consistency checks."""
from __future__ import annotations
import argparse
import concurrent.futures as futures
import os
from pathlib import Path
import subprocess
import sys
import time
HOME=Path(__file__).resolve().parent
DEFAULT_PY312=Path(sys.executable)

def execute(name,script,arg=None,py=sys.executable,fc=False):
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1',QISKIT_PARALLEL='FALSE',
               MPLCONFIGDIR=str(HOME/'temp/mpl'),NUMBA_CACHE_DIR=str(HOME/'temp/numba'))
    if fc and os.environ.get('MPQC_FC_SITE'):
        env['PYTHONPATH']=os.environ['MPQC_FC_SITE']
    cmd=[str(py),'-B','-X','utf8','-u',str(HOME/'code'/script)]
    if arg:cmd.append(arg)
    tic=time.perf_counter()
    path=HOME/'logs'/f'{name}.log'
    print('starting',name,flush=True)
    with path.open('w',encoding='utf8') as log:
        result=subprocess.run(cmd,cwd=HOME,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{name} failed. See {path}')
    print('completed',name,round(time.perf_counter()-tic,2),'s',flush=True)

def pauli_large(mol):
    execute('pauli_'+mol,'pauli_schedule.py',mol)
    execute('large_'+mol,'pauli_large.py',mol)

def fc_large(mol,py):
    execute('fc_'+mol,'fc_ima.py',mol,py,True)
    execute('moments_'+mol,'fc_moments.py',mol,py,True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--py312',type=Path,default=DEFAULT_PY312,help='Python 3.12 executable for Qiskit and Numba')
    parser.add_argument('--workers',type=int,choices=range(1,7),default=4)
    parser.add_argument('--check-only',action='store_true',help='Audit existing results and recreate the summaries')
    args=parser.parse_args()
    for folder in ['logs','temp/mpl','temp/numba','work']:(HOME/folder).mkdir(parents=True,exist_ok=True)
    if not args.check_only:
        if not args.py312.is_file():parser.error('Supply a valid Python 3.12 path via --py312')
        with futures.ThreadPoolExecutor(args.workers) as pool:
            todo=[]
            for mol in ['N2','BeH2']:
                todo.append(pool.submit(pauli_large,mol))
                todo.append(pool.submit(fc_large,mol,args.py312))
            for mode in ['si_h4','H4','H6','scan_0_3','scan_1_3','scan_2_3']:
                todo.append(pool.submit(execute,'small_'+mode,'pauli_small.py',mode))
            for job in futures.as_completed(todo):job.result()
    execute('validate_sampling','validate_sampling.py')
    execute('check','assemble.py')

if __name__=='__main__':main()
