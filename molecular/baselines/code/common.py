"""Files shared across the three independent molecular control runs."""
from pathlib import Path
import csv
import json
import os
import hashlib
import math
import sys

HOME = Path(__file__).resolve().parents[1]
DATA = HOME / 'inputs'
OUT = HOME / 'work'
OUT.mkdir(exist_ok=True)
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','RAYON_NUM_THREADS']:
    os.environ[key]='1'
os.environ['NUMBA_CACHE_DIR']=str(HOME/'temp/numba')
os.environ['QISKIT_PARALLEL']='FALSE'
import numpy as np

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def point(rows,reps,molecule,method,series,R,shots,estimates,target,variance,settings,
          p=0.,max_cnot_count=0,max_cnot_depth=0,bias=0.,seed=''):
    ids=dict(molecule=molecule,method=method,series=series,R=R,shots=shots,p=p)
    es=np.asarray(estimates)
    n=len(es)
    rows.append(dict(**ids,repeats=n,rmse=float(np.sqrt(np.mean((es-target)**2))) if n else '',
                     bias=bias,variance=variance,settings=settings,
                     required_001=math.ceil(max(settings,shots*variance/(1.e-4-bias**2))) if shots==3000 and p==0 and variance!='' else '',
                     max_cnot_count=max_cnot_count,max_cnot_depth=max_cnot_depth,
                     target=target,empirical_bias=float(np.mean(es-target)) if n else '',
                     empirical_variance=float(np.var(es,ddof=1)) if n>1 else '',seed=seed))
    reps.extend(dict(**ids,repeat=i,estimate=x,target=target) for i,x in enumerate(es,1))

def save_pair(name,rows,reps):
    write(OUT/f'{name}_curves.csv',rows)
    write(OUT/f'{name}_replicates.csv',reps)
