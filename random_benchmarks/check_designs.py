"""Validate the saved executable settings independently of both fitting pipelines."""
from pathlib import Path
import csv
import json
import os
import sys

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np
from check_inputs import ROOT, INPUTS

sys.path.insert(0,str(ROOT/"gpd"))
sys.path.insert(0,str(ROOT/"pauli"))
from check_circuit import circuit
import general

DATA = ROOT / "data"


def arrays(name):
    with np.load(DATA/(name+".npz"),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def design_rows(name):
    with (DATA/(name+"_instances.csv")).open(newline="",encoding="utf-8") as f:
        return {(r["benchmark"],int(r["instance"]),int(r["shots"])):r for r in csv.DictReader(f)}


def check():
    rho = np.load(INPUTS/"common_input_state.npy",allow_pickle=False)
    records = arrays("estimates")
    srdd, gpd = arrays("srdd_designs"), arrays("gpd_designs")
    ogm, counts = arrays("ogm_support"), arrays("pauli_counts")["counts"]
    rows = {"SRDD":design_rows("srdd"), "GPD":design_rows("gpd")}
    eye = np.eye(16)
    maxima = dict(unitary=0.,diagonal=0.,frobenius=0.,bias=0.,variance=0.,sample=0.)
    cases = json.loads((INPUTS/"manifest.json").read_text())["cases"]
    for n,c in enumerate(cases):
        h = np.load(INPUTS/c["input_path"],allow_pickle=False)
        target = np.trace(h@rho).real
        sl = slice(*gpd["offsets"][n:n+2])
        gates = np.array([circuit(a) for a in gpd["angles"][sl]])
        gd = gpd["diagonals"][sl]
        residual = h-gpd["constants"][n]*eye
        norms = [np.linalg.norm(residual)]
        for u,d in zip(gates,gd,strict=True):
            delta = np.diag(u@residual@u.conj().T)-d
            maxima["diagonal"] = max(maxima["diagonal"],np.max(np.abs(delta)))
            residual = residual-u.conj().T@(d[:,None]*u)
            norms.append(np.linalg.norm(residual))
        for t,budget in enumerate(records["shots"]):
            T = int(budget)
            sl = slice(*ogm["offsets"][n:n+2])
            seed = general.stable_seed(general.BASE_SEED,c["slug"],"OGM",T)
            bases,hits = general.allocate_ogm_schedule(ogm["bases"][sl],ogm["probabilities"][sl],T,seed)
            allocated = np.zeros(81,dtype=int)
            np.add.at(allocated,(bases-1)@np.array([27,9,3,1]),hits)
            np.testing.assert_array_equal(allocated,counts[n,t,0])
            for m,name in enumerate(("SRDD","GPD"),5):
                r = rows[name][c["benchmark"],c["instance"],T]
                k = int(r["selected_k"])
                if name=="GPD":
                    assert int(r["effective_terminal_k"])==len(gates)
                    assert int(r["k_eps"])==next(i for i,v in enumerate(norms) if v<=.01)
                    constant = gpd["constants"][n]
                    us,ds = gates[:k],gd[:k]
                    seed = int(r["empirical_seed"])
                else:
                    index = 7*n+t
                    sl = slice(*srdd["offsets"][index:index+2])
                    constant = srdd["constants"][index]
                    us = srdd["unitaries"][srdd["indices"][sl]]
                    ds = srdd["diagonals"][sl]
                    seed = int(r["outcome_seed"])
                assert len(us)==len(ds)==k
                rng = np.random.default_rng(seed)
                estimated_h = constant*eye
                draws = np.full(50,constant)
                variance = 0.
                for u,d,b in zip(us,ds,json.loads(r["allocation_json"]),strict=True):
                    maxima["unitary"] = max(maxima["unitary"],np.max(np.abs(u@u.conj().T-eye)))
                    estimated_h = estimated_h+u.conj().T@(d[:,None]*u)
                    probs = np.maximum(np.diag(u@rho@u.conj().T).real,0.)
                    probs /= probs.sum()
                    variance += ((d-probs@d)**2@probs)/b
                    draws += rng.multinomial(b,probs,size=50)@d/b
                bias = np.trace(estimated_h@rho).real-target
                maxima["bias"] = max(maxima["bias"],abs(bias-float(r["analytic_bias"])))
                maxima["variance"] = max(maxima["variance"],abs(variance-float(r["analytic_variance"])))
                err = np.linalg.norm(h-estimated_h)-float(r["approximation_frobenius"])
                maxima["frobenius"] = max(maxima["frobenius"],abs(err))
                diff = np.max(np.abs(draws-records["estimates"][n,m,t]))
                maxima["sample"] = max(maxima["sample"],diff)
    print(json.dumps({k:float(v) for k,v in maxima.items()},indent=2))
    if max(maxima.values())>2e-12:
        raise ValueError("Saved design check failed. Seeded draws require the reference NumPy version.")


if __name__=="__main__":
    check()
