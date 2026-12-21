"""Four-qubit Pauli controls. Replay the published schedules or generate new ones."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import general
import sampling
from decomposition import exact_pauli_decomposition, validate_schedule

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs"
METHODS = ("OGM","SG","Derand","AP","LCS")
SHOTS = sampling.SHOT_BUDGETS
BASES = np.asarray(list(itertools.product((1,2,3),repeat=4)),dtype=np.int8)


def generate(slug, obs, coeff):
    """Return seven budgets x 53 schedules x 81 product bases."""
    counts = np.zeros((len(SHOTS),53,81),dtype=np.uint16)

    def put(T, slot, schedule):
        bases, amounts = schedule
        validate_schedule(bases, amounts, T)
        codes = (bases-1) @ np.array([27,9,3,1])
        np.add.at(counts[SHOTS.index(T),slot],codes,amounts.astype(np.uint16))

    opt = general.measurement_tools.optimize_ogm_distribution(obs, coeff)
    if not opt[3]:
        raise ArithmeticError(f"OGM SLSQP failed for {slug}")
    settings, probabilities = general.combine_ogm_distribution(*opt[:2])
    for T in SHOTS:
        seed = general.stable_seed(general.BASE_SEED,slug,"OGM",T)
        put(T,0,general.allocate_ogm_schedule(settings,probabilities,T,seed))
    for slot, method in enumerate(("SG","Derand"),1):
        seed = general.stable_seed(general.BASE_SEED,slug,method,"fixed-prefix")
        prefix = general.prefixes(method,obs,coeff,SHOTS,seed)
        for T, schedule in prefix.items():
            put(T,slot,schedule)
    settings, probabilities = general.ap_exact_setting_distribution(obs,coeff)
    for r in range(50):
        seed = general.stable_seed(general.BASE_SEED,slug,"AP",r)
        prefix = general.sampled_prefixes_from_distribution(settings,probabilities,SHOTS,seed)
        for T, schedule in prefix.items():
            put(T,3+r,schedule)
    return counts


def simulate(job):
    case, counts, output = job
    slug = case["slug"]
    state_path = INPUT/"common_input_state.npy"
    path = INPUT/case["input_path"]
    h = np.asarray(np.load(path,allow_pickle=False),dtype=complex)
    state = general.pure_state_from_saved(state_path)
    words, weights = exact_pauli_decomposition(h)
    task = general.BenchmarkCase(case["benchmark"],slug,case["instance"],slug,h,state,
                                 words,weights,SHOTS,(path,state_path),{})
    target = task.target_expectation
    np.testing.assert_allclose(target,case["target_expectation"],rtol=0,atol=2e-12)
    obs, coeff, offset = general.split_identity(words,weights)
    evaluator = general.StateEvaluator(task.state.copy())
    if counts is None:
        counts = generate(slug,obs,coeff)
    np.testing.assert_array_equal(counts.sum(axis=2),np.repeat(SHOTS,53).reshape(7,53))
    _, joint, scores = sampling.lcs_joint_law(general,evaluator,obs,coeff)
    np.testing.assert_allclose(offset + joint@scores,target,atol=3e-12,rtol=0)
    lcs_var = max(0.,float(joint@(scores**2)-(joint@scores)**2))
    values = np.empty((5,7,50))
    rows = []
    for mi, method in enumerate(METHODS):
        for ti,T in enumerate(SHOTS):
            biases, variances = [], []
            for repeat in range(50):
                seed = sampling.stable_seed(sampling.PROFILE,sampling.BASE_SEED,slug,method,T,repeat)
                if method=="LCS":
                    value = sampling.lcs_replay(joint,scores,offset,T,seed)
                    bias, variance = 0., lcs_var/T
                else:
                    if repeat==0 or method=="AP":
                        schedule = counts[ti,3+repeat if method=="AP" else mi]
                        basis = BASES[schedule>0]
                        hits = schedule[schedule>0].astype(int)
                        exact = general.fixed_schedule_mse(evaluator,obs,coeff,offset,basis,hits,target)
                        bias, variance = exact["bias"], exact["variance"]
                    value = sampling.fixed_schedule_replay(general,evaluator,obs,coeff,offset,basis,hits,seed)
                values[mi,ti,repeat] = value
                biases.append(bias)
                variances.append(variance)
            err = values[mi,ti]-target
            rows.append(dict(benchmark=task.benchmark,instance=task.instance,method=method,shots=T,
                             empirical_rmse=float(np.sqrt(np.mean(err**2))),
                             analytic_bias=float(np.mean(biases)),
                             analytic_bias_squared=float(np.mean(np.square(biases))),
                             analytic_variance=float(np.mean(variances)),target_expectation=target))
    np.savez_compressed(output/(slug+".npz"),counts=counts,estimates=values)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate",action="store_true",help="Regenerate all schedules from H, including Derand.")
    p.add_argument("--pilot",action="store_true",help="First case in each of the two regimes.")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    out = args.output or ROOT/"build"/("pauli_generated" if args.generate else "pauli")
    if args.pilot and not args.output:
        out = out.with_name(out.name+"_pilot")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Specify a new --output directory (already in use: {out}).")
    out.mkdir(parents=True,exist_ok=True)
    cases = json.loads((INPUT/"manifest.json").read_text())["cases"]
    if args.generate:
        schedules = [None]*len(cases)
    else:
        with np.load(ROOT/"data/pauli_counts.npz",allow_pickle=False) as f:
            schedules = f["counts"]
    jobs = [(case,schedules[i],out) for i,case in enumerate(cases) if not args.pilot or case["instance"]==1]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,group in enumerate(pool.map(simulate,jobs),1):
            print(f"Finished {i}/{len(jobs)} cases.",flush=True)
            rows.extend(group)
    with (out/"instances.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
