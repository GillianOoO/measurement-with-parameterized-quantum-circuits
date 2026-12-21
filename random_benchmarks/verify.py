"""Reconstruct the random ensemble from saved records. Optionally compare fresh runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from check_inputs import ROOT, INPUTS, check

DATA = ROOT/"data"
METHODS = ("OGM","SG","Derand","AP","LCS","SRDD","GPD")
BUDGETS = (12,45,160,572,2038,7259,25848)
REGIMES = ("sparse","dense")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def keyed(rows, default):
    mapping = {(r["benchmark"],int(r["instance"]),r.get("method",default),int(r["shots"])):r
               for r in rows}
    assert len(mapping)==len(rows), "Duplicate observation"
    return mapping


def check_run(folder, name, expected, values, schedules):
    """Compare row by row, independent of float formatting or line endings."""
    rows = keyed(read(folder/"instances.csv"),name.upper())
    assert set(rows)==set(expected),name
    for key,row in rows.items():
        ref = expected[key]
        for field in ("empirical_rmse","analytic_variance","analytic_bias","target_expectation",
                      "approximation_frobenius","loss","wa","ws","analytic_bias_squared"):
            if field in ref:
                np.testing.assert_allclose(float(row[field]),float(ref[field]),atol=2e-12,rtol=1e-12)
        for field in ("selected_k","selected_J","selected_Kdd","k_eps","effective_terminal_k"):
            if field in ref:
                assert row[field]==ref[field],(key,field)
        if "allocation_json" in ref:
            assert json.loads(row["allocation_json"])==json.loads(ref["allocation_json"])
    max_dev = 0.
    if name=="pauli":
        for n in range(100):
            slug = f"{REGIMES[n//50]}4_seed0_{n%50+1}"
            with np.load(folder/(slug+".npz"),allow_pickle=False) as f:
                np.testing.assert_array_equal(f["counts"],schedules[n])
                max_dev = max(max_dev,float(np.max(np.abs(f["estimates"]-values[n,:5]))))
    else:
        trial = np.full((100,7,50),np.nan)
        for r in read(folder/"replicates.csv"):
            i = REGIMES.index(r["benchmark"])*50+int(r["instance"])-1
            t = BUDGETS.index(int(r["shots"]))
            j = int(r["repeat"])-(name=="gpd")
            assert 0<=i<100 and 0<=j<50 and np.isnan(trial[i,t,j])
            trial[i,t,j] = float(r["estimate"])
        max_dev = float(np.max(np.abs(trial-values[:,METHODS.index(name.upper())])))
    assert max_dev < 2e-12, (name,max_dev)
    print(f"{name} replay verified. Maximum absolute estimate difference {max_dev:.3g}.")


def aggregate(replays):
    cases = json.loads((INPUTS/"manifest.json").read_text())["cases"]
    with np.load(DATA/"estimates.npz",allow_pickle=False) as f:
        values = f["estimates"]
        assert tuple(f["shots"])==BUDGETS and tuple(f["methods"])==METHODS
        assert list(f["slugs"])==[c["slug"] for c in cases]
    assert values.shape==(100,7,7,50) and np.isfinite(values).all()
    with np.load(DATA/"pauli_counts.npz",allow_pickle=False) as f:
        schedules = f["counts"]
    assert schedules.shape==(100,7,53,81)
    assert np.all(schedules.sum(axis=-1)==np.array(BUDGETS)[None,:,None])
    with np.load(DATA/"ogm_support.npz",allow_pickle=False) as f:
        offsets = f["offsets"]
        bases, probs = f["bases"], f["probabilities"]
    assert len(offsets)==101 and offsets[-1]==len(bases)==len(probs) and offsets[0]==0
    for n in range(100):
        sl = slice(offsets[n],offsets[n+1])
        codes = (bases[sl]-1)@np.array([27,9,3,1])
        assert len(np.unique(codes))==len(codes) and np.all(probs[sl]>0)
        assert np.isclose(probs[sl].sum(),1.)
        active = np.flatnonzero(np.any(schedules[n,:,0],axis=0))
        assert np.isin(active,codes).all()
    observed = {}
    for name in ("gpd","srdd","pauli"):
        rows = keyed(read(DATA/f"{name}_instances.csv"),name.upper())
        if name in replays:
            check_run(replays[name],name,rows,values,schedules)
        observed.update(rows)
    assert len(observed)==4900
    result = []
    for ib,benchmark in enumerate(REGIMES):
        for im,method in enumerate(METHODS):
            for it,shots in enumerate(BUDGETS):
                errors, variances, settings, biases, active = [], [], [], [], []
                for i in range(50):
                    n = ib*50+i
                    r = observed[benchmark,i+1,method,shots]
                    target = float(cases[n]["target_expectation"])
                    assert abs(target-float(r["target_expectation"]))<2e-12
                    rmse = float(np.sqrt(np.mean((values[n,im,it]-target)**2)))
                    assert abs(rmse-float(r["empirical_rmse"]))<2e-12
                    errors.append(rmse)
                    variances.append(float(r["analytic_variance"]))
                    if method in ("GPD","SRDD"):
                        k = int(r["selected_k"])
                        allocation = json.loads(r["allocation_json"])
                        assert len(allocation)==k and all(t>0 for t in allocation)
                        assert sum(allocation)==int(r["used_measurements"])==(shots if k else 0)
                        active.append(k)
                        biases.append(abs(float(r["analytic_bias"])))
                    elif method=="AP":
                        active.append(np.count_nonzero(schedules[n,it,3:],axis=1).mean())
                    elif method=="LCS":
                        # Expected number of occupied settings in T uniform draws.
                        active.append(81*(1-(80/81)**shots))
                    else:
                        active.append(np.count_nonzero(schedules[n,it,im]))
                    # SI Table II counts OGM and LCS by their full support.
                    settings.append(offsets[n+1]-offsets[n] if method=="OGM" else
                                    81 if method=="LCS" else active[-1])
                result.append(dict(benchmark=benchmark,method=method,shots=shots,
                                   mean_empirical_rmse=float(np.mean(errors)),
                                   mean_variance=float(np.mean(variances)),
                                   mean_settings=float(np.mean(settings)),
                                   mean_active_settings=float(np.mean(active)),
                                   mean_absolute_bias=float(np.mean(biases)) if biases else ""))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gpd","srdd","pauli"):
        parser.add_argument("--"+name,type=Path,help="Compare a full rerun at this directory.")
    parser.add_argument("--export",type=Path,help="Write the reconstructed ensemble table.")
    args = parser.parse_args()
    check()
    rows = aggregate({k:v for k,v in vars(args).items() if k!="export" and v is not None})
    if args.export:
        with args.export.open("x",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for a,b in zip(rows,read(DATA/"ensemble.csv"),strict=True):
        for field,value in a.items():
            if isinstance(value,str):
                assert value==b[field]
            else:
                np.testing.assert_allclose(value,float(b[field]),rtol=0,atol=2e-12)
    print("Verified 245,000 estimates, 4,900 instance rows and 98 ensemble points.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    main()
