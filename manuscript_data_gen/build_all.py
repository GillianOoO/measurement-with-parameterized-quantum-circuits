"""Build molecular SRDD and control figures and their plotting tables."""
from pathlib import Path
import argparse
import os
from tables import ROOT, BIG, METHODS, prepare

os.environ.setdefault("MPLCONFIGDIR",str(ROOT/'build/matplotlib'))
import plotting_backend as base
import layouts, layout_error, layout_variance


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"build/manuscript")
    parser.add_argument("--tables-only", action="store_true")
    dest=(args:=parser.parse_args()).output
    tab,v,res,inv,bias,h4=prepare(dest/"data")
    if args.tables_only:
        return
    base.configure()
    x=sorted({i[3] for i in tab if i[2]=='scan'})
    budgets=sorted({i[3] for i in tab if i[2]=='budget' and i[0]=='H4'})
    values={k:[tab['H4',k,'scan',r] for r in x] for k in METHODS if k!='FC-IMA'}
    fixed={(m,k):[tab[m,k,'budget',t] for t in budgets] for m in ('H4','H6') for k in values}
    layouts.fig2(dest,x,values,budgets,fixed)
    emp=[dict(molecule=m,method=k,curve='error_vs_measurements' if s=='budget' else 'error_vs_depolarizing_rate',
              x=x,y=y) for (m,k,s,x),y in sorted(tab.items()) if m in BIG]
    assert len(emp)==150
    layouts.fig3(dest,emp,inv)
    layouts.fig4(dest,res)
    layout_variance.render(dest,v,bias)
    layout_error.render(dest,h4)
    print("Built five molecular figures and their data in", dest.resolve())


if __name__=='__main__':
    main()
