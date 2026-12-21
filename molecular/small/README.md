# H₄ and H₆ molecular SRDD

This benchmark implements polynomial preprocessing from electronic integrals. The same candidate bank supplies the main text and the H₄ supplementary curve. The fit and selection modules never load a benchmark wavefunction. State-vector simulation is a separate measurement experiment and is excluded from the preprocessing complexity.

## Reproduce the tables

Run from the repository root. The reference run used Python 3.14.7, NumPy 2.5.2 and SciPy 1.18.0 with one BLAS thread per worker. No GPU, chemistry package, installed project package or external data download is required.

~~~sh
python -m molecular.small.run --workers 8
~~~

The command writes under molecular/small/work by default. Pass --output followed by a directory to keep another run. To inspect the boundary between preprocessing and simulation, run the same stages separately.

~~~sh
python -m molecular.small.run --stage fit --workers 8
python -m molecular.small.run --stage select --workers 8
python -m molecular.small.run --stage benchmark --workers 8
python -m molecular.small.run --stage check
~~~

The first two commands need only [integrals](inputs/integrals.npz) and the [probe descriptions](inputs/probes.csv). Selection verifies fit checksums. The benchmark verifies the frozen designs before opening [reference states and energies](inputs/states.npz). The last stage compares every cell of four regenerated tables to [results](results), with absolute tolerance 10⁻¹⁰ for numeric values, and recomputes empirical RMSE from all repeats. Library versions, BLAS implementations and rounding in local optimization can affect rotations and sampling. A mismatch is reported without overwriting the reference tables.

## Python API

~~~python
from molecular.small import prepare, evaluate

rows = prepare("H4", [500, 3000], output="runs/h4")
print(rows[0]["Kdd"], rows[0]["counts"])
curve = evaluate("H4", output="runs/h4")
print(curve[0]["empirical_rmse"])
~~~

The first call refits a single case, freezes the design for each budget and returns the selected rows. Omit the shot list to use the published grid. The second call returns the measured rows. Cases are H4, H6 and H4_R0.4A through H4_R4.4A in steps of 0.2 Å. Use a separate output directory for custom runs. For parallel calls on Windows, guard the calling script with the standard Python main guard. When importing the API directly, set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1 before importing NumPy for the reference settings.

Each frozen case includes selection.csv, frontier.csv, calibration.json and one Kxx.npz archive per factor count. A design contains the classical constant, orbital rotations, quadratic matrices Z, linear coefficients x and allocation scales. If b is the vector of spatial occupations after a rotation, its outcome score is ½ bᵀZb + bᵀ(x − ½ diag Z). Add the classical constant once.

## Inputs and protocol

The compressed integral archive contains arrays named cases, constant, h and G. Each case has four spatial orbitals and four active electrons. The H₆ input freezes the doubly occupied orbital 0 and retains orbitals 1–4 of the six-orbital model. The fixed H₄ case at 1.2 Å and the bond-scan input at 1.2 Å have slightly different integral data and remain separate cases. Spin orbitals follow blocked α then β order. The leftmost probe bit labels the first orbital.

1. [fit.py](fit.py) refits Kdd = 1,…,10 at each depth 1, 2 and 3 for all 23 inputs. The [shallow optimizer](shallow_rcdf.py) fits even and odd Givens rotations by variable projection with regularizer 10⁻⁶, up to six cycles of 40 steps and gradient tolerance 10⁻⁷. The factor count zero is a one-body candidate.
2. [preprocess.py](preprocess.py) chooses the shallowest depth within 10⁻¹² of the minimum projected Frobenius norm. [algebra.py](algebra.py) contracts Slater–Condon terms using spectator counts. The full-space norm uses the same formula with unrestricted spectator occupations. Neither norm enumerates an electronic sector.
3. [protocol.py](protocol.py) uses a closed-shell 11001100 determinant and six weighted least-squares updates for F³–R2. A Powell refinement is limited to three iterations and eight function evaluations. The objective combines the exact one-body half-range from the spatial eigenvalues with a certified bound for diagonal terms. The winning transfer minimizes this objective among zero transfer, the proxy and the refinement. The [one-body completion](shallow_collector_redistribution.py) uses isometric symmetric vectorization and requires all ten independent symmetric directions, relative solve tolerance 10⁻¹⁰ and final reconstruction tolerance 5×10⁻¹⁰.
4. The certified scale is the sum of the absolute nonidentity Z and ZZ coefficients. The same scale drives the sampling feature and integer allocation. Sparse determinant actions supply moments for 500 grouped stabilizer probes. Only 300 training probes enter the 10 approximation and 80 sampling strata. The fixed calibration budgets are 100, 200, 300, 500, 800, 1200, 2000 and 3000. Each setting first receives one measurement. The remaining measurements follow the largest-remainder rule with stable index ties. The lowest balanced loss wins, with smaller Kdd breaking exact ties.
5. [benchmark.py](benchmark.py) constructs determinant minors for the eight-qubit reference state after freezing. It computes analytic moments and draws independent multinomial samples per measurement basis. The fixed stream names and SHA-256 mapping in sample_seed determine repeatable seeds for each case, shot count and factor count.

## Results

| Data | Contents |
| --- | --- |
| [selection.csv](results/selection.csv) | Frozen choices and integer allocations at 45 labeled points |
| [curves.csv](results/curves.csv) | Empirical RMSE, analytic bias, variance, candidate size and per-circuit resources |
| [replicates.csv](results/replicates.csv) | 5,850 labeled estimates with signed errors |
| [resources.csv](results/resources.csv) | Fixed-geometry T = 3000 designs and projected costs at error 0.01 |

There are 21 bond lengths with 50 repetitions at T = 2038. Fixed H₄ and H₆ use the eight calibration budgets and 200 repetitions per point. The supplementary H₄ budgets are 500, 965, 1864, 3598, 6947, 13413, 25897 and 50000, also with 200 repetitions. The main and supplementary H₄ rows at T = 500 share the same sample, giving 5,650 distinct generated estimates. Kset includes the extra one-body settings. The threshold k_eps uses the full-space norm. The required measurement count extrapolates the fixed T = 3000 allocation proportions and rounds up, keeping at least one measurement per setting.
