# Molecular controls

The three product-Pauli schedules (OGM, SG, Derand) and the fully commuting control (FC-IMA) share the molecular inputs used by the SRDD evaluation. The code constructs the schedules, measures the benchmark states and computes the conditional moments. These control experiments do not form part of the SRDD preprocessing bound.

## Run

From the repository root, install NumPy, SciPy, pandas, Qiskit and Numba in a compatible Python environment, then run

~~~sh
python molecular/baselines/run.py --workers 4
~~~

The launcher uses its own interpreter by default. For the original split environment, run the main command in Python 3.14.7 with NumPy 2.5.2, SciPy 1.18.0 and pandas 3.0.5. Pass --py312 followed by the path of a Python 3.12 interpreter with NumPy 2.5.3, SciPy 1.18.1, Qiskit 2.5.2 and Numba 0.67.0 for FC-IMA. MPQC_FC_SITE is an optional Python module search path for that interpreter. Each worker uses one BLAS thread.

The program writes into work/ and logs/. The checked-in [curves](results/curves.csv), [replicates](results/replicates.csv) and [resources](results/resources.csv) remain unchanged. After a full run, use --check-only to recompute moments checks and summary tables from the run products. The reference rerun reproduced all three tables byte for byte in the split environment. Different numerical libraries can resolve near-ties differently during schedule optimization.

## Calculation

- [Small molecules](code/pauli_small.py). Decompose the same eight-qubit Hamiltonian and verify the reference energy. Refit OGM, construct SG and Derand prefixes, sample joint outcomes and cross-check means and variances with independent basis rotations. There are 21 H₄ geometries at T = 2038, two fixed geometries with eight budgets and eight additional H₄ budget labels.
- [Large-molecule schedules](code/pauli_schedule.py) and [sampling](code/pauli_large.py). Start with qubit-wise commuting coverage and retain the actual multiplicities used at each budget. Derand uses the stable Huang Appendix C rule initialized with the coverage counts. Construct the OGM bank from the cover and candidate streams. Use the same schedule for empirical errors, analytic variances and setting counts. Joint samples are drawn from the spin-blocked MPS.
- [FC-IMA](code/fc_ima.py). Build overlapping fully commuting groups, use the reference covariance for iterative allocation and compile measurement circuits. After each CNOT, sample nonidentity two-qubit Pauli faults with total probability 15p/16. The [independent moments](code/fc_moments.py) use propagation through the compiled circuit.
- [Assembly](code/assemble.py). Verify 23,550 labeled estimates against 255 points and compute 14 frozen designs. Each fixed H₄/H₆ and supplementary H₄ point uses 200 repetitions. The scan and the larger molecules use 50. Noise-free T = 3000 is reused at p = 0. Product-Pauli control circuits have no CNOTs, so the same samples apply at all noise levels. Reused rows do not provide additional independent repetitions.

All inputs are in [inputs](inputs/). The [scan seed table](inputs/H4/scan_seeds.csv) preserves all 63 H4 geometry and control pairings at 2,038 shots. The remaining random seed namespaces, optimizer settings and grouping conventions are in the source. Reproduction requires no earlier result cache.
