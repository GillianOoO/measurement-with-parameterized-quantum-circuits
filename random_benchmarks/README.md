# Four-qubit sparse and dense benchmarks

This directory reproduces the two random ensembles in the Supporting Information (SI), including both SRDD and GPD and the OGM, SG, Derand, AP and LCS controls. It uses explicit 16 × 16 Hermitian matrices. These small, general-observable experiments are separate from the molecular integral workflow. Their matrix projection, residual Pauli transform, exact diagonal ranges and Born simulation do **not** carry a polynomial-in-qubit guarantee.

There are 50 Hamiltonians in each regime. All methods share the same Hamiltonians and density matrix. The seven budgets are 12, 45, 160, 572, 2,038, 7,259 and 25,848. Each plotted error is the arithmetic mean over 50 instance-level RMSEs. Each of those RMSEs uses 50 estimates relative to the exact expectation for that instance. This gives 98 ensemble points and 245,000 estimates.

## Quick verification

From this directory run the following commands. Python 3.14.7, NumPy 2.5.2 and SciPy 1.18.0 were used to verify the release. No GPU, JAX installation, external input files or network access is needed after installing the dependencies. Keep assertions enabled.

~~~sh
python -m pip install -r requirements.txt
python -B verify.py
python -B check_designs.py
~~~

[verify.py](verify.py) reconstructs the aggregate table from all saved estimates and per-instance records. [check_designs.py](check_designs.py) reconstructs GPD gates from the angles, checks the projected diagonals, checks the SRDD settings and both methods' conditional moments, reproduces all their seeded estimates, and verifies OGM allocations from the optimized distributions. The largest observed conditional variance discrepancy was below 2 × 10⁻¹⁶. The samples matched exactly in the reference environment.

## Recompute from the Hamiltonians

Use a fresh output directory for each run. The following commands use the default subdirectories of `build/`, which are excluded from version control. Each Python script resolves its input relative to its own location. Paths supplied to command-line flags are relative to the working directory.

~~~sh
python -B gpd/run_gpd.py
python -B gpd/check_circuit.py
python -B srdd/code/run.py run --workers 6
python -B srdd/check_core.py
python -B pauli/run.py --workers 4
python -B verify.py --gpd build/gpd --srdd build/srdd --pauli build/pauli
~~~

The first two methods start from scratch. The Pauli command above replays all five controls with the published finite schedules. It recomputes the Pauli decomposition, conditional variances and joint Born samples. For a quick end-to-end exercise of schedule generation, or to rebuild **all** Pauli schedules from scratch, use the corresponding commands below. SG and Derand process the entire longest schedule of each Hamiltonian so the full generation command is slower than replay.

~~~sh
python -B pauli/run.py --generate --pilot --workers 2
python -B pauli/run.py --generate --workers 4
python -B verify.py --pauli build/pauli_generated
~~~

Use `--output PATH` with any simulation entry point to keep additional runs. Use `--results PATH` with the GPD and SRDD diagnostics for a custom location. `python -B srdd/code/run.py pilot --workers 2` fits the first instance in each regime. The diagnostics and replay comparison above expect complete runs.

The release check reran the full SRDD and GPD optimizations, replayed all five Pauli methods on the published schedules, and generated new Pauli schedules for the first Hamiltonian in each regime. All 245,000 estimates from the full runs matched the saved results. Both pilot schedules matched the saved counts and samples. The all-instance Pauli schedule generator is supplied for independent reproduction. Different BLAS libraries, optimizer versions, arithmetic ordering and random-number implementations may change optimizer ties or samples. The strict checks are intended for reference-environment replay.

## Methods and seeds

- [Inputs](inputs/manifest.json) and [independent reconstruction](check_inputs.py). A seed-zero NumPy RandomState first draws one normalized complex Gaussian state. It draws five dense matrices followed by five sparse matrices, then alternates dense and sparse. Each Hamiltonian is (A + Aᵀ)/2. The sparse A has four uniformly chosen positions without replacement. Dense A fills all 256 entries. Each populated value is independent and uniform on [0,1). The saved density matrix preserves the reference rounding. The calibration array contains 16 determinants and four phase choices for each of 120 determinant pairs. The group-disjoint split has 298 training, 99 validation and 99 test probes, with seed 918273.
- [SRDD](srdd/code/run.py). Project onto the real, two-spatial-orbital electronic-operator subspace by solving its Hilbert–Schmidt Gram system. For every nonzero projection, fit ranks 1 through 10 at both Givens depths 1 and 2 using seed 20260826, cyclic DF initialization and regularization 10⁻⁶. Use the full-space Frobenius residual to select depth. The F³–R2 reference is 1010. Shallow one-body completion uses isometric symmetric vectorization. Expand the remaining residual by local Pauli transforms, retain all nonzero coefficients and consider each product-basis prefix. Include scalar-only and one-body-only candidates. Merge identical executable settings, fold constants, remove duplicates and calibrate eligible designs. The reference run has 28 zero projections, 1,440 tensor fits and 820 completion branches.
- [GPD](gpd/run_gpd.py) and [circuit implementation](gpd/circuit.py). Subtract the trace offset, then optimize each new diagonal projection with four periodic iSWAP layers and five layers of local Rx, Ry, Rx gates. Initialization reproduces the seed 20260808 stream. Each fragment uses one start and 600 Adam steps at learning rate 0.01. Freeze the calibration weights after ten fragments. Stop separately for each instance once five consecutive additional fragments fail to improve the running calibrated loss by more than 0.2% for any tracked budget. The 100-fragment cap is a guard. A total of 1,691 fragments were fitted. A finite local optimization does not certify a global optimum.
- For both algorithms, first assign one measurement per active setting. Allocate the remainder by largest remainders in proportion to the exact half-ranges of the four-qubit diagonal scores. The scalar candidate uses no samples. Select the candidate at each budget before evaluating the target state. The root seed for Born draws is 20260902. The saved records include the derived seeds.
- [Pauli controls](pauli/run.py). OGM optimizes its grouping distribution by SLSQP and rounds it per budget. SG and Derand use a fixed sequence of prefixes. AP samples 50 independent prefixes per instance and budget from its exact setting law. LCS uses uniform product settings and the joint setting/outcome distribution. Seed 20260826 governs schedules and 20260902 governs outcome draws. For AP the reported variance averages the conditional variances across schedules. A finite schedule can have uncovered terms, which contribute to the error. The [ShadowGrouping support code](pauli/shadowgrouping/) retains its [Apache-2.0 license](pauli/shadowgrouping/LICENSE).

## Data map

| File | Meaning |
|---|---|
| [data/ensemble.csv](data/ensemble.csv) | Errors, variances, setting counts and SRDD/GPD absolute biases for all 98 points |
| [SRDD](data/srdd_instances.csv), [GPD](data/gpd_instances.csv), [Pauli](data/pauli_instances.csv) | 700, 700 and 3,500 instance records respectively. Join on benchmark, instance, method and shots. The GPD table is single-method. |
| [data/estimates.npz](data/estimates.npz) | Four axes indexed by slugs, methods, shots and the 50 individual repetitions. The first three index arrays are included. |
| [data/srdd_designs.npz](data/srdd_designs.npz) | For instance index n and budget index t, use slot 7n+t. Its adjacent offsets slice the diagonal rows and indices into the unitary bank. Add the slot's constant once. |
| [data/gpd_designs.npz](data/gpd_designs.npz), [stopping log](data/gpd_stopping.csv) | Adjacent offsets delimit each instance's full sequence of angles and diagonals. Use the first selected_k entries and the corresponding scalar offset. |
| [data/pauli_counts.npz](data/pauli_counts.npz) | Four axes for 100 instances, 7 budgets, 53 schedules (OGM, SG, Derand and 50 AP draws) and 81 lexicographic product bases over XYZ. LCS is evaluated from its joint distribution. |
| [data/ogm_support.npz](data/ogm_support.npz) | Adjacent offsets delimit each instance's optimized basis list and probabilities before finite-budget allocation. |

In all packed arrays the first 50 instances are sparse and the next 50 dense, in increasing instance order. Budget indices follow the seven ascending budgets. No Python pickle objects are required.

The SI setting convention counts OGM's constructed groups and LCS's full support. The `mean_settings` column uses this convention. The separate `mean_active_settings` column uses positive allocations for fixed schedules and the expected number of occupied bases for LCS. For dense OGM at 25,848 shots, 42.74 groups are constructed on average, while 42.34 receive at least one shot. For SRDD and GPD at this budget the corresponding counts are 9.82 and 8.18 for sparse, and 41.98 and 15.12 for dense. The GPD column `k_eps` is the first prefix satisfying a Frobenius tolerance of 0.01. Count it once per instance to recover the sparse and dense means 4.92 and 16.98.
