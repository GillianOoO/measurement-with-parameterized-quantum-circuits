# Archived four-qubit ensemble data

There are 50 Hamiltonians in each regime. All methods share the same Hamiltonians and density matrix. The seven budgets are 12, 45, 160, 572, 2,038, 7,259 and 25,848. Each plotted error is the arithmetic mean over 50 instance-level RMSEs. Each of those RMSEs uses 50 estimates relative to the exact expectation for that instance. This gives 98 ensemble points and 245,000 estimates.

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
