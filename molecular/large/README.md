# Certified SRDD for BeH₂ and N₂

This directory reproduces the two full-space molecular benchmarks with the polynomial classical preprocessing protocol. A run starts from spatial molecular integrals, fits the shallow rotations at every prescribed rank and depth, calibrates the loss, allocates an integer shot budget and freezes the selected settings. The benchmark state and target energy enter only after the settings have been frozen.

The certified scale is used in both F³–R2 redistribution and shot allocation. The polynomial cost statement covers classical design for given rank grids and optimization budgets. The subsequent state-vector and trajectory simulations can require exponential resources.

## Reproduce the results

Run from the repository root. The full workflow was checked with Python 3.12.10 and these packages.

```shell
python -m pip install numpy==2.5.3 scipy==1.18.1 numba==0.67.0
python molecular/large/run.py all --workers 7
```

Use `--molecule BeH2` or `--molecule N2` to select a single molecule. The default covers both. Workers use one BLAS thread each. Reduce the worker count on systems with limited memory. Python, NumPy and SciPy suffice for preprocessing and noiseless evaluation. Only the noise stage imports Numba.

To run one stage at a time, use the following commands in order.

```shell
python molecular/large/run.py preprocess --workers 7
python molecular/large/run.py evaluate
python molecular/large/run.py noise --workers 7
python molecular/large/run.py verify
```

The first command performs all fits again. Local outputs go to `molecular/large/runs/<molecule>/`. Repeating a stage replaces its generated outputs. Run subsequent stages again whenever an upstream design changes.

To check just the evaluation with the published frozen designs, run the following command.

```shell
python molecular/large/run.py all --replay --workers 7
```

Replay checks the supplied design hashes, simulates both sampling experiments and compares their outputs to the published records. It writes to `runs/replay/<molecule>/` and leaves fresh fits untouched. For individual replay stages, add `--replay` to `evaluate`, `noise` or `verify`.

## Published values

All five tested budgets select the same rank within each molecule. The table gives the frozen design at 3,000 shots, the empirical RMSE of 50 independent estimates, the conditional analytic RMSE and the projected number of shots for an RMSE of 0.01 Ha.

| Molecule | Density factors | Settings | Rotation depth | Empirical RMSE (Ha) | Analytic RMSE (Ha) | Bias (Ha) | Required shots |
|---|---:|---:|---:|---:|---:|---:|---:|
| BeH₂ | 20 | 21 | 3 | 0.01980784 | 0.01794381 | −6.4672 × 10⁻⁷ | 9,660 |
| N₂ | 55 | 56 | 3 | 0.03116295 | 0.03405377 | −2.0725 × 10⁻⁶ | 34,790 |

Each BeH₂ setting uses 72 logical CNOT gates. Each N₂ setting uses 108. Both have logical CNOT depth 12. The minimum setting counts for a full-space Frobenius residual at most 0.01 are 21 and 41, respectively. The calibrated 3,000-shot objective and this residual criterion can select different ranks.

## Inputs and stages

| Path | Purpose |
|---|---|
| `inputs/<molecule>.npz` | Complete input to the state-independent fit, redistribution and selection. |
| `fit.py`, `shallow_rcdf.py` | Load spatial integrals, initialize from double factorization and fit every rank and depth independently. |
| `algebra.py` | Evaluate projected and full Frobenius norms with excitation and spectator counts, compute sparse fermionic moments and evaluate the certified scale. |
| `collector.py`, `selection.py` | Choose depth, redistribute one-body terms, test coverage, calibrate and freeze settings. |
| `benchmark/<molecule>/` | Reference MPS and FCI energy used only by the evaluation stage. |
| `evaluate.py` | Read the frozen settings, reconstruct the benchmark state, sample occupations and compute the inverse accuracy curve. |
| `noise.py`, `run_noise.py` | Simulate Pauli trajectories and aggregate independent repetitions. |
| `reference/<molecule>/` | Published rank trials, candidates, frozen settings, repeated estimates, curves and summary. These files are read by verification and explicit replay only. |
| `verify.py` | Check the new tensors, objective, rank selection, allocations, frozen arrays, estimates and curves. |

**BeH₂** uses linear H–Be–H at a Be–H distance of 1.33376 Å in STO-3G with seven spatial orbitals and six electrons. The recovered Jordan–Wigner Hamiltonian uses a zero vacuum constant. Its energy target is −19.04504960280776 Ha.

**N₂** uses a 2.25 Å bond in STO-3G with ten spatial orbitals and fourteen electrons. Its scalar contribution is 11.524303704480001 Ha and its energy target is −107.44361478736064 Ha.

The supplied integrals and benchmark MPS define the numerical instances. The workflow starts at the integral level. The MPS stores sites in blocked spin order, all α orbitals followed by all β orbitals. Each MPS tensor uses left bond, physical occupation and right bond as its axes.

## Design protocol

1. **Fitting.** The base rank grid is 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 45 and 50. The N₂ optimum reached 50 in the base-grid calculation. The released N₂ grid therefore includes 55 and 60. With depths 1, 2 and 3 this yields 48 BeH₂ fits and 54 N₂ fits. BeH₂ rank 50 reuses the first DF rotation as the final initial guess because only 49 pair-space directions exist. All rotations are then optimized jointly.
2. **Shallow objective.** Each layer uses adjacent pairs (1,2), (3,4), … followed by (2,3), (4,5), … in one-based indexing. At each angle evaluation the symmetric coefficient matrices are jointly solved by ridge least squares with coefficient 10⁻⁶. The symmetric packing weights off-diagonal entries by √2. L-BFGS-B has four cycles of at most 20 joint steps each. Choose the shallowest depth within 10⁻¹² of the lowest fixed-electron-number Frobenius residual.
3. **Redistribution.** Sparse actions on the occupied-first Hartree–Fock determinant give the centered moments for six reweighted least-squares updates. For a diagonal score, the certified half-range bound is the sum of the absolute values of all nonconstant Z and ZZ coefficients. This uses only the quadratic and linear coefficients. The one-body contribution is the sum of absolute orbital eigenvalues. Compare the zero-transfer, HF and Powell candidates on this certified objective. Powell has at most three iterations and 40 objective evaluations.
4. **One-body completion.** Test one additional depth-matched rotation. Use the existing basis projectors and this added basis to reconstruct the one-body target. The relative SVD threshold and packed reconstruction tolerance are 10⁻¹⁰. The materialized matrix tolerance is 5 × 10⁻¹⁰. The residual after reconstruction enters the reported norms.
5. **Calibration and allocation.** Each molecule has 120 probes consisting of determinants and two-determinant superpositions. All phases of a pair stay in the same split. The training subsets contain 48 and 80 states, respectively. Fit the squared bias and sampling variance to their respective squared features by nonnegative least squares through the origin. Allocate one shot to each active setting, then distribute the remaining shots by certified scale and largest remainder. Minimize the calibrated loss separately at 1,300, 1,600, 2,000, 2,400 and 3,000 shots.
6. **Freeze.** The design directory contains the selected ranks, integer allocations, calibration weights, angle arrays, score coefficients and a digest manifest. No target energy or state enters the manifest.

The packaged N₂ and BeH₂ grid checks reject an optimum at the largest tested rank. A finite nonlinear fit is sensitive to floating-point order, solver versions and BLAS libraries. A fresh fit on another platform can therefore select a different design. Use replay to isolate evaluation from that effect.

## Apply the design algorithm to another closed-shell Hamiltonian

From the repository root, the following calls use exactly the same preprocessing code. The example uses the supplied BeH₂ integrals so it can run directly.

```python
from pathlib import Path
from molecular.large import Case, preprocess

case = Case(
    name="BeH2-custom",
    integral_file=Path("molecular/large/inputs/BeH2.npz"),
    electrons=6,
    ranks=(16, 20, 24),
    budgets=(3000,),
    output=Path("molecular/large/runs/custom"),
    require_interior=False,
)
frozen = preprocess(case=case, workers=1)
print((frozen / "selected.csv").read_text())
```

For the published inputs, `preprocess(name="N2", workers=1)` and `preprocess(name="BeH2", workers=1)` return the corresponding frozen directories. Keep calls with multiple workers inside an `if __name__ == "__main__"` guard in standalone scripts. The case name participates in the seed, so a custom case can produce different fits from the published benchmark even if its integrals match.

Provide a real-valued NPZ archive in an occupied-first spatial orbital basis. The required arrays are `one_body_integrals` of shape (m,m), `two_body_integrals_openfermion_order` of shape (m,m,m,m) and scalar `nuclear_repulsion_hartree`. Given a chemists' tensor G[p,q,r,s], save `G.transpose(0,2,3,1)` under the second key. The loader reverses this permutation and averages the eight symmetry-related entries. Use the scalar appropriate to your Hamiltonian convention.

Use a positive even electron count less than 2m. Supply increasing positive integer ranks and budgets large enough to cover the maximum rank plus one. The default `require_interior=True` enforces the published endpoint check. A fixed custom grid can opt out with `False`. A custom case must still have at least one feasible rank. Its output is a measurement design. The bundled benchmark evaluation expects the supplied benchmark states.

## Read the output

- `fits/Kxx_dRy.npz` and companion JSON files record the rotations, fitted tensors, optimizer history and input digest. `trials.csv` records depth choices and cover feasibility.
- `designs/` holds the redistribution and cover audits. `calibration.csv` contains the split, features and labels. `candidates.csv` contains the loss and shot vector of every feasible candidate.
- `frozen/selected.csv` lists the selected settings at each budget. For setting i, let n be the spatial occupations in its rotated basis. The score in `frozen/Kxx.npz` is ½ nᵀZᵢn + (linearᵢ − ½ diag Zᵢ)ᵀn. The final setting has Z = 0. Add the manifest constant once.
- `evaluation/curve.csv` and `replicates.csv` give noiseless errors and samples. `summary.json` freezes the 3,000-shot design. `inverse.csv` uses 121 target errors from 0.01 to 0.5 Ha. For targets above the absolute bias, the continuous shot requirement is the larger of the active setting count and 3,000 times the conditional sampling variance divided by the target squared minus the bias squared. The reported integer count rounds upward.
- `evaluation/noise.csv` and `noise_replicates.csv` contain ten rates from 0 to 0.003. Each Givens rotation has two logical CNOTs. Its nonidentity Pauli probability is (15/16)[1 − (1 − p)²]. At each rate there are 50 independent estimates of 3,000 shots each. Positive rates share the underlying random numbers across rates. The zero-rate estimates come from the noiseless 3,000-shot experiment.
- `verification.json` gives the row counts and maximum numerical deviations from the published records. Verification checks the integer allocations, projected counts, 250 budget estimates and 500 noise estimates per molecule. Replay omits the fitting checks.
