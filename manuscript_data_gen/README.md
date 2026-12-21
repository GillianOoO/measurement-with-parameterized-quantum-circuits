# Build the numerical figures and tables

Use the repository root as the working directory.

~~~sh
python -m pip install -e ".[artifacts]"
python manuscript_data_gen/build_all.py --output build/manuscript
~~~

The command reads the shipped experiment tables, regenerates five figures in PDF and PNG, exports the SI panels separately and writes the plotting tables under build/manuscript/data. Use --tables-only to omit rendering. This step does not fit a new model. The experiment READMEs explain how to regenerate each dataset.

| Figure | Artifact stem | Data |
|---|---|---|
| Main 2 | molecular_hamiltonian_errors | H₄ bond scan and fixed H₄/H₆ empirical errors |
| Main 3 | additional_molecular_hamiltonian_errors | BeH₂ and N₂ error, frozen-design projections, noise |
| Main 4 | molecular_resource_summary | Conditional variance, active settings and projected shots |
| SI 1 | supp_state_dependent_variance_vs_budget | Four molecular panels and two random panels with bias bars |
| SI 2 | si_h4_sparse_dense_errors | H₄ and 50 instances per four-qubit ensemble |

[Data assembly](tables.py) accepts only certified molecular SRDD records. [Reference tables](reference/) are included for inspection. Do not substitute the previous exhaustive-range results.

- [molecular.csv](reference/molecular.csv) contains 338 experiment labels. Select method = SRDD to get the 75 certified points. Each row identifies its source relative to this repository. The x field is bond length in Å for scan, depolarizing rate for noise, and the total number of measurements for budget and si_h4.
- [resources.csv](reference/resources.csv) reports conditional sampling variance, signed bias, measurement settings and circuit resources for 18 designs. The two CNOT fields are per-circuit maxima.
- [inverse.csv](reference/inverse.csv) freezes the T₀ = 3000 design. For target error ε above the absolute bias, the continuous projection is max(active settings, T₀ × variance / (ε² − bias²)). Its ceiling is the reported integer count. This extrapolation is distinct from a measured threshold. Curves retain 120 points for FC-IMA and 121 for the other methods, with ten points shown on each curve.
- [molecular_variance.csv](reference/molecular_variance.csv) uses the actual selected design at each budget. For example the certified N₂ design at T = 3000 uses 56 settings. The smallest tested size satisfying the separate full-space residual tolerance 0.01 is 41.
- [supplement_error.csv](reference/supplement_error.csv) and [settings.csv](reference/settings.csv) combine or tabulate the random controls. Consult the [ensemble table](../random_benchmarks/data/ensemble.csv) for the distinction between support size and positive allocations.

Error units are Hartree for molecules and the units of the sampled observable for random Hamiltonians. Variances have the corresponding squared units. Rendering was tested with Matplotlib 3.11.1. Fonts and rasterization can vary across platforms.
