# Build the molecular figures and tables

Use the repository root as the working directory.

~~~sh
python -m pip install -e ".[artifacts]"
python -B verify_release.py
python -B manuscript_data_gen/build_all.py --output build/manuscript
~~~

The verifier checks 30,900 energy estimates against 330 molecular points and compares all six plotting tables with the [references](reference/). The builder reads the saved molecular results, writes five figures in PDF and PNG, exports the four variance panels individually, and saves the tables under `build/manuscript/data`. Use `--tables-only` to skip rendering. For new fits or sampling runs, see the experiment guides for [small molecules](../molecular/small/README.md), [large molecules](../molecular/large/README.md) and [controls](../molecular/baselines/README.md).

| Figure | Artifact stem | Data |
|---|---|---|
| Main 2 | molecular_hamiltonian_errors | H₄ bond scan and fixed H₄/H₆ empirical errors |
| Main 3 | additional_molecular_hamiltonian_errors | BeH₂ and N₂ error, frozen-design projections, noise |
| Main 4 | molecular_resource_summary | Conditional variance, active settings and projected shots |
| SI 1(a–d) | supp_state_dependent_variance_vs_budget | Four molecular variance panels with absolute SRDD bias bars |
| SI 2(a), molecular comparison | si_error_h4 | H₄ at eight measurement budgets for SRDD, OGM, SG and Derand |

[Data assembly](tables.py) accepts only certified molecular SRDD records.

- [molecular.csv](reference/molecular.csv) contains 330 experiment labels. Select method = SRDD to get the 75 certified points. Each row identifies its source relative to this repository. The x field is bond length in Å for scan, depolarizing rate for noise, and the total number of measurements for budget and si_h4.
- [resources.csv](reference/resources.csv) reports conditional sampling variance, signed bias, measurement settings and circuit resources for 18 designs. The two CNOT fields are per-circuit maxima.
- [inverse.csv](reference/inverse.csv) freezes the T₀ = 3000 design. For target error ε above the absolute bias, the continuous projection is max(active settings, T₀ × variance / (ε² − bias²)). Its ceiling is the reported integer count. This extrapolation is distinct from a measured threshold. Curves retain 120 points for FC-IMA and 121 for the other methods, with ten points shown on each curve.
- [molecular_variance.csv](reference/molecular_variance.csv) uses the actual selected design at each budget. For example the certified N₂ design at T = 3000 uses 56 settings. The smallest tested size satisfying the separate full-space residual tolerance 0.01 is 41.
- [supplement_error.csv](reference/supplement_error.csv) stores the 32 H₄ points in the supplementary error plot.
- [supp_absolute_bias.csv](reference/supp_absolute_bias.csv) contains the magnitudes of the 26 signed SRDD biases in the variance table.

Errors and biases are in Hartree, and variances are in Hartree squared. Rendering was tested with Matplotlib 3.11.1. Fonts and rasterization can vary across platforms.
