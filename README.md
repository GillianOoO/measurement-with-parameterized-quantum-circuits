# Measurement with parameterized quantum circuits

This repository provides **certified polynomial preprocessing for molecular SRDD**, the molecular control experiments and the numerical results for four molecular systems. The [data archive](archived_data/) preserves earlier input and result files separately from the package.

## Where to start

| Task | Source and guide | Data |
|---|---|---|
| Fit H₄ and H₆ from electronic integrals | [Small molecular SRDD](molecular/small/README.md) | [45 curve points](molecular/small/results/curves.csv) |
| Fit BeH₂ and N₂, or supply custom spatial integrals | [Large molecular SRDD](molecular/large/README.md) | [BeH₂](molecular/large/reference/BeH2/) · [N₂](molecular/large/reference/N2/) |
| Rebuild FC-IMA, OGM, SG and Derand | [Control implementations](molecular/baselines/README.md) | [255 control points](molecular/baselines/results/curves.csv) |
| Rebuild the five molecular figures | [Figure guide](manuscript_data_gen/README.md) | [Molecular results](manuscript_data_gen/reference/molecular.csv) · [Resource table](manuscript_data_gen/reference/resources.csv) |

### Which complexity guarantee applies?

Shallow Rotated-Density Decomposition (SRDD) starts from spatial integrals for real, spin-restricted closed-shell molecules. The fitting and selection stages work with orbital tensors, combinatorial traces, determinant actions and grouped stabilizer probes. Redistribution and integer allocation use the certified upper bound obtained by summing the absolute coefficients of the nonidentity diagonal Pauli terms. The one-body reference range is available from orbital eigenvalues. Preprocessing freezes rotations, diagonal coefficients and integer allocations before reading a benchmark state.

The polynomial cost applies to molecular preprocessing with polynomially bounded candidate grids and optimization budgets. Benchmark-state simulation and noise sampling are separate evaluation steps.

### Reference values for the certified designs

| System | Active settings at T = 3000 | Empirical RMSE (Ha) | Projected shots at 0.01 Ha |
|---|---:|---:|---:|
| H₄ | 6 | 0.014699 | 5,633 |
| H₆ | 4 | 0.002797 | 219 |
| BeH₂ | 21 | 0.019808 | 9,660 |
| N₂ | 56 | 0.031163 | 34,790 |

The last column projects the required number of measurements from the conditional variance and signed bias of the design frozen at 3,000 measurements.

## Install and verify

Run these commands from the repository root in a virtual environment. Verification checks 30,900 recorded estimates across 330 molecular points. The figure builder writes PDFs, PNGs and six CSV tables to `build/manuscript`.

~~~sh
python -m pip install -e ".[artifacts]"
python -B verify_release.py
python -B manuscript_data_gen/build_all.py --output build/manuscript
python -B -m unittest discover -s tests
~~~

The core API uses NumPy and SciPy. The `artifacts` extra installs Matplotlib for plotting. The `benchmarks` extra adds Numba, pandas and Qiskit for molecular controls.

### Run molecular preprocessing

~~~sh
mpqc-measure srdd H4 --shots 3000 --output build/h4
mpqc-measure srdd N2 --shots 3000 --workers 4 --output build/n2
~~~

~~~python
from mpqc_measurement import run_srdd

design = run_srdd("H6", 3000, output="build/h6")
print(design.design, design.allocation, design.loss)
~~~

Use an empty output directory. A result contains an orbital design file, integer counts, factor count, chosen depth and loss. To score a bit string, combine the two spin occupations at each spatial orbital into a vector b. In a given setting evaluate ½ bᵀ Z b + bᵀ(x − ½ diag Z). Add the scalar contribution once. The small-case archive uses rotations, Z and x. The large-case archive uses u, z and linear. Consult each guide for details on the one-body terms and calibration rules.

### Molecular inputs

- Pass a benchmark name, a spatial-integral NPZ file or an `ElectronicIntegrals` instance to `run_srdd`. The molecular design stage works directly with integrals.
- Use load_integrals for molecular input. The CLI also accepts --particle-number when an external integral file omits the electron count. The original one_body, two_body_chemist, constant and n_electrons NPZ convention remains supported.
- The generic closed-shell path uses the large-molecule calibration rule on the specified grid. Use the named H4 and H6 presets for their particular calibration and completion rules. The benchmark grids have been independently checked. Custom ranks describe a finite search and may require extension.

## Paper and citation

[Expectation value estimation with parametrized quantum circuits](https://arxiv.org/abs/2407.19499) by Bujiao Wu, Lingyu Kong, Yuxuan Yan, Fuchuan Wei and Zhenhuan Liu. Please record the repository commit used for each calculation. See [CITATION.cff](CITATION.cff) and [third-party notices](THIRD_PARTY_NOTICES.md).

```bibtex
@article{wu2024expectation,
  title = {Expectation value estimation with parametrized quantum circuits},
  author = {Wu, Bujiao and Kong, Lingyu and Yan, Yuxuan and Wei, Fuchuan and Liu, Zhenhuan},
  year = {2024},
  eprint = {2407.19499},
  archivePrefix = {arXiv},
  primaryClass = {quant-ph},
  doi = {10.48550/arXiv.2407.19499},
  url = {https://arxiv.org/abs/2407.19499}
}
```
