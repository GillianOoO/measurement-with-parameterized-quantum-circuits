# Eight-qubit H₄ GPD comparison

This directory reproduces the full-matrix greedy projection decomposition (GPD) comparison at 1.2 Å in the supplementary molecular benchmark. It stores a 256 × 256 residual and uses full-domain diagonal half-ranges. Its runtime and memory are separate from the polynomial SRDD preprocessing costs. Everything needed for CPU reconstruction is included. No machine-specific binaries are distributed.

## Check the published data on a CPU

Run the following commands from the repository root in an environment with NumPy.

~~~sh
python -m molecular.gpd.verify_inputs
python -m molecular.gpd.validate
~~~

The first command regenerates the grouped determinant probes and their splits. The second rebuilds the unitary of each fragment from its fitted angles, then independently checks projections, residuals, calibration, shot allocations, stopping, choice of prefix, analytic moments and the RMSE of 1,600 recorded estimates. It requires neither CUDA nor JAX.

To replay every random draw, use the reference environment with Python 3.12 and NumPy 2.0.2, then run the following command.

~~~sh
python -m molecular.gpd.validate --resample
~~~

The published estimates replay exactly in that environment. The NumPy multinomial stream can differ across releases even with identical seeds. In a separate NumPy 2.5.2 replay, T = 3598 changed by about 0.000107 in empirical RMSE while the analytic moments agreed. The default check therefore validates the recorded estimates without drawing new samples.

## Refit the trajectory on a CUDA GPU

The tested configuration used Python 3.12.16, NumPy 2.0.2, NVIDIA CUDA 12.9 NVRTC and a compute capability 12.0 device. [optimizer.py](optimizer.py) loads the NVIDIA driver and NVRTC with ctypes and compiles [kernel.cu](kernel.cu) at runtime. Provide the matching NVRTC builtins library alongside NVRTC. If the system loader cannot locate NVRTC, set GPD_NVRTC to the full filename of the installed NVRTC library. GPD_CUDA_ARCH defaults to compute_120 and can be set to a target supported by both your NVRTC installation and GPU. The Windows configuration was tested. Linux library discovery and other GPU architectures have not been verified.

~~~sh
python -m molecular.gpd.optimizer
python -m molecular.gpd.run
python -m molecular.gpd.validate --results molecular/gpd/work --resample
~~~

The first command checks all 312 gradient components by central differences. The reference run gave a maximum error below 4.7 × 10⁻⁹. The second command starts from the Hamiltonian and initial angles and writes a fresh trajectory under molecular/gpd/work. Use --output followed by another directory to keep multiple runs. The last command checks this regenerated trajectory. Different hardware and arithmetic can change the path of the local optimizer.

The [initial angles](inputs/initial_angles.npz) contain one independent start for each of 100 potential fragments. The inputs were drawn with JAX 0.6.2 on CPU using seed 20260808, one split per fragment, uniform float32 angles in [−0.1π, 0.1π), then converted to double for fitting. JAX is optional. To reconstruct and compare the starts, run the following command in a CPU JAX 0.6.2 environment.

~~~sh
python -m molecular.gpd.verify_inputs --starts
~~~

## Protocol and files

1. [run.py](run.py) subtracts Tr(H)/256 from the [eight-qubit molecular Hamiltonian](inputs/H4_target_state.npz). Each new fragment uses 13 single-qubit Rx–Ry–Rx layers and 12 periodic iSWAP layers, starting with the odd matching. Adam takes 600 steps with learning rate 0.01. The full-space off-diagonal squared norm is minimized numerically. The procedure makes no global optimality claim.
2. The first ten nonempty prefixes and shot counts 100, 200, 300, 500, 800, 1200, 2000 and 3000 define [80 calibration strata](results/calibration_strata.csv). The [probe archive](inputs/calibration_states.npz) contains 28 determinants and 118 groups of four phase-related superpositions. The grouped split uses seed 918273. Only 300 of 500 states are used for fitting. The [weights](results/calibration.json) are approximately 0.0105280710 and 0.2553963239. Approximation features project onto the 70-dimensional four-electron sector. Integer allocation reserves one shot per active setting and distributes the remainder according to full-domain half-ranges, resolving ties by smaller index.
3. Each evaluation budget maintains its own reference loss. Improvement requires a strict reduction of more than 0.2%. After the first ten prefixes, five consecutive prefixes with no qualifying improvement at any budget end the run. This first occurs at fragment 39. The guard rejects a trajectory that has not stopped by 100. All 40 prefixes, including the scalar-only model, appear in the [candidate table](results/frontier.csv).
4. [Selected designs](results/selected_results.csv) use 2, 3, 7, 12, 13, 19, 23 and 36 fragments at T = 500, 965, 1864, 3598, 6947, 13413, 25897 and 50000, respectively. The benchmark state is opened only after selection. Each point uses [200 independent estimates](results/empirical_replicates.csv) and the seed recorded in its row.
5. The compact [trajectory](results/trajectory.npz) contains all angles, native diagonals and squared residual norms. [manifest.json](results/manifest.json) records the stopping history, calibration weights and optimizer configuration. All unitary and residual matrices are reconstructed in memory during validation.
