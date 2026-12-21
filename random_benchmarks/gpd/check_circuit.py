"""Independent gate-by-gate checks and optimizer derivative tests for the new GPD run."""
import argparse
import csv
import json
from pathlib import Path

from run_gpd import HERE, INPUT, allocate, sample_seed
import numpy as np
from circuit import gradient, initial_stream, rotate


def rx(t):
    return np.eye(2) * np.cos(t/2) - 1j*np.sin(t/2)*np.array([[0, 1], [1, 0]])


def ry(t):
    return np.eye(2) * np.cos(t/2) + np.sin(t/2)*np.array([[0, -1], [1, 0]])


def circuit(angles):
    # Apply each two-qubit gate to the state tensor, batching over columns of I.
    iswap = np.array([[1,0,0,0], [0,0,1j,0], [0,1j,0,0], [0,0,0,1]])
    u = np.eye(16, dtype=complex)
    for l, layer in enumerate(angles):
        if l:
            for pair in (((1,2), (3,0)) if l % 2 else ((0,1), (2,3))):
                columns = np.moveaxis(u.reshape(2,2,2,2,16), pair, (0,1))
                acted = (iswap @ columns.reshape(4, -1)).reshape(columns.shape)
                u = np.moveaxis(acted, (0,1), pair).reshape(16, 16)
        w = np.eye(1)
        for a, b, g in layer:
            w = np.kron(w, rx(g) @ ry(b) @ rx(a))
        u = w @ u
    return u


def check_gradient():
    rng = np.random.default_rng(314159)
    z = rng.normal(size=(3,16,16)) + 1j*rng.normal(size=(3,16,16))
    h = (z + z.conj().transpose(0,2,1)) / 4
    t = rng.normal(size=(3,5,4,3))
    g = gradient(t,h)

    def loss(angles):
        r = rotate(angles, h)[1]
        r[:,np.arange(16),np.arange(16)] = 0
        return np.sum(np.abs(r)**2, axis=(1,2))

    step = 1e-5
    fd = np.empty_like(t)
    for j in range(60):
        delta = np.zeros_like(t)
        delta.reshape(3,60)[:,j] = step
        fd.reshape(3,60)[:,j] = (loss(t+delta)-loss(t-delta))/(2*step)
    np.testing.assert_allclose(g, fd, atol=2e-8, rtol=0)
    return float(np.max(np.abs(g-fd)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE.parent / "build/gpd")
    args = parser.parse_args()
    assert sample_seed("sparse4_seed0_1", 12) == 1331501818
    assert allocate(5, np.array([0.,1.,1.]))[0].tolist() == [0,3,2]
    assert allocate(1, np.array([1.,1.])) is None
    assert allocate(5, np.zeros(2))[0].tolist() == [0,0]
    report = {"max_abs_error_gradient_fd_180":check_gradient()}
    with np.load(args.results / "initializations.npz") as z:
        keys, initial = z["keys"], z["angles"]
    stream = initial_stream()
    for j, key in enumerate(keys):
        k, t = next(stream)
        np.testing.assert_array_equal(key, k)
        np.testing.assert_array_equal(initial[j], t)
    with (args.results/"instances.csv").open() as f:
        records = list(csv.DictReader(f))
    seeds = {(r["benchmark"],int(r["instance"]),int(r["shots"])):int(r["empirical_seed"]) for r in records}
    assert len(seeds) == 700
    u_errors, d_errors, f_errors = [], [], []
    for regime in ("sparse", "dense"):
        for n in range(1,51):
            slug = f"{regime}4_seed0_{n}"
            h = np.load(INPUT / f"{regime}_hamiltonian_4_{n}.npy")
            residual = h - np.trace(h)*np.eye(16)/16
            with np.load(args.results / "cases" / f"{slug}.npz") as z:
                angles, unitaries, diagonals = z["angles"], z["unitaries"], z["diagonals"]
                norms = z["full_residual_frobenius"]
            for j, (a, ref_u, ref_d) in enumerate(zip(angles, unitaries, diagonals, strict=True), 1):
                u = circuit(a)
                u_errors.append(float(np.max(np.abs(u-ref_u))))
                d = np.diag(u @ residual @ u.conj().T)
                d_errors.append(float(np.max(np.abs(d-ref_d))))
                residual = residual - u.conj().T @ np.diag(d) @ u
                f_errors.append(float(abs(np.linalg.norm(residual) - norms[j])))
    assert max(u_errors + d_errors + f_errors) < 1e-12
    report.update(cases=100, fragments=len(u_errors), max_abs_gate_error=max(u_errors),
                  max_abs_diagonal_error=max(d_errors), max_abs_norm_error=max(f_errors))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
