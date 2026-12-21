"""Verify the common state, seed-zero matrix stream and calibration split."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / 'inputs'

DIMENSION = 16
ORIGINAL_INSTANCES = 5
REGIMES = ("dense", "sparse")


def draw_matrix(rng: np.random.RandomState, regime: str) -> np.ndarray:
    if regime == "dense":
        return rng.uniform(size=(DIMENSION, DIMENSION))
    matrix = np.zeros((DIMENSION, DIMENSION), dtype=np.float64)
    positions = rng.choice(DIMENSION * DIMENSION, size=4, replace=False)
    matrix.flat[positions] = rng.uniform(size=4)
    if np.count_nonzero(matrix) != 4:
        raise RuntimeError("Sparse generator did not produce four nonzero entries")
    return matrix


def reconstruct_stream(instances: int) -> tuple[np.ndarray, dict[tuple[str, int], np.ndarray]]:
    rng = np.random.RandomState(0)
    state = rng.standard_normal(DIMENSION) + 1j * rng.standard_normal(DIMENSION)
    state /= np.linalg.norm(state)
    matrices: dict[tuple[str, int], np.ndarray] = {}
    # Preserve these original RNG calls even when only a short output is requested.
    for regime in REGIMES:
        for instance in range(1, ORIGINAL_INSTANCES + 1):
            matrices[regime, instance] = draw_matrix(rng, regime)
    for instance in range(ORIGINAL_INSTANCES + 1, instances + 1):
        for regime in REGIMES:
            matrices[regime, instance] = draw_matrix(rng, regime)
    return state, matrices



def check():
    hashes = json.loads((ROOT/"input_sha256.json").read_text())
    for name, digest in hashes.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input digest mismatch for {name}")
    rho = np.load(INPUTS / "common_input_state.npy", allow_pickle=False)
    psi, raw = reconstruct_stream(50)
    np.testing.assert_allclose(rho, np.outer(psi,psi.conj()), atol=1e-14, rtol=0)
    cases = json.loads((INPUTS / "manifest.json").read_text())["cases"]
    assert len(cases)==100 and len(set(c["slug"] for c in cases))==100
    for c in cases:
        a = raw[c["benchmark"],c["instance"]]
        h = np.load(INPUTS/c["input_path"],allow_pickle=False)
        np.testing.assert_array_equal(h,(a + a.T)/2)
        np.testing.assert_allclose(c["target_expectation"],np.trace(h@rho),atol=1e-12,rtol=0)
    with np.load(INPUTS/"calibration_states.npz",allow_pickle=False) as f:
        states=f["states"]
        assert states.shape==(16,496)
        assert np.bincount(f["split"]).tolist()==[298,99,99]
        np.testing.assert_allclose(np.linalg.norm(states,axis=0),1.,atol=1e-14,rtol=0)
        split_sets=[set(tuple(np.flatnonzero(v)) for v in states[:,f["split"]==s].T) for s in range(3)]
        assert sum(map(len,split_sets)) == len(set.union(*split_sets)) == 136
    print("Verified 100 matrices, one shared density matrix and 496 calibration probes.")

if __name__=="__main__":
    check()
