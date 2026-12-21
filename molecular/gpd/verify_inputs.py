"""Regenerate and compare grouped probes and the optional JAX initialization stream."""
from itertools import combinations
import argparse
import math
from pathlib import Path

import numpy as np

INPUTS = Path(__file__).resolve().parent / "inputs"


def probes():
    indices = np.array([i for i in range(256) if i.bit_count() == 4])
    pairs = list(combinations(indices, 2))
    rng = np.random.default_rng(918273)
    det = indices[rng.permutation(len(indices))[:28]]
    slots = rng.choice(len(pairs), size=118, replace=False)
    group = np.empty(118, dtype=np.int8)
    group[rng.permutation(118)] = np.repeat([0, 1, 2], [70, 24, 24])
    split = np.concatenate((np.repeat([0, 1, 2], [20, 4, 4]), np.repeat(group, 4)))
    states = np.zeros((256, 500), dtype=complex)
    states[det, np.arange(28)] = 1.
    for j, idx in enumerate(slots):
        left, right = pairs[idx]
        for t, phase in enumerate((0., .5*math.pi, math.pi, 1.5*math.pi)):
            states[left, 28 + 4*j + t] = 1./math.sqrt(2.)
            states[right, 28 + 4*j + t] = np.exp(1j * phase)/math.sqrt(2.)
    with np.load(INPUTS / "calibration_states.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["split"], split)
        np.testing.assert_allclose(archive["states"], states, atol=1.e-15, rtol=0.)
    print("All 500 calibration probes and group assignments agree.")


def starts():
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(20260808)
    with np.load(INPUTS / "initial_angles.npz", allow_pickle=False) as f:
        angles = f["angles"]
    if angles.shape != (100, 13, 8, 3):
        raise ValueError("Expected 100 initializations of 312 angles each")
    for expected in angles:
        key, subkey = jax.random.split(key)
        values = jax.random.uniform(subkey, (13, 8, 3), minval=-.1*math.pi,
                                    maxval=.1*math.pi, dtype=jnp.float32)
        np.testing.assert_array_equal(values, expected)
    print("All 100 candidate initializations agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", action="store_true", help="Requires the reference JAX CPU backend")
    probes()
    if parser.parse_args().starts:
        starts()
