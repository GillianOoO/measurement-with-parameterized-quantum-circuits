"""Noise Grid. Extracted from replay_fig3_empirical50.py."""

from __future__ import annotations


import hashlib
import numpy as np

P_GRID = np.linspace(0.0, 0.003, 10)

VERSION = "fig3-exact-pauli-trajectories-empirical50-v1"

def seed(*parts):
    return int.from_bytes(hashlib.sha256((VERSION + "|" + "|".join(map(str, parts))).encode()).digest()[:8], "little")
