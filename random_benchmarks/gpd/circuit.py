"""Dense four-qubit greedy projection. Batch axes never mix instances."""
import numpy as np

BASE_SEED = 20260808
STEPS = 600
LEARNING_RATE = .01
DIM = 16


def _random_words(key, size):
    """NumPy reproduction of the legacy 0.4.38 JAX random-bit stream (even sizes)."""
    assert size % 2 == 0
    a, b = np.split(np.arange(size, dtype=np.uint32), 2)
    keys = [*key, key[0] ^ key[1] ^ np.uint32(0x1BD11BDA)]
    a = a + keys[0]
    b = b + keys[1]
    for group in range(5):
        for r in ((13, 15, 26, 6) if group % 2 == 0 else (17, 29, 16, 24)):
            a = a + b
            b = ((b << r) | (b >> (32-r))) ^ a
        a += keys[(group+1) % 3]
        b += keys[(group+2) % 3]
        b += group + 1
    return np.r_[a, b]


def initial_stream():
    """Retain original uniform initial angles, then promote to float64 for Adam."""
    key = np.array([0, BASE_SEED], np.uint32)
    while True:
        key, subkey = _random_words(key, 4).reshape(2, 2)
        u = (_random_words(subkey, 60) >> 9).astype(float) / (1 << 23)
        bound = float(np.float32(.1 * np.pi))
        angles = ((2 * u - 1) * bound).astype(np.float32).astype(float)
        yield subkey, angles.reshape(5, 4, 3)


def adj(a):
    return a.conj().swapaxes(-1, -2)


def entangler(parity):
    gate = np.zeros((16, 16), complex)
    for col in range(16):
        bits = list(f"{col:04b}")
        phase = 1
        for i in range(parity, 4, 2):
            j = (i+1) % 4
            if bits[i] != bits[j]:
                phase *= 1j
            bits[i], bits[j] = bits[j], bits[i]
        gate[int(''.join(bits), 2), col] = phase
    return gate


ENTANGLERS = np.stack([np.eye(DIM)] + [entangler(l % 2) for l in range(1, 5)])
INDS = np.arange(DIM)
BITS = 1 << np.arange(3, -1, -1)
# Rows after a single-bit flip, for traces against X and Y.
FLIPS = BITS[:, None] ^ INDS
SIGNS = 1. - 2. * ((BITS[:, None] & INDS) != 0)


def kron2(a, b):
    """Kronecker product on last two axes with identical batch dimensions."""
    return (a[..., :, None, :, None] * b[..., None, :, None, :]).reshape(
        *a.shape[:-2], a.shape[-1] * b.shape[-1], -1)


def layers(theta):
    """Rx(gamma) Ry(beta) Rx(alpha) on each qubit, then include preceding iSWAP."""
    alpha, beta, gamma = np.moveaxis(theta, -1, 0) * .5
    total, diff = gamma + alpha, gamma - alpha
    c, s = np.cos(beta), np.sin(beta)
    w = np.empty((*alpha.shape, 2, 2), complex)
    w[..., 0, 0] = c * np.cos(total) - 1j * s * np.sin(diff)
    w[..., 0, 1] = -s * np.cos(diff) - 1j * c * np.sin(total)
    w[..., 1, 0] = -w[..., 0, 1].conj()
    w[..., 1, 1] = w[..., 0, 0].conj()
    a, b, c, d = np.moveaxis(w, 2, 0)
    local = kron2(kron2(a, b), kron2(c, d))
    return local @ ENTANGLERS


def rotate(theta, residual):
    gates = layers(theta)
    u = gates[:, 0]
    for l in range(1, 5):
        u = gates[:, l] @ u
    return u, u @ residual @ adj(u), gates


def gradient(theta, residual):
    """Analytic derivative of ||offdiag(U R U†)||² via the diagonal objective.

    Unitarity makes ||R||² constant. For dU = A U the derivative of minus
    the diagonal norm squared is Re Tr(Z† A), Z = -4 diag(U R U†) U R U†.
    Propagate Z backwards by conjugation. A local angle generates -i/2 times
    a rotated Pauli axis. Extract its three components by partial traces.
    """
    _, rotated, gates = rotate(theta, residual)
    z = -4 * rotated[:, INDS, INDS].real[:, :, None] * rotated
    axes = np.empty_like(theta)
    for l in range(4, -1, -1):
        off = z[:, INDS, FLIPS]
        axes[:, l, :, 0] = -.5 * off.imag.sum(axis=-1)
        axes[:, l, :, 1] = -.5 * (off.real * SIGNS).sum(axis=-1)
        axes[:, l, :, 2] = -.5 * (z[:, INDS, INDS].imag @ SIGNS.T)
        if l:
            g = gates[:, l]
            z = adj(g) @ z @ g
    x, y, z = np.moveaxis(axes, -1, 0)
    beta = theta[..., 1]
    gamma = theta[..., 2]
    cg, sg = np.cos(gamma), np.sin(gamma)
    result = np.empty_like(theta)
    result[..., 0] = np.cos(beta) * x + np.sin(beta) * (sg*y - cg*z)
    result[..., 1] = cg*y + sg*z
    result[..., 2] = x
    return result


def fit(residual, theta0, steps=STEPS):
    """One Adam run from the same fragment-specific starting angles for every case."""
    theta = np.repeat(theta0[None], len(residual), axis=0)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, steps+1):
        g = gradient(theta, residual)
        m = .9*m + (1-.9)*g
        v = .999*v + (1-.999)*g*g
        theta -= LEARNING_RATE * (m/(1-.9**step)) / (np.sqrt(v/(1-.999**step)) + 1e-8)
    u, r, _ = rotate(theta, residual)
    diagonal = r[:, INDS, INDS].real.copy()
    residual = residual - adj(u) @ (diagonal[:, :, None] * u)
    return theta, u, diagonal, (residual + adj(residual)) * .5
