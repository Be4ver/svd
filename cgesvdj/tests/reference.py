"""Independent CPU model used for phase and schedule tests, never by the operator."""
import math
import numpy as np


def pairs(k, round_id):
    n = k + k % 2
    for j in range(n // 2):
        a = n - 1 if j == 0 else (round_id + j) % (n - 1)
        b = round_id if j == 0 else (round_id + n - 1 - j) % (n - 1)
        if a < k and b < k:
            yield a, b


def rotation(alpha, beta, gamma):
    rho = abs(gamma)
    if rho == 0:
        return 1.0, 0j
    tau = (beta - alpha) / (2 * rho)
    t = math.copysign(1.0, tau) / (abs(tau) + math.hypot(1.0, tau))
    c = 1 / math.sqrt(1 + t * t)
    return c, (c * t) * gamma / rho


def solve(a, tolerance=2e-7, max_sweeps=100):
    wide = a.shape[0] < a.shape[1]
    b = np.array(a.conj().T if wide else a, dtype=np.complex128, copy=True)
    h, k = b.shape
    v = np.eye(k, dtype=np.complex128)
    for _ in range(max_sweeps):
        active = 0
        for r in range(k + k % 2 - 1):
            for p, q in pairs(k, r):
                x, y = b[:, p].copy(), b[:, q].copy()
                alpha, beta, g = np.vdot(x, x).real, np.vdot(y, y).real, np.vdot(x, y)
                if abs(g) <= tolerance * math.sqrt(alpha * beta):
                    continue
                c, z = rotation(alpha, beta, g)
                b[:, p], b[:, q] = c * x - z.conjugate() * y, z * x + c * y
                x, y = v[:, p].copy(), v[:, q].copy()
                v[:, p], v[:, q] = c * x - z.conjugate() * y, z * x + c * y
                active += 1
        if active == 0:
            break
    s = np.linalg.norm(b, axis=0)
    ix = np.argsort(-s, kind="stable")
    s, b, v = s[ix], b[:, ix], v[:, ix]
    u = b / s
    return (v, s, u.conj().T) if wide else (u, s, v.conj().T)
