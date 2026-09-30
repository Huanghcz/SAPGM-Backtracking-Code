"""Composite image model with matching anisotropic TV value and proximal map.

The dual of prox_{a||W.||_1+b||D.||_1}(v) minimizes
 .5||W.T p + D.T q - v||^2, |p|<=a, |q|<=b.
W is orthonormal one-level Haar; ||D||^2<=8. Projected FISTA uses 1/9.
The primal-dual gap is computed from feasible p,q on every stopping check.
"""

import numpy as np
from PIL import Image
from sapgm_benchmark.algorithms.validated import InnerFailure

IMAGE_NAMES = ("astronaut", "brick", "chelsea", "coffee", "grass", "gravel", "hubble_deep_field", "retina")


def haar(u):
    a = (u[:, 0::2] + u[:, 1::2]) / np.sqrt(2)
    b = (u[:, 0::2] - u[:, 1::2]) / np.sqrt(2)
    return np.block(
        [
            [(a[0::2] + a[1::2]) / np.sqrt(2), (b[0::2] + b[1::2]) / np.sqrt(2)],
            [(a[0::2] - a[1::2]) / np.sqrt(2), (b[0::2] - b[1::2]) / np.sqrt(2)],
        ]
    )


def unhaar(c):
    n = c.shape[0] // 2
    m = c.shape[1] // 2
    a = np.empty_like(c[:, :m])
    b = a.copy()
    a[0::2] = (c[:n, :m] + c[n:, :m]) / np.sqrt(2)
    a[1::2] = (c[:n, :m] - c[n:, :m]) / np.sqrt(2)
    b[0::2] = (c[:n, m:] + c[n:, m:]) / np.sqrt(2)
    b[1::2] = (c[:n, m:] - c[n:, m:]) / np.sqrt(2)
    u = np.empty_like(c)
    u[:, 0::2] = (a + b) / np.sqrt(2)
    u[:, 1::2] = (a - b) / np.sqrt(2)
    return u


def diff(u):
    d = np.zeros((2,) + u.shape)
    d[0, :, :-1] = u[:, 1:] - u[:, :-1]
    d[1, :-1, :] = u[1:, :] - u[:-1, :]
    return d


def adj(q):
    u = np.zeros(q.shape[1:])
    u[:, :-1] -= q[0, :, :-1]
    u[:, 1:] += q[0, :, :-1]
    u[:-1, :] -= q[1, :-1, :]
    u[1:, :] += q[1, :-1, :]
    return u


def prox_image(v, a, b, *, tol=1e-9, max_iter=4000):
    if b == 0:
        c = haar(v)
        u = unhaar(np.sign(c) * np.maximum(np.abs(c) - a, 0))
        return u, {"iterations": 0, "gap": 0.0, "relative_gap": 0.0}
    p = np.zeros_like(v)
    q = diff(p)
    yp = p.copy()
    yq = q.copy()
    t = 1.0
    for k in range(max_iter):
        r = unhaar(yp) + adj(yq) - v
        pn = np.clip(yp - haar(r) / 9, -a, a)
        qn = np.clip(yq - diff(r) / 9, -b, b)
        if k % 10 == 0 or k == max_iter - 1:
            s = unhaar(pn) + adj(qn)
            u = v - s
            reg = a * np.abs(haar(u)).sum() + b * np.abs(diff(u)).sum()
            gap = max(0.0, float(reg - np.sum(s * u)))
            scale = max(1.0, float(0.5 * np.sum(s * s) + reg))
            if gap <= tol * scale:
                return u, {"iterations": k + 1, "gap": gap, "relative_gap": gap / scale}
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        yp = pn + (t - 1) / tn * (pn - p)
        yq = qn + (t - 1) / tn * (qn - q)
        p, q, t = pn, qn, tn
    raise InnerFailure(f"image_prox_gap={gap}, relative={gap / scale}, cap={max_iter}")


def build(input_path, *, noise, seed=42, size=128):
    if size < 2 or size % 2:
        raise ValueError("size must be positive and even")
    with Image.open(input_path) as im:
        target = np.asarray(im.convert("L").resize((size, size), Image.Resampling.LANCZOS), dtype=float) / 255
    # Self-adjoint periodic Gaussian convolution, spectral norm exactly one.
    freq = np.fft.fftfreq(size)
    spectrum = np.exp(-2 * np.pi**2 * 1.5**2 * (freq[:, None] ** 2 + freq[None, :] ** 2))

    def blur(u):
        return np.fft.ifft2(np.fft.fft2(u) * spectrum).real

    observed = blur(target) + np.random.default_rng(seed).normal(0, noise, target.shape)
    a, b = 0.001, 0.005
    stats = {"prox_inner_iterations": 0, "prox_calls": 0, "prox_gap_max": 0.0, "prox_relative_gap_max": 0.0}

    def fv(c, mu):
        r = blur(unhaar(c.reshape(target.shape))) - observed
        value = float(np.sum(r * r))
        return np.array([value, value])

    def jac(c, mu):
        g = haar(2 * blur(blur(unhaar(c.reshape(target.shape))) - observed)).ravel()
        return np.array([g, g])

    def gv(c):
        return np.array([a * np.abs(c).sum(), b * np.abs(diff(unhaar(c.reshape(target.shape)))).sum()])

    def prox(c, step, weights):
        stats["prox_calls"] += 1
        u, diag = prox_image(unhaar(c.reshape(target.shape)), step * weights[0] * a, step * weights[1] * b)
        stats["prox_inner_iterations"] += diag["iterations"]
        stats["prox_gap_max"] = max(stats["prox_gap_max"], diag["gap"])
        stats["prox_relative_gap_max"] = max(stats["prox_relative_gap_max"], diag["relative_gap"])
        return haar(u).ravel()

    problem = {
        "f_vec": fv,
        "g_vec": gv,
        "jac_f": jac,
        "prox_weighted_g": prox,
        "g_coeffs": np.array([a, b]),
        "f11": lambda c: fv(c, 1)[0] + gv(c)[0],
        "f22": lambda c: fv(c, 1)[1] + gv(c)[1],
    }
    return haar(observed).ravel(), problem, target, observed, stats
