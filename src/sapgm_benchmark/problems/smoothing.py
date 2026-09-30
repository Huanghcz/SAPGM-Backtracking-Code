from __future__ import annotations

import numpy as np


def smooth_max(z, mu: float):
    if mu == 0:
        return np.maximum(z, 0)
    mu_safe = max(float(mu), 1e-12)
    z = np.asarray(z)
    return np.where(np.abs(z) > mu_safe, np.maximum(z, 0), ((z + mu_safe) ** 2) / (4 * mu_safe))


def grad_smooth_max(z, mu: float):
    if mu == 0:
        return np.where(np.asarray(z) > 0, 1.0, np.where(np.asarray(z) < 0, 0.0, 0.5))
    mu_safe = max(float(mu), 1e-12)
    z = np.asarray(z)
    return np.where(z > mu_safe, 1.0, np.where(z < -mu_safe, 0.0, (z + mu_safe) / (2 * mu_safe)))


def smooth_abs(z, mu: float):
    if mu == 0:
        return np.abs(z)
    mu_safe = max(float(mu), 1e-12)
    z = np.asarray(z)
    return np.where(np.abs(z) > mu_safe, np.abs(z), (z**2) / (2 * mu_safe) + mu_safe / 2)


def grad_smooth_abs(z, mu: float):
    if mu == 0:
        return np.sign(z)
    mu_safe = max(float(mu), 1e-12)
    z = np.asarray(z)
    return np.where(np.abs(z) > mu_safe, np.sign(z), z / mu_safe)


def soft_threshold(x, threshold: float):
    return np.maximum(np.abs(x) - threshold, 0.0) * np.sign(x)
