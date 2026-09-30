from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class DualWeightSolution:
    weight: float
    primal: np.ndarray
    nfev: int
    method: str


def solve_weight_by_dual_derivative(
    *,
    y: np.ndarray,
    step: float,
    grad1: np.ndarray,
    grad2: np.ndarray,
    f_gap: np.ndarray,
    g_vec: Callable[[np.ndarray], np.ndarray],
    prox: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
    xtol: float,
    max_iter: int = 64,
) -> DualWeightSolution:
    """Solve the two-objective dual through its monotone envelope derivative."""

    grad_diff = np.asarray(grad1, dtype=float) - np.asarray(grad2, dtype=float)
    gap_diff = float(np.asarray(f_gap, dtype=float)[0] - np.asarray(f_gap, dtype=float)[1])
    cache: dict[float, tuple[float, np.ndarray]] = {}
    nfev = 0

    def evaluate(weight: float) -> tuple[float, np.ndarray]:
        nonlocal nfev
        key = float(weight)
        if key in cache:
            return cache[key]
        weights = np.array([key, 1.0 - key], dtype=float)
        weighted_grad = grad2 + key * grad_diff
        descent_point = y - step * weighted_grad
        primal = prox(descent_point, step, weights)
        values = np.asarray(g_vec(primal), dtype=float)
        derivative = -(values[0] - values[1]) - np.dot(grad_diff, primal - y) + gap_diff
        cache[key] = (float(derivative), primal)
        nfev += 1
        return cache[key]

    derivative_lo, primal_lo = evaluate(0.0)
    if derivative_lo >= 0.0:
        return DualWeightSolution(0.0, primal_lo, nfev, "dual_derivative_boundary")
    derivative_hi, primal_hi = evaluate(1.0)
    if derivative_hi <= 0.0:
        return DualWeightSolution(1.0, primal_hi, nfev, "dual_derivative_boundary")

    root = float(
        brentq(
            lambda weight: evaluate(float(weight))[0],
            0.0,
            1.0,
            xtol=max(float(xtol), 1e-14),
            rtol=max(4.0 * np.finfo(float).eps, min(float(xtol), 1e-4)),
            maxiter=max_iter,
        )
    )
    _, primal = evaluate(root)
    return DualWeightSolution(root, primal, nfev, "dual_derivative_brent")


def solve_shared_l1_weight(
    *,
    y: np.ndarray,
    step: float,
    grad1: np.ndarray,
    grad2: np.ndarray,
    f_gap: np.ndarray,
    lambdas: np.ndarray,
    prox: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
    xtol: float,
    initial_weight: float = 0.5,
    max_iter: int = 32,
) -> DualWeightSolution:
    """Solve the two-objective dual when ``g_i(x)=lambda_i ||x||_1``.

    On every fixed soft-thresholding active set, the scalar dual derivative is
    affine and its slope is available in closed form.  A safeguarded
    semismooth-Newton step therefore avoids the 15--25 full-vector proximal
    evaluations normally made by a generic bounded scalar minimizer.
    """

    lambdas = np.asarray(lambdas, dtype=float)
    if lambdas.shape != (2,):
        raise ValueError("shared-L1 dual solver requires exactly two regularization coefficients")

    grad_diff = np.asarray(grad1, dtype=float) - np.asarray(grad2, dtype=float)
    lambda_diff = float(lambdas[0] - lambdas[1])
    gap_diff = float(np.asarray(f_gap, dtype=float)[0] - np.asarray(f_gap, dtype=float)[1])
    nfev = 0

    def evaluate(weight: float) -> tuple[float, float, np.ndarray]:
        nonlocal nfev
        weights = np.array([weight, 1.0 - weight], dtype=float)
        weighted_grad = grad2 + weight * grad_diff
        descent_point = y - step * weighted_grad
        primal = prox(descent_point, step, weights)
        nfev += 1

        derivative = -lambda_diff * np.linalg.norm(primal, ord=1) - np.dot(grad_diff, primal - y) + gap_diff
        active = primal != 0.0
        signed_direction = grad_diff[active] + lambda_diff * np.sign(primal[active])
        slope = step * float(np.dot(signed_direction, signed_direction))
        return float(derivative), slope, primal

    derivative_lo, _, primal_lo = evaluate(0.0)
    if derivative_lo >= 0.0:
        return DualWeightSolution(0.0, primal_lo, nfev, "shared_l1_boundary")

    derivative_hi, _, primal_hi = evaluate(1.0)
    if derivative_hi <= 0.0:
        return DualWeightSolution(1.0, primal_hi, nfev, "shared_l1_boundary")

    lo, hi = 0.0, 1.0
    weight = float(np.clip(initial_weight, lo, hi))
    primal = primal_lo
    for _ in range(max_iter):
        derivative, slope, primal = evaluate(weight)
        if derivative < 0.0:
            lo = weight
        else:
            hi = weight

        if slope > np.finfo(float).eps and abs(derivative) / slope <= xtol:
            break
        if hi - lo <= xtol:
            break

        if slope > np.finfo(float).eps:
            candidate = weight - derivative / slope
        else:
            candidate = 0.5 * (lo + hi)
        if not (lo + 0.1 * xtol < candidate < hi - 0.1 * xtol):
            candidate = 0.5 * (lo + hi)
        weight = float(candidate)

    return DualWeightSolution(weight, primal, nfev, "shared_l1_semismooth")
