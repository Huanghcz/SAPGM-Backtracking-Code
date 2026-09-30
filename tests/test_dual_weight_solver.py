from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from sapgm_benchmark.algorithms._dual_weight import solve_shared_l1_weight, solve_weight_by_dual_derivative


def _soft_threshold(x: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0.0)


def test_shared_l1_dual_matches_high_accuracy_bounded_solver() -> None:
    rng = np.random.default_rng(2026)
    y = rng.normal(size=64)
    grad1 = rng.normal(size=64)
    grad2 = rng.normal(size=64)
    f_gap = np.array([0.3, -0.2])
    lambdas = np.array([0.08, 0.03])
    step = 0.17

    def prox(point: np.ndarray, prox_step: float, weights: np.ndarray) -> np.ndarray:
        threshold = prox_step * float(np.dot(weights, lambdas))
        return _soft_threshold(point, threshold)

    def bounded_objective(weight: float) -> float:
        weights = np.array([weight, 1.0 - weight])
        weighted_grad = weights[0] * grad1 + weights[1] * grad2
        point = y - step * weighted_grad
        primal = prox(point, step, weights)
        g_values = lambdas * np.linalg.norm(primal, ord=1)
        return -(
            np.dot(weights, g_values)
            + np.linalg.norm(primal - point) ** 2 / (2.0 * step)
            - step * np.linalg.norm(weighted_grad) ** 2 / 2.0
            - np.dot(weights, f_gap)
        )

    reference = minimize_scalar(
        bounded_objective,
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-12},
    )
    result = solve_shared_l1_weight(
        y=y,
        step=step,
        grad1=grad1,
        grad2=grad2,
        f_gap=f_gap,
        lambdas=lambdas,
        prox=prox,
        xtol=1e-10,
    )

    assert abs(result.weight - reference.x) <= 2e-8
    assert np.allclose(
        result.primal,
        prox(
            y - step * (result.weight * grad1 + (1.0 - result.weight) * grad2),
            step,
            np.array([result.weight, 1.0 - result.weight]),
        ),
    )
    assert result.nfev < reference.nfev


def test_shared_l1_dual_detects_boundary_solution() -> None:
    y = np.array([1.0, -0.5])
    grad1 = np.array([1.0, 0.0])
    grad2 = np.array([0.0, 1.0])
    lambdas = np.array([0.1, 0.1])

    def prox(point: np.ndarray, step: float, weights: np.ndarray) -> np.ndarray:
        return _soft_threshold(point, step * float(np.dot(weights, lambdas)))

    result = solve_shared_l1_weight(
        y=y,
        step=0.1,
        grad1=grad1,
        grad2=grad2,
        f_gap=np.array([10.0, 0.0]),
        lambdas=lambdas,
        prox=prox,
        xtol=1e-8,
    )
    assert result.weight == 0.0
    assert result.nfev == 1


def test_general_dual_derivative_matches_bounded_solver() -> None:
    rng = np.random.default_rng(71)
    y = rng.normal(size=24)
    grad1 = rng.normal(size=24)
    grad2 = rng.normal(size=24)
    f_gap = np.array([-0.1, 0.2])
    coefficients = np.array([0.7, 0.15])
    step = 0.3

    def g_vec(x: np.ndarray) -> np.ndarray:
        norm_sq = np.dot(x, x)
        return 0.5 * coefficients * norm_sq

    def prox(point: np.ndarray, prox_step: float, weights: np.ndarray) -> np.ndarray:
        return point / (1.0 + prox_step * float(np.dot(weights, coefficients)))

    def objective(weight: float) -> float:
        weights = np.array([weight, 1.0 - weight])
        weighted_grad = weights[0] * grad1 + weights[1] * grad2
        point = y - step * weighted_grad
        primal = prox(point, step, weights)
        return -(
            np.dot(weights, g_vec(primal))
            + np.linalg.norm(primal - point) ** 2 / (2.0 * step)
            - step * np.linalg.norm(weighted_grad) ** 2 / 2.0
            - np.dot(weights, f_gap)
        )

    reference = minimize_scalar(
        objective,
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-12},
    )
    result = solve_weight_by_dual_derivative(
        y=y,
        step=step,
        grad1=grad1,
        grad2=grad2,
        f_gap=f_gap,
        g_vec=g_vec,
        prox=prox,
        xtol=1e-10,
    )

    assert abs(result.weight - reference.x) <= 2e-8
    assert result.nfev <= reference.nfev
