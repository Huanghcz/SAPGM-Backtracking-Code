from __future__ import annotations

import time
import warnings

import numpy as np

from sapgm_benchmark.problems import grad_smooth_abs, smooth_abs
from sapgm_benchmark.types import Problem


warnings.filterwarnings("ignore", category=RuntimeWarning)


def _simplex_min_norm_weight(grad1: np.ndarray, grad2: np.ndarray) -> np.ndarray:
    diff = grad1 - grad2
    denom = float(np.dot(diff, diff))
    if denom <= 1e-24:
        return np.array([0.5, 0.5])
    lam1 = -float(np.dot(grad2, diff)) / denom
    return np.array([float(np.clip(lam1, 0.0, 1.0)), 1.0 - float(np.clip(lam1, 0.0, 1.0))])


def optimize_process(
    x0: np.ndarray,
    problem: Problem,
    L_init: float = 1.0,
    mu_power: float = 2,
    epsilon: float = 1e-3,
    max_iter: int = 500,
    armijo_beta: float = 0.5,
    backtrack: float = 0.5,
    lipschitz_scale: float = 1.0,
    min_step: float = 1e-12,
    early_stop: bool = True,
):
    """Run smoothed Fliege-Svaiter steepest descent on full objectives f + g."""

    start_time = time.time()
    eval_f_num = 0

    xk = np.asarray(x0, dtype=float).copy()
    g_coeffs = np.asarray(problem.get("g_coeffs", np.zeros(2)), dtype=float)
    grad_f1 = problem["grad_f1"]
    grad_f2 = problem["grad_f2"]
    max_iter = int(problem.get("max_iter", max_iter))

    def smooth_g_vec(x: np.ndarray, mu: float) -> np.ndarray:
        return g_coeffs * float(np.sum(smooth_abs(x, mu)))

    def grad_smooth_g(x: np.ndarray, mu: float) -> np.ndarray:
        base_grad = grad_smooth_abs(x, mu)
        return np.array([g_coeffs[0] * base_grad, g_coeffs[1] * base_grad])

    def full_vec(x: np.ndarray, mu: float) -> np.ndarray:
        nonlocal eval_f_num
        eval_f_num += 1
        return problem["f_vec"](x, mu) + smooth_g_vec(x, mu)

    stop_history = {"alpha": [], "residual": [], "mu": [], "step": [], "x_hist": [xk.copy()]}
    k_done = 0

    for k in range(max_iter):
        mu = 1.0 / ((k + 1) ** mu_power)
        lip_mu = max(float(L_init), 1e-12) / max(mu, 1e-12)
        g_grad = grad_smooth_g(xk, mu)
        gradients = np.array([grad_f1(xk, mu) + g_grad[0], grad_f2(xk, mu) + g_grad[1]])

        weight = _simplex_min_norm_weight(gradients[0], gradients[1])
        common_grad = weight @ gradients
        residual = float(np.linalg.norm(common_grad))
        direction = -common_grad
        directional_derivatives = gradients @ direction
        alpha = float(np.max(directional_derivatives) + 0.5 * np.dot(direction, direction))

        if early_stop and -alpha < epsilon and mu < epsilon:
            k_done = k
            stop_history["alpha"].append(alpha)
            stop_history["residual"].append(residual)
            stop_history["mu"].append(mu)
            stop_history["step"].append(0.0)
            break

        values = full_vec(xk, mu)
        step = min(1.0, lipschitz_scale * (1.0 - armijo_beta) / lip_mu)
        step = max(step, min_step)
        accepted = False
        trial = xk.copy()
        trial_values = values.copy()

        while step >= min_step:
            candidate = xk + step * direction
            if np.all(np.isfinite(candidate)):
                candidate_values = full_vec(candidate, mu)
                rhs = values + armijo_beta * step * directional_derivatives
                if np.all(np.isfinite(candidate_values)) and np.all(candidate_values <= rhs):
                    trial = candidate
                    trial_values = candidate_values
                    accepted = True
                    break
            step *= backtrack

        stop_history["alpha"].append(alpha)
        stop_history["residual"].append(residual)
        stop_history["mu"].append(mu)
        stop_history["step"].append(step if accepted else 0.0)

        if not accepted:
            k_done = k
            if early_stop:
                break
            stop_history["x_hist"].append(xk.copy())
            continue

        xk = trial
        k_done = k + 1
        stop_history["x_hist"].append(xk.copy())

        scale = epsilon * max(1.0, np.max(np.abs(values)))
        if early_stop and np.max(np.abs(trial_values - values)) < scale and mu < epsilon:
            break

    return xk, k_done, time.time() - start_time, eval_f_num, 0, stop_history
