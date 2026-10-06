"""Legacy two-objective image solver with an initial-curvature floor.

The first trial uses L_init; later searches use max(shrink_factor * L, L_init).
This separate compatibility implementation does not provide the checked core's
work-budget or convergence-certificate contract.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize_scalar

from sapgm_benchmark.algorithms._dual_weight import solve_shared_l1_weight, solve_weight_by_dual_derivative
from sapgm_benchmark.types import Problem


def optimize_process(
    x0: np.ndarray, problem: Problem, L_init: float = 1e-2, mu_power: float = 2, *, shrink_factor: float = 0.5
):
    """Run SAPGM with backtracking on a two-objective composite problem."""

    if not np.isfinite(shrink_factor) or not 0 < shrink_factor <= 1:
        raise ValueError("shrink_factor must be finite and in (0, 1]")
    start_time = time.time()
    eval_f_num = 0
    eval_prox_num = 0

    def f_vec(x: np.ndarray, mu: float) -> np.ndarray:
        nonlocal eval_f_num
        eval_f_num += 1
        return problem["f_vec"](x, mu)

    prox_weighted_g_impl = problem.get("prox_weighted_g")

    def prox_weighted_g(x: np.ndarray, step: float, weights: np.ndarray) -> np.ndarray:
        nonlocal eval_prox_num
        eval_prox_num += 1
        if prox_weighted_g_impl is not None:
            return prox_weighted_g_impl(x, step, weights)
        return problem["prox_wsum_g"](x, float(np.dot(weights, g_coeffs)) * step)

    g_vec = problem["g_vec"]
    grad_f1 = problem["grad_f1"]
    grad_f2 = problem["grad_f2"]
    g_coeffs = problem.get("g_coeffs", np.array([0.5, 0.5]))

    L = L_init
    mu_old = 1.0
    beta = 2.0
    xk = np.copy(x0)
    xk_old = np.copy(xk)
    k = 0
    t_now = 1.0
    epsilon = float(problem.get("epsilon", 1e-3))
    max_iter = int(problem.get("max_iter", 500))
    dual_xatol = float(problem.get("dual_xatol", 1e-11))
    L_old = L
    crit = np.inf
    dual_weight_previous = 0.5

    stop_history = {
        "residual": [],
        "mu": [],
        "L": [],
        "ell": [],
        "backtracks": [],
        "dual_nfev": [],
        "dual_method": [],
        "x_hist": [np.copy(x0)],
    }

    while k < max_iter:
        mu = 1.0 / ((k + 1) ** mu_power)
        t_old = t_now

        for backtrack_count in range(80):
            t_now = (1 + np.sqrt(1 + 4 * ((L * mu_old) / (L_old * mu)) * (t_old**2))) / 2
            yk = xk + ((t_old - 1) / t_now) * (xk - xk_old)

            grad1 = grad_f1(yk, mu)
            grad2 = grad_f2(yk, mu)
            lr = L / mu

            f_yk = f_vec(yk, mu)
            f_xk = f_vec(xk, mu) + g_vec(xk)

            grad_diff = grad1 - grad2
            f_diff_0 = f_xk[0] - f_yk[0]
            f_diff_1 = f_xk[1] - f_yk[1]
            f_diff_delta = f_diff_0 - f_diff_1
            lr_inv = 1.0 / lr
            half_lr_inv = 0.5 * lr_inv

            def subproblem_1d(w1: float) -> float:
                wsum_jac = grad2 + w1 * grad_diff
                y_minus = yk - wsum_jac * lr_inv
                weights = np.array([w1, 1.0 - w1])
                primal = prox_weighted_g(y_minus, lr_inv, weights)

                g_primal = g_vec(primal)
                inner_g = g_primal[1] + w1 * (g_primal[0] - g_primal[1])
                inner_f = f_diff_1 + w1 * f_diff_delta

                diff_primal = primal - y_minus
                norm_primal_sq = np.dot(diff_primal, diff_primal)
                norm_jac_sq = np.dot(wsum_jac, wsum_jac)
                return -(inner_g + norm_primal_sq * half_lr_inv - norm_jac_sq * half_lr_inv - inner_f)

            if problem.get("regularizer_structure") == "shared_l1":
                dual_solution = solve_shared_l1_weight(
                    y=yk,
                    step=lr_inv,
                    grad1=grad1,
                    grad2=grad2,
                    f_gap=f_xk - f_yk,
                    lambdas=np.asarray(g_coeffs, dtype=float),
                    prox=prox_weighted_g,
                    xtol=dual_xatol,
                    initial_weight=dual_weight_previous,
                )
                lam_star_0 = dual_solution.weight
                hat_x = dual_solution.primal
                dual_nfev = dual_solution.nfev
                dual_method = dual_solution.method
            elif problem.get("dual_solver") == "derivative_brent":
                dual_solution = solve_weight_by_dual_derivative(
                    y=yk,
                    step=lr_inv,
                    grad1=grad1,
                    grad2=grad2,
                    f_gap=f_xk - f_yk,
                    g_vec=g_vec,
                    prox=prox_weighted_g,
                    xtol=dual_xatol,
                )
                lam_star_0 = dual_solution.weight
                hat_x = dual_solution.primal
                dual_nfev = dual_solution.nfev
                dual_method = dual_solution.method
            else:
                res = minimize_scalar(
                    subproblem_1d,
                    bounds=(0, 1),
                    method="bounded",
                    options={"xatol": dual_xatol},
                )
                lam_star_0 = res.x
                wsum_jac_opt = grad2 + lam_star_0 * grad_diff
                y_minus = yk - wsum_jac_opt * lr_inv
                weights = np.array([lam_star_0, 1.0 - lam_star_0])
                hat_x = prox_weighted_g(y_minus, lr_inv, weights)
                dual_nfev = int(res.nfev) + 1
                dual_method = "bounded_scalar"

            f_hat_x = f_vec(hat_x, mu)
            diff_hat = hat_x - yk
            penalty = (lr / 2) * np.dot(diff_hat, diff_hat)

            err1 = f_hat_x[0] - f_yk[0] - np.dot(grad1, diff_hat) - penalty
            err2 = f_hat_x[1] - f_yk[1] - np.dot(grad2, diff_hat) - penalty

            if err1 > 1e-6 or err2 > 1e-6:
                L *= beta
                continue

            xk_old = np.copy(xk)
            xk = hat_x
            crit = lr * np.linalg.norm(diff_hat)

            stop_history["residual"].append(crit)
            stop_history["mu"].append(mu)
            stop_history["L"].append(L)
            stop_history["ell"].append(lr)
            stop_history["backtracks"].append(backtrack_count)
            stop_history["dual_nfev"].append(dual_nfev)
            stop_history["dual_method"].append(dual_method)
            stop_history["x_hist"].append(np.copy(xk))

            k += 1
            L_old = L
            L = max(shrink_factor * L, L_init)
            mu_old = mu
            dual_weight_previous = lam_star_0
            break
        else:
            break

        if crit < epsilon and mu < epsilon:
            break

    return xk, k, time.time() - start_time, eval_f_num, eval_prox_num, stop_history
