from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.optimize import minimize_scalar

from sapgm_benchmark.algorithms._dual_weight import solve_shared_l1_weight, solve_weight_by_dual_derivative
from sapgm_benchmark.types import Problem

warnings.filterwarnings("ignore", category=RuntimeWarning)


def optimize_process(
    x0: np.ndarray,
    problem: Problem,
    L_init: float = 1.0,
    mu_power: float = 2,
    correction_c: float = 0.10,
    beta_max: float = 0.98,
):
    """Run the corrected-momentum SAPGM-OneProx-Modified variant."""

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
    g_coeffs = problem.get("g_coeffs", np.array([0.1, 0.1]))

    L = L_init
    theta_ls = 0.5
    delta = 0.5
    epsilon = float(problem.get("epsilon", 1e-3))
    max_iter = int(problem.get("max_iter", 500))
    dual_xatol = float(problem.get("dual_xatol", 1e-11))

    xk = np.copy(x0)
    xk_old = np.copy(x0)
    t_previous = 1.0
    ell_previous = None
    dual_weight_previous = 0.5
    k = 0

    stop_history = {
        "rhs": [],
        "mu": [],
        "x_hist": [np.copy(x0)],
        "beta": [],
        "chi": [],
        "lambda": [],
        "L": [],
        "ell": [],
        "line_search_steps": [],
        "dual_nfev": [],
        "dual_method": [],
    }

    while k < max_iter:
        mu = 1.0 / ((k + 1) ** mu_power)
        ell = L / mu
        chi_k = 1.0 + correction_c / (k + 1)
        if k == 0:
            t_current = 1.0
            beta_k = 0.0
        else:
            chi_previous = 1.0 + correction_c / k
            t_current = (
                1.0 + np.sqrt(1.0 + 4.0 * chi_previous * (ell / ell_previous) * (t_previous**2))
            ) / 2.0
            beta_k = min((t_previous - 1.0) / t_current, beta_max)
        yk = xk + beta_k * (xk - xk_old)

        grad1 = grad_f1(yk, mu)
        grad2 = grad_f2(yk, mu)
        grad = np.array([grad1, grad2])

        f_yk = f_vec(yk, mu)
        f_xk = f_vec(xk, mu) + g_vec(xk)

        def subproblem_1d(w1: float) -> float:
            weight = np.array([w1, 1.0 - w1])
            step = 1.0 / ell
            descent_point = yk - (weight @ grad) * step
            primal = prox_weighted_g(descent_point, step, weight)
            return -(
                np.inner(weight, g_vec(primal))
                + (ell / 2.0) * np.linalg.norm(primal - descent_point) ** 2
                - (1.0 / (2.0 * ell)) * np.linalg.norm(weight @ grad) ** 2
                - np.inner(weight, f_xk - f_yk)
            )

        step = 1.0 / ell
        if problem.get("regularizer_structure") == "shared_l1":
            dual_solution = solve_shared_l1_weight(
                y=yk,
                step=step,
                grad1=grad1,
                grad2=grad2,
                f_gap=f_xk - f_yk,
                lambdas=np.asarray(g_coeffs, dtype=float),
                prox=prox_weighted_g,
                xtol=dual_xatol,
                initial_weight=dual_weight_previous,
            )
            dual_weight_previous = dual_solution.weight
            lam_star = np.array([dual_solution.weight, 1.0 - dual_solution.weight])
            hat_x = dual_solution.primal
            dual_nfev = dual_solution.nfev
            dual_method = dual_solution.method
        elif problem.get("dual_solver") == "derivative_brent":
            dual_solution = solve_weight_by_dual_derivative(
                y=yk,
                step=step,
                grad1=grad1,
                grad2=grad2,
                f_gap=f_xk - f_yk,
                g_vec=g_vec,
                prox=prox_weighted_g,
                xtol=dual_xatol,
            )
            dual_weight_previous = dual_solution.weight
            lam_star = np.array([dual_solution.weight, 1.0 - dual_solution.weight])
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
            lam_star = np.array([res.x, 1.0 - res.x])
            descent_point = yk - (lam_star @ grad) * step
            hat_x = prox_weighted_g(descent_point, step, lam_star)
            dual_nfev = int(res.nfev) + 1
            dual_method = "bounded_scalar"
        d_k = hat_x - yk

        lambda_k = 1.0
        for line_search_steps in range(80):
            trial_point = yk + lambda_k * d_k
            f_trial = f_vec(trial_point, mu)
            error1 = f_trial[0] - f_yk[0] - np.inner(grad1, trial_point - yk)
            error2 = f_trial[1] - f_yk[1] - np.inner(grad2, trial_point - yk)
            rhs = delta * lambda_k * ell * (np.linalg.norm(d_k) ** 2)

            if error1 <= rhs and error2 <= rhs:
                break
            lambda_k *= theta_ls
        else:
            trial_point = hat_x
            rhs = delta * ell * (np.linalg.norm(d_k) ** 2)

        xk_old = np.copy(xk)
        xk = trial_point
        t_previous = t_current
        ell_previous = ell
        L = L * theta_ls / lambda_k

        stop_history["rhs"].append(rhs)
        stop_history.setdefault("residual", []).append(ell * np.linalg.norm(d_k))
        stop_history["mu"].append(mu)
        stop_history["x_hist"].append(np.copy(xk))
        stop_history["beta"].append(beta_k)
        stop_history["chi"].append(chi_k)
        stop_history["lambda"].append(lambda_k)
        stop_history["L"].append(ell * mu)
        stop_history["ell"].append(ell)
        stop_history["line_search_steps"].append(line_search_steps)
        stop_history["dual_nfev"].append(dual_nfev)
        stop_history["dual_method"].append(dual_method)

        k += 1
        if ell * np.linalg.norm(d_k) < epsilon and mu < epsilon:
            break

    return xk, k, time.time() - start_time, eval_f_num, eval_prox_num, stop_history
