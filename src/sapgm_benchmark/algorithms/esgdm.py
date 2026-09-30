from __future__ import annotations

import time
import warnings

import numpy as np
from ._simplex_qp import solve_simplex, QPFailure
from ._work import WorkCounter

from sapgm_benchmark.types import Problem


warnings.filterwarnings("ignore", category=RuntimeWarning)


def optimize_process(x0: np.ndarray, problem: Problem, L_init: float | None = None):
    """Run the enriched subgradient descent method baseline."""

    start_time = time.perf_counter()
    work = WorkCounter(problem.get("max_total_steps"))
    qp_solves = 0
    null_steps = 0
    epsilon = float(problem.get("esgdm_probe_radius", 1e-3))
    stop_tolerance = float(problem.get("epsilon", 1e-3))
    delta = stop_tolerance if stop_tolerance > 0.0 else 0.0
    armijo_c = float(problem.get("esgdm_armijo_c", 0.25))
    if not 0 < armijo_c < 1 or epsilon <= 0:
        raise ValueError("ESGDM requires 0<c<1 and a positive probe radius")
    max_iter = int(problem.get("max_iter", 500))
    time_limit = float(problem.get("time_limit", 0.0))
    record_iterates = bool(problem.get("record_iterates", False))

    objectives = problem.get("solver_objective_functions", problem.get("objective_functions"))
    subgradients = problem.get("solver_subgradient_functions", problem.get("subgradient_functions"))
    K = len(objectives) if objectives is not None else 2
    eval_f_num = 0
    eval_prox_num = 0

    def f_exact(x: np.ndarray) -> np.ndarray:
        nonlocal eval_f_num
        eval_f_num += 1
        return (
            np.array([f(x) for f in objectives])
            if objectives is not None
            else np.array([problem["f11"](x), problem["f22"](x)])
        )

    subgrad_f1 = problem.get("subgrad_F1")
    subgrad_f2 = problem.get("subgrad_F2")

    def subgrad_exact(x: np.ndarray) -> np.ndarray:
        nonlocal eval_prox_num
        eval_prox_num += 1
        if subgradients is not None:
            return np.array([f(x) for f in subgradients])
        if subgrad_f1 is not None and subgrad_f2 is not None:
            return np.array([subgrad_f1(x), subgrad_f2(x)])
        return np.array([problem["grad_f1"](x, 0.0), problem["grad_f2"](x, 0.0)]) + np.asarray(
            problem.get("g_coeffs", np.zeros(K))
        )[:, None] * np.sign(x)

    def check_time():
        if time_limit > 0 and time.perf_counter() - start_time > time_limit:
            raise RuntimeError("time_limit")

    def h_func(x: np.ndarray, t: float, v: np.ndarray, c_val: float, i: int) -> float:
        return f_exact(x + t * v)[i] - f_exact(x)[i] + c_val * t * (np.linalg.norm(v) ** 2)

    def solve_convex_hull(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal qp_solves
        work.step("direction_model_trials")
        qp_solves += 1
        qp = solve_simplex(W)
        return qp.weights, qp.aggregate

    def compute_new_subgradient(x: np.ndarray, v_tilde: np.ndarray, radius: float, c_val: float, i: int):
        a = 0.0
        norm_v = np.linalg.norm(v_tilde)
        if norm_v <= 1e-14:
            return 0.0, subgrad_exact(x)[i]

        b = radius / norm_v
        t = (a + b) / 2.0
        for _ in range(int(problem.get("esgdm_subgradient_budget", 50))):
            check_time()
            work.step("subgradient_search_trials")
            xi_prime = subgrad_exact(x + t * v_tilde)[i]
            if np.dot(v_tilde, xi_prime) > -c_val * (norm_v**2):
                return t, xi_prime
            if h_func(x, b, v_tilde, c_val, i) > h_func(x, t, v_tilde, c_val, i):
                a = t
            else:
                b = t
            t = (a + b) / 2.0
        raise RuntimeError("subgradient_search_budget")

    def compute_descent_direction(x: np.ndarray, radius: float, delta_val: float, c_val: float) -> np.ndarray:
        nonlocal null_steps
        gradients = subgrad_exact(x)
        W = -gradients.T

        v_l = W[:, 0]
        for _ in range(int(problem.get("esgdm_direction_budget", 20))):
            check_time()
            _, v_l = solve_convex_hull(W)
            norm_v = np.linalg.norm(v_l)
            if norm_v <= delta_val:
                return v_l

            fx = f_exact(x)
            fx_step = f_exact(x + (radius / norm_v) * v_l)
            active = [j for j in range(K) if fx_step[j] > fx[j] - c_val * radius * norm_v]
            if not active:
                return v_l
            null_steps += 1

            for j in active:
                _, xi_new = compute_new_subgradient(x, v_l, radius, c_val, j)
                W = np.column_stack((W, -xi_new))

        raise RuntimeError("direction_enrichment_budget")

    x_k = np.copy(x0)
    k = 0
    stop_history = {
        "residual": [],
        "x_hist": [np.copy(x0)] if record_iterates else [],
        "termination_reason": "max_iter",
    }

    def finish():
        stop_history.update(work.report())
        stop_history.update(accepted_steps=k, null_steps=null_steps, qp_solves=qp_solves)
        return x_k, k, time.perf_counter() - start_time, eval_f_num, eval_prox_num, stop_history

    while k < max_iter:
        if time_limit > 0.0 and time.perf_counter() - start_time > time_limit:
            stop_history["termination_reason"] = "time_limit"
            break
        try:
            v_k = compute_descent_direction(x_k, epsilon, delta, armijo_c)
        except QPFailure as exc:
            stop_history["failure"] = str(exc)
            stop_history["termination_reason"] = "qp_failure"
            break
        except RuntimeError as exc:
            stop_history["termination_reason"] = str(exc)
            break
        norm_v = np.linalg.norm(v_k)
        stop_history["residual"].append(norm_v)
        if (stop_tolerance > 0.0 and norm_v <= delta) or norm_v <= 0.0:
            stop_history["termination_reason"] = "tolerance"
            break

        s = 0
        fx_k = f_exact(x_k)
        t0 = max(1.0 / norm_v, 1.0)
        while s < 30:
            if time_limit > 0 and time.perf_counter() - start_time > time_limit:
                stop_history["termination_reason"] = "time_limit"
                return finish()
            if not work.try_step("line_search_trials"):
                stop_history["termination_reason"] = "total_step_budget"
                return finish()
            step = max((2 ** (-s)) * t0, epsilon / norm_v)
            fx_trial = f_exact(x_k + step * v_k)
            if np.all(fx_trial <= fx_k - step * armijo_c * (norm_v**2)):
                break
            s += 1

        if s == 30:
            stop_history["termination_reason"] = "line_search_budget"
            break
        t_bar = step
        x_k = x_k + t_bar * v_k
        if record_iterates:
            stop_history["x_hist"].append(np.copy(x_k))
        k += 1

    return finish()
