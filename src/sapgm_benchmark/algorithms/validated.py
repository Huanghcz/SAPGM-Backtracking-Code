"""SAPGM recurrences and fixed-smoothing APGMO comparator.

Backtracking optionally lowers each initial trial L, then increases failed trials.
The default lowers trial curvature; nondecreasing trials remain explicitly selectable.
APGMO uses standard FISTA t, the multiobjective f(y)-F(x) subproblem offset,
and nondecreasing majorization backtracking (Tanabe et al., 2202.10994).
All reported residuals are stopping indicators, not finite accuracy certificates.
"""

from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize
from sapgm_benchmark.algorithms._dual_weight import solve_weight_by_dual_derivative
from ._work import WorkCounter, WorkLimit

METHODS = ("SAPGM_Back", "SAPGM_OneProx", "SAPGM_OneProx_Modified")


class InnerFailure(RuntimeError):
    pass


def solve(
    x0,
    problem,
    method,
    *,
    sigma=2.0,
    max_iter=3000,
    epsilon=1e-3,
    fixed_mu=None,
    L_init=0.01,
    dual_tol=1e-7,
    max_ls=80,
    callback=None,
    curvature_policy="decrease_then_increase",
    time_limit=None,
    backtracking_factor=2.0,
    max_total_steps=None,
    shrink_factor=None,
):
    if method not in METHODS + ("APGMO",):
        raise ValueError("Unknown method")
    if max_iter < 0 or int(max_iter) != max_iter or max_ls < 1 or int(max_ls) != max_ls:
        raise ValueError("Iteration limits must be integers with max_iter >= 0 and max_ls >= 1")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be nonnegative and finite")
    if fixed_mu is not None and (not np.isfinite(fixed_mu) or fixed_mu <= 0):
        raise ValueError("fixed_mu must be positive and finite")
    if epsilon < 0 or not np.isfinite(epsilon) or dual_tol <= 0 or not np.isfinite(dual_tol):
        raise ValueError("Invalid stopping tolerance")
    if curvature_policy not in ("nondecreasing", "decrease_then_increase"):
        raise ValueError("Unknown curvature policy")
    if L_init <= 0 or not np.isfinite(L_init):
        raise ValueError("L_init must be positive and finite")
    if not np.isfinite(backtracking_factor) or backtracking_factor <= 1:
        raise ValueError("backtracking_factor must exceed one")
    reciprocal_shrink = shrink_factor is None
    if shrink_factor is None:
        shrink_factor = 1.0 / backtracking_factor
    if not np.isfinite(shrink_factor) or not 0 < shrink_factor <= 1:
        raise ValueError("shrink_factor must be finite and in (0, 1]")
    started = time.perf_counter()
    x = np.array(x0, dtype=float)
    old = x.copy()
    m = len(problem["g_vec"](x))
    w = np.ones(m) / m
    L = L_init
    last_ell = None
    t = 1.0
    beta_apg = 0.0
    counts = dict(eval_f=0, eval_jac=0, eval_prox=0, subproblems=0)
    work = WorkCounter(max_total_steps)
    rejected_trials = 0
    inner_retries = 0
    hist = []
    reason = "max_iter"
    failure = None

    def f(z, mu):
        counts["eval_f"] += 1
        return np.asarray(problem["f_vec"](z, mu))

    def prox(z, step, weights):
        counts["eval_prox"] += 1
        if "prox_weighted_g" in problem:
            return problem["prox_weighted_g"](z, step, weights)
        return problem["prox_wsum_g"](z, step * float(weights @ problem["g_coeffs"]))

    def dual(y, ell, jac, gap, initial):
        counts["subproblems"] += 1
        step = 1 / ell
        if m == 2:
            answer = solve_weight_by_dual_derivative(
                y=y,
                step=step,
                grad1=jac[0],
                grad2=jac[1],
                f_gap=gap,
                g_vec=problem["g_vec"],
                prox=prox,
                xtol=1e-12,
                max_iter=100,
            )
            weights = np.array([answer.weight, 1 - answer.weight])
            p = answer.primal
        else:
            cache = {}

            def value(weights):
                key = weights.tobytes()
                if key not in cache:
                    v = weights @ jac
                    z = y - step * v
                    p = prox(z, step, weights)
                    gv = problem["g_vec"](p)
                    val = -(
                        weights @ gv
                        + np.dot(p - z, p - z) / (2 * step)
                        - step * np.dot(v, v) / 2
                        - weights @ gap
                    )
                    grad = -(gv + jac @ (p - y) - gap)
                    cache[key] = float(val), grad, p
                return cache[key]

            result = minimize(
                lambda a: value(a)[0],
                initial,
                jac=lambda a: value(a)[1],
                method="SLSQP",
                bounds=[(0.0, 1.0)] * m,
                constraints={"type": "eq", "fun": lambda a: a.sum() - 1, "jac": lambda a: np.ones(m)},
                options={"ftol": 1e-14, "maxiter": 500},
            )
            if not result.success or abs(result.x.sum() - 1) > 1e-8:
                raise InnerFailure("simplex_dual: " + result.message)
            weights = np.clip(result.x, 0, 1)
            weights /= weights.sum()
            p = value(weights)[2]
        grad = -(problem["g_vec"](p) + jac @ (p - y) - gap)
        dgap = max(0.0, float(weights @ grad - grad.min()))
        scale = max(1.0, float(np.max(np.abs(gap))), float(np.max(np.abs(grad))))
        if not np.all(np.isfinite(p)) or not np.isfinite(dgap) or dgap > dual_tol * scale:
            raise InnerFailure(f"dual_gap={dgap}, scale={scale}, threshold={dual_tol * scale}")
        return weights, p, dgap, scale

    for k in range(max_iter):
        if time_limit and time.perf_counter() - started > time_limit:
            reason = "time_limit"
            break
        mu = fixed_mu if fixed_mu is not None else (k + 1.0) ** (-sigma)
        accepted = False
        previous_L = L
        if method == "SAPGM_Back" and curvature_policy == "decrease_then_increase":
            L = previous_L / backtracking_factor if reciprocal_shrink else previous_L * shrink_factor
        initial_trial_L = L
        attempt = {
            "iteration": k + 1,
            "mu": mu,
            "previous_L": float(previous_L),
            "initial_trial_L": float(initial_trial_L),
            "previous_t": float(t),
            "previous_ell": float(last_ell) if last_ell is not None else None,
        }
        try:
            for bt in range(max_ls if method in ("SAPGM_Back", "APGMO") else 1):
                if time_limit and time.perf_counter() - started > time_limit:
                    raise RuntimeError("time_limit")
                work.step("proximal_model_trials")
                ell = L / mu
                if method == "APGMO":
                    tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
                elif method == "SAPGM_Back":
                    ratio = (
                        ell / last_ell
                        if k
                        else (L / previous_L if curvature_policy == "decrease_then_increase" else 1.0)
                    )
                    tn = (1 + np.sqrt(1 + 4 * ratio * t * t)) / 2
                else:
                    ratio = ell / last_ell if k else 1.0
                    if method == "SAPGM_OneProx_Modified" and k:
                        ratio *= 1 + 0.1 / k
                    tn = (1 + np.sqrt(1 + 4 * ratio * t * t)) / 2 if k else 1.0
                beta = (t - 1) / tn
                if method == "APGMO":
                    beta = beta_apg
                if method == "SAPGM_OneProx_Modified":
                    beta = min(beta, 0.98)
                y = x + beta * (x - old)
                counts["eval_jac"] += 1
                jac = np.asarray(problem["jac_f"](y, mu))
                fy = f(y, mu)
                gap = f(x, mu) + problem["g_vec"](x) - fy
                try:
                    w, p, dgap, dscale = dual(y, ell, jac, gap, w)
                except InnerFailure as exc:
                    # An uncertified inner point cannot be accepted. A larger
                    # curvature regularizes the same proximal model; retry it.
                    if method in ("SAPGM_Back", "APGMO") and bt + 1 < max_ls:
                        attempt["inner_retry_reason"] = str(exc)
                        inner_retries += 1
                        L *= backtracking_factor
                        continue
                    raise
                d = p - y
                dn = float(d @ d)
                lam = 1.0
                for ls in range(1 if method in ("SAPGM_Back", "APGMO") else max_ls):
                    if ls:
                        work.step("additional_line_search_trials")
                    trial = y + lam * d
                    ft = f(trial, mu)
                    error = ft - fy - jac @ (trial - y) - 0.5 * lam * ell * dn
                    # Use a fixed roundoff allowance in the majorization condition.
                    slack = (
                        64
                        * np.finfo(float).eps
                        * max(1.0, float(np.max(np.abs(fy))), float(np.max(np.abs(ft))))
                    )
                    attempt.update(
                        L=float(L),
                        t=float(tn),
                        ell=float(ell),
                        lambda_ls=lam,
                        dual_gap=dgap,
                        dual_weights=w.tolist(),
                        dual_scale=dscale,
                        violation=float(np.max(error)),
                        roundoff_slack=slack,
                        line_search_trials=(bt + 1 if method in ("SAPGM_Back", "APGMO") else ls + 1),
                    )
                    if np.all(np.isfinite(trial)) and np.all(np.isfinite(error)) and np.all(error <= slack):
                        accepted = True
                        break
                    rejected_trials += 1
                    lam *= 0.5
                if accepted:
                    break
                if method in ("SAPGM_Back", "APGMO"):
                    L *= backtracking_factor
            if not accepted:
                reason = "line_search_failed"
                failure = attempt
                break
        except (InnerFailure, RuntimeError, ValueError, FloatingPointError, OverflowError) as exc:
            reason = (
                str(exc) if isinstance(exc, WorkLimit) or str(exc) == "time_limit" else "inner_solver_failed"
            )
            failure = {**attempt, "message": str(exc)}
            break
        if method == "APGMO":
            beta_apg = (t - 1) / tn
        old = x.copy()
        x = trial
        t = tn
        last_ell = ell
        residual = float(ell * np.linalg.norm(d))
        if method in ("SAPGM_OneProx", "SAPGM_OneProx_Modified"):
            L *= 0.5 / lam
        row = {
            **attempt,
            **counts,
            "residual": residual,
            "beta": float(beta),
            "seconds": time.perf_counter() - started,
        }
        hist.append(row)
        if callback:
            callback(row)
        if residual < epsilon and (fixed_mu is not None or mu < epsilon):
            reason = "residual_tolerance" if fixed_mu is not None else "joint_tolerance"
            break
    return x, {
        "termination": reason,
        "iterations": len(hist),
        "seconds": time.perf_counter() - started,
        **counts,
        **work.report(),
        "accepted_steps": len(hist),
        "rejected_trials": rejected_trials,
        "inner_retries": inner_retries,
        "failure": failure,
        "history": hist,
        "curvature_policy": curvature_policy,
        "backtracking_factor": backtracking_factor,
        "shrink_factor": shrink_factor,
    }
