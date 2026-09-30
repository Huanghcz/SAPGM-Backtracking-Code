"""Current SAPGM recurrences for m objectives with one shared convex g.

Separate from the optimized two-objective backend. The simplex dual is solved
by SLSQP with its analytic gradient; no objective is projected or discarded.
"""

import time
import numpy as np
from scipy.optimize import minimize


def solve_dual(y, step, jac, gap, problem, initial):
    cache = {}
    calls = 0

    def value(w):
        nonlocal calls
        key = w.tobytes()
        if key not in cache:
            v = w @ jac
            z = y - step * v
            p = problem["prox_wsum_g"](z, step)
            calls += 1
            gv = problem["g_vec"](p)
            # Shared g: prox does not depend on weights within the simplex.
            val = -(w @ gv + np.dot(p - z, p - z) / (2 * step) - step * np.dot(v, v) / 2 - w @ gap)
            grad = -(gv + jac @ (p - y) - gap)
            cache[key] = (float(val), grad, p)
        return cache[key]

    result = minimize(
        lambda w: value(w)[0],
        initial,
        jac=lambda w: value(w)[1],
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(initial),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not result.success or abs(result.x.sum() - 1) > 1e-7:
        raise RuntimeError("Simplex dual failed: " + result.message)
    w = np.maximum(result.x, 0)
    w /= w.sum()
    _, grad, p = value(w)
    # First-order dual gap on the unit simplex (minimization).
    dual_gap = max(0.0, float(w @ grad - grad.min()))
    return w, p, calls, dual_gap


def optimize_process(x0, problem, L_init=1.0, mu_power=2.0, variant="SAPGM_OneProx"):
    start = time.perf_counter()
    x = np.array(x0, dtype=float)
    old = x.copy()
    m = len(problem["g_vec"](x))
    if not np.allclose(problem["g_coeffs"], np.ones(m)):
        raise ValueError("This backend requires the shared-g CE model")
    w = np.ones(m) / m
    L = L_init
    last_L = L
    last_mu = 1.0
    last_ell = None
    t = 1.0
    epsilon = problem.get("epsilon", 1e-3)
    history = {k: [] for k in ["residual", "mu", "ell", "dual_gap", "line_search_steps"]}
    nf = 0
    np_ = 0
    reason = "max_iter"

    def f(z, mu):
        nonlocal nf
        nf += 1
        return problem["f_vec"](z, mu)

    for k in range(problem.get("max_iter", 500)):
        mu = (k + 1.0) ** (-mu_power)
        accepted = False
        for bt in range(80 if variant == "SAPGM_Back" else 1):
            ell = L / mu
            ratio = (
                (L * last_mu) / (last_L * mu) if variant == "SAPGM_Back" else (ell / last_ell if k else 1.0)
            )
            if variant == "SAPGM_OneProx_Modified" and k:
                ratio *= 1.0 + 0.10 / k
            tnext = 1.0 if not k else (1 + np.sqrt(1 + 4 * ratio * t * t)) / 2
            # Backtracking initializes t=1 and computes its first recurrence;
            # beta is zero initially, but tnext must match the 2D backend.
            if variant == "SAPGM_Back":
                tnext = (1 + np.sqrt(1 + 4 * ratio * t * t)) / 2
            beta = (t - 1) / tnext
            if variant == "SAPGM_OneProx_Modified":
                beta = min(beta, 0.98)
            y = x + beta * (x - old)
            jac = problem["jac_f"](y, mu)
            fy = f(y, mu)
            gap = f(x, mu) + problem["g_vec"](x) - fy
            w, p, ncalls, dgap = solve_dual(y, 1 / ell, jac, gap, problem, w)
            np_ += ncalls
            d = p - y
            if variant == "SAPGM_Back":
                error = f(p, mu) - fy - jac @ d - ell * np.dot(d, d) / 2
                if np.any(error > 1e-6):
                    L *= 2
                    continue
                trial = p
                ls = bt
                accepted = True
            else:
                lam = 1.0
                for ls in range(80):
                    trial = y + lam * d
                    error = f(trial, mu) - fy - jac @ (trial - y)
                    if np.all(error <= 0.5 * lam * ell * np.dot(d, d)):
                        accepted = True
                        break
                    lam *= 0.5
                if not accepted:
                    reason = "line_search_failed"
                    break
            break
        if not accepted:
            reason = "line_search_failed"
            break
        old = x.copy()
        x = trial
        residual = float(ell * np.linalg.norm(d))
        for key, val in [
            ("residual", residual),
            ("mu", mu),
            ("ell", ell),
            ("dual_gap", dgap),
            ("line_search_steps", ls),
        ]:
            history[key].append(val)
        t = tnext
        last_ell = ell
        last_L = L
        last_mu = mu
        L = max(L / 2, L_init) if variant == "SAPGM_Back" else L * 0.5 / lam
        if residual < epsilon and mu < epsilon:
            reason = "joint_tolerance"
            break
    history["termination_reason"] = reason
    return x, len(history["mu"]), time.perf_counter() - start, nf, np_, history
