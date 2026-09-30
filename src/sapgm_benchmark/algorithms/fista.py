"""Scalar FISTA for an explicitly weighted, fixed-smoothing objective."""

import time

import numpy as np

from ._work import WorkCounter, WorkLimit


def solve(
    x0,
    problem,
    weights,
    *,
    mu=1.0,
    L_init=2.0,
    max_iter=100,
    max_total_steps=1000,
    epsilon=1e-6,
    time_limit=None,
):
    """Return the final iterate, without selecting it using a target image."""
    weights = np.asarray(weights, dtype=float)
    x = np.array(x0, dtype=float)
    if (
        weights.shape != problem["g_vec"](x).shape
        or not np.all(weights >= 0)
        or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError("weights must belong to the objective simplex")
    if not np.isfinite(mu) or mu <= 0 or not np.isfinite(L_init) or L_init <= 0 or max_iter < 0:
        raise ValueError("Invalid smoothing, curvature or iteration limit")
    y, momentum, L = x.copy(), 1.0, float(L_init)
    work, history, started = WorkCounter(max_total_steps), [], time.perf_counter()
    status, failure = "max_iter", None
    for _ in range(max_iter):
        if time_limit and time.perf_counter() - started > time_limit:
            status = "time_limit"
            break
        try:
            gradient = weights @ problem["jac_f"](y, mu)
            fy = float(weights @ problem["f_vec"](y, mu))
            while True:
                if time_limit and time.perf_counter() - started > time_limit:
                    raise RuntimeError("time_limit")
                work.step("proximal_model_trials")
                v = y - gradient / L
                if "prox_weighted_g" in problem:
                    trial = problem["prox_weighted_g"](v, 1 / L, weights)
                else:
                    trial = problem["prox_wsum_g"](v, float(weights @ problem["g_coeffs"]) / L)
                d = trial - y
                ft = float(weights @ problem["f_vec"](trial, mu))
                slack = 64 * np.finfo(float).eps * max(1.0, abs(fy), abs(ft))
                if (
                    np.isfinite(trial).all()
                    and np.isfinite(ft)
                    and ft <= fy + gradient @ d + 0.5 * L * (d @ d) + slack
                ):
                    break
                L *= 2
                if not np.isfinite(L):
                    raise FloatingPointError("nonfinite curvature")
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            status = (
                str(exc) if isinstance(exc, WorkLimit) or str(exc) == "time_limit" else "inner_solver_failed"
            )
            failure = str(exc)
            break
        residual = float(L * np.linalg.norm(d))
        next_momentum = (1 + np.sqrt(1 + 4 * momentum * momentum)) / 2
        y = trial + (momentum - 1) / next_momentum * (trial - x)
        x, momentum = trial, next_momentum
        history.append(dict(residual=residual, L=L))
        if residual < epsilon:
            status = "residual_tolerance"
            break
    return x, dict(
        termination=status,
        failure=failure,
        iterations=len(history),
        seconds=time.perf_counter() - started,
        history=history,
        **work.report(),
    )
