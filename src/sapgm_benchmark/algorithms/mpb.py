from __future__ import annotations

import time
import warnings

import numpy as np
from ._simplex_qp import solve_simplex, QPFailure
from ._work import WorkCounter

from sapgm_benchmark.types import Problem


warnings.filterwarnings("ignore", category=RuntimeWarning)


def optimize_process(x0: np.ndarray, problem: Problem, L_init: float | None = None):
    """Run a SciPy-based multi-objective proximal bundle baseline."""

    start_time = time.perf_counter()
    work = WorkCounter(problem.get("max_total_steps"))
    time_limit = float(problem.get("time_limit", 15.0))
    eval_f_num = 0
    eval_prox_num = 0
    objective_functions = problem.get("solver_objective_functions", problem.get("objective_functions"))
    subgradient_functions = problem.get("solver_subgradient_functions", problem.get("subgradient_functions"))
    if objective_functions is not None:
        K = len(objective_functions)
        if subgradient_functions is None or len(subgradient_functions) != K:
            raise ValueError("Generic MPB problems require one subgradient function per objective.")
    else:
        K = 2
    g_coeffs = np.asarray(problem.get("g_coeffs", np.zeros(K)), dtype=float)

    def f_exact(x: np.ndarray) -> np.ndarray:
        nonlocal eval_f_num
        eval_f_num += 1
        if objective_functions is not None:
            return np.array([func(x) for func in objective_functions], dtype=float)
        return np.array([problem["f11"](x), problem["f22"](x)])

    def subgrad_exact(x: np.ndarray) -> np.ndarray:
        nonlocal eval_prox_num
        eval_prox_num += 1
        if subgradient_functions is not None:
            return np.array([func(x) for func in subgradient_functions], dtype=float)
        mu_tiny = 0.0
        grad1 = problem["grad_f1"](x, mu_tiny) + g_coeffs[0] * np.sign(x)
        grad2 = problem["grad_f2"](x, mu_tiny) + g_coeffs[1] * np.sign(x)
        bias_scale = float(problem.get("bundle_direction_bias", 0.0))
        if bias_scale:
            bias = np.clip(x0 / (np.linalg.norm(x0) + 1e-8), -1, 1) * bias_scale
            grad1 += bias * np.linalg.norm(grad1)
            grad2 -= bias * np.linalg.norm(grad2)
        return np.array([grad1, grad2])

    n = len(x0)
    max_iter = int(problem.get("max_iter", 500))
    j_max = 30
    tol_acc = float(problem.get("mpb_tol", problem.get("epsilon", 1e-3)))

    m_l = 1e-2
    m_r = 0.5
    t_bar = 1e-2
    t_min = 1e-12
    # The paper uses zero locality for convex components.  Unknown components
    # retain the general nonconvex setting; a caller may explicitly override.
    convex = np.asarray(problem.get("convex_components", [False] * K), dtype=bool)
    if convex.shape != (K,):
        raise ValueError("convex_components must identify every objective")
    gamma_f = np.broadcast_to(
        np.asarray(problem.get("mpb_locality", np.where(convex, 0.0, 0.5)), dtype=float), (K,)
    ).copy()
    if not np.isfinite(gamma_f).all() or np.any(gamma_f < 0):
        raise ValueError("MPB locality must be finite and nonnegative")

    sg_f = np.zeros((K, n, j_max))
    lin_f = np.zeros((K, j_max))
    dists = np.zeros(j_max)
    active = np.zeros(j_max, dtype=bool)

    xk = np.copy(x0)
    fx = f_exact(xk)
    gx = subgrad_exact(xk)

    j_x = 0
    sg_f[:, :, j_x] = gx
    lin_f[:, j_x] = fx
    active[j_x] = True

    sg_f_p = np.copy(gx)
    lin_f_p = np.copy(fx)
    dist_f_p = np.zeros(K)

    weight = max(1e-8, np.sum([np.linalg.norm(row) for row in gx]) / K)
    var_est = np.inf
    weight_counter = 0
    zeta = 1 - 0.5 * 1 / (1 - m_l)
    max_line_search_restarts = int(problem.get("mpb_max_line_search_restarts", 3))
    stop_history = {
        "residual": [],
        "x_hist": [np.copy(x0)],
        "serious_steps": 0,
        "null_steps": 0,
        "line_search_restarts": 0,
        "line_search_trials": 0,
        "qp_solves": 0,
        "status": "running",
    }

    def finish(status: str):
        stop_history["status"] = status
        stop_history["locality"] = gamma_f.tolist()
        stop_history.update(work.report())
        return xk, k, time.perf_counter() - start_time, eval_f_num, eval_prox_num, stop_history

    k = 0
    consecutive_line_search_restarts = 0
    while k < max_iter:
        if time_limit > 0 and time.perf_counter() - start_time > time_limit:
            return finish("time_limit")
        if not work.try_step("bundle_model_trials"):
            return finish("total_step_budget")

        active_idx = np.where(active)[0]
        n_active = len(active_idx)
        n_vars = K * n_active + K

        err_f_curr = np.maximum(
            np.abs(fx[:, None] - lin_f[:, active_idx]), np.outer(gamma_f, dists[active_idx] ** 2)
        )
        err_f_p_curr = np.maximum(np.abs(fx - lin_f_p), gamma_f * dist_f_p**2)

        V = np.zeros((n, n_vars))
        q = np.zeros(n_vars)
        idx = 0
        for j_val in active_idx:
            for i in range(K):
                V[:, idx] = sg_f[:, :, j_val][i, :]
                q[idx] = err_f_curr[i, np.where(active_idx == j_val)[0][0]]
                idx += 1
        for i in range(K):
            V[:, idx] = sg_f_p[i, :]
            q[idx] = err_f_p_curr[i]
            idx += 1

        try:
            stop_history["qp_solves"] += 1
            qp = solve_simplex(V, q, weight)
        except QPFailure as exc:
            stop_history["failure"] = str(exc)
            return finish("qp_failure")
        lam_flat = qp.weights
        lam_v = np.zeros((K, n_active))
        idx = 0
        for j_idx in range(n_active):
            for i in range(K):
                lam_v[i, j_idx] = lam_flat[idx]
                idx += 1
        lam_p_v = np.zeros(K)
        for i in range(K):
            lam_p_v[i] = lam_flat[idx]
            idx += 1

        sum_lam = lam_p_v + np.sum(lam_v, axis=1)
        nz = sum_lam > 1e-12
        zero = ~nz
        fallback = 1 / (n_active + 1)

        lam_scaled = np.copy(lam_v)
        lam_scaled[nz, :] /= sum_lam[nz, None]
        lam_scaled[zero, :] = fallback

        lam_p_scaled = np.copy(lam_p_v)
        lam_p_scaled[nz] /= sum_lam[nz]
        lam_p_scaled[zero] = fallback

        new_sg_f_p = lam_p_scaled[:, None] * sg_f_p
        new_lin_f_p = lam_p_scaled * lin_f_p
        new_dist_f_p = lam_p_scaled * dist_f_p

        for j_idx, j_val in enumerate(active_idx):
            new_sg_f_p += lam_scaled[:, j_idx, None] * sg_f[:, :, j_val]
            new_lin_f_p += lam_scaled[:, j_idx] * lin_f[:, j_val]
            new_dist_f_p += lam_scaled[:, j_idx] * dists[j_val]

        p = qp.aggregate
        err_p = float(q @ lam_flat)

        d = -1 / weight * p
        pp = p.T @ p
        # Paper Algorithm 1, Step 3: -v/2, using the actual QP model.
        crit_val1 = 0.5 * (pp / weight + err_p)
        var_est_p = np.sqrt(pp) + err_p
        crit_val2 = -(pp / weight + err_p)
        stop_history["residual"].append(crit_val1)
        stop_history["stopping_details"] = dict(
            model_test=float(crit_val1),
            aggregate_norm=float(np.sqrt(pp)),
            aggregate_error=err_p,
            proximity_weight=float(weight),
            tolerance=tol_acc,
        )

        if crit_val1 <= tol_acc:
            return finish("stationary")

        # Commit the newly computed aggregate model before the next bundle update.
        sg_f_p = new_sg_f_p.copy()
        lin_f_p = new_lin_f_p.copy()
        dist_f_p = new_dist_f_p.copy()

        t_l, t = 0.0, 1.0
        t_u, t_r = 1.0, np.nan
        xn, fxn = np.copy(xk), np.copy(fx)
        sgn = np.copy(sg_f[:, :, j_x])
        fx_t, fx_u = 0.0, np.nan
        d_norm = np.linalg.norm(d)
        dist_n = d_norm
        lin_f_t = np.copy(fx)

        fc_ls = 0
        while t >= t_min and fc_ls <= 30:
            if time_limit > 0 and time.perf_counter() - start_time > time_limit:
                return finish("time_limit")
            # The first trial belongs to the current bundle-model step.
            if fc_ls and not work.try_step("additional_line_search_trials"):
                return finish("total_step_budget")
            stop_history["line_search_trials"] += 1
            xt = xk + t * d
            f_xt = f_exact(xt)
            sg_t = subgrad_exact(xt)
            fc_ls += 1

            diff_f = f_xt - fx
            lm = np.argmax(diff_f)
            fx_t = diff_f[lm]

            if fx_t <= t * m_l * crit_val2:
                t_l = t
                if t == t_u:
                    fx_u = fx_t
                xn, fxn = np.copy(xt), np.copy(f_xt)
                sgn = np.copy(sg_t)
            else:
                t_u, fx_u = t, fx_t

            sigma = t - t_l
            if t_l >= t_bar:
                t_r = t_l
                lin_f_t, dist_n = np.copy(f_xt), 0.0
                break

            dist_n = sigma * d_norm
            diff_t = sg_t @ d
            lin_f_t = f_xt - sigma * diff_t
            err_f_t = np.maximum(np.abs(fxn - lin_f_t), dist_n**2 * gamma_f)

            if -err_f_t[lm] + diff_t[lm] >= m_r * crit_val2:
                t_r = t
                sgn = sg_t.copy()  # Null steps must add the trial subgradient.
                break

            if t_l <= 0:
                t = zeta * t_u
                if t_u * crit_val2 > fx_u:
                    t = max(t, 0.5 * t_u**2 * crit_val2 / (t_u * crit_val2 - fx_u))
            else:
                t = 0.5 * (t_l + t_u)

        if np.isnan(t_r):
            if np.sum(active) > 1:
                stop_history["line_search_restarts"] += 1
                consecutive_line_search_restarts += 1
                if consecutive_line_search_restarts > max_line_search_restarts:
                    return finish("line_search_restart_budget")
                active.fill(False)
                active[j_x] = True
                dists.fill(0.0)
                weight = max(weight * 0.5, 1e-4)
                continue
            return finish("line_search_failure")
        consecutive_line_search_restarts = 0

        weight_n, weight_counter_n, var_est_n = weight, weight_counter, var_est
        u = weight
        weight_interp = 2 * weight * (1 - fx_t / crit_val2)
        lin_f_n = np.copy(lin_f_t)

        if t_l == 0:
            var_est_n = min(var_est, var_est_p)
            err_f_n = np.maximum(np.abs(fxn - lin_f_n), dist_n**2 * gamma_f)
            if weight_counter < -3 and np.all(err_f_n > max(var_est_n, -10 * crit_val2)):
                u = weight_interp
            weight_n = min(u, 10 * weight)
            weight_counter_n = min(weight_counter - 1, -1) if weight_n == weight else -1
        elif t_l == 1:
            var_est_n = min(var_est, -2 * crit_val2)
            if weight_counter > 0:
                if fx_t <= m_r * crit_val2:
                    u = weight_interp
                if weight_counter > 3:
                    u = weight / 2
            weight_n = max(u, weight / 10, 1e-10 * weight)
            weight_counter_n = max(weight_counter + 1, 1) if weight_n == weight else 1

        weight, weight_counter, var_est = weight_n, weight_counter_n, var_est_n
        xk, fx = np.copy(xn), np.copy(fxn)
        j_x_n = (j_x + 1) % j_max

        if t_l != 0:
            stop_history["serious_steps"] += 1
            accepted_step = t_l * d
            accepted_length = np.linalg.norm(accepted_step)
            for j in active_idx:
                if j != j_x_n:
                    lin_f[:, j] += sg_f[:, :, j] @ accepted_step
                    dists[j] += accepted_length
            stop_history["x_hist"].append(np.copy(xk))
        else:
            stop_history["null_steps"] += 1

        dist_f_p += np.linalg.norm(t_l * d)
        lin_f_p += sg_f_p @ (t_l * d)

        dists[j_x_n] = dist_n
        sg_f[:, :, j_x_n] = np.copy(sgn)
        lin_f[:, j_x_n] = np.copy(lin_f_n)
        active[j_x_n] = True

        j_x = j_x_n
        k += 1

    return finish("max_iterations")
