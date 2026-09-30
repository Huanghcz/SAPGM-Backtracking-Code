from __future__ import annotations

import time
import warnings

import numpy as np
from ._simplex_qp import solve_simplex, QPFailure
from ._work import WorkCounter, WorkLimit

from sapgm_benchmark.types import Problem


warnings.filterwarnings("ignore", category=RuntimeWarning)


class FastBundleQPSolver:
    """Compatibility wrapper around a checked, unregularized bundle QP."""

    def solve(self, columns: list[np.ndarray], alphas: np.ndarray, u: float) -> np.ndarray:
        return solve_simplex(np.column_stack(columns), alphas, u).weights


def optimize_process(x0: np.ndarray, problem: Problem, L_init: float | None = None):
    """Run the multiple subgradient descent bundle method.

    The paper's Algorithm 1 contains a sign inconsistency in Step 3.  The
    vectors produced by its equation (7) are already descent directions, so the
    minimum-norm vector in their convex hull must be used directly.  Applying
    the extra minus sign printed in Step 3 turns the direction uphill (this is
    also contradicted by Example 3.2 in the same paper).

    The default is a disclosed implementation variant, ``center_joint``:
    retain a current-center cut and verify a small combined direction with
    the joint bundle model. ``direction`` retains the earlier stopping rule
    for diagnosis. Neither replaces independent terminal-quality validation.
    Null/trial steps consume the shared work budget; exhaustion is failure.
    """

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
            raise ValueError("Generic MSGDB problems require one subgradient function per objective.")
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
        # Historical benchmark runs injected an opposite start-dependent bias
        # into the two objectives to spread points over the front.  That changes
        # the mathematical method, so exact reproduction keeps it disabled.
        bias_scale = float(problem.get("bundle_direction_bias", 0.0))
        if bias_scale:
            bias = np.clip(x0 / (np.linalg.norm(x0) + 1e-8), -1, 1) * bias_scale
            grad1 += bias * np.linalg.norm(grad1)
            grad2 -= bias * np.linalg.norm(grad2)
        return np.array([grad1, grad2])

    n = len(x0)
    max_iter = int(problem.get("max_iter", 500))
    j_max = int(problem.get("msgdb_bundle_size", 25))
    m_l = float(problem.get("msgdb_m_l", 0.25))
    eps = float(problem.get("msgdb_tolerance", 1e-3))
    n_max = int(problem.get("msgdb_n_max", 2))
    tau = float(problem.get("msgdb_tau", 1e-3))
    shared_limit = int(problem.get("max_total_steps") or 10000)
    max_inner_iterations = int(problem.get("msgdb_max_inner_iterations", shared_limit))
    max_common_null_steps = int(problem.get("msgdb_max_common_null_steps", shared_limit))
    stopping_rule = problem.get("msgdb_stopping_rule", "center_joint")
    if stopping_rule not in ("center_joint", "direction"):
        raise ValueError("Unknown MSGDB stopping rule")
    guarded = stopping_rule == "center_joint"
    error_tol = float(problem.get("msgdb_model_error_tolerance", 1e-6))
    if j_max < 3 or eps <= 0 or error_tol < 0:
        raise ValueError("Invalid MSGDB bundle size or stopping tolerance")
    # Constant u=1 is one of the settings explicitly studied in Section 4.1.
    # Do not shrink the stopping direction by doubling u after every null step.
    literal_step3_sign = bool(problem.get("msgdb_literal_step3_sign", False))
    qp_solver = FastBundleQPSolver()

    x_l = np.copy(x0)
    l = 0
    n_null = 0
    bundles = [{"y": [], "xi": [], "fy": []} for _ in range(K)]
    fx_l = f_exact(x_l)
    gx_l = subgrad_exact(x_l)

    for i in range(K):
        bundles[i]["y"].append(np.copy(x_l))
        bundles[i]["xi"].append(np.copy(gx_l[i]))
        bundles[i]["fy"].append(fx_l[i])
        bundles[i]["center_cut"] = (x_l.copy(), gx_l[i].copy(), float(fx_l[i]))

    u_weight = [1.0 for _ in range(K)]
    stop_history = {
        "residual": [],
        "x_hist": [np.copy(x0)],
        "null_steps": 0,
        "inner_null_steps": 0,
        "serious_steps": 0,
        "weight_policy": "constant-one-paper-section-4.1",
        "qp_solves": 0,
        "direction_convention": "paper-literal-extra-minus"
        if literal_step3_sign
        else "corrected-single-minus",
        "status": "running",
        "implementation": "MSGDB-center-joint" if guarded else "MSGDB-direction-stop",
        "joint_stop_checks": 0,
        "center_refreshes": 0,
    }

    def budget_exhausted() -> bool:
        return time_limit > 0 and time.perf_counter() - start_time > time_limit

    def finish(status: str):
        stop_history["status"] = status
        stop_history.update(work.report())
        return x_l, l, time.perf_counter() - start_time, eval_f_num, eval_prox_num, stop_history

    def min_norm_convex_hull(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        work.step("direction_combination_models")
        stop_history["qp_solves"] += 1
        columns = [W[:, j] for j in range(W.shape[1])]
        lam = qp_solver.solve(columns, np.zeros(len(columns)), 1.0)
        return lam, W @ lam

    def checked_qp(columns, alphas, u, event="individual_bundle_trials"):
        work.step(event)
        stop_history["qp_solves"] += 1
        return qp_solver.solve(columns, alphas, u)

    def errors(i):
        raw = np.array(
            [
                fx_l[i] - fy - np.dot(g, x_l - y)
                for y, g, fy in zip(bundles[i]["y"], bundles[i]["xi"], bundles[i]["fy"])
            ]
        )
        scale = max(1.0, abs(fx_l[i]), max(abs(v) for v in bundles[i]["fy"]))
        if raw.min() < -1e-9 * scale:
            stop_history["minimum_linearization_error"] = float(raw.min())
            raise ValueError("convexity_assumption_violated")
        return np.maximum(raw, 0.0)

    def trim_bundle(bundle: dict[str, list]) -> None:
        if len(bundle["y"]) > j_max:
            if guarded:
                # Preserve both the exact current-center cut and the most
                # recent aggregate, then retain the newest remaining cuts.
                keep = [bundle["center_cut"]]
                if "aggregate" in bundle:
                    keep.insert(0, bundle["aggregate"])
                recent = list(zip(bundle["y"], bundle["xi"], bundle["fy"]))[-(j_max - len(keep)) :]
                keep.extend(recent)
                bundle["y"] = [a.copy() for a, b, c in keep]
                bundle["xi"] = [b.copy() for a, b, c in keep]
                bundle["fy"] = [float(c) for a, b, c in keep]
                return
            # Section 3.1 permits aggregation. Retain the last QP aggregate
            # when deleting old cuts, so long null sequences cannot discard
            # all information supporting the current model.
            if "aggregate" in bundle:
                y, g, f = bundle["aggregate"]
                bundle["y"][0] = y.copy()
                bundle["xi"][0] = g.copy()
                bundle["fy"][0] = f
                drop = 1
            else:
                drop = 0
            for key in ("y", "xi", "fy"):
                bundle[key].pop(drop)

    def joint_direction():
        alpha_groups = [errors(i) for i in range(K)]
        all_xi = [g for bundle in bundles for g in bundle["xi"]]
        all_alphas = np.concatenate(alpha_groups)
        lam = checked_qp(all_xi, all_alphas, 0.5, "joint_bundle_models")
        G = np.column_stack(all_xi)
        if guarded:
            offset = 0
            for i, alphas in enumerate(alpha_groups):
                ww = lam[offset : offset + len(alphas)]
                offset += len(alphas)
                if ww.sum() > 1e-14:
                    ww = ww / ww.sum()
                    g = np.column_stack(bundles[i]["xi"]) @ ww
                    bundles[i]["aggregate"] = (x_l.copy(), g, float(fx_l[i] - alphas @ ww))
        return -(G @ lam), float(all_alphas @ lam)

    def checked_joint_direction():
        try:
            return joint_direction(), None
        except QPFailure as exc:
            stop_history["failure"] = str(exc)
            return None, "qp_failure"
        except (WorkLimit, ValueError) as exc:
            return None, str(exc)

    while l < max_iter:
        if budget_exhausted():
            return finish("time_limit")

        d_i = np.zeros((K, n))
        for i in range(K):
            for _ in range(max_inner_iterations):
                if budget_exhausted():
                    return finish("time_limit")
                try:
                    alphas = errors(i)
                    lam = checked_qp(bundles[i]["xi"], alphas, u_weight[i])
                except QPFailure as exc:
                    stop_history["failure"] = str(exc)
                    return finish("qp_failure")
                except WorkLimit as exc:
                    return finish(str(exc))
                except ValueError as exc:
                    return finish(str(exc))

                sum_xi = np.zeros(n)
                for j_idx, val in enumerate(lam):
                    sum_xi += val * bundles[i]["xi"][j_idx]
                bundles[i]["aggregate"] = (x_l.copy(), sum_xi.copy(), float(fx_l[i] - alphas @ lam))

                d_ik = -(1.0 / u_weight[i]) * sum_xi
                v_ik = -((1.0 / u_weight[i]) * np.dot(sum_xi, sum_xi) + np.dot(alphas, lam))

                y_next = x_l + d_ik
                fy_next = f_exact(y_next)[i]

                if fy_next <= fx_l[i] + m_l * v_ik:
                    d_i[i] = d_ik
                    break

                xi_next = subgrad_exact(y_next)[i]
                bundles[i]["y"].append(y_next)
                bundles[i]["xi"].append(xi_next)
                bundles[i]["fy"].append(fy_next)
                trim_bundle(bundles[i])
                stop_history["inner_null_steps"] += 1
            else:
                stop_history["failed_objective"] = i
                if work.limit is not None and work.total >= work.limit:
                    return finish("total_step_budget")
                return finish("inner_bundle_budget")

        try:
            _, p_star = min_norm_convex_hull(d_i.T)
        except QPFailure as exc:
            stop_history["failure"] = str(exc)
            return finish("qp_failure")
        except WorkLimit as exc:
            return finish(str(exc))
        # Equation (7) already returns negative aggregate subgradients.  The
        # extra minus printed in Algorithm 1, Step 3 is retained only as an
        # explicit diagnostic mode for reproducing the null-step failure.
        d_l = -p_star if literal_step3_sign else p_star
        d_norm_sq = np.dot(d_l, d_l)
        direction_source = "individual_combination"
        joint_error = None

        while True:
            if budget_exhausted():
                return finish("time_limit")
            # Record the actual candidate, including updates from Step 6.
            stop_history["residual"].append(float(np.sqrt(d_norm_sq)))
            stop_history["stopping_details"] = dict(
                direction_source=direction_source,
                direction_norm=float(np.sqrt(d_norm_sq)),
                aggregate_error=joint_error,
                direction_tolerance=eps,
                model_error_tolerance=error_tol,
            )
            if np.sqrt(d_norm_sq) < eps:
                if not guarded:
                    return finish("stationary")
                if direction_source != "joint_bundle":
                    stop_history["joint_stop_checks"] += 1
                    result, failure = checked_joint_direction()
                    if failure:
                        return finish(failure)
                    d_l, joint_error = result
                    d_norm_sq = float(d_l @ d_l)
                    direction_source = "joint_bundle"
                    continue
                if joint_error <= error_tol:
                    return finish("stationary")

            if not work.try_step("common_descent_probes"):
                return finish("total_step_budget")
            fx_tau = f_exact(x_l + tau * d_l)
            if all(fx_tau[i] < fx_l[i] for i in range(K)):
                t = 1.0
                while t >= tau:
                    if budget_exhausted():
                        return finish("time_limit")
                    if not work.try_step("line_search_trials"):
                        return finish("total_step_budget")
                    fx_t = f_exact(x_l + t * d_l)
                    if all(fx_t[i] <= fx_l[i] - 1e-4 * t * d_norm_sq for i in range(K)):
                        break
                    t *= 0.5
                else:
                    t = tau

                x_l = x_l + t * d_l
                fx_l = f_exact(x_l)
                n_null = 0
                if guarded:
                    gx_l = subgrad_exact(x_l)
                    for i in range(K):
                        bundles[i]["center_cut"] = (x_l.copy(), gx_l[i].copy(), float(fx_l[i]))
                        bundles[i]["y"].append(x_l.copy())
                        bundles[i]["xi"].append(gx_l[i].copy())
                        bundles[i]["fy"].append(float(fx_l[i]))
                        trim_bundle(bundles[i])
                    stop_history["center_refreshes"] += 1
                stop_history["x_hist"].append(np.copy(x_l))
                stop_history["serious_steps"] += 1
                l += 1
                break

            if not work.try_step("common_null_trials"):
                return finish("total_step_budget")
            z = x_l + d_l
            fz = f_exact(z)
            gz = subgrad_exact(z)
            for i in range(K):
                bundles[i]["y"].append(z)
                bundles[i]["xi"].append(gz[i])
                bundles[i]["fy"].append(fz[i])
                trim_bundle(bundles[i])

            n_null += 1
            stop_history["null_steps"] += 1
            if n_null >= max_common_null_steps:
                if work.limit is not None and work.total >= work.limit:
                    return finish("total_step_budget")
                return finish("common_null_budget")
            if n_null > n_max:
                result, failure = checked_joint_direction()
                if failure:
                    return finish(failure)
                d_l, joint_error = result
                d_norm_sq = float(d_l @ d_l)
                direction_source = "joint_bundle"
            else:
                break

    return finish("max_serious_iterations")
