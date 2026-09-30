"""Common terminal quality checks, separate from each solver's native status.

A verified small convex combination of exact subgradients sampled within an
epsilon ball is an (epsilon,delta)-stationarity witness. Not finding such a
witness is inconclusive, and it is not a global optimality certificate.
"""

import time
import numpy as np
from . import esgdm


def terminal_quality(x, problem, *, radius=1e-3, delta=1e-3, time_limit=5.0, max_steps=3000):
    started = time.perf_counter()
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        return dict(passed=False, status="nonfinite_point", seconds=0.0, total_steps=0)
    probe = dict(
        problem,
        max_iter=1,
        max_total_steps=max_steps,
        time_limit=time_limit,
        epsilon=delta,
        esgdm_probe_radius=radius,
        esgdm_armijo_c=0.25,
        esgdm_direction_budget=100,
        esgdm_subgradient_budget=100,
        record_iterates=False,
    )
    y, k, seconds, ef, eg, h = esgdm.optimize_process(x, probe)
    status = h["termination_reason"]
    passed = k == 0 and status == "tolerance"
    result = dict(
        passed=bool(passed),
        status=status,
        norm=float(h["residual"][0]) if h["residual"] else None,
        radius=radius,
        delta=delta,
        seconds=time.perf_counter() - started,
        total_steps=h["total_steps"],
        eval_f=ef,
        eval_subgradient=eg,
    )
    if k:
        funcs = problem["objective_functions"]
        decrease = np.array([f(x) - f(y) for f in funcs])
        result["verified_probe_step_decrease"] = decrease.tolist()
    if "distance_to_pareto_set" in problem:
        result["distance_to_known_set"] = float(problem["distance_to_pareto_set"](x))
    return result
