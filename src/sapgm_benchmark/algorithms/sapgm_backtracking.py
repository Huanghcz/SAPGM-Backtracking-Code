"""Compatibility adapter to the checked SAPGM-Back solver."""

from __future__ import annotations

import numpy as np

from .validated import solve


def optimize_process(x0, problem, L_init=1e-2, mu_power=2):
    """Return the conventional six-tuple while retaining solver diagnostics."""
    p = problem.copy()
    if "jac_f" not in p:
        m = len(p["g_vec"](np.asarray(x0)))
        p["jac_f"] = lambda x, mu: np.stack([p[f"grad_f{i}"](x, mu) for i in range(1, m + 1)])
    x, info = solve(
        x0,
        p,
        "SAPGM_Back",
        sigma=mu_power,
        fixed_mu=p.get("fixed_mu"),
        L_init=L_init,
        max_iter=int(p.get("max_iter", 500)),
        epsilon=float(p.get("epsilon", 1e-3)),
        dual_tol=float(p.get("dual_tol", 1e-7)),
        max_ls=int(p.get("max_backtracks", 80)),
        time_limit=p.get("time_limit"),
        curvature_policy=p.get("curvature_policy", "decrease_then_increase"),
        backtracking_factor=float(p.get("backtracking_factor", 2.0)),
        max_total_steps=p.get("max_total_steps"),
        shrink_factor=p.get("shrink_factor"),
    )
    rows = info["history"]
    history = {key: [r[key] for r in rows] for key in ["residual", "mu", "L", "ell"]}
    history.update({key: value for key, value in info.items() if key != "history"})
    history.update(
        status=info["termination"],
        termination_reason=info["termination"],
        backtracks=[r["line_search_trials"] for r in rows],
        validated_history=rows,
        x_hist=[np.asarray(x0).copy(), x.copy()],
    )
    return x, info["iterations"], info["seconds"], info["eval_f"], info["eval_prox"], history
