"""Checks of mathematical operators and failure/resume contracts."""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sapgm_benchmark.algorithms.validated import solve
from sapgm_benchmark.problems.image_tv import haar, unhaar, diff, adj, prox_image


def quadratic():
    return {
        "f_vec": lambda x, mu: np.repeat(0.5 * (x @ x), 2),
        "jac_f": lambda x, mu: np.array([x, x]),
        "g_vec": lambda x: np.zeros(2),
        "g_coeffs": np.zeros(2),
        "prox_wsum_g": lambda x, s: x,
    }


def test_operators_and_tv_prox_gap():
    rng = np.random.default_rng(2)
    u = rng.normal(size=(8, 8))
    q = rng.normal(size=(2, 8, 8))
    assert np.allclose(unhaar(haar(u)), u)
    assert np.allclose(np.sum(diff(u) * q), np.sum(u * adj(q)))
    p, diag = prox_image(u, 0.1, 0.2, tol=1e-9)
    objective = lambda v: (
        0.5 * np.sum((v - u) ** 2) + 0.1 * np.abs(haar(v)).sum() + 0.2 * np.abs(diff(v)).sum()
    )
    assert objective(p) < objective(u)
    assert diag["relative_gap"] <= 1e-9


def test_failed_line_search_does_not_move_point():
    x0 = np.array([1.0, 2.0])
    x, r = solve(x0, quadratic(), "SAPGM_OneProx", L_init=0.001, max_ls=1, max_iter=3)
    assert r["termination"] == "line_search_failed"
    assert r["iterations"] == 0
    assert np.array_equal(x, x0)


def test_backtracking_acceptance_and_joint_stop():
    x, r = solve(np.array([1.0, 2.0]), quadratic(), "SAPGM_Back", max_iter=1100, sigma=1)
    assert r["termination"] == "joint_tolerance"
    assert r["history"][-1]["mu"] < 0.001
    assert r["iterations"] >= 1001
    assert all(h["violation"] <= h["roundoff_slack"] for h in r["history"])
    assert all(h["dual_gap"] <= 1e-7 * h["dual_scale"] for h in r["history"])


def test_apg_matches_scalar_fista_recurrence():
    x0 = np.array([1.0, 2.0])
    p = quadratic()
    x, r = solve(x0, p, "APGMO", fixed_mu=1, L_init=2, max_iter=5, epsilon=0)
    xprev = x0.copy()
    y = x0.copy()
    t = 1.0
    for _ in range(5):
        xn = y / 2
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = xn + (t - 1) / tn * (xn - xprev)
        xprev = xn
        t = tn
    assert np.allclose(x, xprev)


def test_inner_failure_is_not_convergence():
    p = quadratic()

    def broken(x, s):
        raise RuntimeError("synthetic inner solver failure")

    p["prox_wsum_g"] = broken
    x0 = np.array([2.0, 3.0])
    x, r = solve(x0, p, "SAPGM_Back")
    assert r["termination"] == "inner_solver_failed"
    assert np.array_equal(x, x0)
    assert "synthetic" in r["failure"]["message"]


def test_three_objective_dual_retains_all_objectives():
    p = quadratic()
    p["f_vec"] = lambda x, mu: np.repeat(0.5 * (x @ x), 3)
    p["jac_f"] = lambda x, mu: np.tile(x, (3, 1))
    p["g_vec"] = lambda x: np.zeros(3)
    p["g_coeffs"] = np.zeros(3)
    x, r = solve(np.array([1.0, 2.0]), p, "SAPGM_Back", fixed_mu=1.0, L_init=2.0, max_iter=5)
    assert r["termination"] == "residual_tolerance"
    assert np.linalg.norm(x) < 1e-12
    assert all(len(h["dual_weights"]) == 3 for h in r["history"])
