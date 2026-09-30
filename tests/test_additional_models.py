import numpy as np
import pytest

from sapgm_benchmark.problems.clustering import make_problem, make_starts, solve_reference
from sapgm_benchmark.problems.scaled_sparse import create_scaled_sparse_problem


def test_clustering_gradient_and_dual_bound():
    p, labels, _, _ = make_problem(per_group=3, neighbors=2)
    x = make_starts(p)[0].ravel()
    d = np.random.default_rng(7).normal(size=x.size)
    eps = 1e-6
    finite_difference = (p.values(x + eps * d, 0.1) - p.values(x - eps * d, 0.1)) / (2 * eps)
    np.testing.assert_allclose(finite_difference, p.jacobian(x, 0.1) @ d, rtol=1e-5, atol=1e-7)
    u, _, info = solve_reference(p, 0.5, tol=1e-5, max_iter=2000)
    assert info["dual"] <= info["primal"] + 1e-10
    assert info["dual_feasibility_violation"] < 1e-10
    assert info["certified"]
    assert np.all(u >= p.lo) and np.all(u <= p.hi)


def test_scaled_sparse_exact_subgradients():
    p = create_scaled_sparse_problem(15, 4, starts=1)
    x = np.array([0.2, 0.3, -0.4, 0.7])
    d = np.array([1.0, -0.2, 0.5, 0.1])
    eps = 1e-7
    for f, g in zip(p["objective_functions"], p["subgradient_functions"]):
        assert (f(x + eps * d) - f(x - eps * d)) / (2 * eps) == pytest.approx(g(x) @ d, rel=1e-5)


def test_clustering_variants_agree_with_base_generator():
    from sapgm_benchmark.problems.clustering_variants import make_gaussian_problem, enclose_partitions

    p, *_ = make_problem(seed=42, per_group=3, neighbors=2)
    q, *_ = make_gaussian_problem(seed=42, counts=(3, 3, 3), neighbors=2)
    np.testing.assert_array_equal(p.X, q.X)
    np.testing.assert_array_equal(p.w, q.w)
    U = np.tile(p.mean, (p.n, 1))
    assert enclose_partitions(p, U, 0.5, 0.0)["all_partitions_fixed"]


def test_scalar_fista_quadratic_recurrence_and_failure_budget():
    from sapgm_benchmark.algorithms.fista import solve

    p = {
        "f_vec": lambda x, mu: np.repeat(0.5 * (x @ x), 2),
        "jac_f": lambda x, mu: np.stack([x, x]),
        "g_vec": lambda x: np.zeros(2),
        "prox_weighted_g": lambda x, step, weights: x,
    }
    x0 = np.array([1.0, 2.0])
    x, info = solve(x0, p, [0.5, 0.5], max_iter=5, epsilon=0, L_init=2)
    y, prev, t = x0.copy(), x0.copy(), 1.0
    for _ in range(5):
        xn = y / 2
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y, prev, t = xn + (t - 1) / tn * (xn - prev), xn, tn
    np.testing.assert_allclose(x, prev)
    x, info = solve(x0, p, [0.5, 0.5], L_init=1e-9, max_total_steps=1)
    assert info["termination"] == "total_step_budget"
    np.testing.assert_array_equal(x, x0)


def test_robust_image_gradient_and_smoothing():
    pytest.importorskip("pywt")
    pytest.importorskip("skimage")
    from sapgm_benchmark.problems.robust_image import build_problem

    p, data = build_problem(size=16, max_iter=1)
    x = p["initial_x"] + np.random.default_rng(2).normal(size=256) * 0.03
    d = np.random.default_rng(3).normal(size=256)
    eps = 1e-7
    fd = (p["f_vec"](x + eps * d, 0.2) - p["f_vec"](x - eps * d, 0.2)) / (2 * eps)
    np.testing.assert_allclose(fd, p["jac_f"](x, 0.2) @ d, rtol=1e-5, atol=1e-7)
    assert not np.allclose(p["f_vec"](x, 0.2), p["f_vec"](x, 0.02))
    assert data.source == "synthetic phantom"
