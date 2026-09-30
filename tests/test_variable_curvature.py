import numpy as np
import pytest
from test_validated_solver import quadratic
from sapgm_benchmark.algorithms.validated import solve
from sapgm_benchmark.problems.image_tv import build, haar, unhaar, diff


def test_lower_trial_and_failed_trial_increase():
    _, r = solve(
        np.array([1.0, 2.0]),
        quadratic(),
        "SAPGM_Back",
        fixed_mu=1.0,
        L_init=0.25,
        max_iter=5,
        epsilon=0,
        curvature_policy="decrease_then_increase",
    )
    assert len(r["history"]) == 5
    h = r["history"][0]
    assert h["initial_trial_L"] == 0.125 and h["L"] == 1.0
    assert h["line_search_trials"] == 4
    for h in r["history"]:
        assert h["initial_trial_L"] == h["previous_L"] / 2
        assert h["L"] == h["initial_trial_L"] * 2 ** (h["line_search_trials"] - 1)
        prev = h["previous_ell"] or h["previous_L"] / h["mu"]
        assert np.isclose(h["t"] * (h["t"] - 1) / h["ell"], h["previous_t"] ** 2 / prev)
        assert h["violation"] <= h["roundoff_slack"]


def test_accepted_curvature_can_decrease_and_legacy_remains_available():
    args = dict(fixed_mu=1.0, L_init=16.0, max_iter=3, epsilon=0)
    _, old = solve(np.array([1.0, 2.0]), quadratic(), "SAPGM_Back", curvature_policy="nondecreasing", **args)
    _, new = solve(
        np.array([1.0, 2.0]), quadratic(), "SAPGM_Back", curvature_policy="decrease_then_increase", **args
    )
    assert [h["L"] for h in old["history"]] == [16.0, 16.0, 16.0]
    assert [h["L"] for h in new["history"]] == [8.0, 4.0, 2.0]


def test_image_objectives_gradient_and_mu_independence(tmp_path):
    from PIL import Image

    path = tmp_path / "target.png"
    Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).save(path)
    x, p, target, obs, stats = build(path, noise=0.01, size=16)
    rng = np.random.default_rng(4)
    x = x + rng.normal(size=x.shape) * 0.1
    direction = rng.normal(size=x.shape)
    direction /= np.linalg.norm(direction)
    eps = 1e-5
    fd = (p["f_vec"](x + eps * direction, 0.1) - p["f_vec"](x - eps * direction, 0.1)) / (2 * eps)
    assert np.allclose(fd, p["jac_f"](x, 0.1) @ direction, rtol=1e-6, atol=1e-7)
    assert np.array_equal(p["f_vec"](x, 0.1), p["f_vec"](x, 1.0))
    assert np.allclose(
        p["g_vec"](x), [0.001 * np.abs(x).sum(), 0.005 * np.abs(diff(unhaar(x.reshape(16, 16)))).sum()]
    )
    assert np.allclose([p["f11"](x), p["f22"](x)], p["f_vec"](x, 1) + p["g_vec"](x))
    y = p["prox_weighted_g"](x, 1.0, np.array([0.5, 0.5]))
    objective = lambda z: 0.5 * np.sum((z - x) ** 2) + np.array([0.5, 0.5]) @ p["g_vec"](z)
    assert objective(y) <= objective(x)
    assert stats["prox_relative_gap_max"] <= 1e-9


def test_default_policy_and_invalid_parameters():
    _, result = solve(
        np.array([1.0, 2.0]), quadratic(), "SAPGM_Back", fixed_mu=1.0, L_init=16.0, max_iter=3, epsilon=0
    )
    assert [h["L"] for h in result["history"]] == [8.0, 4.0, 2.0]
    for kwargs in ({"fixed_mu": 0}, {"sigma": -1}, {"max_ls": 0}, {"dual_tol": 0}):
        with pytest.raises(ValueError):
            solve(np.ones(2), quadratic(), "SAPGM_Back", **kwargs)
    with pytest.raises(ValueError, match="Unknown method"):
        solve(np.ones(2), quadratic(), "missing")
