import numpy as np
import pytest

from test_validated_solver import quadratic
from sapgm_benchmark.algorithms.validated import solve
from sapgm_benchmark.algorithms.legacy_image import optimize_process
from sapgm_benchmark.algorithms.legacy_tv import solve as solve_tv
from sapgm_benchmark.experiments.benchmark import RunConfig, run_one
from sapgm_benchmark.problems.suite import create_suite


@pytest.mark.parametrize("rho", [0.5, 0.8])
def test_reduction_is_independent_of_expansion_and_preserves_energy_identity(rho):
    _, result = solve(
        np.array([1.0, 2.0]),
        quadratic(),
        "SAPGM_Back",
        fixed_mu=1,
        shrink_factor=rho,
        backtracking_factor=3,
        L_init=0.1,
        max_iter=5,
        epsilon=0,
    )
    assert result["shrink_factor"] == rho
    assert len(result["history"]) == 5
    for h in result["history"]:
        assert h["initial_trial_L"] == h["previous_L"] * rho
        assert h["L"] == pytest.approx(h["initial_trial_L"] * 3 ** (h["line_search_trials"] - 1))
        prev = h["previous_ell"] or h["previous_L"] / h["mu"]
        assert h["t"] * (h["t"] - 1) / h["ell"] == pytest.approx(h["previous_t"] ** 2 / prev)
        assert h["violation"] <= h["roundoff_slack"]


@pytest.mark.parametrize("rho", [0, -0.1, 1.01, np.inf, np.nan])
def test_invalid_reductions_rejected(rho):
    with pytest.raises(ValueError, match="shrink_factor"):
        solve(np.ones(2), quadratic(), "SAPGM_Back", shrink_factor=rho)
    with pytest.raises(ValueError, match="shrink_factor"):
        RunConfig(shrink_factor=rho)


def test_named_configuration_overrides_general_options():
    p = create_suite(starts=1)[7]
    row = run_one(
        p,
        p["initial_points"][0],
        "back-1.5-rho0.8",
        RunConfig(max_iter=3, max_total_steps=20, shrink_factor=0.3, sigma=1),
    )
    assert row["details"]["shrink_factor"] == 0.8
    assert row["details"]["backtracking_factor"] == 2
    assert row["details"]["final_mu"] == pytest.approx(3**-1.5)


@pytest.mark.parametrize("rho", [0.5, 0.8])
def test_legacy_image_floor_and_tv_no_floor_are_distinct(rho):
    p = dict(quadratic(), max_iter=4, epsilon=0)
    p["grad_f1"] = p["grad_f2"] = lambda x, mu: x
    _, iterations, _, _, _, image = optimize_process(np.ones(2), p, L_init=8, mu_power=0, shrink_factor=rho)
    assert iterations == 4 and image["L"] == [8.0] * 4
    _, tv = solve_tv(
        np.ones(2),
        p,
        "SAPGM_Back",
        fixed_mu=1,
        L_init=8,
        max_iter=4,
        epsilon=0,
        shrink_factor=rho,
        curvature_policy="decrease_then_increase",
    )
    assert tv["history"][0]["initial_trial_L"] == 8 * rho
    assert tv["history"][1]["initial_trial_L"] < 8 * rho
