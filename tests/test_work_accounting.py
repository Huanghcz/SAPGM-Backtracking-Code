import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sapgm_benchmark.algorithms import mpb, msgdb, esgdm, validated
from sapgm_benchmark.problems import create_test_problems
from sapgm_benchmark.problems.benchmark_oracles import attach_exact_oracles


def problem():
    p = create_test_problems(seed=42)[7]
    attach_exact_oracles(p)
    p.update(
        max_iter=30,
        time_limit=0,
        epsilon=1e-3,
        record_iterates=False,
        bundle_direction_bias=0.0,
        msgdb_tolerance=1e-3,
        esgdm_armijo_c=0.25,
    )
    return p


@pytest.mark.parametrize("module", [mpb, msgdb, esgdm])
def test_budget_stops_without_unchecked_update(module):
    p = problem()
    p["max_total_steps"] = 1
    x0 = np.array([-3.0, -3.0])
    x, k, elapsed, _, _, info = module.optimize_process(x0, p)
    assert info["total_steps"] == 1
    assert info.get("status", info.get("termination_reason")) == "total_step_budget"
    assert np.isfinite(x).all() and elapsed > 0
    assert k <= 1


def test_sapgm_failed_curvature_trials_are_counted():
    p = problem()
    x0 = np.array([-3.0, -3.0])
    x, info = validated.solve(x0, p, "SAPGM_Back", sigma=2, max_iter=30, L_init=1e-8, max_total_steps=2)
    assert info["termination"] == "total_step_budget"
    assert info["total_steps"] == 2
    assert info["iterations"] == 0
    np.testing.assert_array_equal(x, x0)


def test_msgdb_null_steps_are_in_primary_total():
    p = problem()
    _, k, _, _, _, info = msgdb.optimize_process(np.array([-3.0, -3.0]), p)
    assert info["inner_null_steps"] > 0
    assert info["step_counts"]["individual_bundle_trials"] >= info["inner_null_steps"]
    assert info["total_steps"] > k + info["inner_null_steps"]
