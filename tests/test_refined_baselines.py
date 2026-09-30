import numpy as np
from sapgm_benchmark.algorithms import msgdb, mpb
from sapgm_benchmark.algorithms.quality import terminal_quality
from sapgm_benchmark.problems import create_test_problems
from sapgm_benchmark.problems.benchmark_oracles import attach_exact_oracles


def problem(number):
    p = attach_exact_oracles(create_test_problems(seed=42)[number - 1])
    p.update(max_iter=10000, max_total_steps=10000, time_limit=20, msgdb_tolerance=1e-4, mpb_tol=1e-5)
    return p


def test_msgdb_cancellation_is_not_final_stationarity():
    p = problem(15)
    x, k, _, _, _, h = msgdb.optimize_process(p["initial_points"][7], p)
    assert h["status"] == "stationary"
    assert h["stopping_details"]["direction_source"] == "joint_bundle"
    assert h["stopping_details"]["aggregate_error"] <= 1e-6
    assert terminal_quality(x, p)["passed"]
    assert h["center_refreshes"] == h["serious_steps"] == k
    assert h["residual"][-1] == h["stopping_details"]["direction_norm"]


def test_mpb_locality_tracks_component_convexity():
    p = problem(1)
    _, _, _, _, _, h = mpb.optimize_process(p["initial_points"][7], p)
    assert h["locality"] == [0.0, 0.0]
    p = problem(16)
    p.update(max_total_steps=1)
    _, _, _, _, _, h = mpb.optimize_process(p["initial_points"][7], p)
    assert h["locality"] == [0.5, 0.0]


def test_common_quality_does_not_accept_known_dominated_point():
    p = problem(15)
    q = terminal_quality(np.array([-0.7963917844110383, 0.32130740365354515]), p)
    assert not q["passed"]
    assert min(q["verified_probe_step_decrease"]) > 0.2


def test_nonfinite_quality_point_is_rejected():
    assert not terminal_quality(np.array([np.nan]), {})["passed"]
