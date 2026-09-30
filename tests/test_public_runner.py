from dataclasses import replace
import json

import numpy as np
import pytest

from sapgm_benchmark.algorithms.sapgm_backtracking import optimize_process
from sapgm_benchmark.experiments.benchmark import METHODS, RunConfig, run_one, run_suite
from sapgm_benchmark.problems.suite import create_suite


@pytest.fixture(scope="module")
def suite():
    return create_suite(starts=2)


def test_suite_dimensions_and_exact_values(suite):
    assert len(suite) == 34
    for number, p in enumerate(suite, 1):
        x = p["initial_points"][0]
        values = np.array([f(x) for f in p["objective_functions"]])
        assert p["number"] == number and values.shape == (3 if number >= 32 else 2,)
        assert p["jac_f"](x, 0.1).shape == (len(values), len(x))
        assert np.isfinite(values).all()
        assert np.isfinite([g(x) for g in p["subgradient_functions"]]).all()


def test_reference_generator_preserves_start_prefix_and_global_rng(suite):
    before = np.random.get_state()
    again = create_suite(starts=1)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    for p, q in zip(suite, again):
        np.testing.assert_array_equal(p["initial_points"][:1], q["initial_points"])
        x = q["initial_points"][0]
        np.testing.assert_array_equal(p["f_vec"](x, 0.1), q["f_vec"](x, 0.1))


@pytest.mark.parametrize("method", METHODS)
def test_all_primary_methods_respect_work_budget(method, suite):
    p = suite[7]
    r = run_one(p, p["initial_points"][0], method, RunConfig(max_iter=3, max_total_steps=5, time_limit=10))
    assert r["total_steps"] == sum(r["step_counts"].values()) <= 5
    assert r["outer_iterations"] <= 3
    assert r["accepted_success"] is None
    if r["status"] in ("total_step_budget", "max_iter", "max_iterations", "line_search_failed"):
        assert not r["native_success"]
    json.dumps(r, allow_nan=False)


def test_public_adapter_forwards_budget(suite):
    p = dict(suite[7], max_total_steps=1, max_iter=100)
    x0 = np.array([-3.0, -3.0])
    x, iterations, _, _, _, history = optimize_process(x0, p, L_init=1e-8)
    assert history["status"] == "total_step_budget"
    assert history["total_steps"] == 1 and iterations == 0
    np.testing.assert_array_equal(x, x0)


def test_msgdb_nonconvex_is_explicitly_inapplicable(suite):
    p = suite[15]
    r = run_one(p, p["initial_points"][0], "msgdb")
    assert not r["applicable"] and not r["native_success"]


def test_resume_and_configuration_guard(tmp_path):
    config = RunConfig(starts=1, max_iter=1, max_total_steps=2, time_limit=10)
    first = run_suite(tmp_path, [8], ["back-2"], config)
    record = next((tmp_path / "records").glob("*.json"))
    content, modified = record.read_bytes(), record.stat().st_mtime_ns
    assert run_suite(tmp_path, [8], ["back-2"], config) == first
    assert record.read_bytes() == content and record.stat().st_mtime_ns == modified
    with pytest.raises(ValueError, match="changed"):
        run_suite(tmp_path, [8], ["back-2"], replace(config, max_iter=2))
    assert not (tmp_path / ".run.lock").exists()


def test_existing_lock_is_preserved(tmp_path):
    lock = tmp_path / ".run.lock"
    lock.write_text("another process", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_suite(tmp_path)
    assert lock.read_text(encoding="utf-8") == "another process"
