import numpy as np
import pytest
from pymoo.indicators.hv import Hypervolume

from sapgm_benchmark.experiments.profiles import nondominated, ratio, problem_metrics, profile_steps


def record(f, time=1.0, iterations=2, success=True):
    return dict(
        f=f,
        finite=True,
        applicable=True,
        solver_seconds=time,
        outer_iterations=iterations,
        total_steps=2 * iterations,
        native_success=success,
        accepted_success=None,
        quality=None,
    )


def test_known_hypervolume_and_nondominance():
    points = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    front = nondominated(points)
    assert len(front) == 2
    assert Hypervolume(ref_point=np.array([2.0, 2.0]))(front) == pytest.approx(3.0)


def test_zero_failure_and_nan_ratios():
    np.testing.assert_equal(ratio([0, 0, 2]), [1, 1, np.inf])
    np.testing.assert_equal(ratio([0, 2, 1], higher=True), [np.inf, 1, 2])
    np.testing.assert_equal(ratio([np.nan, 2, 4]), [np.inf, 1, 2])
    np.testing.assert_equal(ratio([np.inf, np.inf]), [np.inf, np.inf])


def test_front_duplicate_and_native_timing_conventions():
    a = [record([0.0, 1.0], time=2), record([1.0, 0.0], time=100, success=False)]
    b = [record([0.0, 1.0], time=4), record([0.5, 0.5], time=6)]
    m = problem_metrics({"a": a, "b": b})
    assert m["Time"] == {"a": 2.0, "b": 5.0}
    assert m["Purity"] == {"a": 0.5, "b": 0.5}  # four entries in empirical union
    assert m["Hypervolume"]["a"] == 0.0 and m["Hypervolume"]["b"] == pytest.approx(0.25)
    assert problem_metrics({"a": a}, front_policy="native")["Gamma"]["a"] == np.inf
    with pytest.raises(ValueError, match="quality-check"):
        problem_metrics({"a": a}, front_policy="accepted")


def test_ecdf_includes_ratio_one_and_failed_problems():
    x, y = profile_steps([1.0, 1.0, 2.0, np.inf], 4.0)
    np.testing.assert_equal(x, [1.0, 2.0, 4.0])
    np.testing.assert_equal(y, [0.5, 0.75, 0.75])
