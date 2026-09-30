from __future__ import annotations

import unittest

import numpy as np

from sapgm_benchmark.algorithms.msgdb import optimize_process


def quadratic_problem(*, literal_sign: bool = False) -> dict:
    def f(x: np.ndarray) -> float:
        return 0.5 * float(np.dot(x, x))

    def grad(x: np.ndarray, _mu: float) -> np.ndarray:
        return np.asarray(x, dtype=float)

    return {
        "f11": f,
        "f22": f,
        "grad_f1": grad,
        "grad_f2": grad,
        "g_coeffs": np.zeros(2),
        "max_iter": 20,
        "time_limit": 5.0,
        "msgdb_tolerance": 1e-6,
        "msgdb_n_max": 100,
        "msgdb_max_common_null_steps": 3,
        "msgdb_literal_step3_sign": literal_sign,
    }


class TestMsgdbNullStepRegression(unittest.TestCase):
    def test_corrected_single_minus_takes_serious_steps(self) -> None:
        _, _, _, _, _, history = optimize_process(np.array([2.0, -1.0]), quadratic_problem())

        self.assertNotEqual(history["status"], "common_null_budget")
        self.assertGreater(history["serious_steps"], 0)
        self.assertEqual(history["direction_convention"], "corrected-single-minus")

    def test_paper_literal_extra_minus_reproduces_null_cycle(self) -> None:
        _, _, _, _, _, history = optimize_process(
            np.array([2.0, -1.0]),
            quadratic_problem(literal_sign=True),
        )

        self.assertEqual(history["status"], "common_null_budget")
        self.assertEqual(history["serious_steps"], 0)
        self.assertEqual(history["null_steps"], 3)

    def test_inner_bundle_has_independent_budget(self) -> None:
        problem = quadratic_problem()
        problem["f11"] = problem["f22"] = lambda x: 50.0 * float(x @ x)
        problem["grad_f1"] = problem["grad_f2"] = lambda x, _mu: 100.0 * x
        problem["msgdb_max_inner_iterations"] = 1

        _, _, _, _, _, history = optimize_process(np.array([-2.0, -1.0]), problem)

        self.assertEqual(history["status"], "inner_bundle_budget")
        self.assertLessEqual(history["inner_null_steps"], 4)


if __name__ == "__main__":
    unittest.main()
