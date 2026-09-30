import unittest
import numpy as np
from sapgm_benchmark.algorithms import msgdb, mpb, esgdm
from sapgm_benchmark.algorithms._simplex_qp import solve_simplex, QPFailure
from sapgm_benchmark.problems import create_test_problems
from sapgm_benchmark.problems.benchmark_oracles import attach_exact_oracles


class BaselineCertificates(unittest.TestCase):
    def test_msgdb_example_3_2_direction(self):
        result = solve_simplex(np.array([[-3.0, -1.0], [-1.0, -3.0]]))
        np.testing.assert_allclose(result.aggregate, [-2.0, -2.0], atol=1e-10)

    def test_qp_known_zero_and_offsets(self):
        G = np.array([[1.0, -1.0, 0.0], [0.0, 0.0, 10.0]])
        result = solve_simplex(G, [0.0, 0.0, 1.0])
        self.assertLess(np.linalg.norm(result.aggregate), 1e-8)
        self.assertLess(result.gap, 1e-9)
        with self.assertRaises(QPFailure):
            solve_simplex(np.array([[np.nan]]))

    def test_msgdb_convex_false_zero_iteration_regression(self):
        problems = create_test_problems(seed=42)
        for number in [8, 15]:
            p = attach_exact_oracles(problems[number - 1])
            p.update(max_iter=100, time_limit=10, record_iterates=True)
            x, k, sec, ev, sg, h = msgdb.optimize_process(np.array([-3.0, -3.0]), p)
            self.assertFalse(k == 0 and h["status"] == "stationary", str((number, h)))
            self.assertGreater(k, 0, str((number, h)))
            for a, b in zip(h["x_hist"], h["x_hist"][1:]):
                fa = np.array([f(a) for f in p["objective_functions"]])
                fb = np.array([f(b) for f in p["objective_functions"]])
                self.assertTrue(np.all(fb <= fa + 1e-10))

    def test_esgdm_unverified_direction_is_never_used(self):
        p = dict(
            objective_functions=[lambda x: abs(x[0])],
            subgradient_functions=[lambda x: np.sign(x)],
            esgdm_direction_budget=1,
            max_iter=10,
            epsilon=1e-6,
            esgdm_probe_radius=0.001,
        )
        x, k, _, _, _, h = esgdm.optimize_process(np.array([1e-5]), p)
        self.assertEqual(h["termination_reason"], "direction_enrichment_budget")
        self.assertEqual(k, 0)
        np.testing.assert_array_equal(x, [1e-5])

    def test_msgdb_aggregate_survives_long_null_sequence(self):
        p = attach_exact_oracles(create_test_problems(seed=42)[0])
        p.update(max_iter=100, time_limit=15)
        x, k, _, _, _, h = msgdb.optimize_process(p["initial_points"][39], p)
        self.assertGreater(h["inner_null_steps"], 25)
        self.assertGreater(k, 0)
        self.assertNotEqual(h["status"], "qp_failure")

    def test_zero_gradient_mpb(self):
        p = dict(
            objective_functions=[lambda x: float(x @ x)], subgradient_functions=[lambda x: 2 * x], max_iter=10
        )
        _, k, _, _, _, h = mpb.optimize_process(np.zeros(2), p)
        self.assertEqual(h["status"], "stationary")
        self.assertEqual(k, 0)


if __name__ == "__main__":
    unittest.main()
