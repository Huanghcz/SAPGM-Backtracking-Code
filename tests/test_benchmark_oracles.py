import unittest
import numpy as np
from sapgm_benchmark.problems import create_test_problems, create_ce_composite_3_problems
from sapgm_benchmark.problems.benchmark_oracles import attach_exact_oracles
from sapgm_benchmark.algorithms import mpb


class OraclesTest(unittest.TestCase):
    def test_directional_derivatives_away_from_kinks(self):
        rng = np.random.default_rng(123)
        for p in create_test_problems(seed=42) + create_ce_composite_3_problems(n_starts=3, seed=42):
            attach_exact_oracles(p)
            x = np.asarray(p["initial_points"][-1]) + rng.normal(0, 0.013, len(p["initial_points"][-1]))
            direction = rng.normal(size=len(x))
            direction /= np.linalg.norm(direction)
            h = 1e-6
            for f, g in zip(p["objective_functions"], p["subgradient_functions"]):
                numeric = (f(x + h * direction) - f(x - h * direction)) / (2 * h)
                self.assertAlmostEqual(
                    float(g(x) @ direction), float(numeric), delta=2e-3 * max(1, abs(numeric)), msg=p["name"]
                )

    def test_mpb_three_objective_reaches_known_set(self):
        p = attach_exact_oracles(create_ce_composite_3_problems(n_starts=16, seed=42)[0])
        p.update(max_iter=500, time_limit=10)
        for x0 in [np.array([2.0, 2.0]), np.array([-2.0, -2.0]), np.array([2.0, -2.0])]:
            x, k, sec, ev, sg, h = mpb.optimize_process(x0, p)
            self.assertLess(p["distance_to_pareto_set"](x), 0.02)
            self.assertEqual(h["status"], "stationary")


if __name__ == "__main__":
    unittest.main()
