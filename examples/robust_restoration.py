"""Requires the image extra; the default target is generated without downloads."""

import numpy as np

from sapgm_benchmark.algorithms.validated import solve
from sapgm_benchmark.problems.robust_image import build_problem


if __name__ == "__main__":
    p, _ = build_problem(size=16, max_iter=20)
    p["jac_f"] = lambda x, mu: np.stack([p["grad_f1"](x, mu), p["grad_f2"](x, mu)])
    for rho in [0.5, 0.8]:
        x, info = solve(
            p["initial_x"],
            p,
            "SAPGM_Back",
            sigma=2,
            max_iter=20,
            max_total_steps=50,
            time_limit=10,
            shrink_factor=rho,
        )
        print(f"SAPGM rho={rho}", info["termination"], [p["f11"](x), p["f22"](x)])
