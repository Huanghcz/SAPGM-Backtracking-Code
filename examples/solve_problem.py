"""Solve one classical problem with explicit work limits."""

from sapgm_benchmark.problems.suite import create_suite
from sapgm_benchmark.algorithms.validated import solve


def main():
    p = create_suite(starts=1)[7]
    x, info = solve(
        p["initial_points"][0], p, "SAPGM_Back", sigma=2, max_iter=100, max_total_steps=200, time_limit=20
    )
    print(p["name"])
    print("status:", info["termination"])
    print("objectives:", [f(x) for f in p["objective_functions"]])
    print("outer iterations:", info["iterations"], "total steps:", info["total_steps"])


if __name__ == "__main__":
    main()
