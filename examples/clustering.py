"""Small convex clustering instance and a dual-certified reference point."""

from sapgm_benchmark.problems.clustering import make_problem, make_starts, solve_reference
from sapgm_benchmark.algorithms.validated import solve


def main():
    problem, _, _, _ = make_problem(per_group=4, neighbors=2)
    x0 = make_starts(problem)[0].ravel()
    x, info = solve(
        x0, problem.sapgm_interface(), "SAPGM_Back", sigma=2, max_iter=50, max_total_steps=100, time_limit=10
    )
    _, _, reference = solve_reference(problem, 0.5, max_iter=2000)
    print("SAPGM:", info["termination"], problem.values(x))
    print("Reference:", reference)


if __name__ == "__main__":
    main()
