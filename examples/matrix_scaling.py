"""Start with a small matrix; larger dimensions are explicit command options."""

import argparse

from sapgm_benchmark.problems.scaled_sparse import create_scaled_sparse_problem
from sapgm_benchmark.experiments.benchmark import RunConfig, run_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--variables", type=int, default=20)
    parser.add_argument("--max-total-steps", type=int, default=50)
    args = parser.parse_args()
    p = create_scaled_sparse_problem(args.samples, args.variables, starts=1)
    config = RunConfig(max_iter=20, max_total_steps=args.max_total_steps, time_limit=10)
    for method in ("back-2", "mpb", "esgdm", "msgdb"):
        r = run_one(p, p["initial_points"][0], method, config)
        print(method, r["status"], r["total_steps"], r["f"])


if __name__ == "__main__":
    main()
