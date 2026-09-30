"""Compare smoothing exponents, fixed smoothing and curvature policies."""

from sapgm_benchmark.experiments.benchmark import RunConfig, run_suite


if __name__ == "__main__":
    rows = run_suite(
        "runs/parameter_sweep",
        numbers=[8, 32],
        methods=["back-1", "back-1.5", "back-2", "back-fixed", "back-monotone", "apgmo"],
        config=RunConfig(starts=2, max_iter=40, max_total_steps=100, time_limit=10),
    )
    for r in rows:
        print(r["number"], r["method"], r["status"], r.get("f"))
