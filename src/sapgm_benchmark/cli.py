"""Command-line entry points for controlled benchmark runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .experiments.benchmark import DEFAULT_METHODS, METHODS, RunConfig, run_suite
from .problems.suite import create_suite


def main(argv=None):
    parser = argparse.ArgumentParser(description="SAPGM-Back benchmark tools")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List the 34 numbered problems")
    run = commands.add_parser("run", help="Run or resume a matched-start comparison")
    run.add_argument("--problems", type=int, nargs="+", default=[8])
    run.add_argument("--all-problems", action="store_true")
    run.add_argument("--methods", choices=METHODS, nargs="+", default=list(DEFAULT_METHODS))
    run.add_argument("--output", type=Path, required=True)
    for name in ("seed", "starts", "max_iter", "max_total_steps", "max_ls"):
        run.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(RunConfig(), name))
    for name in (
        "time_limit",
        "epsilon",
        "sigma",
        "fixed_mu",
        "L_init",
        "dual_tol",
        "backtracking_factor",
        "quality_time_limit",
    ):
        run.add_argument(
            "--" + name.replace("_", "-").lower(), dest=name, type=float, default=getattr(RunConfig(), name)
        )
    run.add_argument("--learning", choices=["reference", "conditioned"], default="reference")
    run.add_argument("--quality-check", action="store_true")
    profiles = commands.add_parser("profiles", help="Plot six problem-level performance profiles")
    profiles.add_argument("run_directory", type=Path)
    profiles.add_argument("--output", type=Path, required=True)
    profiles.add_argument("--front-policy", choices=["finite", "native", "accepted"], default="finite")
    profiles.add_argument(
        "--iteration-field", choices=["outer_iterations", "total_steps"], default="outer_iterations"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            for p in create_suite(starts=1):
                print(f"{p['number']:02d}  {p['name']}  [{p['group']}] n={p['initial_points'].shape[1]}")
        elif args.command == "run":
            config = RunConfig(**{k: getattr(args, k) for k in RunConfig.__dataclass_fields__})
            rows = run_suite(
                args.output,
                range(1, 35) if args.all_problems else args.problems,
                args.methods,
                config,
                progress=lambda r: print(
                    f"p{r['number']:02d} start={r['start']} {r['method']}: {r['status']}", flush=True
                ),
            )
            print(f"Saved {len(rows)} records; {sum(r['native_success'] for r in rows)} native successes.")
        else:
            from .experiments.profiles import plot_profiles

            plot_profiles(
                args.run_directory,
                args.output,
                front_policy=args.front_policy,
                iteration_field=args.iteration_field,
            )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
