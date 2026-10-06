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
        "shrink_factor",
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
    summary = commands.add_parser(
        "summarize", help="Summarize saved JSON/JSON.GZ records without running solvers"
    )
    summary.add_argument("source", type=Path)
    summary.add_argument("--output", type=Path, required=True)
    summary.add_argument("--family")
    summary.add_argument("--methods", nargs="+")
    summary.add_argument("--problems", type=int, nargs="+")
    summary.add_argument("--profiles", action="store_true")
    summary.add_argument("--images", action="store_true")
    summary.add_argument("--split", choices=["test", "tuning", "all"], default="test")
    summary.add_argument("--expected-iterations", type=int)
    profiles.add_argument("--layout", choices=["standard", "compact"], default="standard")
    summary.add_argument("--layout", choices=["standard", "compact"], default="compact")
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
        elif args.command == "summarize":
            from .experiments.summary import (
                load_records,
                select_records,
                summarize_records,
                summarize_images,
                export_profile_input,
            )

            rows = load_records(args.source)
            if args.images:
                if args.profiles or args.methods or args.problems:
                    raise ValueError("Image summaries do not support profile/method/problem options")
                if args.family:
                    rows = [row for row in rows if row["task"]["family"] == args.family]
                summarize_images(
                    rows, args.output, split=args.split, expected_iterations=args.expected_iterations
                )
            else:
                rows = select_records(rows, family=args.family, methods=args.methods, problems=args.problems)
                summarize_records(rows, args.output)
                if args.profiles:
                    from .experiments.profiles import plot_profiles

                    directory = export_profile_input(rows, args.output / "profile_input")
                    plot_profiles(directory, args.output / "profiles", layout=args.layout)
            print(f"Summarized saved records in {args.output}; no solver runs.")
        else:
            from .experiments.profiles import plot_profiles

            plot_profiles(
                args.run_directory,
                args.output,
                front_policy=args.front_policy,
                iteration_field=args.iteration_field,
                layout=args.layout,
            )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
