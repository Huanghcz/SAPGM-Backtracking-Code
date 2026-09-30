from sapgm_benchmark.cli import build_arg_parser, main
from sapgm_benchmark.experiments.runner import run_benchmark as run_all_problems

__all__ = ["build_arg_parser", "main", "run_all_problems"]


if __name__ == "__main__":
    raise SystemExit(main())
