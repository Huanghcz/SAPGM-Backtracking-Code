# SAPGM-Backtracking-Code

Python implementations of smoothing accelerated proximal-gradient methods with
backtracking for nonsmooth multiobjective optimization.

[中文说明](README.zh-CN.md) · [Algorithms](docs/algorithms.md) ·
[Problems](docs/problems.md) · [Reproducibility](docs/reproducibility.md)

## Included

- SAPGM-Back with independent 50%/20% curvature reductions, configurable smoothing decay and fixed smoothing.
- Checked APGMO, MPB, ESGDM and MSGDB comparison implementations.
- Scalar FISTA with explicit objective weights for image comparisons.
- Additional OneProx variants and a smoothing steepest-descent implementation.
- 34 numbered problems: classical, learning, sparse and three-objective composite problems.
- Configurable matrix problems, convex clustering, and two image-restoration models.
- Matched-start runs, resumable JSON records, six performance profiles and regression tests.

## Install

Requires Python 3.10 or later. From a checkout:

```bash
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -e ".[dev,image,legacy]"
```

Use `python -m pip install .` for the main solvers, suite and plotting tools.
The `image` extra supports robust restoration; `legacy` supports the older Excel runner.

## Quick start

```bash
sapgm-back list
sapgm-back run --problems 8 --methods back-2 mpb esgdm msgdb --starts 2 --max-iter 40 --max-total-steps 100 --output runs/quickstart
sapgm-back profiles runs/quickstart --output runs/quickstart/figures
python examples/solve_problem.py
```

The short run checks the installation; its budget is intentionally small and may
end before convergence. A finite returned point is not automatically a successful solve.

Python interface:

```python
from sapgm_benchmark.problems.suite import create_suite
from sapgm_benchmark.algorithms.validated import solve

problem = create_suite(starts=1)[7]
x, info = solve(
    problem["initial_points"][0], problem, "SAPGM_Back", sigma=2, max_iter=3000, max_total_steps=10000
)
print(info["termination"], info["iterations"], info["total_steps"])
```

## Curvature reductions and existing results

The default comparison includes both reduction strategies at each smoothing
exponent. Explicit names such as `back-1.5-rho0.5` and `back-1.5-rho0.8` keep them
in the same matched-start run. `--shrink-factor` controls the initial reduction
independently of the trial expansion factor.

Summarize already saved data without invoking a solver:

```bash
sapgm-back summarize runs/quickstart --output runs/summary --profiles
```

JSON.GZ archives, family selection, joint-success iteration/time comparisons,
and condition-level image summaries are supported. See
[curvature reductions and summaries](docs/curvature-reductions.md) for all options
and the separate legacy image policies.

## Layout

```text
src/sapgm_benchmark/       Solvers, problem generators and experiment utilities
src/nonsmooth_benchmark/   Compatibility imports
examples/                 Small, self-contained demonstrations
tests/                    Numerical and runner regression tests
docs/                     Interfaces, assumptions and execution instructions
tools/                    Release-content checks
.github/workflows/        Cross-platform test and package-build configuration
```

Run `python -m pytest -q`, `python -m ruff check .`, and `python tools/check_release.py`
before packaging with `python -m build`.
See [local validation](docs/validation.md) for the tested environment.

## Reporting results

Report the software version or commit, command, random-data generator, seeds,
stopping rules, start count, hardware and BLAS thread settings. Native termination,
independent stationarity checks, outer iterations and algorithm-stage work counts
are distinct quantities; see [reproducibility](docs/reproducibility.md).
MSGDB is restricted to problems whose components are declared convex.

All examples generate their data locally. Generated runs and figures are ignored
by Git and excluded from release packages. No hosted results are required.

## Attribution and license

MIT; see [LICENSE](LICENSE). Public method references and third-party notices are
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
To reference the software, cite this repository's actual URL together with a
release tag or commit. A persistent archive DOI can be added after publication.
