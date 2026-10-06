# Local validation

## Version 1.1.0

- 89 pytest cases passed, including independent reduction/expansion controls,
  fixed-smoothing configurations, distinct legacy curvature policies and
  solver-free record summaries.
- Aggregate and image summaries were cross-checked against existing saved
  records; all six profile metrics agreed with the reference calculations.
- Formatting, static checks and release-content scanning passed.
- No full benchmark or image experiment was rerun for this code update.

## Version 1.0.0 baseline validation

Validated on Windows x64 with CPython 3.12.14, NumPy 2.5.3, SciPy 1.18.1,
pymoo 0.6.2 and Matplotlib 3.11.2. The exact installed dependency versions are
recorded in `requirements-tested.txt`, which is a constraint file for this
Python 3.12 environment, not a universal lock file for every supported Python.

- 65 pytest cases passed, covering numerical operators, dual residuals, bundle
  stopping, line searches, work budgets, problem generators, resume guards and
  performance metrics.
- Static undefined-name/syntax checks and `pip check` passed.
- All six example scripts completed with their default small budgets.
- The CLI listed all 34 problems, completed and resumed a 48-task matched-start
  smoke run across classical, learning, sparse and three-objective families, and
  exported all six performance panels in PDF, SVG and PNG.

These are software validation checks, not a comparison of algorithm rankings.
Small-budget examples need not converge. The GitHub Actions workflow is configured
for Windows and Ubuntu on Python 3.10/3.12; hosted CI results become available only
after the repository is pushed and the workflow runs.
