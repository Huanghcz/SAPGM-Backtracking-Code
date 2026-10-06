# Curvature reductions and saved-result summaries

## Two independent factors

`validated.solve(..., shrink_factor=0.5)` reduces the initial trial curvature by
50%; `shrink_factor=0.8` reduces it by 20%. `backtracking_factor=2` still doubles
rejected trials. When `shrink_factor` is omitted, its reciprocal-expansion
behavior is preserved for compatibility. The accepted-curvature momentum,
majorization checks, budgets and stopping rules are unchanged.

The CLI provides six explicit configurations, the cross product of
`back-{1,1.5,2}-rho{0.5,0.8}`. An explicit method suffix overrides `--sigma` and
`--shrink-factor`. These six and the three nonsmooth comparators form the default
comparison. Existing method names still work; `back --shrink-factor 0.8` accepts
an arbitrary smoothing exponent via `--sigma`.

A small installation check (run only when a new solve is intended):

```bash
sapgm-back run --problems 8 --methods back-1.5-rho0.5 back-1.5-rho0.8 esgdm mpb msgdb --starts 2 --max-iter 40 --max-total-steps 100 --quality-check --output runs/reductions
```

For fixed smoothing, the four configurations are `back-fixed-rho0.5`,
`back-fixed-rho0.8`, `back-fixed-monotone`, and `apgmo`. They share `--fixed-mu`,
`--l-init`, residual tolerance and matched starts. The nondecreasing control
never shrinks its initial trial.

## Aggregate existing data without running solvers

A source can be a run directory containing `results.json`, or a JSON/JSON.GZ
array of result records. Existing combined archives can be separated by their
`family` field. Each record keeps problem number, start, method, initial point,
termination status, native/verified outcomes, work counts and solver seconds.
No optimizer is called by either summary command.

```bash
sapgm-back summarize runs/reductions --output runs/reductions-summary --profiles
sapgm-back summarize combined-results.json.gz --family benchmark --output runs/benchmark-summary --profiles
sapgm-back summarize combined-results.json.gz --family fixed_smoothing --output runs/fixed-summary
```

`--methods` and `--problems` select explicit subsets. Different families cannot
be pooled. Duplicate records and unequal recorded initial points are rejected.
Missing methods/starts are rejected when exporting profiles.

Outputs:

- `summary.csv`: attempt/applicability/success counts and arithmetic means for
  all, native-success and verified-success subsets separately.
- `outcomes.csv`: every recorded termination category, including failures.
- `paired.csv`: comparisons on identical problem/start pairs and joint native
  or verified success. Both the ratio of means and mean/median individual ratios
  are reported as **B/A**, together with denominators and the count where B is lower.
- `summary.json`: the same results and explicit conventions.
- `profiles/`: optional six performance panels and their numeric source tables.

An unchecked outcome is not a verified success. A native-success mean and a
verified-success mean need not use the same samples. Time limits and failed
subproblems remain in outcome counts; their short exit times do not imply speed.

The compact three-by-two profile layout pairs dashed 50% and solid 20% curves
with the same color for each smoothing exponent. It uses linear ratio axes;
`--layout standard` retains the larger logarithmic-axis layout. Front metrics
continue to use all finite endpoints by default, and costs use native successes.
Undefined ratios remain in the common-problem denominator.

## Archived image task groups

Image records use a `task` object (`run_id`, `family`, `label`, `split`) and a
`rows` array of solver statistics. Summaries default to the test split. For
batch families, repeated starts are averaged within each condition before the
condition-level sample standard deviation is computed. Illustration families
report individual starts. Nonsmooth baseline oracle counts are not relabeled
as proximal evaluations.

```bash
sapgm-back summarize image-results.json --images --family standard_batch --output runs/standard-summary
sapgm-back summarize image-results.json --images --family robust_batch --output runs/robust-summary
sapgm-back summarize image-results.json --images --family nonzero_tv --expected-iterations 300 --output runs/tv-summary
```

`--expected-iterations` explicitly identifies budget-completed conditions;
without it completion is unknown. It never converts a fixed-iteration exit into
a convergence claim. All selected outcomes remain in the summary.

## Distinct legacy image policies

The checked `validated.solve` implementation has no initial-curvature floor.
Two older image interfaces remain explicitly separate:

- `algorithms.legacy_image.optimize_process`: two objectives, first trial
  `L_init`, subsequent trials `max(shrink_factor * L, L_init)`, expansion factor 2.
- `algorithms.legacy_tv.solve`: older nonzero-TV recurrence with no floor;
  choose `curvature_policy="decrease_then_increase"` and `shrink_factor=0.5` or
  `0.8`. Its default policy remains nondecreasing for compatibility.

These compatibility interfaces preserve their older stopping/history contracts;
they are not interchangeable with the checked solver's work accounting. The
problem dictionary, data realization, proximal tolerances and scalarization
weights must also match when reproducing a saved image run. Both legacy solvers
return the final iterate, independently of target-image quality.

Generated data, images, execution logs and result reports are excluded from the
repository. All examples generate their inputs or accept a user-supplied path.
