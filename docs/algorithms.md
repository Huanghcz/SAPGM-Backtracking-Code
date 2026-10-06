# Algorithms and interfaces

The primary solver is `sapgm_benchmark.algorithms.validated.solve(x0, problem,
method, **options)`, returning `(x, info)`. `info` contains native termination,
elapsed solver time, accepted outer iterations, trial work counts, oracle counts,
failure details and accepted-step history. An unsuccessful inner solve or failed
line search does not update the returned point.

## Methods

| CLI name | Implementation and convention |
| --- | --- |
| `back`, `back-1`, `back-1.5`, `back-2` | SAPGM-Back; mu(k) = (k+1)^(-sigma). `back` uses `--sigma`; suffixes set sigma explicitly. |
| `back-fixed` | SAPGM-Back with `--fixed-mu`. |
| `back-monotone` | SAPGM-Back with nondecreasing trial curvature and configurable sigma. |
| `apgmo` | FISTA momentum, multiobjective model offset and majorization backtracking; fixed smoothing. |
| `oneprox`, `oneprox-modified` | Additional SAPGM recurrences through the checked core. |
| `mpb` | Multiobjective proximal bundle method; zero locality for convex components and 0.5 otherwise. |
| `esgdm` | Enriched subgradient descent; checked convex-hull subproblems and Armijo decrease. |
| `msgdb` | Multiple subgradient descent bundle method; convex components only; center-based joint stopping. |

The default SAPGM-Back trial curvature is half the preceding accepted value;
rejected trials multiply it by two. `shrink_factor` independently controls the
initial multiplier (0.5 or 0.8); `backtracking_factor` controls enlargement.
Omitting `shrink_factor` preserves the reciprocal-expansion default. The effective curvature is L/mu, and momentum accounts for
changes in this curvature. Joint stopping requires both the proximal residual
and mu below epsilon. Fixed smoothing uses the residual alone.

For two objectives, the proximal model uses a scalar dual derivative solve;
larger objective counts use a simplex-constrained dual solve with an explicit
dual-gap check. The shared bundle QP solver checks its residual rather than
silently accepting an unsuccessful numerical optimizer.

The benchmark runner sets MPB's stopping tolerance to 1e-7, ESGDM's Armijo constant
to 0.25 and direction enrichment budget to 100, and MSGDB's direction/model-error
tolerances to 1e-4/1e-6. MSGDB uses a single minus sign for the descent direction;
the printed Algorithm 1 sign inconsistency and its numerical check are documented
in the implementation. These implementation choices must accompany comparisons.

See [the reduction guide](curvature-reductions.md) for the six named configurations,
fixed-smoothing controls and explicitly separate legacy image interfaces.

## Problem dictionary

- `f_vec(x, mu)`: smooth approximation, shape `(m,)`.
- `jac_f(x, mu)`: Jacobian, shape `(m, n)`.
- `g_vec(x)`: nonsmooth objective parts, shape `(m,)`.
- `prox_weighted_g(v, step, weights)`: prox of the weighted nonsmooth sum.
- Alternatively, `g_coeffs` and `prox_wsum_g(v, penalty)` for a shared regularizer.
- `objective_functions`: exact unsmoothed objectives for reporting.
- Baselines additionally need exact `subgradient_functions` and declared
  `convex_components`. `attach_exact_oracles` supplies these for the numbered suite.

Do not substitute independent component proximal maps for the proximal map of
their weighted sum. `image_tv.py` solves the joint Haar/TV prox with a checked
primal-dual gap. Clustering uses projection onto the data bounding box.

## Compatibility

`algorithms.fista.solve` provides scalar FISTA with explicit scalarization
weights and fixed smoothing for additional image comparisons. It returns the
final iterate; the target image is not used to select an iterate. A scalarized
run produces a single tradeoff point and is not a multiobjective front method.


`sapgm_backtracking.optimize_process` forwards to the checked core and returns
`(x, iterations, seconds, eval_f, eval_prox, history)`, retaining work budgets.
Older `sapgm_oneprox`, `sapgm_oneprox_modified`, `sapgm_shared_multi` and
`steepest_descent` entry points remain available for existing callers. Their
legacy stopping/history contracts differ; new comparisons should use the primary
solver or CLI. `nonsmooth_benchmark` preserves the older import namespace.
