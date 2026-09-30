# Running and reporting comparisons

## Execution

Set BLAS thread counts before starting Python if reproducible timing is needed:

```powershell
# PowerShell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

```bash
# POSIX shells
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

```bash
sapgm-back run --all-problems --starts 200 --max-iter 10000 --max-total-steps 10000 --time-limit 120 --quality-check --output runs/full
sapgm-back profiles runs/full --output runs/full/figures
```

This is an explicitly requested full run and can take substantial time. The CLI
runs sequentially to keep timing interpretation simple. For parallel experiments,
partition problem IDs into separate output directories and record concurrency.

Each completed task is saved atomically. Repeat the same command to resume.
Configuration, software-source digest, dependency versions and thread settings
must match. A `.run.lock` prevents simultaneous writers. After a forced process
termination, remove that lock only after confirming that no process is using
the directory. Do not edit existing result records to change the protocol.

`protocol.json` records settings and source digest; `records/` contains one JSON
file per problem/start/method; `results.json` collects the completed matrix.
New experiments should use a new output directory.

## Quantities

- `native_success` requires a finite point and a successful native stopping status.
- `accepted_success` additionally requires the optional independent local
  stationarity witness. It is `null` when that check was not run.
- The independent witness is not a global optimality certificate. Failure to find
  a witness is inconclusive. Its cost appears under `quality`, separately from
  `solver_seconds`.
- `outer_iterations` counts accepted SAPGM updates or the baseline's outer loop.
- `total_steps` sums nonoverlapping algorithm-stage events, including model
  trials, null steps and line-search stages. These events do not have equal CPU
  cost across methods and are not primitive-operation counts.
- Oracle calls and numerical QP iterations are separate diagnostics. Optional
  `_simplex_qp.WORK_OBSERVER` instrumentation is process-local and should not be
  changed concurrently by threads.

Time limits are checked between algorithm operations. An individual library
operation can overshoot the requested wall-clock limit. Budget termination,
line-search failure and inner-solver failure remain visible as unsuccessful
statuses.

## Six performance profiles

The primary `experiments.profiles` module follows the public zfista conventions:

1. Build each method's nondominated returned front. The default includes finite
   returned points; `--front-policy native` or `accepted` restricts eligibility.
2. Build the nondominated union as the empirical reference. It is not a known
   true Pareto front. Do not normalize objectives or add a hypervolume margin.
3. Hypervolume uses `pymoo.Hypervolume(pf=reference)`, whose reference point is
   the coordinatewise maximum of the empirical reference.
4. Purity uses exact set intersection divided by the length of the reference
   array. Duplicate reference entries are retained to match this convention.
5. Gamma and Delta use coordinatewise gaps on the intersection with that
   reference. Zero/one-point intersections have infinite spread values.
   A coordinate with zero range contributes zero to Delta.
6. Time and iteration averages use native-success runs within each problem.
   No successes produces an infinite ratio, retained in the profile denominator.

The default iteration field is `outer_iterations`; use
`--iteration-field total_steps` for an explicitly labeled work-count comparison.
Hypervolume and purity ratios are best/value; the other ratios are value/best.
Zero ties receive ratio one, nonbest zero denominators give infinity, and missing
values are not winners. The ECDF is right-continuous, starts at ratio one, and
uses all common applicable problems as its denominator. Nonapplicable problems
are listed in the profile protocol. Comparing fewer methods changes the
empirical reference and may change front metrics.

The output includes a 3-by-2 figure in PDF/SVG/PNG, `metrics.csv` and
`profile_protocol.json`. The older `experiments.metrics` and spreadsheet runner
retain legacy metric definitions; do not mix them with this protocol.

## Packaging and sharing

Run the tests, static checks and release scan before creating a release. The scan
checks release-source paths and common credential/local-path patterns; manually
review the staged diff as well. Generated artifacts belong under ignored `runs/`.
The wheel contains executable packages; the source archive also contains docs,
examples and tests. No experiment output is needed to install the software.
