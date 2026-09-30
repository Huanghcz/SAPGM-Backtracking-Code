# Problem collections

`create_suite(seed=42, starts=2, learning="reference")` returns these stable IDs:

| IDs | Count | Family |
| --- | --- | --- |
| 1–18 | 18 | Classical nonsmooth two-objective combinations |
| 19–26 | 8 | Robust regression and classification objectives |
| 27–31 | 5 | Sparse regularization, matrices of size 500 by 100 |
| 32–34 | 3 | Three-objective composite distance problems with known Pareto sets |

Use `sapgm-back list` for names and dimensions. Problems 16–18 contain nonconvex
components and are excluded from MSGDB comparisons. Shared-domain profiles of all
six default methods therefore contain 31 problems when the full suite is run.

The `reference` learning generator uses local MT19937 seeds 42 for data and 101
for starting points, with replacement for outlier indices. The `conditioned`
generator uses the seed-dependent factory. These are different instances; state
the chosen generator. The command's seed controls the seed-dependent families,
not the fixed seeds of the reference learning generator. Start counts select a
prefix of up to 200 points. `create_test_problems` remains available as the older
31-problem factory; it does not substitute reference learning instances.

## Additional models

| Module | Model | Example |
| --- | --- | --- |
| `scaled_sparse` | Configurable sample/variable counts, sparsity and noise | `examples/matrix_scaling.py` |
| `clustering` | Normalized convex fidelity/fusion tradeoff, box projection, dual reference solver | `examples/clustering.py` |
| `clustering_variants` | Adjustable group sizes, centers and noise, contraction starts and partition gap bounds | Python API |
| `image_tv` | Squared data fidelity, Haar sparsity and anisotropic total variation | `examples/image_restoration.py` |
| `robust_image` | Two observations with smoothed L1 fidelity and wavelet sparsity | `examples/robust_restoration.py` |

Matrix sizes 5000 by 1000 and 10000 by 2000 can be requested explicitly. A dense
double matrix alone uses about 40 MB and 160 MB, respectively; solvers use
additional memory. Clustering labels are returned separately and never enter
objective or graph construction. The clustering reference certificate applies
to a weighted scalarization; it is separate from SAPGM's native residual.

The numbered baseline oracle adapter is not a generic constraint handler.
Clustering and composite image examples use their own prox interfaces, and are
not automatically passed to MPB/MSGDB/ESGDM. All generated data stay local.
