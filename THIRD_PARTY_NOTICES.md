# Attribution

The benchmark implementation retains the MIT license of its source distribution
(Copyright 2026 Benchmark contributors). Dependencies are distributed under their
own licenses and are not vendored here.

The performance-metric conventions follow
[zfista](https://github.com/zalgo3/zfista), specifically its `zfista/metrics.py`
at commit `58223f201fedf700d19541dd3f08e0c293f061c4`.
The profile module is an independent implementation of these conventions.
Hypervolume and nondominated sorting are provided by pymoo.

The APGMO implementation uses the accelerated multiobjective proximal-gradient
recurrence described in
[An accelerated proximal gradient method for multiobjective optimization](https://arxiv.org/abs/2202.10994).
This is an implementation of the method, not a bundled copy of the zfista solver.

MPB, ESGDM and MSGDB are local implementations. Their numerical conventions,
stopping rules and applicability are described in [docs/algorithms.md](docs/algorithms.md).

- ESGDM: Gebken and Peitz, *An efficient descent method for locally Lipschitz
  multiobjective optimization problems*, [preprint](https://arxiv.org/abs/2004.11578),
  [published article](https://doi.org/10.1007/s10957-020-01803-w).
- MPB: Mäkelä, Karmitsa and Wilppu, *Proximal Bundle Method for Nonsmooth and
  Nonconvex Multiobjective Optimization*, 2016;
  [author's method and reference page](https://napsu.karmitsa.fi/proxbundle/).
  The external Fortran MPBNGC package is not included.
- MSGDB: Montonen, Karmitsa and Mäkelä, *Multiple subgradient descent bundle
  method for convex nonsmooth multiobjective optimization*,
  [article DOI](https://doi.org/10.1080/02331934.2017.1387259).

Default image examples use generated phantoms. User-supplied images remain subject
to their respective licenses.
