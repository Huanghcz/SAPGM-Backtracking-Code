"""Configurable dense-matrix sparse-regularized test problems."""

import numpy as np

from .factory import _pack_sparse_problem
from .benchmark_oracles import attach_exact_oracles


def create_scaled_sparse_problem(
    samples=500, variables=100, *, starts=2, seed=42, zero_probability=0.1, noise=0.1
):
    if min(samples, variables, starts) < 1 or not 0 <= zero_probability <= 1 or noise < 0:
        raise ValueError("Invalid dimensions, sparsity or noise")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 31, samples, variables]))
    A = rng.standard_normal((samples, variables))
    truth = rng.standard_normal(variables) * rng.binomial(1, 1 - zero_probability, variables)
    b = A @ truth + rng.standard_normal(samples) * noise
    initial = np.random.default_rng(np.random.SeedSequence([101, seed, 31, variables])).uniform(
        0, 1, (starts, variables)
    )
    p = _pack_sparse_problem(f"SparseOpt_{samples}x{variables}", A, b, initial)
    attach_exact_oracles(p)
    return p
