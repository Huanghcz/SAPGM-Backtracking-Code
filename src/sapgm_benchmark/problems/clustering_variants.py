"""Configurable clustering instances, starting-point designs and gap diagnostics."""

import numpy as np

from .clustering import ClusteringProblem, partition


def make_gaussian_problem(
    *,
    seed=42,
    centers=None,
    counts=(30, 30, 30),
    standard_deviation=0.18,
    neighbors=6,
    uniform_edge_mass=0.05,
):
    if centers is None:
        centers = np.array([[-1.5, 0.0], [0.0, 0.2], [2.8, 1.5]])
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 2 or len(counts) != len(centers) or min(counts) < 1:
        raise ValueError("Provide one positive count for each center")
    if not 0 < uniform_edge_mass <= 1 or standard_deviation <= 0 or not 1 <= neighbors < sum(counts):
        raise ValueError("Invalid graph or noise parameters")
    rng = np.random.default_rng(seed)
    raw = np.vstack(
        [rng.normal(c, standard_deviation, size=(n, centers.shape[1])) for c, n in zip(centers, counts)]
    )
    X = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    distances = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    radii = np.sort(distances, axis=1)[:, neighbors]
    a, b = np.triu_indices(len(X), 1)
    kernel = np.exp(-(distances[a, b] ** 2) / (radii[a] * radii[b]))
    w = (1 - uniform_edge_mass) * kernel / kernel.sum() + uniform_edge_mass / len(a)
    return ClusteringProblem(X, a, b, w), np.repeat(np.arange(len(counts)), counts), raw, radii


def contraction_starts(problem, *, count=24, seed=101, perturbation=0.02):
    if count < 1 or perturbation < 0:
        raise ValueError("Invalid starting-point parameters")
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            problem.project(
                problem.mean + t * (problem.X - problem.mean) + rng.normal(0, perturbation, problem.X.shape)
            )
            for t in np.linspace(0.05, 0.95, count)
        ]
    )


def enclose_partitions(problem, U, theta, gap, thresholds=(0.01, 0.02, 0.05), *, roundoff_allowance=0.0):
    """Bracket partitions using a valid scalarization primal-dual gap.

    Strong convexity gives ||U-U*||_F <= sqrt(T*gap/theta); pairwise
    distances differ by at most sqrt(2) times this radius.
    """
    if not 0 < theta < 1 or gap < 0 or roundoff_allowance < 0:
        raise ValueError("A nonnegative valid gap and interior weight are required")
    radius = float(np.sqrt(problem.T * (gap + roundoff_allowance) / theta))
    error = np.sqrt(2) * radius
    brackets = []
    for threshold in thresholds:
        lower, upper = partition(U, threshold - error), partition(U, threshold + error)
        # Pairwise equivalence is independent of numeric cluster labels.
        fixed = np.array_equal(lower[:, None] == lower[None, :], upper[:, None] == upper[None, :])
        brackets.append(dict(threshold=threshold, lower_labels=lower, upper_labels=upper, fixed=bool(fixed)))
    return dict(
        frobenius_radius=radius,
        pair_distance_error=float(error),
        brackets=brackets,
        all_partitions_fixed=all(r["fixed"] for r in brackets),
    )
