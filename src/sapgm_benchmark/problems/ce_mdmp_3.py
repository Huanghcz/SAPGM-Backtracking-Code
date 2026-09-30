from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


SQRT3 = float(np.sqrt(3.0))

TARGETS = np.array(
    [
        [1.0, 0.0],
        [-0.5, SQRT3 / 2.0],
        [-0.5, -SQRT3 / 2.0],
    ],
    dtype=float,
)


def _as_point(x: np.ndarray) -> np.ndarray:
    point = np.asarray(x, dtype=float)
    if point.shape != (2,):
        raise ValueError("x must have shape (2,)")
    return point


def _as_triangle(triangle: np.ndarray) -> np.ndarray:
    tri = np.asarray(triangle, dtype=float)
    if tri.shape != (3, 2):
        raise ValueError("triangle must have shape (3, 2)")
    return tri


def project_to_segment(z: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Project a point onto the closed Euclidean segment [u, v]."""

    z = _as_point(z)
    u = _as_point(u)
    v = _as_point(v)
    direction = v - u
    denom = float(direction @ direction)
    if denom <= 0.0:
        return u.copy()
    t = float((z - u) @ direction) / denom
    t = float(np.clip(t, 0.0, 1.0))
    return u + t * direction


def barycentric_coordinates(z: np.ndarray, triangle: np.ndarray = TARGETS) -> np.ndarray:
    """Return alpha with z = alpha_1 a_1 + alpha_2 a_2 + alpha_3 a_3."""

    z = _as_point(z)
    a, b, c = _as_triangle(triangle)
    matrix = np.column_stack((a - c, b - c))
    rhs = z - c
    alpha_1, alpha_2 = np.linalg.solve(matrix, rhs)
    alpha_3 = 1.0 - alpha_1 - alpha_2
    return np.array([alpha_1, alpha_2, alpha_3], dtype=float)


def is_in_triangle(z: np.ndarray, triangle: np.ndarray = TARGETS, tol: float = 1e-12) -> bool:
    """Return whether z lies in conv{a_1, a_2, a_3}, up to tol."""

    alpha = barycentric_coordinates(z, triangle)
    return bool(np.all(alpha >= -tol))


def project_to_triangle(z: np.ndarray, triangle: np.ndarray = TARGETS, tol: float = 1e-12) -> np.ndarray:
    """Project z onto the closed triangle C = conv{a_1, a_2, a_3}."""

    z = _as_point(z)
    triangle = _as_triangle(triangle)
    if is_in_triangle(z, triangle, tol=tol):
        return z.copy()

    candidates = [project_to_segment(z, triangle[i], triangle[j]) for i, j in ((0, 1), (1, 2), (2, 0))]
    distances = [float(np.linalg.norm(z - candidate)) for candidate in candidates]
    return candidates[int(np.argmin(distances))]


def distance_to_triangle(x: np.ndarray, triangle: np.ndarray = TARGETS) -> float:
    """Return dist(x, C) for C = conv{a_1, a_2, a_3}."""

    x = _as_point(x)
    projection = project_to_triangle(x, triangle)
    return float(np.linalg.norm(x - projection))


def distance_to_triangle_gradient(
    x: np.ndarray, triangle: np.ndarray = TARGETS, tol: float = 1e-14
) -> np.ndarray:
    """Return the Euclidean-distance gradient outside C and 0 inside C."""

    x = _as_point(x)
    projection = project_to_triangle(x, triangle)
    residual = x - projection
    distance = float(np.linalg.norm(residual))
    if distance <= tol:
        return np.zeros_like(x)
    return residual / distance


def f_values(x: np.ndarray, targets: np.ndarray = TARGETS) -> np.ndarray:
    """Return [||x-a_1||_2, ||x-a_2||_2, ||x-a_3||_2]."""

    x = _as_point(x)
    targets = _as_triangle(targets)
    diff = x[None, :] - targets
    return np.linalg.norm(diff, axis=1)


def smooth_f_values(x: np.ndarray, mu: float, targets: np.ndarray = TARGETS) -> np.ndarray:
    """Return sqrt(||x-a_i||_2^2 + mu^2) - mu for i = 1, 2, 3."""

    if mu <= 0.0:
        raise ValueError("mu must be positive")
    x = _as_point(x)
    targets = _as_triangle(targets)
    diff = x[None, :] - targets
    sq_norm = np.sum(diff * diff, axis=1)
    return np.sqrt(sq_norm + mu * mu) - mu


def smooth_f_gradients(x: np.ndarray, mu: float, targets: np.ndarray = TARGETS) -> np.ndarray:
    """Return rows grad_x sqrt(||x-a_i||_2^2 + mu^2), i = 1, 2, 3."""

    if mu <= 0.0:
        raise ValueError("mu must be positive")
    x = _as_point(x)
    targets = _as_triangle(targets)
    diff = x[None, :] - targets
    denom = np.sqrt(np.sum(diff * diff, axis=1) + mu * mu)
    return diff / denom[:, None]


def g_value(x: np.ndarray, eta: float = 0.5, triangle: np.ndarray = TARGETS) -> float:
    """Return g(x) = eta * dist(x, C)."""

    if eta < 0.0:
        raise ValueError("eta must be nonnegative")
    return float(eta * distance_to_triangle(x, triangle))


def g_values(x: np.ndarray, eta: float = 0.5, triangle: np.ndarray = TARGETS) -> np.ndarray:
    """Return the shared regularizer vector [g(x), g(x), g(x)]."""

    value = g_value(x, eta, triangle)
    return np.full(3, value, dtype=float)


def smooth_g_value(x: np.ndarray, mu: float, eta: float = 0.5, triangle: np.ndarray = TARGETS) -> float:
    """Return eta * (sqrt(dist(x, C)^2 + mu^2) - mu)."""

    if mu <= 0.0:
        raise ValueError("mu must be positive")
    if eta < 0.0:
        raise ValueError("eta must be nonnegative")
    distance = distance_to_triangle(x, triangle)
    return float(eta * (np.sqrt(distance * distance + mu * mu) - mu))


def smooth_g_gradient(
    x: np.ndarray, mu: float, eta: float = 0.5, triangle: np.ndarray = TARGETS
) -> np.ndarray:
    """Return grad eta * (sqrt(dist(x, C)^2 + mu^2) - mu)."""

    if mu <= 0.0:
        raise ValueError("mu must be positive")
    x = _as_point(x)
    projection = project_to_triangle(x, triangle)
    residual = x - projection
    distance_sq = float(residual @ residual)
    if distance_sq <= 1e-28:
        return np.zeros_like(x)
    return eta * residual / np.sqrt(distance_sq + mu * mu)


def prox_g(
    z: np.ndarray,
    gamma: float,
    eta: float = 0.5,
    triangle: np.ndarray = TARGETS,
    tol: float = 1e-14,
) -> np.ndarray:
    """Return prox_{gamma * eta * dist(., C)}(z)."""

    if gamma < 0.0:
        raise ValueError("gamma must be nonnegative")
    if eta < 0.0:
        raise ValueError("eta must be nonnegative")
    z = _as_point(z)
    projection = project_to_triangle(z, triangle)
    residual = z - projection
    distance = float(np.linalg.norm(residual))
    if distance <= tol:
        return z.copy()
    factor = max(1.0 - gamma * eta / distance, 0.0)
    return projection + factor * residual


def prox_weighted_g(
    z: np.ndarray,
    gamma: float,
    lambdas: np.ndarray,
    eta: float = 0.5,
    triangle: np.ndarray = TARGETS,
    tol: float = 1e-12,
) -> np.ndarray:
    """Return the weighted shared prox when lambdas belong to the simplex."""

    lambdas = np.asarray(lambdas, dtype=float)
    if lambdas.shape != (3,):
        raise ValueError("lambdas must have shape (3,)")
    if np.any(lambdas < -tol):
        raise ValueError("lambdas must be nonnegative")
    if not np.isclose(np.sum(lambdas), 1.0, atol=tol):
        raise ValueError("lambdas must sum to one")
    return prox_g(z, gamma, eta, triangle)


def objective_values(x: np.ndarray, eta: float = 0.5, triangle: np.ndarray = TARGETS) -> np.ndarray:
    """Return the exact vector F_i(x) = ||x-a_i||_2 + eta * dist(x, C)."""

    return f_values(x, triangle) + g_value(x, eta, triangle)


def smoothed_objective_values(
    x: np.ndarray,
    mu: float,
    eta: float = 0.5,
    triangle: np.ndarray = TARGETS,
) -> np.ndarray:
    """Return smooth f_i(x, mu) + exact g(x), used by proximal algorithms."""

    return smooth_f_values(x, mu, triangle) + g_value(x, eta, triangle)


def smooth_full_values(
    x: np.ndarray,
    mu: float,
    eta: float = 0.5,
    triangle: np.ndarray = TARGETS,
) -> np.ndarray:
    """Return smooth f_i(x, mu) + smooth g(x, mu), used by full-gradient algorithms."""

    return smooth_f_values(x, mu, triangle) + smooth_g_value(x, mu, eta, triangle)


def smooth_full_gradients(
    x: np.ndarray,
    mu: float,
    eta: float = 0.5,
    triangle: np.ndarray = TARGETS,
) -> np.ndarray:
    """Return rows grad(smooth f_i + smooth g), i = 1, 2, 3."""

    return smooth_f_gradients(x, mu, triangle) + smooth_g_gradient(x, mu, eta, triangle)[None, :]


def sample_pareto_set(resolution: int, triangle: np.ndarray = TARGETS) -> tuple[np.ndarray, np.ndarray]:
    """Sample C by barycentric grid points at the requested resolution."""

    if resolution <= 0:
        raise ValueError("resolution must be positive")
    triangle = _as_triangle(triangle)
    points: list[np.ndarray] = []
    barycentric: list[np.ndarray] = []
    for i in range(resolution + 1):
        for j in range(resolution + 1 - i):
            alpha_1 = i / resolution
            alpha_2 = j / resolution
            alpha_3 = 1.0 - alpha_1 - alpha_2
            alpha = np.array([alpha_1, alpha_2, alpha_3], dtype=float)
            barycentric.append(alpha)
            points.append(alpha @ triangle)
    return np.asarray(points, dtype=float), np.asarray(barycentric, dtype=float)


def sample_true_pareto_front(
    resolution: int,
    eta: float = 0.5,
    triangle: np.ndarray = TARGETS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact Pareto-front objective samples, Pareto-set points, and barycentric coordinates."""

    points, barycentric = sample_pareto_set(resolution, triangle)
    front = np.vstack([objective_values(point, eta, triangle) for point in points])
    return front, points, barycentric


def generate_initial_points(
    n_points: int,
    seed: int = 2026,
    lower: float = -2.0,
    upper: float = 2.0,
) -> np.ndarray:
    """Generate reproducible uniform starts in [lower, upper]^2."""

    if n_points <= 0:
        raise ValueError("n_points must be positive")
    rng = np.random.default_rng(seed)
    return rng.uniform(lower, upper, size=(n_points, 2))


def generate_mixed_initial_points(
    n_points: int, seed: int = 2026, triangle: np.ndarray = TARGETS
) -> np.ndarray:
    """Generate inside, near-boundary, and global starts for stress testing g."""

    if n_points <= 0:
        raise ValueError("n_points must be positive")
    rng = np.random.default_rng(seed)
    n_inside = n_points // 3
    n_near = n_points // 3
    n_global = n_points - n_inside - n_near

    weights = rng.exponential(size=(max(n_inside, n_near), 3))
    weights /= np.sum(weights, axis=1, keepdims=True)
    inside_all = weights @ _as_triangle(triangle)
    inside = inside_all[:n_inside]
    near = inside_all[:n_near] + rng.normal(0.0, 0.15, size=(n_near, 2))
    global_points = rng.uniform(-2.0, 2.0, size=(n_global, 2))
    return np.vstack([inside, near, global_points])


def nondominated_mask(values: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return a boolean mask selecting nondominated rows for minimization."""

    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("values must be a 2D array")
    keep = np.ones(values.shape[0], dtype=bool)
    for i in range(values.shape[0]):
        if not keep[i]:
            continue
        weakly_better = np.all(values <= values[i] + tol, axis=1)
        strictly_better = np.any(values < values[i] - tol, axis=1)
        dominated = weakly_better & strictly_better
        dominated[i] = False
        if np.any(dominated):
            keep[i] = False
    return keep


def _nearest_distances(points: np.ndarray, reference: np.ndarray, chunk_size: int = 1024) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if points.ndim != 2 or reference.ndim != 2:
        raise ValueError("points and reference must be 2D arrays")
    if len(points) == 0 or len(reference) == 0:
        return np.full(len(points), np.inf)
    distances = np.empty(len(points), dtype=float)
    for start in range(0, len(points), chunk_size):
        stop = min(start + chunk_size, len(points))
        diff = points[start:stop, None, :] - reference[None, :, :]
        distances[start:stop] = np.min(np.linalg.norm(diff, axis=2), axis=1)
    return distances


def generational_distance(front: np.ndarray, true_front: np.ndarray, p: int = 2) -> float:
    """Return GD(front, true_front) in objective space."""

    front = np.asarray(front, dtype=float)
    if len(front) == 0:
        return float("inf")
    distances = _nearest_distances(front, true_front)
    return float(np.mean(distances**p) ** (1.0 / p))


def inverted_generational_distance(front: np.ndarray, true_front: np.ndarray) -> float:
    """Return IGD(front, true_front) in objective space."""

    front = np.asarray(front, dtype=float)
    if len(front) == 0:
        return float("inf")
    distances = _nearest_distances(true_front, front)
    return float(np.mean(distances))


@dataclass(frozen=True)
class CEMDMP3:
    """Composite Euclidean Multi-point Distance Problem with three objectives."""

    eta: float = 0.5

    def __post_init__(self) -> None:
        if self.eta < 0.0:
            raise ValueError("eta must be nonnegative")

    @property
    def n_variables(self) -> int:
        return 2

    @property
    def n_objectives(self) -> int:
        return 3

    @property
    def targets(self) -> np.ndarray:
        return TARGETS.copy()

    def f(self, x: np.ndarray) -> np.ndarray:
        return f_values(x, TARGETS)

    def smooth_f(self, x: np.ndarray, mu: float) -> np.ndarray:
        return smooth_f_values(x, mu, TARGETS)

    def smooth_gradients(self, x: np.ndarray, mu: float) -> np.ndarray:
        return smooth_f_gradients(x, mu, TARGETS)

    def g(self, x: np.ndarray) -> float:
        return g_value(x, self.eta, TARGETS)

    def F(self, x: np.ndarray) -> np.ndarray:
        return objective_values(x, self.eta, TARGETS)

    def smooth_F(self, x: np.ndarray, mu: float) -> np.ndarray:
        return smoothed_objective_values(x, mu, self.eta, TARGETS)

    def prox_g(self, z: np.ndarray, gamma: float) -> np.ndarray:
        return prox_g(z, gamma, self.eta, TARGETS)

    def project_pareto_set(self, x: np.ndarray) -> np.ndarray:
        return project_to_triangle(x, TARGETS)

    def distance_to_pareto_set(self, x: np.ndarray) -> float:
        return distance_to_triangle(x, TARGETS)

    def sample_true_front(self, resolution: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return sample_true_pareto_front(resolution, self.eta, TARGETS)


def create_ce_mdmp3_problem(
    n_starts: int = 200,
    seed: int = 2026,
    eta: float = 0.5,
    max_iter: int | None = None,
    time_limit: float | None = None,
    mode: Literal["split", "smooth_full"] = "split",
    mixed_starts: bool = False,
) -> dict:
    """Create a benchmark problem dictionary for the existing algorithm API.

    ``mode="split"`` exposes smooth f_i, exact shared g, and prox_g for SAPGM.
    ``mode="smooth_full"`` exposes a smooth approximation of the whole F_i and
    zero g, which lets ESGDM, MPB, and SD use the existing gradient interface
    without assuming an L1 regularizer.
    """

    if mode not in {"split", "smooth_full"}:
        raise ValueError("mode must be 'split' or 'smooth_full'")
    initial_points = (
        generate_mixed_initial_points(n_starts, seed=seed)
        if mixed_starts
        else generate_initial_points(n_starts, seed=seed)
    )

    def split_f_vec(x: np.ndarray, mu: float) -> np.ndarray:
        return smooth_f_values(x, mu, TARGETS)

    def split_jac_f(x: np.ndarray, mu: float) -> np.ndarray:
        return smooth_f_gradients(x, mu, TARGETS)

    def full_f_vec(x: np.ndarray, mu: float) -> np.ndarray:
        return smooth_full_values(x, mu, eta, TARGETS)

    def full_jac_f(x: np.ndarray, mu: float) -> np.ndarray:
        return smooth_full_gradients(x, mu, eta, TARGETS)

    def f_exact_vec(x: np.ndarray) -> np.ndarray:
        return f_values(x, TARGETS)

    def full_vec_exact(x: np.ndarray) -> np.ndarray:
        return objective_values(x, eta, TARGETS)

    def shared_g_vec(x: np.ndarray) -> np.ndarray:
        return g_values(x, eta, TARGETS)

    def zero_g_vec(x: np.ndarray) -> np.ndarray:
        _as_point(x)
        return np.zeros(3, dtype=float)

    def split_prox_wsum_g(z: np.ndarray, gamma: float) -> np.ndarray:
        return prox_g(z, float(gamma), eta, TARGETS)

    def identity_prox_wsum_g(z: np.ndarray, gamma: float) -> np.ndarray:
        _ = gamma
        return _as_point(z).copy()

    use_split = mode == "split"
    jac_f = split_jac_f if use_split else full_jac_f
    problem = {
        "name": "CE_MDMP_3",
        "n_obj": 3,
        "n_var": 2,
        "eta": float(eta),
        "targets": TARGETS.copy(),
        "f_vec": split_f_vec if use_split else full_f_vec,
        "f_exact_vec": f_exact_vec,
        "full_vec_exact": full_vec_exact,
        "g_vec": shared_g_vec if use_split else zero_g_vec,
        "jac_f": jac_f,
        "prox_wsum_g": split_prox_wsum_g if use_split else identity_prox_wsum_g,
        "initial_points": np.asarray(initial_points, dtype=float),
        "g_coeffs": np.ones(3, dtype=float) if use_split else np.zeros(3, dtype=float),
        "epsilon": 1e-3,
        "distance_to_pareto_set": lambda x: distance_to_triangle(x, TARGETS),
        "project_pareto_set": lambda x: project_to_triangle(x, TARGETS),
        "sample_true_front": lambda resolution=100: sample_true_pareto_front(resolution, eta, TARGETS),
        "description": "CE-MDMP-3 with shared eta * dist(x, C) regularizer.",
        "mode": mode,
    }

    for idx in range(1, 4):
        problem[f"grad_f{idx}"] = lambda x, mu, i=idx - 1: jac_f(x, mu)[i]
        problem[f"f{idx}{idx}"] = lambda x, i=idx - 1: float(full_vec_exact(x)[i])

    if max_iter is not None:
        problem["max_iter"] = int(max_iter)
    if time_limit is not None:
        problem["time_limit"] = float(time_limit)
        problem["mpb_time_limit"] = float(time_limit)
        problem["esgdm_time_limit"] = float(time_limit)

    return problem
