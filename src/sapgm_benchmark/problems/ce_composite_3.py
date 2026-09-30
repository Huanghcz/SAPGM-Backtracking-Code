from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .ce_mdmp_3 import (
    TARGETS as CE_MDMP_TARGETS,
    barycentric_coordinates,
    distance_to_triangle,
    generational_distance,
    inverted_generational_distance,
    nondominated_mask,
    project_to_triangle,
    prox_g as prox_distance_to_triangle,
    sample_pareto_set,
)


ProblemKind = Literal["mdmp", "rhmdmp", "amdmp"]
ProblemMode = Literal["split", "smooth_full"]

CE_AMDMP_TARGETS = np.array(
    [
        [1.20, 0.00],
        [-0.80, 1.00],
        [-1.00, -0.70],
    ],
    dtype=float,
)

CE_AMDMP_Q = np.array(
    [
        [2.5, 0.7],
        [0.7, 1.2],
    ],
    dtype=float,
)

PARETO_ALGORITHMS = {
    "ESGDM",
    "SAPGM_Back",
    "SAPGM_OneProx",
    "SAPGM_OneProx_Modify",
}


def _as_point(x: np.ndarray) -> np.ndarray:
    point = np.asarray(x, dtype=float)
    if point.shape != (2,):
        raise ValueError("x must have shape (2,)")
    return point


def _as_targets(targets: np.ndarray) -> np.ndarray:
    targets = np.asarray(targets, dtype=float)
    if targets.shape != (3, 2):
        raise ValueError("targets must have shape (3, 2)")
    return targets


def validate_q_matrix(q_matrix: np.ndarray) -> None:
    matrix = np.asarray(q_matrix, dtype=float)
    if matrix.shape != (2, 2):
        raise ValueError("Q must have shape (2, 2)")
    if not np.allclose(matrix, matrix.T, atol=1e-12):
        raise ValueError("Q must be symmetric")
    if float(np.min(np.linalg.eigvalsh(matrix))) <= 0.0:
        raise ValueError("Q must be positive definite")


def euclidean_distances(x: np.ndarray, targets: np.ndarray) -> np.ndarray:
    x = _as_point(x)
    targets = _as_targets(targets)
    return np.linalg.norm(x[None, :] - targets, axis=1)


def q_distances(x: np.ndarray, targets: np.ndarray, q_matrix: np.ndarray) -> np.ndarray:
    x = _as_point(x)
    targets = _as_targets(targets)
    validate_q_matrix(q_matrix)
    diff = x[None, :] - targets
    values = np.einsum("ni,ij,nj->n", diff, q_matrix, diff)
    return np.sqrt(np.maximum(values, 0.0))


def smooth_hinge(value: np.ndarray | float, mu: float) -> np.ndarray | float:
    if mu <= 0.0:
        raise ValueError("mu must be positive")
    value = np.asarray(value, dtype=float)
    return 0.5 * (value + np.sqrt(value * value + mu * mu))


def smooth_hinge_derivative(value: np.ndarray | float, mu: float) -> np.ndarray | float:
    if mu <= 0.0:
        raise ValueError("mu must be positive")
    value = np.asarray(value, dtype=float)
    return 0.5 * (1.0 + value / np.sqrt(value * value + mu * mu))


@dataclass(frozen=True)
class CEComposite3:
    """Three-objective composite distance benchmark with a shared dist(x, C) term."""

    kind: ProblemKind
    name: str
    eta: float
    rho: float = 0.0
    radius: float = 0.90
    targets: np.ndarray | None = None
    q_matrix: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.eta < 0.0:
            raise ValueError("eta must be nonnegative")
        if self.rho < 0.0:
            raise ValueError("rho must be nonnegative")
        if self.radius <= 0.0:
            raise ValueError("radius must be positive")
        _as_targets(self.targets_array)
        if self.kind == "amdmp":
            validate_q_matrix(self.q_matrix_array)

    @property
    def n_variables(self) -> int:
        return 2

    @property
    def n_objectives(self) -> int:
        return 3

    @property
    def targets_array(self) -> np.ndarray:
        if self.targets is not None:
            return np.asarray(self.targets, dtype=float)
        if self.kind == "amdmp":
            return CE_AMDMP_TARGETS.copy()
        return CE_MDMP_TARGETS.copy()

    @property
    def q_matrix_array(self) -> np.ndarray:
        if self.q_matrix is not None:
            return np.asarray(self.q_matrix, dtype=float)
        return CE_AMDMP_Q.copy()

    @property
    def initial_bounds(self) -> tuple[float, float]:
        if self.kind == "amdmp":
            return -2.5, 2.5
        return -2.0, 2.0

    @property
    def description(self) -> str:
        descriptions = {
            "mdmp": "Composite Euclidean multi-point distance problem.",
            "rhmdmp": "Composite Euclidean radial-hinge multi-point distance problem.",
            "amdmp": "Composite anisotropic multi-point distance problem.",
        }
        return descriptions[self.kind]

    def f(self, x: np.ndarray) -> np.ndarray:
        targets = self.targets_array
        if self.kind == "amdmp":
            return q_distances(x, targets, self.q_matrix_array)

        distances = euclidean_distances(x, targets)
        if self.kind == "rhmdmp":
            return distances + self.rho * np.maximum(distances - self.radius, 0.0)
        return distances

    def smooth_f(self, x: np.ndarray, mu: float) -> np.ndarray:
        if mu <= 0.0:
            raise ValueError("mu must be positive")
        x = _as_point(x)
        targets = self.targets_array
        diff = x[None, :] - targets

        if self.kind == "amdmp":
            q_matrix = self.q_matrix_array
            q_values = np.einsum("ni,ij,nj->n", diff, q_matrix, diff)
            return np.sqrt(np.maximum(q_values, 0.0) + mu * mu) - mu

        smooth_distance = np.sqrt(np.sum(diff * diff, axis=1) + mu * mu) - mu
        if self.kind == "rhmdmp":
            return smooth_distance + self.rho * smooth_hinge(smooth_distance - self.radius, mu)
        return smooth_distance

    def smooth_gradients(self, x: np.ndarray, mu: float) -> np.ndarray:
        if mu <= 0.0:
            raise ValueError("mu must be positive")
        x = _as_point(x)
        targets = self.targets_array
        diff = x[None, :] - targets

        if self.kind == "amdmp":
            q_matrix = self.q_matrix_array
            q_values = np.einsum("ni,ij,nj->n", diff, q_matrix, diff)
            denom = np.sqrt(np.maximum(q_values, 0.0) + mu * mu)
            return (diff @ q_matrix.T) / denom[:, None]

        denom = np.sqrt(np.sum(diff * diff, axis=1) + mu * mu)
        base = diff / denom[:, None]
        if self.kind == "rhmdmp":
            smooth_distance = denom - mu
            multiplier = 1.0 + self.rho * smooth_hinge_derivative(smooth_distance - self.radius, mu)
            return multiplier[:, None] * base
        return base

    def g(self, x: np.ndarray) -> float:
        return float(self.eta * distance_to_triangle(x, self.targets_array))

    def smooth_g(self, x: np.ndarray, mu: float) -> float:
        if mu <= 0.0:
            raise ValueError("mu must be positive")
        distance = distance_to_triangle(x, self.targets_array)
        return float(self.eta * (np.sqrt(distance * distance + mu * mu) - mu))

    def smooth_g_gradient(self, x: np.ndarray, mu: float) -> np.ndarray:
        if mu <= 0.0:
            raise ValueError("mu must be positive")
        x = _as_point(x)
        projection = project_to_triangle(x, self.targets_array)
        residual = x - projection
        distance_sq = float(residual @ residual)
        if distance_sq <= 1e-28:
            return np.zeros_like(x)
        return self.eta * residual / np.sqrt(distance_sq + mu * mu)

    def F(self, x: np.ndarray) -> np.ndarray:
        return self.f(x) + self.g(x)

    def smooth_F_split(self, x: np.ndarray, mu: float) -> np.ndarray:
        return self.smooth_f(x, mu) + self.g(x)

    def smooth_F_full(self, x: np.ndarray, mu: float) -> np.ndarray:
        return self.smooth_f(x, mu) + self.smooth_g(x, mu)

    def smooth_full_gradients(self, x: np.ndarray, mu: float) -> np.ndarray:
        return self.smooth_gradients(x, mu) + self.smooth_g_gradient(x, mu)[None, :]

    def prox_g(self, z: np.ndarray, gamma: float) -> np.ndarray:
        return prox_distance_to_triangle(z, gamma, self.eta, self.targets_array)

    def project_pareto_set(self, x: np.ndarray) -> np.ndarray:
        return project_to_triangle(x, self.targets_array)

    def distance_to_pareto_set(self, x: np.ndarray) -> float:
        return distance_to_triangle(x, self.targets_array)

    def sample_true_front(self, resolution: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points, weights = sample_pareto_set(resolution, self.targets_array)
        front = np.vstack([self.F(point) for point in points])
        return front, points, weights


def get_ce_composite3(kind: ProblemKind, name: str | None = None) -> CEComposite3:
    if kind == "mdmp":
        return CEComposite3("mdmp", name or "CE_MDMP_3", eta=0.5)
    if kind == "rhmdmp":
        return CEComposite3("rhmdmp", name or "CE_RHMDMP_3", eta=0.35, rho=0.45, radius=0.90)
    if kind == "amdmp":
        return CEComposite3("amdmp", name or "CE_AMDMP_3", eta=0.40)
    raise ValueError(f"Unknown CE composite problem kind: {kind}")


def generate_initial_points(
    n_points: int,
    seed: int = 2026,
    lower: float = -2.0,
    upper: float = 2.0,
) -> np.ndarray:
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    rng = np.random.default_rng(seed)
    return rng.uniform(lower, upper, size=(n_points, 2))


def generate_mixed_initial_points(
    n_points: int,
    seed: int,
    triangle: np.ndarray,
    lower: float,
    upper: float,
) -> np.ndarray:
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    rng = np.random.default_rng(seed)
    n_inside = n_points // 3
    n_near = n_points // 3
    n_global = n_points - n_inside - n_near

    weights = rng.exponential(size=(max(n_inside, n_near, 1), 3))
    weights /= np.sum(weights, axis=1, keepdims=True)
    inside_all = weights @ _as_targets(triangle)
    inside = inside_all[:n_inside]
    near = inside_all[:n_near] + rng.normal(0.0, 0.15, size=(n_near, 2))
    global_points = rng.uniform(lower, upper, size=(n_global, 2))
    return np.vstack([inside, near, global_points])


def ce_algorithm_mode(algorithm_name: str) -> ProblemMode:
    normalized = algorithm_name.replace("-", "_").lower()
    if normalized in {"sapgm_back", "sapgm_backtracking", "sapgm_oneprox", "sapgm_oneprox_modify"}:
        return "split"
    return "smooth_full"


def create_ce_composite3_problem(
    kind: ProblemKind,
    n_starts: int = 200,
    seed: int = 2026,
    max_iter: int | None = None,
    time_limit: float | None = None,
    mode: ProblemMode = "split",
    name: str | None = None,
    mixed_starts: bool = False,
) -> dict:
    if mode not in {"split", "smooth_full"}:
        raise ValueError("mode must be 'split' or 'smooth_full'")

    ce_problem = get_ce_composite3(kind, name=name)
    lower, upper = ce_problem.initial_bounds
    initial_points = (
        generate_mixed_initial_points(n_starts, seed, ce_problem.targets_array, lower, upper)
        if mixed_starts
        else generate_initial_points(n_starts, seed, lower, upper)
    )

    def split_f_vec(x: np.ndarray, mu: float) -> np.ndarray:
        return ce_problem.smooth_f(x, mu)

    def split_jac_f(x: np.ndarray, mu: float) -> np.ndarray:
        return ce_problem.smooth_gradients(x, mu)

    def full_f_vec(x: np.ndarray, mu: float) -> np.ndarray:
        return ce_problem.smooth_F_full(x, mu)

    def full_jac_f(x: np.ndarray, mu: float) -> np.ndarray:
        return ce_problem.smooth_full_gradients(x, mu)

    def f_exact_vec(x: np.ndarray) -> np.ndarray:
        return ce_problem.f(x)

    def full_vec_exact(x: np.ndarray) -> np.ndarray:
        return ce_problem.F(x)

    def shared_g_vec(x: np.ndarray) -> np.ndarray:
        return np.full(3, ce_problem.g(x), dtype=float)

    def zero_g_vec(x: np.ndarray) -> np.ndarray:
        _as_point(x)
        return np.zeros(3, dtype=float)

    def split_prox_wsum_g(z: np.ndarray, gamma: float) -> np.ndarray:
        return ce_problem.prox_g(z, float(gamma))

    def identity_prox_wsum_g(z: np.ndarray, gamma: float) -> np.ndarray:
        _ = gamma
        return _as_point(z).copy()

    use_split = mode == "split"
    jac_f = split_jac_f if use_split else full_jac_f
    problem = {
        "name": ce_problem.name,
        "base_name": ce_problem.name.replace("Prob32_", "").replace("Prob33_", "").replace("Prob34_", ""),
        "kind": kind,
        "n_obj": 3,
        "n_var": 2,
        "is_ce_composite_3": True,
        "ce_problem": ce_problem,
        "eta": ce_problem.eta,
        "rho": ce_problem.rho,
        "radius": ce_problem.radius,
        "targets": ce_problem.targets_array.copy(),
        "q_matrix": ce_problem.q_matrix_array.copy() if kind == "amdmp" else None,
        "f_vec": split_f_vec if use_split else full_f_vec,
        "f_exact_vec": f_exact_vec,
        "full_vec_exact": full_vec_exact,
        "g_vec": shared_g_vec if use_split else zero_g_vec,
        "jac_f": jac_f,
        "prox_wsum_g": split_prox_wsum_g if use_split else identity_prox_wsum_g,
        "initial_points": np.asarray(initial_points, dtype=float),
        "g_coeffs": np.ones(3, dtype=float) if use_split else np.zeros(3, dtype=float),
        "epsilon": 1e-3,
        "distance_to_pareto_set": ce_problem.distance_to_pareto_set,
        "project_pareto_set": ce_problem.project_pareto_set,
        "sample_true_front": ce_problem.sample_true_front,
        "barycentric_coordinates": lambda x: barycentric_coordinates(x, ce_problem.targets_array),
        "pareto_algorithms": sorted(PARETO_ALGORITHMS),
        "plot_exclude_algorithms": ["MPB", "SD"],
        "description": ce_problem.description,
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


def create_ce_composite_3_problems(
    n_starts: int = 200,
    seed: int = 2026,
    max_iter: int | None = None,
    time_limit: float | None = None,
    mixed_starts: bool = False,
    numbered: bool = True,
) -> list[dict]:
    entries: list[tuple[ProblemKind, str]] = [
        ("mdmp", "CE_MDMP_3"),
        ("rhmdmp", "CE_RHMDMP_3"),
        ("amdmp", "CE_AMDMP_3"),
    ]
    problems = []
    for offset, (kind, base_name) in enumerate(entries, start=32):
        name = f"Prob{offset:02d}_{base_name}" if numbered else base_name
        problem = create_ce_composite3_problem(
            kind,
            n_starts=n_starts,
            seed=seed,
            max_iter=max_iter,
            time_limit=time_limit,
            mode="split",
            name=name,
            mixed_starts=mixed_starts,
        )

        def factory(
            algorithm_name: str,
            *,
            _kind: ProblemKind = kind,
            _name: str = name,
            _n_starts: int = n_starts,
            _seed: int = seed,
            _max_iter: int | None = max_iter,
            _time_limit: float | None = time_limit,
            _mixed_starts: bool = mixed_starts,
        ) -> dict:
            return create_ce_composite3_problem(
                _kind,
                n_starts=_n_starts,
                seed=_seed,
                max_iter=_max_iter,
                time_limit=_time_limit,
                mode=ce_algorithm_mode(algorithm_name),
                name=_name,
                mixed_starts=_mixed_starts,
            )

        problem["algorithm_problem_factory"] = factory
        problems.append(problem)
    return problems


__all__ = [
    "CEComposite3",
    "CE_AMDMP_Q",
    "CE_AMDMP_TARGETS",
    "PARETO_ALGORITHMS",
    "create_ce_composite3_problem",
    "create_ce_composite_3_problems",
    "ce_algorithm_mode",
    "generational_distance",
    "get_ce_composite3",
    "inverted_generational_distance",
    "nondominated_mask",
    "validate_q_matrix",
]
