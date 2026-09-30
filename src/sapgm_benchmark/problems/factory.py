from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.optimize import approx_fprime

from sapgm_benchmark.types import Problem

from .makela import MAKELA_PAIRS
from .smoothing import grad_smooth_abs, grad_smooth_max, smooth_abs, smooth_max, soft_threshold


VALID_GROUPS = ("classical", "learning", "sparse")


class ProblemNameBuilder:
    def __init__(self) -> None:
        self.counter = 1

    def make(self, base_name: str) -> str:
        name = f"Prob{self.counter:02d}_{base_name}"
        self.counter += 1
        return name


def _limit_initial_points(points: np.ndarray, max_initial_points: int | None) -> np.ndarray:
    if max_initial_points is None:
        return points
    return points[: max(1, int(max_initial_points))]


def _grid_initial_points(low: float, high: float) -> np.ndarray:
    x_lin = np.linspace(low, high, 10)
    y_lin = np.linspace(low, high, 20)
    X, Y = np.meshgrid(x_lin, y_lin)
    return np.vstack([X.ravel(), Y.ravel()]).T


def _pack_l1_two_objective_problem(
    name: str,
    f1_smooth,
    f2_smooth,
    f1_exact,
    f2_exact,
    initial_points: np.ndarray,
    g_coeffs: np.ndarray,
) -> Problem:
    def g_vec(x: np.ndarray) -> np.ndarray:
        return np.array([g_coeffs[0] * np.linalg.norm(x, ord=1), g_coeffs[1] * np.linalg.norm(x, ord=1)])

    def prox_wsum_g(x: np.ndarray, penalty: float) -> np.ndarray:
        return soft_threshold(x, penalty)

    def grad_f1(x: np.ndarray, mu: float) -> np.ndarray:
        return approx_fprime(x, lambda x_: f1_smooth(x_, mu), np.sqrt(np.finfo(float).eps))

    def grad_f2(x: np.ndarray, mu: float) -> np.ndarray:
        return approx_fprime(x, lambda x_: f2_smooth(x_, mu), np.sqrt(np.finfo(float).eps))

    def f_vec(x: np.ndarray, mu: float) -> np.ndarray:
        return np.array([f1_smooth(x, mu), f2_smooth(x, mu)])

    def jac_f(x: np.ndarray, mu: float) -> np.ndarray:
        return np.array([grad_f1(x, mu), grad_f2(x, mu)])

    return {
        "name": name,
        "f_vec": f_vec,
        "g_vec": g_vec,
        "jac_f": jac_f,
        "prox_wsum_g": prox_wsum_g,
        "f11": lambda x: f1_exact(x) + g_coeffs[0] * np.linalg.norm(x, ord=1),
        "f22": lambda x: f2_exact(x) + g_coeffs[1] * np.linalg.norm(x, ord=1),
        "grad_f1": grad_f1,
        "grad_f2": grad_f2,
        "initial_points": initial_points,
        "g_coeffs": g_coeffs,
    }


def _add_classical_problems(
    problems: list[Problem],
    names: ProblemNameBuilder,
    max_initial_points: int | None,
) -> None:
    g_coeffs = np.array([0.5, 0.5])
    for pair in MAKELA_PAIRS:
        init_points = _limit_initial_points(_grid_initial_points(pair.low, pair.high), max_initial_points)
        problems.append(
            _pack_l1_two_objective_problem(
                names.make(pair.name),
                pair.f1_smooth,
                pair.f2_smooth,
                pair.f1_exact,
                pair.f2_exact,
                init_points,
                g_coeffs,
            )
        )


def _conditioned_dataset(rng: np.random.Generator, m: int, n: int, condition: float = 1e4):
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    S = np.zeros((m, n))
    singular_values = np.logspace(0, -np.log10(condition), min(m, n))
    np.fill_diagonal(S, singular_values)
    A = U @ S @ V.T
    x_true = rng.standard_normal(n) * rng.binomial(1, 0.3, n)
    b = A @ x_true + rng.standard_normal(m) * 0.1
    outlier_idx = rng.choice(m, 3, replace=False)
    b[outlier_idx] += rng.standard_normal(3) * 10
    y = np.sign(A @ x_true + rng.standard_normal(m) * 0.1)
    y[y == 0] = 1
    return A, b, y


def _pack_learning_problem(
    name: str,
    f1_smooth,
    f2_smooth,
    f1_exact,
    f2_exact,
    grad_f1,
    grad_f2,
    initial_points: np.ndarray,
    g_coeffs: np.ndarray,
) -> Problem:
    def g_vec(x: np.ndarray) -> np.ndarray:
        return np.array([g_coeffs[0] * np.linalg.norm(x, ord=1), g_coeffs[1] * np.linalg.norm(x, ord=1)])

    return {
        "name": name,
        "f_vec": lambda x, mu: np.array([f1_smooth(x, mu), f2_smooth(x, mu)]),
        "g_vec": g_vec,
        "jac_f": lambda x, mu: np.array([grad_f1(x, mu), grad_f2(x, mu)]),
        "prox_wsum_g": lambda x, penalty: soft_threshold(x, penalty),
        "f11": lambda x: f1_exact(x) + g_coeffs[0] * np.linalg.norm(x, ord=1),
        "f22": lambda x: f2_exact(x) + g_coeffs[1] * np.linalg.norm(x, ord=1),
        "grad_f1": grad_f1,
        "grad_f2": grad_f2,
        "initial_points": initial_points,
        "g_coeffs": g_coeffs,
    }


def _add_learning_problems(
    problems: list[Problem],
    names: ProblemNameBuilder,
    max_initial_points: int | None,
    seed: int,
) -> None:
    n_dim = 10
    m_samples = 20
    rng = np.random.default_rng(seed)
    datasets = [_conditioned_dataset(rng, m_samples, n_dim) for _ in range(15)]
    g_coeffs = np.array([0.1, 0.1])
    initial_points = _limit_initial_points(rng.uniform(-1, 1, (200, n_dim)), max_initial_points)

    def add(name, f1_s, f2_s, f1_e, f2_e, grad1, grad2):
        problems.append(
            _pack_learning_problem(
                names.make(name), f1_s, f2_s, f1_e, f2_e, grad1, grad2, initial_points, g_coeffs
            )
        )

    A1, b1, _ = datasets[0]
    A2, _, y2 = datasets[1]
    add(
        "BSR_L1_vs_Hinge",
        lambda x, mu: np.sum(smooth_abs(A1 @ x - b1, mu)) / m_samples,
        lambda x, mu: np.sum(smooth_max(1 - y2 * (A2 @ x), mu)) / m_samples,
        lambda x: np.sum(np.abs(A1 @ x - b1)) / m_samples,
        lambda x: np.sum(np.maximum(0, 1 - y2 * (A2 @ x))) / m_samples,
        lambda x, mu: (A1.T @ grad_smooth_abs(A1 @ x - b1, mu)) / m_samples,
        lambda x, mu: (A2.T @ (grad_smooth_max(1 - y2 * (A2 @ x), mu) * (-y2))) / m_samples,
    )

    A3, b3, _ = datasets[2]
    A4, b4, _ = datasets[3]
    q_pinball = 0.1
    add(
        "BSR_Pinball_vs_ReLU",
        lambda x, mu: np.sum(q_pinball * (A3 @ x - b3) + smooth_max(-(A3 @ x - b3), mu)) / m_samples,
        lambda x, mu: np.sum(smooth_abs(smooth_max(A4 @ x, mu) - b4, mu)) / m_samples,
        lambda x: np.sum(np.maximum(q_pinball * (A3 @ x - b3), (q_pinball - 1) * (A3 @ x - b3))) / m_samples,
        lambda x: np.sum(np.abs(np.maximum(A4 @ x, 0) - b4)) / m_samples,
        lambda x, mu: (A3.T @ (q_pinball - grad_smooth_max(-(A3 @ x - b3), mu))) / m_samples,
        lambda x, mu: (
            (A4.T @ (grad_smooth_abs(smooth_max(A4 @ x, mu) - b4, mu) * grad_smooth_max(A4 @ x, mu)))
            / m_samples
        ),
    )

    A5, b5, _ = datasets[4]
    A6, _, y6 = datasets[5]
    eps_reg = 0.5
    add(
        "BSR_Eps_vs_Perceptron",
        lambda x, mu: np.sum(smooth_max(smooth_abs(A5 @ x - b5, mu) - eps_reg, mu)) / m_samples,
        lambda x, mu: np.sum(smooth_max(-y6 * (A6 @ x), mu)) / m_samples,
        lambda x: np.sum(np.maximum(np.abs(A5 @ x - b5) - eps_reg, 0)) / m_samples,
        lambda x: np.sum(np.maximum(0, -y6 * (A6 @ x))) / m_samples,
        lambda x, mu: (
            (
                A5.T
                @ (
                    grad_smooth_max(smooth_abs(A5 @ x - b5, mu) - eps_reg, mu)
                    * grad_smooth_abs(A5 @ x - b5, mu)
                )
            )
            / m_samples
        ),
        lambda x, mu: (A6.T @ (grad_smooth_max(-y6 * (A6 @ x), mu) * (-y6))) / m_samples,
    )

    A7, b7, _ = datasets[6]
    A8, b8, _ = datasets[7]
    add(
        "BSR_PosErr_vs_NegErr",
        lambda x, mu: np.sum(smooth_max(A7 @ x - b7, mu)) / m_samples,
        lambda x, mu: np.sum(smooth_max(-(A8 @ x - b8), mu)) / m_samples,
        lambda x: np.sum(np.maximum(A7 @ x - b7, 0)) / m_samples,
        lambda x: np.sum(np.maximum(-(A8 @ x - b8), 0)) / m_samples,
        lambda x, mu: (A7.T @ grad_smooth_max(A7 @ x - b7, mu)) / m_samples,
        lambda x, mu: (A8.T @ (-grad_smooth_max(-(A8 @ x - b8), mu))) / m_samples,
    )

    A9, b9, _ = datasets[8]
    A10, _, y10 = datasets[9]
    alpha = 0.1
    add(
        "BSR_LeakyReLU_vs_LargeHinge",
        lambda x, mu: (
            np.sum(smooth_abs(alpha * (A9 @ x) + (1 - alpha) * smooth_max(A9 @ x, mu) - b9, mu)) / m_samples
        ),
        lambda x, mu: np.sum(smooth_max(2 - y10 * (A10 @ x), mu)) / m_samples,
        lambda x: np.sum(np.abs(np.maximum(A9 @ x, alpha * (A9 @ x)) - b9)) / m_samples,
        lambda x: np.sum(np.maximum(0, 2 - y10 * (A10 @ x))) / m_samples,
        lambda x, mu: (
            (
                A9.T
                @ (
                    grad_smooth_abs(alpha * (A9 @ x) + (1 - alpha) * smooth_max(A9 @ x, mu) - b9, mu)
                    * (alpha + (1 - alpha) * grad_smooth_max(A9 @ x, mu))
                )
            )
            / m_samples
        ),
        lambda x, mu: (A10.T @ (grad_smooth_max(2 - y10 * (A10 @ x), mu) * (-y10))) / m_samples,
    )

    A11, b11, _ = datasets[10]
    A12, b12, _ = datasets[11]
    add(
        "BSR_LAD",
        lambda x, mu: np.sum(smooth_abs(A11 @ x - b11, mu)) / m_samples,
        lambda x, mu: np.sum(smooth_abs(A12 @ x - b12, mu)) / m_samples,
        lambda x: np.sum(np.abs(A11 @ x - b11)) / m_samples,
        lambda x: np.sum(np.abs(A12 @ x - b12)) / m_samples,
        lambda x, mu: (A11.T @ grad_smooth_abs(A11 @ x - b11, mu)) / m_samples,
        lambda x, mu: (A12.T @ grad_smooth_abs(A12 @ x - b12, mu)) / m_samples,
    )

    A13, b13, _ = datasets[12]
    q1, q2 = 0.1, 0.9
    add(
        "BSR_Pinball",
        lambda x, mu: np.sum(q1 * (A13 @ x - b13) + smooth_max(-(A13 @ x - b13), mu)) / m_samples,
        lambda x, mu: np.sum(q2 * (A13 @ x - b13) + smooth_max(-(A13 @ x - b13), mu)) / m_samples,
        lambda x: np.sum(np.maximum(q1 * (A13 @ x - b13), (q1 - 1) * (A13 @ x - b13))) / m_samples,
        lambda x: np.sum(np.maximum(q2 * (A13 @ x - b13), (q2 - 1) * (A13 @ x - b13))) / m_samples,
        lambda x, mu: (A13.T @ (q1 - grad_smooth_max(-(A13 @ x - b13), mu))) / m_samples,
        lambda x, mu: (A13.T @ (q2 - grad_smooth_max(-(A13 @ x - b13), mu))) / m_samples,
    )

    A14, _, y14 = datasets[13]
    A15, _, y15 = datasets[14]
    add(
        "BSR_Hinge",
        lambda x, mu: np.sum(smooth_max(1 - y14 * (A14 @ x), mu)) / m_samples,
        lambda x, mu: np.sum(smooth_max(1 - y15 * (A15 @ x), mu)) / m_samples,
        lambda x: np.sum(np.maximum(0, 1 - y14 * (A14 @ x))) / m_samples,
        lambda x: np.sum(np.maximum(0, 1 - y15 * (A15 @ x))) / m_samples,
        lambda x, mu: (A14.T @ (grad_smooth_max(1 - y14 * (A14 @ x), mu) * (-y14))) / m_samples,
        lambda x, mu: (A15.T @ (grad_smooth_max(1 - y15 * (A15 @ x), mu) * (-y15))) / m_samples,
    )


def _pack_sparse_problem(name: str, A: np.ndarray, b: np.ndarray, initial_points: np.ndarray) -> Problem:
    m = A.shape[0]
    g_coeffs = np.array([0.5 / m, 0.5 / m])

    def f1_smooth(x: np.ndarray, mu: float):
        return np.mean(smooth_abs(A @ x - b, mu))

    def f2_smooth(x: np.ndarray, mu: float):
        return np.mean(smooth_max(A @ x, mu) - b)

    def f1_exact(x: np.ndarray):
        return np.mean(np.abs(A @ x - b))

    def f2_exact(x: np.ndarray):
        return np.mean(np.maximum(A @ x, 0) - b)

    def grad_f1(x: np.ndarray, mu: float):
        return (A.T @ grad_smooth_abs(A @ x - b, mu)) / m

    def grad_f2(x: np.ndarray, mu: float):
        return (A.T @ grad_smooth_max(A @ x, mu)) / m

    def g_vec(x: np.ndarray):
        return np.array([g_coeffs[0] * np.linalg.norm(x, ord=1), g_coeffs[1] * np.linalg.norm(x, ord=1)])

    return {
        "name": name,
        "f_vec": lambda x, mu: np.array([f1_smooth(x, mu), f2_smooth(x, mu)]),
        "g_vec": g_vec,
        "jac_f": lambda x, mu: np.array([grad_f1(x, mu), grad_f2(x, mu)]),
        "prox_wsum_g": lambda x, penalty: soft_threshold(x, penalty),
        "f11": lambda x: f1_exact(x) + g_coeffs[0] * np.linalg.norm(x, ord=1),
        "f22": lambda x: f2_exact(x) + g_coeffs[1] * np.linalg.norm(x, ord=1),
        "grad_f1": grad_f1,
        "grad_f2": grad_f2,
        "initial_points": initial_points,
        "g_coeffs": g_coeffs,
    }


def _add_sparse_problems(
    problems: list[Problem],
    names: ProblemNameBuilder,
    max_initial_points: int | None,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    for m, n in [(500, 100)]:
        for sparsity in [0.8, 0.6, 0.4, 0.2, 0.1]:
            A = rng.standard_normal((m, n))
            x_true = rng.standard_normal(n) * rng.binomial(1, 1.0 - sparsity, n)
            b = A @ x_true + rng.standard_normal(m) * 0.1
            initial_points = _limit_initial_points(rng.uniform(0, 1, (200, n)), max_initial_points)
            base_name = f"SparseOpt_{m}x{n}_Sp{sparsity:.1f}"
            problems.append(_pack_sparse_problem(names.make(base_name), A, b, initial_points))


def _normalize_groups(groups: Iterable[str] | None) -> set[str]:
    if groups is None:
        return set(VALID_GROUPS)
    normalized = {group.strip().lower() for group in groups if group.strip()}
    unknown = normalized - set(VALID_GROUPS)
    if unknown:
        raise ValueError(f"Unknown problem group(s): {', '.join(sorted(unknown))}")
    return normalized


def create_test_problems(
    groups: Iterable[str] | None = None,
    max_initial_points: int | None = None,
    seed: int = 42,
) -> list[Problem]:
    """Create benchmark problems in stable numbered order."""

    selected = _normalize_groups(groups)
    problems: list[Problem] = []
    names = ProblemNameBuilder()

    if "classical" in selected:
        _add_classical_problems(problems, names, max_initial_points)
    if "learning" in selected:
        _add_learning_problems(problems, names, max_initial_points, seed)
    if "sparse" in selected:
        _add_sparse_problems(problems, names, max_initial_points, seed)

    return problems
