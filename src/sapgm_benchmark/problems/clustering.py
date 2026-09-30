"""A normalized convex biobjective clustering instance (NumPy only).

The graph is frozen from observations. Labels are returned separately and never
used by the objectives, graph, starting points, or reference optimizer.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class ClusteringProblem:
    X: np.ndarray
    a: np.ndarray
    b: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=float)
        self.n, self.d = self.X.shape
        self.mean = self.X.mean(axis=0)
        self.T = float(np.sum((self.X - self.mean) ** 2))
        self.C = float(self.w @ np.linalg.norm(self.B(self.X), axis=1))
        self.lo, self.hi = self.X.min(axis=0), self.X.max(axis=0)
        assert self.T > 0 and self.C > 0
        assert np.all(self.w > 0) and np.isclose(self.w.sum(), 1)

    def B(self, U):
        return U[self.a] - U[self.b]

    def BT(self, Q):
        return np.column_stack(
            [
                np.bincount(self.a, weights=Q[:, j], minlength=self.n)
                - np.bincount(self.b, weights=Q[:, j], minlength=self.n)
                for j in range(self.d)
            ]
        )

    def values(self, U, mu=0.0):
        U = np.asarray(U).reshape(self.X.shape)
        norms = np.linalg.norm(self.B(U), axis=1) / self.C
        fusion = self.w @ (np.hypot(norms, mu) - mu)
        return np.array([np.sum((U - self.X) ** 2) / self.T, fusion])

    def jacobian(self, U, mu):
        if mu <= 0:
            raise ValueError("The smoothing Jacobian requires mu > 0.")
        U = np.asarray(U).reshape(self.X.shape)
        D = self.B(U)
        denom = np.sqrt(np.sum(D * D, axis=1) + (mu * self.C) ** 2)
        Q = (self.w / self.C / denom)[:, None] * D
        return np.stack([(2 * (U - self.X) / self.T).ravel(), self.BT(Q).ravel()])

    def project(self, U):
        return np.clip(np.asarray(U).reshape(self.X.shape), self.lo, self.hi)

    def sapgm_interface(self):
        def g(z):
            U = np.asarray(z).reshape(self.X.shape)
            feasible = np.all(U >= self.lo) and np.all(U <= self.hi)
            return np.zeros(2) if feasible else np.full(2, np.inf)

        return {
            "f_vec": lambda z, mu: self.values(z, mu),
            "jac_f": lambda z, mu: self.jacobian(z, mu),
            "g_vec": g,
            "prox_weighted_g": lambda z, step, weights: self.project(z).ravel(),
        }


def make_problem(seed=42, per_group=30, rho=0.05, neighbors=6):
    rng = np.random.default_rng(seed)
    centers = np.array([[-1.5, 0.0], [0.0, 0.2], [2.8, 1.5]])
    raw = np.vstack([rng.normal(c, 0.18, size=(per_group, 2)) for c in centers])
    X = (raw - raw.mean(axis=0)) / raw.std(axis=0, ddof=0)
    n = len(X)
    distances = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    radii = np.sort(distances, axis=1)[:, neighbors]
    a, b = np.triu_indices(n, 1)
    kernel = np.exp(-(distances[a, b] ** 2) / (radii[a] * radii[b]))
    w = (1 - rho) * kernel / kernel.sum() + rho / len(a)
    problem = ClusteringProblem(X, a, b, w)
    return problem, np.repeat(np.arange(3), per_group), raw, radii


def make_starts(problem, seed=101):
    rng = np.random.default_rng(seed)
    starts = []
    for t in np.linspace(0.05, 0.95, 12):
        perturbation = rng.normal(0, 0.02, size=problem.X.shape)
        starts.append(problem.project(problem.mean + t * (problem.X - problem.mean) + perturbation))
    starts.extend(rng.uniform(problem.lo, problem.hi, size=(12, *problem.X.shape)))
    return np.stack(starts)


def project_dual(Q, radii):
    norms = np.linalg.norm(Q, axis=1)
    factors = np.minimum(1.0, radii / np.maximum(norms, np.finfo(float).tiny))
    return Q * factors[:, None]


def solve_reference(problem, theta, initial=None, tol=1e-8, max_iter=50000):
    """Accelerated projected dual ascent, certified on nonsmooth objectives.

    P_theta = theta * F1 + (1-theta) * F2; acoef = 2*theta/T.
    D(Q) = <B^T Q, X> - ||B^T Q||^2/(2*acoef),
    ||Q_e|| <= (1-theta)*w_e/C.
    Complete-graph ||B||^2 = n, hence a safe dual step is acoef/n.
    The unconstrained dual remains a valid lower bound with the box constraint.
    """
    if not 0 < theta < 1:
        raise ValueError("Use analytic endpoints for theta=0 or theta=1.")
    acoef = 2 * theta / problem.T
    radii = (1 - theta) * problem.w / problem.C
    Q = np.zeros((len(problem.w), problem.d)) if initial is None else initial.copy()
    Q = project_dual(Q, radii)
    Y, momentum = Q.copy(), 1.0
    best_primal, best_dual = np.inf, -np.inf
    best_U, best_Q = None, None
    gap = np.inf
    for iteration in range(1, max_iter + 1):
        U_y = problem.X - problem.BT(Y) / acoef
        new_Q = project_dual(Y + (acoef / problem.n) * problem.B(U_y), radii)
        next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        if np.sum((Y - new_Q) * (new_Q - Q)) > 0:
            next_momentum = 1.0
        Y = new_Q + ((momentum - 1) / next_momentum) * (new_Q - Q) if next_momentum > 1 else new_Q.copy()
        Q, momentum = new_Q, next_momentum
        if iteration == 1 or iteration % 25 == 0:
            V = problem.BT(Q)
            U = problem.project(problem.X - V / acoef)
            primal = float(np.array([theta, 1 - theta]) @ problem.values(U))
            dual = float(np.sum(V * problem.X) - np.sum(V * V) / (2 * acoef))
            if primal < best_primal:
                best_primal, best_U = primal, U.copy()
            if dual > best_dual:
                best_dual, best_Q = dual, Q.copy()
            gap = best_primal - best_dual
            if gap < -1e-10:
                raise ArithmeticError("Weak duality failed.")
            if gap <= tol:
                break
    feasibility = float(np.max(np.linalg.norm(best_Q, axis=1) - radii))
    return (
        best_U,
        best_Q,
        {
            "theta": float(theta),
            "lambda": float((1 - theta) / theta),
            "iterations": iteration,
            "primal": best_primal,
            "dual": best_dual,
            "gap": float(max(0, gap)),
            "certified": bool(gap <= tol and feasibility <= 1e-12),
            "dual_feasibility_violation": max(0, feasibility),
            "f": problem.values(best_U).tolist(),
        },
    )


def partition(U, threshold):
    n = len(U)
    parents = np.arange(n)

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    a, b = np.triu_indices(n, 1)
    for i, j in zip(a, b):
        if np.linalg.norm(U[i] - U[j]) <= threshold:
            parents[root(j)] = root(i)
    roots = np.array([root(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def adjusted_rand(labels, truth):
    _, a = np.unique(labels, return_inverse=True)
    _, b = np.unique(truth, return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=np.int64)
    np.add.at(table, (a, b), 1)
    choose2 = lambda z: np.sum(z * (z - 1) / 2)
    index, row, col = choose2(table), choose2(table.sum(1)), choose2(table.sum(0))
    expected = row * col / (len(a) * (len(a) - 1) / 2)
    denominator = (row + col) / 2 - expected
    return float((index - expected) / denominator) if denominator else 1.0
