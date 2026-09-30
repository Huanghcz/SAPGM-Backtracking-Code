"""Unregularized simplex QPs: analytic solutions or checked KKT residuals."""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.optimize import minimize

# Optional observation hook for detailed QP work accounting.
# No optimization inputs, tolerances, or return values are changed.
WORK_OBSERVER = None


def observe_work(name):
    if WORK_OBSERVER is not None:
        WORK_OBSERVER(name)


class QPFailure(RuntimeError):
    pass


@dataclass
class SimplexSolution:
    weights: np.ndarray
    aggregate: np.ndarray
    gap: float
    value: float
    iterations: int
    certificate: str = "simplex-gap"


def solve_simplex(columns, offsets=None, weight=1.0, tolerance=1e-9, initial=None):
    """Minimize ||G lambda||^2/(2u)+a.lambda on the probability simplex.

    The mathematical subproblem is not changed by diagonal regularization or
    fallback weights. Singleton/two-column problems have analytic solutions;
    larger problems require an explicit gap or scaled KKT residual check.
    """
    G = np.asarray(columns, dtype=float)
    if G.ndim != 2 or not np.isfinite(G).all() or weight <= 0 or not np.isfinite(weight):
        raise QPFailure("invalid QP input")
    m = G.shape[1]
    a = np.zeros(m) if offsets is None else np.asarray(offsets, dtype=float)
    if a.shape != (m,) or not np.isfinite(a).all() or m == 0:
        raise QPFailure("invalid QP offsets")
    shift = float(a.min())
    a = a - shift

    def evaluate(w):
        p = G @ w
        grad = G.T @ p / weight + a
        val = 0.5 * float(p @ p) / weight + float(a @ w)
        gap = max(0.0, float(w @ grad - grad.min()))
        return val, grad, p, gap

    if m == 1:
        val, _, p, gap = evaluate(np.ones(1))
        return SimplexSolution(np.ones(1), p, gap, val + shift, 0)
    if m == 2:
        diff = G[:, 1] - G[:, 0]
        curv = float(diff @ diff) / weight
        if not np.isfinite(curv):
            raise QPFailure("QP curvature overflow")
        # Compute each weight from its own endpoint.  Subtracting a tiny
        # weight from one and then recovering it loses extreme-scale cuts.
        if curv > 0:
            w2 = float(np.clip(-(float(diff @ G[:, 0]) / weight + a[1] - a[0]) / curv, 0, 1))
            w1 = float(np.clip((float(diff @ G[:, 1]) / weight + a[1] - a[0]) / curv, 0, 1))
            w = np.array([w1, w2])
            w /= w.sum()
        else:
            w = np.array([1.0, 0.0]) if a[0] <= a[1] else np.array([0.0, 1.0])
        val, _, p, gap = evaluate(w)
        # This is the closed-form minimizer of a scalar convex quadratic.
        # Its unscaled dual gap can be ill-conditioned for exponential cuts.
        return SimplexSolution(w, p, gap, val + shift, 0, "analytic-two-columns")
    diagonal = np.sum(G * G, axis=0) / weight
    w = np.zeros(m)
    w[int(np.argmin(0.5 * diagonal + a))] = 1.0
    if initial is not None and len(initial) == m and np.min(initial) >= 0 and np.sum(initial) > 0:
        candidate = np.asarray(initial, dtype=float) / np.sum(initial)
        if evaluate(candidate)[0] < evaluate(w)[0]:
            w = candidate
    # Normalize small as well as large models.  Flooring the scale at one
    # makes SLSQP's absolute ftol stop prematurely for small sparse-problem
    # gradients; the unscaled KKT test below still controls acceptance.
    scale = max(np.finfo(float).tiny, float(diagonal.max()), float(np.max(np.abs(a))))
    count = 0
    # Exact variable substitution z_j=s_j*lambda_j handles extremely large
    # exponential cuts without losing their tiny but significant weights.
    if np.max(diagonal) > 1e12:
        s = np.maximum(1.0, np.maximum(np.sqrt(diagonal), np.sqrt(np.abs(a))))
        C = G / s
        b = a / s
        c = 1 / s

        def scaled(z):
            p = C @ z
            return 0.5 * float(p @ p) / weight + float(b @ z), C.T @ p / weight + b

        res = minimize(
            lambda z: scaled(z)[0],
            w * s,
            jac=lambda z: scaled(z)[1],
            method="SLSQP",
            bounds=[(0.0, None)] * m,
            constraints={"type": "eq", "fun": lambda z: float(c @ z - 1.0), "jac": lambda z: c},
            options={"ftol": 1e-12, "maxiter": 500},
        )
        count += int(res.nit)
        if np.isfinite(res.x).all() and res.x.min() >= -1e-7 and abs(c @ res.x - 1) < 1e-7:
            z = np.maximum(res.x, 0.0)
            z /= c @ z
            trial = z / s
            val, _, p, gap = evaluate(trial)
            nu = float(p @ p) / weight + float(a @ trial)
            slack = C.T @ p / weight + b - nu * c
            scaled_tol = 1e-8 * max(1.0, np.linalg.norm(p) / weight)
            if slack.min() >= -scaled_tol and np.max(np.abs(z * slack)) <= 1e-8 * max(1.0, abs(val)):
                return SimplexSolution(trial, p, gap, val + shift, count, "scaled-kkt")
            if val < evaluate(w)[0]:
                w = trial
    for objective_scale in (scale, 1.0, 0.01 * scale):
        res = minimize(
            lambda z: evaluate(z)[0] / objective_scale,
            w,
            jac=lambda z: evaluate(z)[1] / objective_scale,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda z: float(z.sum() - 1), "jac": lambda z: np.ones(m)},
            options={"ftol": 1e-15, "maxiter": 500},
        )
        count += int(res.nit)
        if np.isfinite(res.x).all() and np.min(res.x) >= -1e-7 and abs(res.x.sum() - 1) < 1e-6:
            trial = np.clip(res.x, 0, 1)
            trial /= trial.sum()
            if evaluate(trial)[0] <= evaluate(w)[0] + 1e-12 * max(1.0, evaluate(w)[0]):
                w = trial
        val, grad, p, gap = evaluate(w)
        if gap <= tolerance * max(1.0, abs(val)):
            return SimplexSolution(w, p, gap, val + shift, count)
        # Remove numerical error on the active face without changing the QP.
        active = np.flatnonzero(w > 1e-9)
        if len(active) > 1:
            H = (G[:, active].T @ G[:, active]) / weight
            s = max(1.0, float(np.max(np.abs(H))), float(np.max(np.abs(a[active]))))
            K = np.block([[H / s, np.ones((len(active), 1))], [np.ones((1, len(active))), np.zeros((1, 1))]])
            observe_work("qp_active_face_solves")
            sol = np.linalg.lstsq(K, np.r_[-a[active] / s, 1.0], rcond=1e-13)[0][:-1]
            if sol.min() >= -1e-10:
                trial = np.zeros(m)
                trial[active] = np.maximum(sol, 0)
                trial /= trial.sum()
                if evaluate(trial)[0] <= val + 1e-12 * max(1.0, abs(val)):
                    w = trial
                val, grad, p, gap = evaluate(w)
                if gap <= tolerance * max(1.0, abs(val)):
                    return SimplexSolution(w, p, gap, val + shift, count)
    # In the two-dimensional benchmarks an optimum has a representation on
    # at most three affinely independent columns. Enumerate these supports
    # only if the general solver did not provide a certificate. This avoids
    # the normal-equation conditioning of a large rank-two dual Hessian.
    if G.shape[0] == 2 and m <= 100:
        candidates = [w]
        for i, j in combinations(range(m), 2):
            diff = G[:, j] - G[:, i]
            curv = float(diff @ diff) / weight
            if curv <= 0 or not np.isfinite(curv):
                continue
            t = float(np.clip(-(float(diff @ G[:, i]) / weight + a[j] - a[i]) / curv, 0, 1))
            z = np.zeros(m)
            z[i] = 1 - t
            z[j] = t
            candidates.append(z)
        ids = np.array(list(combinations(range(m), 3)))
        if len(ids):
            bases = G[:, ids[:, 0]].T
            D = np.stack((G[:, ids[:, 1]].T - bases, G[:, ids[:, 2]].T - bases), axis=2)
            determinant = np.linalg.det(D)
            sizes = np.linalg.norm(D[:, :, 0], axis=1) * np.linalg.norm(D[:, :, 1], axis=1)
            good = np.abs(determinant) > 1e-12 * np.maximum(sizes, 1e-300)
            ids = ids[good]
            D = D[good]
            bases = bases[good]
            if len(ids):
                rhs = -weight * np.stack((a[ids[:, 1]] - a[ids[:, 0]], a[ids[:, 2]] - a[ids[:, 0]]), axis=1)
                aggregate = np.linalg.solve(np.swapaxes(D, 1, 2), rhs[..., None])[..., 0]
                t = np.linalg.solve(D, (aggregate - bases)[..., None])[..., 0]
                ww = np.column_stack((1 - t.sum(1), t))
                for support, coeff in zip(ids[ww.min(1) >= -1e-12], ww[ww.min(1) >= -1e-12]):
                    z = np.zeros(m)
                    z[support] = np.maximum(coeff, 0)
                    z /= z.sum()
                    candidates.append(z)
        values = np.array([evaluate(z)[0] for z in candidates])
        for idx in np.argsort(values)[:10]:
            z = candidates[idx]
            v, _, p, gap = evaluate(z)
            if gap <= tolerance * max(1.0, abs(v)):
                return SimplexSolution(z, p, gap, v + shift, count)
        w = candidates[int(values.argmin())]
    # Pairwise exact coordinate updates provide a bounded, checked fallback.
    for j in range(3000):
        val, grad, p, gap = evaluate(w)
        if gap <= tolerance * max(1.0, abs(val)):
            return SimplexSolution(w, p, gap, val + shift, count + j)
        enter = int(grad.argmin())
        active = np.flatnonzero(w > 1e-15)
        leave = int(active[np.argmax(grad[active])])
        diff = G[:, enter] - G[:, leave]
        curvature = float(diff @ diff) / weight
        step = (
            min(float(w[leave]), float((grad[leave] - grad[enter]) / curvature))
            if curvature > 0
            else float(w[leave])
        )
        if step <= 0:
            break
        observe_work("qp_coordinate_updates")
        w[leave] -= step
        w[enter] += step
    raise QPFailure(f"simplex KKT gap {gap:.3e} exceeds {tolerance * max(1.0, abs(val)):.3e}")
