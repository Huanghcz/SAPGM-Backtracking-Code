"""Unsmoothed component subgradients for the existing 34 benchmark definitions."""

import numpy as np
from .makela import MAKELA_PAIRS


def classical_gradient(name, x):
    a, b = x
    r = np.linalg.norm(x)
    if name == "cb3_exact":
        e = 2 * np.exp(b - a)
        vals = [a**4 + b * b, (2 - a) ** 2 + (2 - b) ** 2, e]
        return np.array([[4 * a**3, 2 * b], [2 * a - 4, 2 * b - 4], [-e, e]])[np.argmax(vals)]
    if name == "dem_exact":
        return np.array([[5, 1], [-5, 1], [2 * a, 2 * b + 4]])[
            np.argmax([5 * a + b, -5 * a + b, a * a + b * b + 4 * b])
        ]
    if name == "ql_exact":
        return (
            2 * x
            + np.array([[0, 0], [-40, -10], [-10, -20]])[
                np.argmax([0, 10 * (-4 * a - b + 4), 10 * (-a - 2 * b + 6)])
            ]
        )
    if name == "lq_exact":
        return np.array([-1.0, -1.0]) + (2 * x if r * r > 1 else 0)
    if name == "mif1_exact":
        return np.array([-1.0, 0.0]) + (40 * x if r * r > 1 else 0)
    if name == "wolfe_exact":
        if a >= abs(b):
            q = np.sqrt(9 * a * a + 16 * b * b)
            return 5 * np.array([9 * a, 16 * b]) / q if q else np.zeros(2)
        return np.array([9 - (9 * a**8 if a <= 0 else 0), 16 * np.sign(b)])
    if name == "cres_exact":
        v = [a * a + (b - 1) ** 2 + b - 1, -a * a - (b - 1) ** 2 + b + 1]
        return np.array([[2 * a, 2 * b - 1], [-2 * a, 3 - 2 * b]])[np.argmax(v)]
    if name == "mif2_exact":
        return np.array([-1.0, 0.0]) + (4 + 3.5 * np.sign(r * r - 1)) * x
    if name == "wf_exact":
        t = 10 * a / (a + 0.1)
        dt = 1 / (a + 0.1) ** 2
        return (
            0.5
            * np.array([[1 + dt, 4 * b], [-1 + dt, 4 * b], [1 - dt, 4 * b]])[
                np.argmax([a + t, -a + t, a - t])
            ]
        )
    if name == "spiral_exact":
        if r == 0:
            return np.zeros(2)
        u = a - r * np.cos(r)
        v = b - r * np.sin(r)
        if u * u >= v * v:
            return 2 * u * (np.array([1.0, 0.0]) - (np.cos(r) - r * np.sin(r)) * x / r) + 0.01 * x
        return 2 * v * (np.array([0.0, 1.0]) - (np.sin(r) + r * np.cos(r)) * x / r) + 0.01 * x
    raise ValueError(name)


def attach_exact_oracles(p):
    m = p.get("n_obj", 2)
    p["objective_functions"] = [p[f"f{i}{i}"] for i in range(1, m + 1)]
    if m == 3:
        p["convex_components"] = [True] * m
        ce = p["ce_problem"]

        def jac(x):
            x = np.asarray(x)
            diff = x - ce.targets_array
            if ce.kind == "amdmp":
                q = diff @ ce.q_matrix_array
                dist = np.sqrt(np.maximum(np.sum(q * diff, axis=1), 0))
                g = np.divide(q, dist[:, None], out=np.zeros_like(q), where=dist[:, None] > 0)
            else:
                dist = np.linalg.norm(diff, axis=1)
                g = np.divide(diff, dist[:, None], out=np.zeros_like(diff), where=dist[:, None] > 0)
                if ce.kind == "rhmdmp":
                    g *= np.where(dist > ce.radius, 1 + ce.rho, 1)[:, None]
            d = x - ce.project_pareto_set(x)
            dn = np.linalg.norm(d)
            return g + (ce.eta * d / dn if dn > 1e-12 else 0)

        p["subgradient_functions"] = [lambda x, i=i: jac(x)[i] for i in range(m)]
    elif "Makela" in p["name"]:
        index = int(p["name"][4:6]) - 1
        pair = MAKELA_PAIRS[index]
        funcs = [pair.f1_exact, pair.f2_exact]
        # Mifflin2 is max(.25*q,3.75*q)-x1 with q=||x||^2-1.
        # The three stress components below are not globally convex.
        p["convex_components"] = [f.__name__ not in ("cres_exact", "wf_exact", "spiral_exact") for f in funcs]
        p["subgradient_functions"] = [
            lambda x, i=i: (
                classical_gradient(funcs[i].__name__, np.asarray(x)) + p["g_coeffs"][i] * np.sign(x)
            )
            for i in range(m)
        ]
    else:
        p["convex_components"] = [True] * m
        # At mu=0, the piecewise smoothing helpers select actual abs/hinge subgradients.
        p["subgradient_functions"] = [
            lambda x, i=i: p[f"grad_f{i + 1}"](x, 0.0) + p["g_coeffs"][i] * np.sign(x) for i in range(m)
        ]
    for i, g in enumerate(p["subgradient_functions"]):
        p[f"subgrad_F{i + 1}"] = g
    return p
