from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .smoothing import smooth_abs, smooth_max


ScalarFunction = Callable[[np.ndarray], float]
SmoothFunction = Callable[[np.ndarray, float], float]


@dataclass(frozen=True)
class MakelaPair:
    name: str
    f1_smooth: SmoothFunction
    f2_smooth: SmoothFunction
    f1_exact: ScalarFunction
    f2_exact: ScalarFunction
    low: float
    high: float


def cb3_exact(x):
    return np.max([x[0] ** 4 + x[1] ** 2, (2 - x[0]) ** 2 + (2 - x[1]) ** 2, 2 * np.exp(x[1] - x[0])])


def cb3_smooth(x, mu):
    t1 = x[0] ** 4 + x[1] ** 2
    t2 = (2 - x[0]) ** 2 + (2 - x[1]) ** 2
    t3 = 2 * np.exp(x[1] - x[0])
    res1 = t1 + smooth_max(t2 - t1, mu)
    return res1 + smooth_max(t3 - res1, mu)


def dem_exact(x):
    return np.max([5 * x[0] + x[1], -5 * x[0] + x[1], x[0] ** 2 + x[1] ** 2 + 4 * x[1]])


def dem_smooth(x, mu):
    t1 = 5 * x[0] + x[1]
    t2 = -5 * x[0] + x[1]
    t3 = x[0] ** 2 + x[1] ** 2 + 4 * x[1]
    res1 = t1 + smooth_max(t2 - t1, mu)
    return res1 + smooth_max(t3 - res1, mu)


def ql_exact(x):
    base = x[0] ** 2 + x[1] ** 2
    return np.max([base, base + 10 * (-4 * x[0] - x[1] + 4), base + 10 * (-x[0] - 2 * x[1] + 6)])


def ql_smooth(x, mu):
    base = x[0] ** 2 + x[1] ** 2
    t1 = base
    t2 = base + 10 * (-4 * x[0] - x[1] + 4)
    t3 = base + 10 * (-x[0] - 2 * x[1] + 6)
    res1 = t1 + smooth_max(t2 - t1, mu)
    return res1 + smooth_max(t3 - res1, mu)


def lq_exact(x):
    return np.max([-x[0] - x[1], -x[0] - x[1] + x[0] ** 2 + x[1] ** 2 - 1])


def lq_smooth(x, mu):
    t1 = -x[0] - x[1]
    t2 = t1 + x[0] ** 2 + x[1] ** 2 - 1
    return t1 + smooth_max(t2 - t1, mu)


def mif1_exact(x):
    return -x[0] + 20 * np.maximum(x[0] ** 2 + x[1] ** 2 - 1, 0)


def mif1_smooth(x, mu):
    return -x[0] + 20 * smooth_max(x[0] ** 2 + x[1] ** 2 - 1, mu)


def wolfe_exact(x):
    if x[0] >= np.abs(x[1]):
        return 5 * np.sqrt(9 * x[0] ** 2 + 16 * x[1] ** 2)
    if x[0] > 0:
        return 9 * x[0] + 16 * np.abs(x[1])
    return 9 * x[0] + 16 * np.abs(x[1]) - x[0] ** 9


def wolfe_smooth(x, mu):
    abs_x1 = smooth_abs(x[1], mu)
    if x[0] >= np.abs(x[1]):
        return 5 * np.sqrt(9 * x[0] ** 2 + 16 * x[1] ** 2 + mu)
    if x[0] > 0:
        return 9 * x[0] + 16 * abs_x1
    return 9 * x[0] + 16 * abs_x1 - x[0] ** 9


def cres_exact(x):
    return np.max([x[0] ** 2 + (x[1] - 1) ** 2 + x[1] - 1, -(x[0] ** 2) - (x[1] - 1) ** 2 + x[1] + 1])


def cres_smooth(x, mu):
    t1 = x[0] ** 2 + (x[1] - 1) ** 2 + x[1] - 1
    t2 = -(x[0] ** 2) - (x[1] - 1) ** 2 + x[1] + 1
    return t1 + smooth_max(t2 - t1, mu)


def mif2_exact(x):
    v = x[0] ** 2 + x[1] ** 2 - 1
    return -x[0] + 2 * v + 1.75 * np.abs(v)


def mif2_smooth(x, mu):
    v = x[0] ** 2 + x[1] ** 2 - 1
    return -x[0] + 2 * v + 1.75 * smooth_abs(v, mu)


def wf_exact(x):
    t = 10 * x[0] / (x[0] + 0.1)
    return 0.5 * np.max([x[0] + t + 2 * x[1] ** 2, -x[0] + t + 2 * x[1] ** 2, x[0] - t + 2 * x[1] ** 2])


def wf_smooth(x, mu):
    t = 10 * x[0] / (x[0] + 0.1)
    t1 = x[0] + t + 2 * x[1] ** 2
    t2 = -x[0] + t + 2 * x[1] ** 2
    t3 = x[0] - t + 2 * x[1] ** 2
    res1 = t1 + smooth_max(t2 - t1, mu)
    return 0.5 * (res1 + smooth_max(t3 - res1, mu))


def spiral_exact(x):
    radius = np.sqrt(x[0] ** 2 + x[1] ** 2)
    return np.max(
        [
            (x[0] - radius * np.cos(radius)) ** 2 + 0.005 * radius**2,
            (x[1] - radius * np.sin(radius)) ** 2 + 0.005 * radius**2,
        ]
    )


def spiral_smooth(x, mu):
    r2 = x[0] ** 2 + x[1] ** 2
    radius = np.sqrt(r2 + mu)
    t1 = (x[0] - radius * np.cos(radius)) ** 2 + 0.005 * r2
    t2 = (x[1] - radius * np.sin(radius)) ** 2 + 0.005 * r2
    return t1 + smooth_max(t2 - t1, mu)


MAKELA_PAIRS = [
    MakelaPair("Makela_CB3_DEM", cb3_smooth, dem_smooth, cb3_exact, dem_exact, -3, 3),
    MakelaPair("Makela_CB3_QL", cb3_smooth, ql_smooth, cb3_exact, ql_exact, -3, 3),
    MakelaPair("Makela_CB3_LQ", cb3_smooth, lq_smooth, cb3_exact, lq_exact, 0.5, 1.5),
    MakelaPair("Makela_CB3_Mif1", cb3_smooth, mif1_smooth, cb3_exact, mif1_exact, -3, 3),
    MakelaPair("Makela_CB3_Wolfe", cb3_smooth, wolfe_smooth, cb3_exact, wolfe_exact, -3, 3),
    MakelaPair("Makela_DEM_QL", dem_smooth, ql_smooth, dem_exact, ql_exact, -3, 3),
    MakelaPair("Makela_DEM_LQ", dem_smooth, lq_smooth, dem_exact, lq_exact, -3, 3),
    MakelaPair("Makela_DEM_Mif1", dem_smooth, mif1_smooth, dem_exact, mif1_exact, -3, 3),
    MakelaPair("Makela_DEM_Wolfe", dem_smooth, wolfe_smooth, dem_exact, wolfe_exact, -3, 3),
    MakelaPair("Makela_QL_LQ", ql_smooth, lq_smooth, ql_exact, lq_exact, -3, 3),
    MakelaPair("Makela_QL_Mif1", ql_smooth, mif1_smooth, ql_exact, mif1_exact, -3, 3),
    MakelaPair("Makela_QL_Wolfe", ql_smooth, wolfe_smooth, ql_exact, wolfe_exact, -3, 3),
    MakelaPair("Makela_LQ_Mif1", lq_smooth, mif1_smooth, lq_exact, mif1_exact, 0.5, 1.5),
    MakelaPair("Makela_LQ_Wolfe", lq_smooth, wolfe_smooth, lq_exact, wolfe_exact, -3, 3),
    MakelaPair("Makela_Mif1_Wolfe", mif1_smooth, wolfe_smooth, mif1_exact, wolfe_exact, -3, 3),
    MakelaPair("Makela_Cres_Mif2", cres_smooth, mif2_smooth, cres_exact, mif2_exact, -0.5, 1.5),
    MakelaPair("Makela_Mif2_WF", mif2_smooth, wf_smooth, mif2_exact, wf_exact, -3, 3),
    MakelaPair("Makela_Mif2_Spi", mif2_smooth, spiral_smooth, mif2_exact, spiral_exact, -3, 3),
]
