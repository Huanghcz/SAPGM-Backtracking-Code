from __future__ import annotations

import numpy as np


def extract_non_dominated_points(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.array([])
    try:
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

        return points[NonDominatedSorting().do(points, only_non_dominated_front=True)]
    except Exception:
        mask = np.ones(len(points), dtype=bool)
        for i, point in enumerate(points):
            if not mask[i]:
                continue
            dominated = np.all(points <= point, axis=1) & np.any(points < point, axis=1)
            if np.any(dominated):
                mask[i] = False
        return points[mask]


def purity(front: np.ndarray, reference: np.ndarray, threshold: float = 1e-4) -> float:
    if len(reference) == 0 or len(front) == 0:
        return 0.0
    count = 0
    for point in front:
        if np.any(np.linalg.norm(reference - point, axis=1) < threshold):
            count += 1
    return count / len(reference)


def spread_metrics(front: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    if len(reference) == 0 or len(front) <= 1:
        return np.inf, np.inf

    n_objectives = reference.shape[1]
    gamma = 0.0
    delta = 0.0

    for j in range(n_objectives):
        sorted_values = np.sort(front[:, j])
        ref_min = np.min(reference[:, j])
        ref_max = np.max(reference[:, j])
        gaps = sorted_values[1:] - sorted_values[:-1]
        start_gap = sorted_values[0] - ref_min
        end_gap = ref_max - sorted_values[-1]
        gamma = max(gamma, np.max(gaps), start_gap, end_gap)

        avg_gap = np.mean(gaps)
        denom = start_gap + end_gap + (len(sorted_values) - 1) * avg_gap
        delta = max(
            delta, (start_gap + end_gap + np.sum(np.abs(gaps - avg_gap))) / denom if denom else np.inf
        )

    return gamma, delta


def hypervolume(front: np.ndarray, reference_front: np.ndarray) -> float:
    if len(front) == 0 or len(reference_front) == 0:
        return 0.0
    try:
        from pymoo.indicators.hv import Hypervolume

        return float(Hypervolume(pf=reference_front).do(front))
    except Exception:
        ref_point = np.max(reference_front, axis=0) + 1.0
        clipped = front[np.argsort(front[:, 0])]
        hv = 0.0
        prev_f2 = ref_point[1]
        for f1, f2 in clipped:
            width = max(ref_point[0] - f1, 0.0)
            height = max(prev_f2 - f2, 0.0)
            hv += width * height
            prev_f2 = min(prev_f2, f2)
        return float(hv)
