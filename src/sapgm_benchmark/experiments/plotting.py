from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import extract_non_dominated_points


COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
MARKERS = ["o", "^", "s", "D", "v", "p", "*", "h"]


def plot_convergence(history: dict, algorithm: str, problem_name: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))

    if "residual" in history:
        plt.plot(history["residual"], label="Residual", color="tab:blue")
    if "rhs" in history:
        plt.plot(history["rhs"], label="Line-search RHS", color="tab:purple")
    if "mu" in history:
        plt.plot(history["mu"], label="Smoothing parameter", linestyle="--", color="tab:green")

    plt.axhline(y=1e-3, color="tab:red", linestyle=":", label="Tolerance")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Value")
    plt.title(f"{algorithm} convergence on {problem_name}")
    handles, _ = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend(loc="best")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / f"{problem_name}_{algorithm}_convergence.png", dpi=250)
    plt.close()


def plot_pareto(problem_name: str, result_frames: dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 7))

    first_frame = next((frame for frame in result_frames.values() if not frame.empty), None)
    if first_frame is not None:
        plt.scatter(
            first_frame["f1_initial"],
            first_frame["f2_initial"],
            color="#9aa0a6",
            marker="x",
            alpha=0.3,
            s=18,
            label="Initial",
        )

    for idx, (algorithm, frame) in enumerate(result_frames.items()):
        if frame.empty:
            continue
        color = COLORS[idx % len(COLORS)]
        marker = MARKERS[idx % len(MARKERS)]
        points = np.column_stack((frame["f1_final"], frame["f2_final"]))
        front = extract_non_dominated_points(points)
        plt.scatter(points[:, 0], points[:, 1], color=color, marker=marker, alpha=0.45, s=16, label=algorithm)
        if len(front):
            plt.scatter(
                front[:, 0],
                front[:, 1],
                facecolors="none",
                edgecolors=color,
                marker=marker,
                s=44,
                linewidths=1.1,
            )

    plt.xlabel("F1")
    plt.ylabel("F2")
    plt.title(f"Pareto front: {problem_name}")
    handles, _ = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend(loc="best", fontsize=8)
    plt.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / f"{problem_name}_pareto.png", dpi=250)
    plt.close()


def plot_performance_profile(
    matrix: np.ndarray, algorithms: list[str], metric: str, higher_is_better: bool, output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    values = np.array(matrix, dtype=float)
    if higher_is_better:
        values = 1.0 / (values + 1e-12)

    values = np.where(np.isinf(values), np.nan, values)
    with np.errstate(invalid="ignore", divide="ignore"):
        best = np.nanmin(values, axis=1, keepdims=True)
        ratios = values / best
        max_ratio = np.nanmax(ratios)

    if np.isnan(max_ratio) or np.isinf(max_ratio):
        max_ratio = 2.0

    plt.figure(figsize=(8, 6))
    n_problems = matrix.shape[0]
    for j, algorithm in enumerate(algorithms):
        col = ratios[:, j]
        col = col[np.isfinite(col)]
        if len(col) == 0:
            continue
        thresholds = np.unique(col)
        probabilities = np.array([np.sum(col <= threshold) / n_problems for threshold in thresholds])

        x_plot = [0.0, 1.0]
        y_plot = [0.0, 0.0]
        for threshold, probability in zip(thresholds, probabilities):
            x_plot.extend([threshold, threshold])
            y_plot.extend([y_plot[-1], probability])

        x_plot.append(max(max_ratio * 1.05, 1.5))
        y_plot.append(y_plot[-1])
        plt.plot(x_plot, y_plot, color=COLORS[j % len(COLORS)], linewidth=1.5, label=algorithm)

    plt.xlabel("Threshold")
    plt.ylabel("Fraction of problems")
    plt.xlim([0.0, max(max_ratio * 1.05, 1.5)])
    plt.ylim([-0.02, 1.05])
    plt.title(f"Performance profile: {metric}")
    handles, _ = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend(loc="best", fontsize=8)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / f"perfprof_{metric}.png", dpi=250)
    plt.close()
