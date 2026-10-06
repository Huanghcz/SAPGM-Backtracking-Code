"""Problem-level performance profiles using the documented zfista conventions.

The reference front is the nondominated union of the compared methods' fronts.
See THIRD_PARTY_NOTICES.md and docs/reproducibility.md for definitions.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
from pymoo.indicators.hv import Hypervolume
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from .benchmark import atomic_json

METRICS = ("Time", "Iterations", "Hypervolume", "Purity", "Gamma", "Delta")


def nondominated(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("Expected a two-dimensional objective array")
    if not len(points):
        return points.copy()
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite objective values")
    return points[NonDominatedSorting().do(points, only_non_dominated_front=True)]


def ratio(values, higher=False):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values) & (values >= 0)
    result = np.full(values.shape, np.inf)
    if not valid.any():
        return result
    best = (np.max if higher else np.min)(values[valid])
    if best == 0:
        result[valid & (values == 0)] = 1.0
    elif higher:
        positive = valid & (values > 0)
        result[positive] = best / values[positive]
    else:
        result[valid] = values[valid] / best
    return result


def spread(front, reference):
    if len(front) <= 1:
        return np.inf, np.inf
    gamma, delta = 0.0, 0.0
    for j in range(reference.shape[1]):
        values = np.sort(front[:, j])
        gaps = np.diff(values)
        left, right = values[0] - reference[:, j].min(), reference[:, j].max() - values[-1]
        gamma = max(gamma, left, right, float(gaps.max()))
        denominator = left + right + float(gaps.sum())
        if denominator > 0:
            delta = max(delta, (left + right + np.abs(gaps - gaps.mean()).sum()) / denominator)
    return gamma, delta


def problem_metrics(groups, *, front_policy="finite", iteration_field="outer_iterations"):
    if front_policy not in ("finite", "native", "accepted"):
        raise ValueError("Unknown front policy")
    if iteration_field not in ("outer_iterations", "total_steps"):
        raise ValueError("Unknown iteration field")
    all_rows = [r for rows in groups.values() for r in rows]
    if front_policy == "accepted" and any(
        r.get("applicable", True) and r.get("quality") is None for r in all_rows
    ):
        raise ValueError("Accepted fronts require runs with --quality-check")
    example = next((r["f"] for r in all_rows if r.get("finite")), None)
    dimension = len(example) if example is not None else 2
    fronts = {}
    for name, rows in groups.items():
        selected = [
            r["f"]
            for r in rows
            if r.get("finite")
            and (
                front_policy == "finite"
                or r.get("native_success" if front_policy == "native" else "accepted_success")
            )
        ]
        fronts[name] = nondominated(np.asarray(selected, dtype=float).reshape(-1, dimension))
    reference = nondominated(np.concatenate(list(fronts.values())))
    reference_set = set(map(tuple, reference))
    result = {key: {} for key in METRICS}
    for name, rows in groups.items():
        successful = [r for r in rows if r.get("native_success")]
        result["Time"][name] = (
            float(np.mean([r["solver_seconds"] for r in successful])) if successful else np.inf
        )
        result["Iterations"][name] = (
            float(np.mean([r[iteration_field] for r in successful])) if successful else np.inf
        )
        front = fronts[name]
        intersection = np.asarray(sorted(set(map(tuple, front)) & reference_set)).reshape(-1, dimension)
        result["Hypervolume"][name] = float(Hypervolume(pf=reference)(front)) if len(reference) else np.nan
        result["Purity"][name] = len(intersection) / len(reference) if len(reference) else np.nan
        result["Gamma"][name], result["Delta"][name] = spread(intersection, reference)
    return result


def profile_steps(values, xmax):
    """Right-continuous ECDF retaining failed problems in its denominator."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    x = np.unique(np.r_[1.0, finite[(finite >= 1) & (finite <= xmax)], xmax])
    y = np.array([np.count_nonzero(values <= t) / len(values) for t in x])
    return x, y


def method_style(method, index):
    match = re.fullmatch(r"(?:back-|sigma)(1|1\.5|2)-rho(0\.5|0\.8)", method)
    if match:
        sigma, rho = match.groups()
        color = {"1": "#E69B93", "1.5": "#D9534F", "2": "#9E292F"}[sigma]
        label = rf"SAPGM ($\sigma={sigma}$, {50 if rho == '0.5' else 20}%)"
        return label, color, "--" if rho == "0.5" else "-"
    label = {"esgdm": "ESGDM", "mpb": "MPB", "msgdb": "MSGDB-center-joint"}.get(method, method)
    color = {"ESGDM": "#2878B5", "MPB": "#E6A124", "MSGDB-center-joint": "#8B6BB8"}.get(
        label, f"C{index % 10}"
    )
    return label, color, ["-", "--", "-.", ":"][index % 4]


def plot_profiles(
    run_directory, output, *, front_policy="finite", iteration_field="outer_iterations", layout="standard"
):
    if layout not in ("standard", "compact"):
        raise ValueError("Unknown profile layout")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    folder, out = Path(run_directory), Path(output)
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    rows = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    methods, numbers = protocol["methods"], protocol["problems"]
    metrics_rows, matrices, excluded = [], {m: [] for m in METRICS}, []
    for number in numbers:
        groups = {m: [r for r in rows if r["number"] == number and r["method"] == m] for m in methods}
        if any(len(rr) != protocol["config"]["starts"] for rr in groups.values()):
            raise ValueError("Incomplete run matrix; resume the run before plotting")
        if any(any(not r["applicable"] for r in rr) for rr in groups.values()):
            excluded.append(number)
            continue
        metrics = problem_metrics(groups, front_policy=front_policy, iteration_field=iteration_field)
        for key in METRICS:
            values = [metrics[key][m] for m in methods]
            matrices[key].append(ratio(values, key in ("Hypervolume", "Purity")))
        for method in methods:
            metrics_rows.append(
                dict(number=number, method=method, **{k: metrics[k][method] for k in METRICS})
            )
    if not metrics_rows:
        raise ValueError("No common applicable problems")
    out.mkdir(parents=True, exist_ok=True)
    if layout == "compact":
        plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
        fig, axes = plt.subplots(3, 2, figsize=(5.1, 6.7))
        fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.17, wspace=0.43, hspace=0.48)
        panel_order = ("Iterations", "Time", "Hypervolume", "Gamma", "Delta", "Purity")
    else:
        fig, axes = plt.subplots(3, 2, figsize=(8.4, 9.4), constrained_layout=True)
        panel_order = METRICS
    for index, (key, ax) in enumerate(zip(panel_order, axes.flat)):
        matrix = np.asarray(matrices[key])
        finite = matrix[np.isfinite(matrix)]
        xmax = max(2.0, float(finite.max()) if finite.size else 2.0)
        for col, method in enumerate(methods):
            x, y = profile_steps(matrix[:, col], xmax)
            label, color, style = method_style(method, col)
            ax.step(x, y, where="post", label=label, color=color, linestyle=style, linewidth=1.35)
        if layout == "standard":
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(np.geomspace(1.0, xmax, 3)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
            ax.xaxis.set_minor_locator(NullLocator())
        title = "Total steps" if key == "Iterations" and iteration_field == "total_steps" else key
        ax.set(
            xlim=(1, xmax),
            ylim=(0, 1.03),
            xlabel="Performance ratio",
            ylabel="Fraction of problems",
            title=f"({chr(97 + index)}) {title}",
        )
        ax.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center" if layout == "compact" else "outside upper center",
        ncol=min(3, len(methods)),
        frameon=False,
        fontsize=6.3 if layout == "compact" else None,
    )
    for extension in ("pdf", "svg", "png"):
        fig.savefig(out / f"performance_profiles.{extension}", dpi=300)
    plt.close(fig)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["number", "method", *METRICS])
        writer.writeheader()
        writer.writerows(metrics_rows)
    atomic_json(
        out / "profile_protocol.json",
        dict(
            layout=layout,
            front_policy=front_policy,
            iteration_field=iteration_field,
            excluded_noncommon_problems=excluded,
            common_problem_count=len(matrices["Time"]),
            ratios=matrices,
        ),
    )
