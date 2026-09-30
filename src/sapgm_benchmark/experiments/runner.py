from __future__ import annotations

import concurrent.futures
from pathlib import Path

import numpy as np
import pandas as pd

from sapgm_benchmark.algorithms import ALGORITHMS, ALGORITHM_ALIASES, DEFAULT_L_INIT
from sapgm_benchmark.types import Optimizer, Problem

from .metrics import extract_non_dominated_points, hypervolume, purity, spread_metrics
from .plotting import plot_convergence, plot_pareto, plot_performance_profile


def _algorithm_map(names: list[str] | None) -> dict[str, Optimizer]:
    if not names:
        return {key: value for key, value in ALGORITHMS.items() if key != "MSGDB"}
    normalized = [ALGORITHM_ALIASES.get(name, name) for name in names]
    unknown = [name for name in normalized if name not in ALGORITHMS]
    if unknown:
        raise ValueError(f"Unknown algorithm(s): {', '.join(unknown)}")
    return {name: ALGORITHMS[name] for name in normalized}


def _run_algorithm(
    problem: Problem, algorithm_name: str, optimize_func: Optimizer, l_init: float
) -> tuple[str, pd.DataFrame, dict]:
    records = []
    total_time = 0.0
    total_eval_f = 0
    total_eval_prox = 0
    total_iterations = 0
    representative_history = {}

    for idx, x0 in enumerate(problem["initial_points"], start=1):
        x_opt, iterations, seconds, eval_f, eval_prox, history = optimize_func(x0, problem, L_init=l_init)
        total_time += seconds
        total_eval_f += eval_f
        total_eval_prox += eval_prox
        total_iterations += iterations
        if idx == 1:
            representative_history = history

        x_hist = history.get("x_hist", [x0, x_opt])
        mid_idx = 10 if len(x_hist) > 10 else max(0, len(x_hist) // 2)
        x_mid = x_hist[mid_idx]

        f1_final = problem["f11"](x_opt)
        f2_final = problem["f22"](x_opt)
        if np.isfinite(f1_final) and np.isfinite(f2_final):
            records.append(
                {
                    "problem": problem["name"],
                    "algorithm": algorithm_name,
                    "initial_index": idx,
                    "initial_x": np.asarray(x0).tolist(),
                    "final_x": np.asarray(x_opt).tolist(),
                    "f1_initial": problem["f11"](x0),
                    "f2_initial": problem["f22"](x0),
                    "f1_mid": problem["f11"](x_mid),
                    "f2_mid": problem["f22"](x_mid),
                    "f1_final": f1_final,
                    "f2_final": f2_final,
                    "iterations": iterations,
                    "time": seconds,
                    "eval_f": eval_f,
                    "eval_prox": eval_prox,
                }
            )

    frame = pd.DataFrame(records)
    summary = {
        "time_total": total_time,
        "eval_f_avg": total_eval_f / max(len(problem["initial_points"]), 1),
        "eval_prox_avg": total_eval_prox / max(len(problem["initial_points"]), 1),
        "iterations_avg": total_iterations / max(len(problem["initial_points"]), 1),
        "history": representative_history,
    }
    return algorithm_name, frame, summary


def _metrics_for_problem(
    problem: Problem, result_frames: dict[str, pd.DataFrame], summaries: dict[str, dict]
) -> list[dict]:
    fronts = {}
    for algorithm, frame in result_frames.items():
        if frame.empty:
            fronts[algorithm] = np.array([])
        else:
            fronts[algorithm] = extract_non_dominated_points(
                np.column_stack((frame["f1_final"], frame["f2_final"]))
            )

    valid_fronts = [front for front in fronts.values() if len(front)]
    reference = extract_non_dominated_points(np.vstack(valid_fronts)) if valid_fronts else np.array([])

    rows = []
    for algorithm, front in fronts.items():
        if len(front):
            hv_val = hypervolume(front, reference)
            purity_val = purity(front, reference)
            gamma_val, delta_val = spread_metrics(front, reference)
        else:
            hv_val, purity_val, gamma_val, delta_val = 0.0, 0.0, np.inf, np.inf

        summary = summaries[algorithm]
        rows.append(
            {
                "Problem": problem["name"],
                "Algorithm": algorithm,
                "HV": hv_val,
                "Purity": purity_val,
                "Gamma": gamma_val,
                "Delta": delta_val,
                "Time": summary["time_total"],
                "Eval_F": summary["eval_f_avg"],
                "Eval_Prox": summary["eval_prox_avg"],
                "Iterations": summary["iterations_avg"],
            }
        )
    return rows


def _write_performance_profiles(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    if metrics_df.empty:
        return

    algorithms = metrics_df["Algorithm"].unique().tolist()
    problems = metrics_df["Problem"].unique().tolist()
    metrics = [
        ("Time", False),
        ("HV", True),
        ("Purity", True),
        ("Gamma", False),
        ("Delta", False),
        ("Eval_F", False),
        ("Eval_Prox", False),
        ("Iterations", False),
    ]

    profile_dir = output_dir / "figures" / "performance_profiles"
    for metric, higher_is_better in metrics:
        matrix = np.zeros((len(problems), len(algorithms)))
        for i, problem in enumerate(problems):
            for j, algorithm in enumerate(algorithms):
                values = metrics_df[
                    (metrics_df["Problem"] == problem) & (metrics_df["Algorithm"] == algorithm)
                ][metric].values
                matrix[i, j] = values[0] if len(values) else np.nan
        plot_performance_profile(matrix, algorithms, metric, higher_is_better, profile_dir)


def _write_markdown_table(frame: pd.DataFrame, path: Path) -> None:
    headers = frame.columns.tolist()
    rows = frame.astype(object).where(pd.notnull(frame), "").values.tolist()

    def fmt(value) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(value) for value in row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(
    problems: list[Problem],
    output_dir: str | Path = "runs/default",
    algorithm_names: list[str] | None = None,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Run benchmark problems and write tables, figures, and logs."""

    algorithms = _algorithm_map(algorithm_names)
    output_dir = Path(output_dir)
    tables_dir = output_dir / "tables"
    logs_dir = output_dir / "logs"
    pareto_dir = output_dir / "figures" / "pareto_fronts"
    convergence_dir = output_dir / "figures" / "convergence"
    for directory in [tables_dir, logs_dir, pareto_dir, convergence_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / "run.log"
    metric_rows: list[dict] = []

    with log_path.open("w", encoding="utf-8") as log_file:
        for problem in problems:
            log_file.write(
                f"Problem {problem['name']} with {len(problem['initial_points'])} initial points\n"
            )
            result_frames: dict[str, pd.DataFrame] = {}
            summaries: dict[str, dict] = {}

            workers = max_workers or len(algorithms)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {}
                for algorithm_name, optimize_func in algorithms.items():
                    l_init = DEFAULT_L_INIT.get(algorithm_name, 1.0)
                    future = executor.submit(_run_algorithm, problem, algorithm_name, optimize_func, l_init)
                    future_map[future] = algorithm_name

                for future in concurrent.futures.as_completed(future_map):
                    algorithm_name = future_map[future]
                    try:
                        algo, frame, summary = future.result()
                    except Exception as exc:
                        log_file.write(f"[WARN] {algorithm_name} failed: {exc}\n")
                        continue

                    result_frames[algo] = frame
                    summaries[algo] = summary
                    frame.to_csv(tables_dir / f"{problem['name']}_{algo}.csv", index=False)
                    if not frame.empty:
                        frame.to_excel(tables_dir / f"{problem['name']}_{algo}.xlsx", index=False)
                    plot_convergence(summary["history"], algo, problem["name"], convergence_dir)
                    log_file.write(f"[OK] {algo}\n")

            if result_frames:
                plot_pareto(problem["name"], result_frames, pareto_dir)
                metric_rows.extend(_metrics_for_problem(problem, result_frames, summaries))

    metrics_df = pd.DataFrame(metric_rows)
    if not metrics_df.empty:
        metrics_df.to_csv(tables_dir / "metrics.csv", index=False)
        _write_markdown_table(metrics_df, tables_dir / "metrics.md")
        _write_performance_profiles(metrics_df, output_dir)

    return metrics_df
