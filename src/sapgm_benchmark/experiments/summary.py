"""Aggregate existing records only; this module never invokes an optimizer."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path
import statistics

import numpy as np

from .benchmark import atomic_json


def load_records(source):
    path = Path(source)
    if path.is_dir():
        path = path / "results.json"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected a nonempty JSON array of result records")
    return rows


def select_records(rows, *, family=None, methods=None, problems=None):
    if family is not None:
        rows = [row for row in rows if row.get("family", "benchmark") == family]
    if methods is not None:
        rows = [row for row in rows if row["method"] in methods]
    if problems is not None:
        rows = [row for row in rows if row["number"] in problems]
    families = {row.get("family", "benchmark") for row in rows}
    if not rows:
        raise ValueError("No records match the selection")
    if len(families) != 1:
        raise ValueError("Select one --family; different experiment families must not be pooled")
    seen = set()
    for row in rows:
        key = (row["number"], row["start"], row["method"])
        if key in seen:
            raise ValueError("Duplicate problem/start/method record")
        seen.add(key)
    return rows


def _mean(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return statistics.fmean(values) if values else None


def _write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_records(rows, output):
    """Keep all outcomes and report joint-success comparisons on identical starts.

    Pair ratios are B/A. The ratio of arithmetic means and the arithmetic mean
    of individual ratios are reported separately. Timings remain solver timings.
    """
    rows = select_records(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    summary, outcomes = [], []
    fields = ("outer_iterations", "total_steps", "solver_seconds")
    for method, values in sorted(groups.items()):
        applicable = [row for row in values if row.get("applicable", True)]
        native = [row for row in applicable if row.get("native_success")]
        verified = [row for row in applicable if row.get("accepted_success")]
        checked = sum(row.get("accepted_success") is not None for row in applicable)
        item = dict(
            method=method,
            attempts=len(values),
            applicable=len(applicable),
            native=len(native),
            quality_checked=checked,
            verified=len(verified) if checked else None,
        )
        for subset, selected in [("all", applicable), ("native", native), ("verified", verified)]:
            for field in fields:
                item[f"mean_{subset}_{field}"] = _mean(row.get(field) for row in selected)
        summary.append(item)
        outcomes.extend(
            dict(method=method, status=status, count=count)
            for status, count in sorted(Counter(row.get("status", "unknown") for row in values).items())
        )
    pairs = []
    for a, b in combinations(sorted(groups), 2):
        aa = {(row["number"], row["start"]): row for row in groups[a]}
        bb = {(row["number"], row["start"]): row for row in groups[b]}
        common = sorted(aa.keys() & bb.keys())
        for key in common:
            if "x0" not in aa[key] or "x0" not in bb[key]:
                raise ValueError("Paired comparisons require recorded x0 values")
            if not np.array_equal(aa[key]["x0"], bb[key]["x0"]):
                raise ValueError("Paired records have different starting points")
        for policy in ["native_success", "accepted_success"]:
            joint = [key for key in common if aa[key].get(policy) and bb[key].get(policy)]
            for field in fields:
                valid = [
                    (float(aa[k][field]), float(bb[k][field]))
                    for k in joint
                    if aa[k].get(field) is not None
                    and bb[k].get(field) is not None
                    and np.isfinite(aa[k][field])
                    and np.isfinite(bb[k][field])
                ]
                av, bv = _mean(x for x, y in valid), _mean(y for x, y in valid)
                ratios = [y / x for x, y in valid if x > 0]
                pairs.append(
                    dict(
                        a=a,
                        b=b,
                        success=policy,
                        metric=field,
                        matched_starts=len(common),
                        joint_success=len(joint),
                        measured_pairs=len(valid),
                        mean_a=av,
                        mean_b=bv,
                        ratio_of_means=bv / av if av is not None and av > 0 else None,
                        mean_individual_ratio=_mean(ratios),
                        median_individual_ratio=statistics.median(ratios) if ratios else None,
                        positive_reference_pairs=len(ratios),
                        b_lower=sum(y < x for x, y in valid),
                    )
                )
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "summary.csv", summary)
    _write_csv(out / "outcomes.csv", outcomes)
    _write_csv(out / "paired.csv", pairs)
    atomic_json(
        out / "summary.json",
        dict(
            records=len(rows),
            methods=summary,
            pairs=pairs,
            outcomes=outcomes,
            conventions=dict(
                paired_ratio="B/A",
                means="Arithmetic; all, native and verified subsets remain separate",
                quality="Unchecked outcomes are not verified successes",
                reruns=0,
            ),
        ),
    )
    return summary


def export_profile_input(rows, output):
    """Adapt complete archived matrices to the existing profile renderer."""
    rows = select_records(rows)
    methods = sorted({row["method"] for row in rows})
    numbers = sorted({row["number"] for row in rows})
    counts = set()
    for number in numbers:
        sets = [
            {row["start"] for row in rows if row["number"] == number and row["method"] == method}
            for method in methods
        ]
        if not sets[0] or any(starts != sets[0] for starts in sets):
            raise ValueError("Profiles require a complete matched-start matrix")
        counts.add(len(sets[0]))
    if len(counts) != 1:
        raise ValueError("Profiles require the same start count for every problem")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(
        out / "protocol.json",
        dict(
            methods=methods,
            problems=numbers,
            config=dict(starts=counts.pop()),
            source="existing records",
            reruns=0,
        ),
    )
    atomic_json(out / "results.json", rows)
    return out


def summarize_images(tasks, output, *, split="test", expected_iterations=None):
    """Summarize archived image task groups by family and method.

    For batches, average repeated starts within each condition first; use sample
    SD across condition means. For illustrations, report the starts directly.
    Budget completion is unknown unless expected_iterations is supplied.
    Pipeline completion flags are never treated as numerical convergence.
    """
    groups = defaultdict(list)
    seen = set()
    for result in tasks:
        task = result["task"]
        if split != "all" and task.get("split", "test") != split:
            continue
        key = task["run_id"]
        if key in seen:
            raise ValueError("Duplicate image task")
        seen.add(key)
        groups[task["family"], task["label"]].append(result)
    if not groups:
        raise ValueError("No image tasks match the split")
    summaries, statuses = [], []
    for (family, method), results in sorted(groups.items()):
        samples, completed = [], 0
        for result in results:
            values = [row for row in result["rows"] if row.get("Method") != "Degraded"]
            if not values:
                raise ValueError("Image task contains no solver rows")
            parsed = []
            for row in values:
                parsed.append(
                    dict(
                        iterations=float(row["Iterations"]),
                        seconds=float(row.get("Time", row.get("TCPU"))),
                        PSNR=float(row["PSNR"]),
                        SSIM=float(row["SSIM"]),
                        eval_f=float(row["Eval_F"]),
                        eval_prox=float(row["Eval_Prox"]) if method not in ("ESGDM", "MPB") else None,
                    )
                )
                statuses.append(
                    dict(
                        family=family,
                        method=method,
                        task=task_id(result),
                        termination=row.get("Termination", "unknown"),
                        iterations=float(row["Iterations"]),
                    )
                )
            completed += int(
                expected_iterations is not None
                and all(row["iterations"] == expected_iterations for row in parsed)
            )
            if family.endswith("illustration"):
                samples.extend(parsed)
            else:
                samples.append({key: _mean(row[key] for row in parsed) for key in parsed[0]})
        item = dict(
            family=family,
            method=method,
            task_count=len(results),
            sample_count=len(samples),
            expected_iterations=expected_iterations,
            budget_completed=completed if expected_iterations is not None else None,
        )
        for key in samples[0]:
            vals = [row[key] for row in samples if row[key] is not None and np.isfinite(row[key])]
            item[key + "_mean"] = _mean(vals)
            item[key + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0 if vals else None
        summaries.append(item)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "image_summary.csv", summaries)
    _write_csv(out / "image_outcomes.csv", statuses)
    atomic_json(
        out / "image_summary.json",
        dict(
            split=split,
            rows=summaries,
            reruns=0,
            note="All selected outcomes retained; fixed-budget completion is not convergence.",
        ),
    )
    return summaries


def task_id(result):
    return result["task"]["run_id"]
