from copy import deepcopy
import gzip
import json

import numpy as np
import pytest

from sapgm_benchmark.cli import main
from sapgm_benchmark.experiments.summary import (
    select_records,
    summarize_records,
    summarize_images,
    export_profile_input,
    load_records,
)


def records():
    return [
        dict(
            number=1,
            start=i,
            method=m,
            x0=[i],
            native_success=(i == 0 or m == "a"),
            accepted_success=None,
            applicable=True,
            finite=True,
            f=[i, 1 - i],
            outer_iterations=10,
            total_steps=12,
            solver_seconds=t,
            status="tolerance" if i == 0 else "max_iter",
        )
        for m, times in [("a", [2.0, 8.0]), ("b", [1.0, 100.0])]
        for i, t in enumerate(times)
    ]


def test_failures_retained_and_pairing_uses_joint_success(tmp_path):
    summarize_records(records(), tmp_path)
    data = json.loads((tmp_path / "summary.json").read_text())
    assert data["records"] == 4
    b = next(row for row in data["methods"] if row["method"] == "b")
    assert b["attempts"] == 2 and b["native"] == 1 and b["verified"] is None
    assert b["mean_all_solver_seconds"] == 50.5 and b["mean_native_solver_seconds"] == 1
    pair = next(
        row
        for row in data["pairs"]
        if row["success"] == "native_success" and row["metric"] == "solver_seconds"
    )
    assert pair["joint_success"] == 1 and pair["ratio_of_means"] == 0.5
    assert pair["matched_starts"] == 2 and data["conventions"]["reruns"] == 0


def test_rejects_duplicates_mismatched_starts_and_incomplete_profiles(tmp_path):
    data = records()
    with pytest.raises(ValueError, match="Duplicate"):
        select_records(data + data[:1])
    changed = deepcopy(data)
    changed[2]["x0"] = [999]
    with pytest.raises(ValueError, match="different starting"):
        summarize_records(changed, tmp_path)
    with pytest.raises(ValueError, match="complete matched-start"):
        export_profile_input(data[:-1], tmp_path)
    export_profile_input(data, tmp_path)
    assert json.loads((tmp_path / "protocol.json").read_text())["config"]["starts"] == 2


def test_cli_reads_gzip_without_calling_solver(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Summary must never run a solver")

    monkeypatch.setattr("sapgm_benchmark.experiments.benchmark.solve", forbidden)
    source = tmp_path / "records.json.gz"
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        json.dump(records(), stream)
    assert load_records(source) == records()
    assert main(["summarize", str(source), "--output", str(tmp_path / "out"), "--profiles"]) == 0
    assert (tmp_path / "out/profiles/performance_profiles.pdf").exists()


def test_family_selection_cannot_mix_fixed_and_variable_smoothing():
    data = records()
    data[0]["family"] = "fixed_smoothing"
    with pytest.raises(ValueError, match="Select one"):
        select_records(data)
    assert len(select_records(data, family="fixed_smoothing")) == 1


def test_image_starts_are_averaged_within_condition_before_sd(tmp_path):
    tasks = []
    for i, psnrs in enumerate([[10, 12], [20, 22]]):
        tasks.append(
            dict(
                task=dict(run_id=str(i), family="robust_batch", label="SAPGM-rho0.8", split="test"),
                rows=[
                    dict(
                        Iterations=3, Time=2, Eval_F=9, Eval_Prox=6, PSNR=p, SSIM=0.9, Termination="max_iter"
                    )
                    for p in psnrs
                ],
            )
        )
    result = summarize_images(tasks, tmp_path, expected_iterations=3)[0]
    assert result["sample_count"] == 2 and result["budget_completed"] == 2
    assert result["PSNR_mean"] == 16 and result["PSNR_sd"] == pytest.approx(np.sqrt(50))
    assert "not convergence" in json.loads((tmp_path / "image_summary.json").read_text())["note"]
