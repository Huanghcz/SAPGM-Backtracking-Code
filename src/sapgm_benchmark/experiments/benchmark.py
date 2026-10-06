"""Portable, resumable benchmark runs with native and independent outcomes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np
import scipy

from .. import __version__
from ..algorithms import esgdm, mpb, msgdb
from ..algorithms.validated import solve
from ..algorithms.quality import terminal_quality
from ..problems.suite import create_suite

METHODS = (
    "back",
    "back-1",
    "back-1.5",
    "back-2",
    "back-fixed",
    "back-monotone",
    "apgmo",
    "mpb",
    "esgdm",
    "msgdb",
    "oneprox",
    "oneprox-modified",
)
REDUCTION_METHODS = {
    f"back-{sigma}-rho{rho}": (float(sigma), rho) for sigma in ("1", "1.5", "2") for rho in (0.5, 0.8)
}
FIXED_REDUCTION_METHODS = {"back-fixed-rho0.5": 0.5, "back-fixed-rho0.8": 0.8}
METHODS += tuple(REDUCTION_METHODS) + tuple(FIXED_REDUCTION_METHODS) + ("back-fixed-monotone",)
DEFAULT_METHODS = tuple(REDUCTION_METHODS) + ("mpb", "esgdm", "msgdb")
SUCCESS = {"stationary", "tolerance", "joint_tolerance", "residual_tolerance"}


@dataclass(frozen=True)
class RunConfig:
    seed: int = 42
    starts: int = 2
    learning: str = "reference"
    max_iter: int = 3000
    max_total_steps: int = 10000
    time_limit: float = 120.0
    epsilon: float = 1e-3
    sigma: float = 2.0
    fixed_mu: float = 1e-3
    L_init: float = 0.01
    max_ls: int = 80
    dual_tol: float = 1e-7
    backtracking_factor: float = 2.0
    shrink_factor: float | None = None
    quality_check: bool = False
    quality_time_limit: float = 5.0

    def __post_init__(self):
        if not 1 <= self.starts <= 200 or self.max_iter < 0 or self.max_total_steps < 1 or self.max_ls < 1:
            raise ValueError("Invalid iteration or start limits")
        if self.learning not in ("reference", "conditioned"):
            raise ValueError("Invalid learning generator")
        for name in ("time_limit", "fixed_mu", "L_init", "dual_tol", "quality_time_limit"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not np.isfinite(self.sigma) or self.sigma < 0 or not np.isfinite(self.epsilon) or self.epsilon < 0:
            raise ValueError("sigma and epsilon must be nonnegative and finite")
        if not np.isfinite(self.backtracking_factor) or self.backtracking_factor <= 1:
            raise ValueError("backtracking_factor must exceed 1")
        if self.shrink_factor is not None and (
            not np.isfinite(self.shrink_factor) or not 0 < self.shrink_factor <= 1
        ):
            raise ValueError("shrink_factor must be finite and in (0, 1]")


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_one(problem, x0, method, config=RunConfig()):
    """Run one start; quality work is timed independently of the solver."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    p = dict(problem)
    convex = p.get("convex_components")
    base = dict(problem=p.get("name", "custom"), method=method, x0=np.asarray(x0).tolist())
    if method == "msgdb" and (convex is None or not all(convex)):
        return dict(
            base,
            applicable=False,
            status="not_applicable_nonconvex_or_unknown",
            native_success=False,
            accepted_success=None,
            solver_seconds=0.0,
            quality=None,
        )
    p.update(
        max_iter=config.max_iter,
        max_total_steps=config.max_total_steps,
        time_limit=config.time_limit,
        epsilon=config.epsilon,
        mpb_tol=1e-7,
        msgdb_tolerance=1e-4,
        msgdb_model_error_tolerance=1e-6,
        msgdb_stopping_rule="center_joint",
        msgdb_max_inner_iterations=config.max_total_steps,
        msgdb_max_common_null_steps=config.max_total_steps,
        esgdm_armijo_c=0.25,
        esgdm_direction_budget=100,
        record_iterates=False,
        bundle_direction_bias=0.0,
    )
    if method in ("mpb", "msgdb", "esgdm"):
        x, outer, seconds, ef, eg, h = {"mpb": mpb, "msgdb": msgdb, "esgdm": esgdm}[method].optimize_process(
            x0, p
        )
        status = h.get("status", h.get("termination_reason"))
        details = {
            k: h[k]
            for k in (
                "serious_steps",
                "null_steps",
                "inner_null_steps",
                "qp_solves",
                "stopping_details",
                "implementation",
                "locality",
                "failure",
            )
            if k in h
        }
        details.update(eval_f=ef, eval_subgradient=eg)
    else:
        core = {
            "apgmo": "APGMO",
            "oneprox": "SAPGM_OneProx",
            "oneprox-modified": "SAPGM_OneProx_Modified",
        }.get(method, "SAPGM_Back")
        sigma = {"back-1": 1.0, "back-1.5": 1.5, "back-2": 2.0}.get(method, config.sigma)
        shrink_factor = config.shrink_factor
        if method in REDUCTION_METHODS:
            sigma, shrink_factor = REDUCTION_METHODS[method]
        elif method in FIXED_REDUCTION_METHODS:
            shrink_factor = FIXED_REDUCTION_METHODS[method]
        fixed = method in ("apgmo", "back-fixed", "back-fixed-monotone") or method in FIXED_REDUCTION_METHODS
        nondecreasing = method in ("back-monotone", "back-fixed-monotone")
        x, h = solve(
            x0,
            p,
            core,
            sigma=sigma,
            max_iter=config.max_iter,
            max_total_steps=config.max_total_steps,
            time_limit=config.time_limit,
            epsilon=config.epsilon,
            L_init=config.L_init,
            fixed_mu=config.fixed_mu if fixed else None,
            curvature_policy="nondecreasing" if nondecreasing else "decrease_then_increase",
            max_ls=config.max_ls,
            dual_tol=config.dual_tol,
            backtracking_factor=config.backtracking_factor,
            shrink_factor=shrink_factor,
        )
        status, outer, seconds = h["termination"], h["iterations"], h["seconds"]
        details = {
            k: h[k]
            for k in (
                "eval_f",
                "eval_jac",
                "eval_prox",
                "subproblems",
                "accepted_steps",
                "rejected_trials",
                "inner_retries",
                "failure",
                "shrink_factor",
                "curvature_policy",
                "backtracking_factor",
            )
        }
        details["final_residual"] = h["history"][-1]["residual"] if h["history"] else None
        details["final_mu"] = h["history"][-1]["mu"] if h["history"] else None
    functions = p.get("objective_functions")
    if functions is None:
        functions = [p[f"f{i}{i}"] for i in range(1, len(p["g_vec"](x)) + 1)]
    values = np.array([f(x) for f in functions])
    finite = bool(np.isfinite(x).all() and np.isfinite(values).all())
    native = finite and status in SUCCESS
    quality = (
        terminal_quality(x, p, time_limit=config.quality_time_limit)
        if finite and config.quality_check
        else None
    )
    if h["total_steps"] != sum(h["step_counts"].values()) or h["total_steps"] > config.max_total_steps:
        raise ArithmeticError("Inconsistent work accounting")
    return json_safe(
        dict(
            base,
            status=status,
            applicable=True,
            finite=finite,
            x=x,
            f=values,
            native_success=native,
            accepted_success=bool(native and quality["passed"]) if quality else None,
            solver_seconds=seconds,
            outer_iterations=outer,
            total_steps=h["total_steps"],
            step_counts=h["step_counts"],
            details=details,
            quality=quality,
        )
    )


def source_digest():
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def run_suite(output, numbers=(1,), methods=DEFAULT_METHODS, config=RunConfig(), *, progress=None):
    """Resume identical configurations. An exclusive lock prevents concurrent writers."""
    numbers, methods = list(numbers), list(methods)
    if not numbers or len(numbers) != len(set(numbers)) or any(n not in range(1, 35) for n in numbers):
        raise ValueError("Choose distinct problem numbers from 1 to 34")
    if not methods or len(methods) != len(set(methods)) or any(m not in METHODS for m in methods):
        raise ValueError("Choose distinct supported methods")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".run.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        protocol = dict(
            schema_version=1,
            version=__version__,
            config=asdict(config),
            problems=numbers,
            methods=methods,
            source_sha256=source_digest(),
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            blas_threads={
                k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        )
        protocol_path = out / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Configuration, source or environment changed; choose a new output directory")
        atomic_json(protocol_path, protocol)
        records_dir = out / "records"
        records_dir.mkdir(exist_ok=True)
        problems = create_suite(seed=config.seed, starts=config.starts, learning=config.learning)
        rows = []
        for number in numbers:
            p = problems[number - 1]
            for start, x0 in enumerate(p["initial_points"]):
                for method in methods:
                    path = records_dir / f"p{number:02d}_{method}_s{start:03d}.json"
                    if path.exists():
                        row = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        row = dict(run_one(p, x0, method, config), number=number, start=start)
                        atomic_json(path, row)
                    rows.append(row)
                    if progress:
                        progress(row)
        atomic_json(out / "results.json", rows)
        return rows
    finally:
        os.close(fd)
        lock.unlink()
