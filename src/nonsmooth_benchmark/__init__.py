"""Backward-compatible imports for the previous package name."""

from sapgm_benchmark import __version__, create_test_problems
from sapgm_benchmark.algorithms import (
    esgdm,
    mpb,
    msgdb,
    sapgm_backtracking,
    sapgm_oneprox,
    sapgm_oneprox_modified,
    steepest_descent,
)

__all__ = [
    "__version__",
    "create_test_problems",
    "esgdm",
    "mpb",
    "msgdb",
    "sapgm_backtracking",
    "sapgm_oneprox",
    "sapgm_oneprox_modified",
    "steepest_descent",
]

# Original public attribute retained for older callers.
sapgm_oneprox_modify = sapgm_oneprox_modified
__all__.append("sapgm_oneprox_modify")
