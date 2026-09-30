"""Stable problem numbering and explicit choices of random-data generators."""

from .factory import create_test_problems
from .historical_learning import create_historical_learning_problems
from .ce_composite_3 import create_ce_composite_3_problems
from .benchmark_oracles import attach_exact_oracles


def create_suite(*, seed=42, starts=2, learning="reference"):
    """Build 18 classical, 8 learning, 5 sparse and 3 three-objective problems.

    ``reference`` learning uses fixed MT19937 seeds 42/101. ``conditioned``
    uses the seed-dependent default factory. Selecting fewer starts preserves
    the prefix of the full initial-point array.
    """
    if learning not in ("reference", "conditioned"):
        raise ValueError("learning must be reference or conditioned")
    if not 1 <= starts <= 200:
        raise ValueError("starts must be between 1 and 200")
    problems = create_test_problems(seed=seed)
    if learning == "reference":
        problems[18:26] = create_historical_learning_problems()
    problems += create_ce_composite_3_problems(n_starts=200, seed=seed)
    for number, p in enumerate(problems, 1):
        attach_exact_oracles(p)
        p["number"] = number
        p["initial_points"] = p["initial_points"][:starts].copy()
        p["group"] = (
            "classical"
            if number <= 18
            else "learning"
            if number <= 26
            else "sparse"
            if number <= 31
            else "three-objective"
        )
    return problems
