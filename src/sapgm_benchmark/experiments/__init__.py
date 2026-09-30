"""Experiment orchestration utilities."""


def run_benchmark(*args, **kwargs):
    """Load the legacy spreadsheet runner only when explicitly requested."""
    from .runner import run_benchmark as legacy_run

    return legacy_run(*args, **kwargs)


__all__ = ["run_benchmark"]
