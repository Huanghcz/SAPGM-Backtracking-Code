"""Reusable optimization algorithm implementations."""

from . import esgdm, mpb, msgdb, sapgm_backtracking, sapgm_oneprox, sapgm_oneprox_modified, steepest_descent

ALGORITHMS = {
    "ESGDM": esgdm.optimize_process,
    "MPB": mpb.optimize_process,
    "MSGDB": msgdb.optimize_process,
    "SD": steepest_descent.optimize_process,
    "SAPGM_Back": sapgm_backtracking.optimize_process,
    "SAPGM_OneProx": sapgm_oneprox.optimize_process,
    "SAPGM_OneProx_Modified": sapgm_oneprox_modified.optimize_process,
}

DEFAULT_L_INIT = {
    "ESGDM": 1.0,
    "MPB": 1.0,
    "MSGDB": 1.0,
    "SD": 1.0,
    "SAPGM_Back": 1e-2,
    "SAPGM_OneProx": 1.0,
    "SAPGM_OneProx_Modified": 1.0,
}

ALGORITHM_ALIASES = {
    "SAPGM_OneProx_Modify": "SAPGM_OneProx_Modified",
    "SAPGM-OneProx": "SAPGM_OneProx",
    "SAPGM-Back": "SAPGM_Back",
    "SAPGM-OneProx-Modified": "SAPGM_OneProx_Modified",
    # Legacy spellings are accepted as inputs, but all new outputs use Modified.
    "SteepestDescent": "SD",
    "Steepest-Descent": "SD",
}

__all__ = [
    "ALGORITHMS",
    "ALGORITHM_ALIASES",
    "DEFAULT_L_INIT",
    "esgdm",
    "mpb",
    "msgdb",
    "sapgm_backtracking",
    "sapgm_oneprox",
    "sapgm_oneprox_modified",
    "steepest_descent",
]
