from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np


Array: TypeAlias = np.ndarray
Problem: TypeAlias = dict[str, Any]
Optimizer: TypeAlias = Callable[..., tuple[Array, int, float, int, int, dict[str, Any]]]
