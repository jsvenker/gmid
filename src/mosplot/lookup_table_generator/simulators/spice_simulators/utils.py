from typing import List

import numpy as np


def list_to_string(lst: List) -> str:
    return "\n".join(s for s in lst if s is not None)


def sweep_axis(sweep_range) -> np.ndarray:
    """Axis values of a sweep: a (start, stop, step) tuple, endpoint included, or the values
    themselves as a list or array."""
    if not isinstance(sweep_range, tuple):
        return np.asarray(sweep_range, dtype=float)
    start, stop, step = sweep_range
    n = int(round((stop - start) / step)) + 1
    return np.linspace(start, stop, n)
