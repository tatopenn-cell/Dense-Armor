"""Make the state of an optimizer longer when a model gets new weights."""

from typing import Any

import numpy as np


def grow_state(optimizer: Any, old: int, new: int) -> None:
    """Extend every per-weight array of ``optimizer`` from ``old`` to ``new`` entries.

    The new entries of the vectors are 0, the state of a weight never
    updated. The matrix of the Newton step, the inverse of ``A``, starts
    from ``A = eps I``, so its new diagonal is ``1 / eps``.
    """
    for name, value in list(vars(optimizer).items()):
        if not isinstance(value, np.ndarray):
            continue
        if value.shape == (old,):
            setattr(optimizer, name, np.concatenate([value, np.zeros(new - old, dtype=value.dtype)]))
        elif value.shape == (old, old):
            bigger = np.zeros((new, new), dtype=value.dtype)
            bigger[:old, :old] = value
            bigger[range(old, new), range(old, new)] = 1.0 / optimizer.eps
            setattr(optimizer, name, bigger)
