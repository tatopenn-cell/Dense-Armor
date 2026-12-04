"""The vector of a sample, shared by the stream clusterers."""

from typing import Any

import numpy as np

from dense_armor._dtype import as_default_array


def _vec(x: Any) -> np.ndarray | None:
    """Return a finite 1D array, or ``None``."""
    try:
        v = as_default_array(x).ravel()
    except (TypeError, ValueError):
        return None
    if v.size == 0 or not np.all(np.isfinite(v)):
        return None
    return v


class PointInput:
    """Turns a sample into a vector with the same features every time.

    A dict with one entry gives the value of that entry, a number or a
    vector. A dict with several entries gives one coordinate per entry,
    in the order of the keys of the first such sample. A sample with
    other keys, or a vector of another length, cannot be used.
    """

    _keys: list | None = None
    _dim: int | None = None

    def _point(self, x: Any) -> np.ndarray | None:
        if hasattr(x, "to_dict"):
            x = x.to_dict()
        if isinstance(x, dict):
            if len(x) == 1 and self._keys is None:
                x = next(iter(x.values()))
            else:
                keys = self._keys if self._keys is not None else list(x)
                if set(x) != set(keys):
                    return None
                x = [x[k] for k in keys]
        v = _vec(x)
        if v is None or (self._dim is not None and v.size != self._dim):
            return None
        return v

    def _remember(self, x: Any, v: np.ndarray) -> None:
        """Fix the features on the first sample that is learned."""
        if self._dim is not None:
            return
        self._dim = v.size
        if hasattr(x, "to_dict"):
            x = x.to_dict()
        if isinstance(x, dict) and len(x) > 1:
            self._keys = list(x)
