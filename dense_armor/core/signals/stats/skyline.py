"""Skyline of a sliding window, from Börzsönyi et al. (2001) and Tao and Papadias (2006).

Two definitions are used:

- dominance (Börzsönyi et al. 2001, Section 1, page 1, with the formal
  conditions of Section 2, page 2): a point `p` dominates `q`, written
  `p << q`, if `p[d] <= q[d]` for every dimension `d` and `p[d] < q[d]`
  for at least one dimension. Ties are not dominance.
- skyline: the set of points of the window not dominated by any other
  point of the window.

The window maintenance is the one of Tao and Papadias (2006, Section 3,
page 3 of the PDF): when a new point arrives and the window is full, the
oldest point leaves and the new point enters. ``update`` costs O(1): it
only moves the window. ``skyline()`` computes the skyline of the current
window by comparing every point with every other point, the naive nested
loops that Börzsönyi et al. (2001, Section 3.3, page 4) describe before
their block-nested-loops algorithm; it costs O(W^2) comparisons for a
window of size W, at each call. The block-nested-loops algorithm
(Section 3.3.1, page 5) and the incremental methods of Tao and Papadias
(Sections 3.1 and 3.2, pages 3 and 4) are not implemented, because W is
small in the tests and the naive algorithm is easy to verify against the
direct definition.
"""

from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from dense_armor._dtype import as_default_array
from dense_armor.roles import Root


def _dominates(p: np.ndarray, q: np.ndarray) -> bool:
    """True if ``p`` dominates ``q`` (Börzsönyi et al. 2001, Def. 1)."""
    return bool(np.all(p <= q) and np.any(p < q))


def _skyline(points: Sequence[np.ndarray]) -> list[int]:
    """Return the indices of the points not dominated by any other point."""
    n = len(points)
    keep = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i != j and _dominates(points[j], points[i]):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


class Skyline(Root):
    """Skyline of a sliding window over a stream of points.

    A point is a ``dict`` mapping a dimension name to a value. The
    window keeps the last ``window`` points; ``skyline()`` returns the
    points not dominated by any other point of the window, with their
    original index in the window.

    Args:
        window: window length, strictly positive.
        dims: the dimension names, in order. ``None`` takes the sorted
            keys of the first point seen.

    Raises:
        ValueError: if ``window < 1``.

    Examples:
        >>> from dense_armor.core.signals.stats.skyline import Skyline
        >>> s = Skyline(window=3)
        >>> _ = s.update({"x": 1.0, "y": 5.0})
        >>> _ = s.update({"x": 3.0, "y": 3.0})
        >>> _ = s.update({"x": 5.0, "y": 1.0})
        >>> len(s.skyline())
        3

    References:
        Börzsönyi, S., Kossmann, D., Stocker, K. (2001). The Skyline
        Operator. In ICDE 2001. Section 1 page 1 and Section 2 page 2
        (dominance), Section 3.3 page 4 (the naive nested loops).
        Tao, Y., Papadias, D. (2006). Maintaining Sliding Window
        Skylines on Data Streams. IEEE Transactions on Knowledge and
        Data Engineering 18(3), 377-391. Section 3 page 3 of the PDF
        (sliding window maintenance).
    """

    budget_s: float = 1e-2
    memory_class: str = "O(window)"

    def __init__(self, window: int = 10, dims: Sequence[str] | None = None) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = int(window)
        self.dims = list(dims) if dims is not None else None
        self.dims_: list[str] | None = None
        self.buffer_: deque = deque(maxlen=self.window)
        self.n_seen_: int = 0
        self.n_missing_: int = 0

    @property
    def n_missing(self) -> int:
        return self.n_missing_

    def set_params(self, **params: Any) -> "Skyline":
        """Set hyper-parameters; a new ``window`` resizes the window, a new ``dims`` empties it."""
        if "window" in params and int(params["window"]) < 1:
            raise ValueError(f"window must be >= 1, got {params['window']}")
        super().set_params(**params)
        if "window" in params:
            self.window = int(self.window)
            self.buffer_ = deque(self.buffer_, maxlen=self.window)
        if "dims" in params:
            self.dims = list(self.dims) if self.dims is not None else None
            self.dims_ = None
            self.buffer_.clear()
        return self

    def _as_point(self, p: Any) -> np.ndarray | None:
        if isinstance(p, dict):
            d = p
        else:
            to_dict = getattr(p, "to_dict", None)
            if callable(to_dict):
                d = to_dict()
            else:
                return None
        keys = self.dims if self.dims is not None else self.dims_
        if keys is None:
            keys = sorted(d)
        try:
            arr = as_default_array([float(d[k]) for k in keys])
        except (KeyError, TypeError, ValueError):
            return None
        if not np.all(np.isfinite(arr)):
            return None
        if self.dims is None and self.dims_ is None:
            self.dims_ = keys
        return arr

    def update(self, point: Any) -> "Skyline":
        """Push one point, dropping the oldest when the window is full."""
        p = self._as_point(point)
        if p is None:
            self.n_missing_ += 1
            return self
        self.buffer_.append(p)
        self.n_seen_ += 1
        return self

    def update_many(self, points: Any) -> "Skyline":
        """Push several points in order."""
        for p in points:
            _ = self.update(p)
        return self

    def skyline(self) -> list[int]:
        """Indices (in the current window) of the non-dominated points.

        The indices refer to the position of the point in the current
        window, from 0 (oldest) to ``len(window) - 1`` (newest).
        """
        pts = list(self.buffer_)
        return _skyline(pts)

    def skyline_points(self) -> list[np.ndarray]:
        """The non-dominated points, as arrays in the order of ``dims``."""
        return [np.asarray(self.buffer_[i]) for i in self.skyline()]
