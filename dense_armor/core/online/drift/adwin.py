"""ADWIN drift detector (Bifet & Gavalda 2006).

Two algorithms share this name. The first one (Section 3.2 of the
paper) stores the window as an explicit list of samples and tests
every cut; the cost of ``update`` is O(W) with W the window size.
The second one (Section 3.3 of the paper, ADWIN2) stores the window
as an exponential histogram of buckets: level ``i`` holds buckets
that pack ``2**i`` samples, each level keeps at most ``max_buckets``
buckets, and when a level overflows its two oldest buckets are
merged into one at the level above. The number of buckets is
O(log W), so ``update`` costs O(log W) worst case and O(1)
amortised.

The cut threshold. For a partition of the window into a historical
part ``W0`` (with ``n0`` samples, mean ``mu0``) and a recent part
``W1`` (with ``n1`` samples, mean ``mu1``), with ``m = n0 n1 /
(n0 + n1)`` the harmonic-mean-like factor, ``R`` the observed range
of the window, and ``delta' = delta / ln(n)`` the multiple-
hypothesis correction of Section 3.2 ("only O(log n) subwindows are
checked, which justifies using delta' = delta / ln(n)"), the window
is dropped when

    |mu0 - mu1| > R sqrt( ln(4/delta') / (2 m) ).

Both sides carry the units of the data, so the detector is scale-
invariant.

Differences from the paper. The paper assumes values in [0, 1] (or in a
known interval [a, b], by rescaling) and gives the rigorous threshold
sqrt(ln(4/delta') / (2 m)) with delta' = delta / n. It then says that this
is too conservative and uses in practice (equation 3.1) a threshold with
the observed variance of the window,
sqrt(2 var ln(2/delta') / m) + 2 ln(2/delta') / (3 m), with
delta' = delta / ln(n). This class uses the first form, with the observed
range R of the window in place of the known interval, and the delta' of the
second form; it does not use the variance. On seeded streams
(benchmarks/adwin_threshold.py) it is slower than the threshold of equation
3.1 with the default window of 200 and with no limit, and one large value
raises R and can hide a step of 3 standard deviations; with a window of 100
it finds a step of 4 standard deviations more often. The test compares
averages, so a change of the variance alone is not seen.

One change can be flagged on several consecutive updates. At each update
the oldest buckets are dropped while some cut passes the test (Algorithm 1
of the paper); a change that has only just started leaves part of the old
regime in the window, and as more samples of the new regime arrive the
test passes again a few updates later. Act on the first flag of a burst,
or start a new detector after it, if one event per change is wanted. Before
this version the detector flagged a change once, later.

Memory: O(max_buckets * log W).
"""

import math

from dense_armor.roles import DriftDetector


class _Bucket:
    """A run of consecutive samples stored as one unit.

    Args:
        total: sum of the samples in the bucket.
        total_sq: sum of the squares of the samples in the bucket.
        n: number of samples in the bucket.
        size: bucket level; ``2**size`` samples fit in the bucket.
    """

    __slots__ = ("hi", "lo", "n", "size", "total", "total_sq")

    def __init__(
        self,
        total: float,
        total_sq: float,
        n: int,
        size: int,
        lo: float = math.inf,
        hi: float = -math.inf,
    ) -> None:
        self.total = total
        self.total_sq = total_sq
        self.n = n
        self.size = size
        self.lo = lo
        self.hi = hi


class ADWIN(DriftDetector):
    """Adaptive Windowing drift detector.

    Args:
        delta: confidence parameter, in ``(0, 1)``. Default ``0.002``.
        max_window: maximum window size before the oldest samples start
            being dropped. Default ``None``: no limit, which is the algorithm
            of the paper. The window is only cut when a change is found, and
            the memory stays O(log W) thanks to the buckets, so slow drifts and
            noisy signals are seen. An integer (for example ``200``) keeps a
            rigid sliding window and bounds the memory, at the price of not
            seeing changes that are slower than the window.
        min_sub: minimum sub-window size considered during the cut
            scan. Default ``2``.
        max_buckets: maximum number of buckets kept per level before the
            two oldest are merged into one at the level above.
            Default ``5``.
        clock: the cut test runs once every ``clock`` updates. Default ``1``
            (every update, the algorithm of the paper). A larger value makes
            ``update`` cheaper and delays the flag of a change by at most
            ``clock - 1`` updates.

    Raises:
        ValueError: if ``delta`` is not in ``(0, 1)`` or ``max_window``
            is too small.

    Examples:
        >>> from dense_armor.core.online.drift.adwin import ADWIN
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> det = ADWIN(delta=0.002, max_window=100)
        >>> stream = list(rng.normal(0, 1, 300)) + list(rng.normal(4, 1, 300))
        >>> for i, x in enumerate(stream):
        ...     _ = det.update(x)
        ...     if det.drift_detected:
        ...         print(i)
        ...         break
        327
    """

    def __init__(
        self,
        delta: float = 0.002,
        max_window: int | None = None,
        min_sub: int = 2,
        max_buckets: int = 5,
        clock: int = 1,
    ) -> None:
        super().__init__()
        if clock < 1:
            raise ValueError(f"clock must be at least 1, got {clock}")
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if max_window is not None and max_window < 4 * min_sub:
            raise ValueError(
                f"max_window must be at least {4 * min_sub}, got {max_window}"
            )
        self.delta = delta
        self.max_window = max_window
        self.min_sub = min_sub
        self.max_buckets = max_buckets
        self.clock = clock
        self._ticks = 0
        self._buckets: list[list[_Bucket]] = [[]]
        self._total = 0.0
        self._total_sq = 0.0
        self._n = 0
        self._min = math.inf
        self._max = -math.inf
        self.n_missing_ = 0

    def _reset(self) -> None:
        super()._reset()
        self._buckets = [[]]
        self._ticks = 0
        self._total = 0.0
        self._total_sq = 0.0
        self._n = 0
        self._min = math.inf
        self._max = -math.inf
        self.n_missing_ = 0

    def _unit_test_skips(self) -> set:
        return set()

    @property
    def n_missing(self) -> int:
        return self.n_missing_

    def _add(self, x: float) -> None:
        buckets = self._buckets
        buckets[0].append(_Bucket(x, x * x, 1, 1, x, x))
        self._total += x
        self._total_sq += x * x
        self._n += 1
        if x < self._min:
            self._min = x
        if x > self._max:
            self._max = x
        max_buckets = self.max_buckets
        i = 0
        while i < len(buckets) and len(buckets[i]) > max_buckets:
            level = buckets[i]
            b1 = level.pop(0)
            b2 = level.pop(0)
            if i + 1 >= len(buckets):
                buckets.append([])
            buckets[i + 1].append(
                _Bucket(
                    b1.total + b2.total,
                    b1.total_sq + b2.total_sq,
                    b1.n + b2.n,
                    b1.size + b2.size,
                    b1.lo if b1.lo < b2.lo else b2.lo,
                    b1.hi if b1.hi > b2.hi else b2.hi,
                )
            )
            i += 1

    def _remove_oldest(self) -> None:
        for level in range(len(self._buckets) - 1, -1, -1):
            if self._buckets[level]:
                b = self._buckets[level].pop(0)
                self._total -= b.total
                self._total_sq -= b.total_sq
                self._n -= b.n
                self._refresh_range()
                return

    def _refresh_range(self) -> None:
        lo = math.inf
        hi = -math.inf
        for level in self._buckets:
            for b in level:
                if b.lo < lo:
                    lo = b.lo
                if b.hi > hi:
                    hi = b.hi
        self._min = lo
        self._max = hi

    def _drift(self) -> bool:
        n = self._n
        if n < 2 * self.min_sub:
            return False
        r = self._max - self._min
        if r <= 1e-12:
            r = 1.0
        ln_n = math.log(n) if n > 1 else 1.0
        delta_prime = self.delta / ln_n if ln_n > 0.0 else self.delta
        coef = 0.5 * r * r * math.log(4.0 / delta_prime)
        total = self._total
        min_sub = self.min_sub
        buckets = self._buckets
        left_sum = 0.0
        left_n = 0
        prev_total = 0.0
        prev_n = 0
        first = True
        for level in range(len(buckets) - 1, -1, -1):
            for b in buckets[level]:
                if not first:
                    left_sum += prev_total
                    left_n += prev_n
                    n1 = n - left_n
                    if left_n >= min_sub and n1 >= min_sub:
                        diff = left_sum / left_n - (total - left_sum) / n1
                        if diff * diff * (left_n * n1 / (left_n + n1)) > coef:
                            return True
                first = False
                prev_total = b.total
                prev_n = b.n
        return False

    def update(self, x: float, t: float | None = None) -> "ADWIN":
        self._drift_detected = False
        if not math.isfinite(x):
            self.n_missing_ += 1
            return self
        self._add(float(x))
        if self.max_window is not None and self._n > self.max_window:
            self._remove_oldest()
        self._ticks += 1
        if self._ticks % self.clock == 0:
            while self._drift():
                self._drift_detected = True
                self._remove_oldest()
        return self
