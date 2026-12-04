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
(n0 + n1)`` the harmonic-mean-like factor, ``var`` the observed
variance of the window, ``R`` its observed range, and
``delta' = delta / ln(n)`` the multiple-hypothesis correction of
Section 3.2 ("only O(log n) subwindows are checked, which justifies
using delta' = delta / ln(n)"), the window is dropped when

    |mu0 - mu1| > sqrt( 2 var ln(2/delta') / m ) + 2 R ln(2/delta') / (3 m).

This is the practical threshold of the paper (equation 3.1, a Bernstein
bound). Both sides carry the units of the data, so the detector is scale-
invariant. The variance of the window is built from the buckets: each one
keeps the sum of the squared deviations from its mean, merged with the
formula of Chan et al.

Differences from the paper. The paper assumes values in [0, 1] (or in a
known interval [a, b], by rescaling); the second term of equation 3.1 is
multiplied here by the observed range R of the window, because the data
are not in [0, 1]. The test compares averages, so a change of the variance
alone is not seen. Before this version the threshold was the Hoeffding form
R sqrt(ln(4/delta') / (2 m)), which does not use the variance: one large
value raised R and could hide a step for as long as it stayed in the
window, and with ``max_window=None`` it never leaves. The two thresholds are
compared on seeded streams by ``benchmarks/adwin_threshold.py``.

One change can be flagged on several consecutive updates. At each update
the oldest buckets are dropped while some cut passes the test (Algorithm 1
of the paper); a change that has only just started leaves part of the old
regime in the window, and as more samples of the new regime arrive the
test passes again a few updates later. With ``reset_on_drift=True`` (the
default) a flag empties the window, so a change gives one flag and the
detector starts again from the next sample; the samples of the window are
lost. With ``reset_on_drift=False`` the window keeps its recent part, as in
the paper, and the burst can happen: act on its first flag, or start a new
detector after it.

Memory: O(max_buckets * log W).
"""

import math

from dense_armor.roles import DriftDetector

try:
    from dense_armor.core.online.drift import _adwin_core
except ImportError:  # pragma: no cover
    _adwin_core = None

_FAST = bool(_adwin_core is not None and _adwin_core.COMPILED)


class _Bucket:
    """A run of consecutive samples stored as one unit.

    Args:
        total: sum of the samples in the bucket.
        m2: sum of the squared deviations of the samples from their mean
            (merged with the formula of Chan et al., so it does not lose
            precision when the mean is large).
        n: number of samples in the bucket.
        size: bucket level; ``2**size`` samples fit in the bucket.
    """

    __slots__ = ("hi", "lo", "m2", "n", "size", "total")

    def __init__(
        self,
        total: float,
        m2: float,
        n: int,
        size: int,
        lo: float = math.inf,
        hi: float = -math.inf,
    ) -> None:
        self.total = total
        self.m2 = m2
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
        reset_on_drift: if ``True`` (default), a flag empties the window and
            the detector starts again from the next sample, so one change
            gives one flag. If ``False``, the window keeps its recent part
            after a flag (as in the paper), and a change that has just
            started can be flagged on several consecutive updates.

    Raises:
        ValueError: if ``delta`` is not in ``(0, 1)`` or ``max_window``
            is too small.

    Examples:
        >>> from dense_armor.core.online.drift.adwin import ADWIN
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> det = ADWIN(delta=0.002)
        >>> stream = list(rng.normal(0, 1, 300)) + list(rng.normal(4, 1, 300))
        >>> for i, x in enumerate(stream):
        ...     _ = det.update(x)
        ...     if det.drift_detected:
        ...         print(i)
        ...         break
        319
    """

    def __init__(
        self,
        delta: float = 0.002,
        max_window: int | None = None,
        min_sub: int = 2,
        max_buckets: int = 5,
        clock: int = 1,
        reset_on_drift: bool = True,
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
        self.reset_on_drift = reset_on_drift
        self._ticks = 0
        self._buckets: list[list[_Bucket]] = [[]]
        self._total = 0.0
        self._n = 0
        self._min = math.inf
        self._max = -math.inf
        self.n_missing_ = 0
        self._core = (
            _adwin_core.FlatADWIN(
                delta, max_window, min_sub, max_buckets, clock, reset_on_drift
            )
            if _FAST
            else None
        )

    def _reset(self) -> None:
        super()._reset()
        if self._core is not None:
            self._core.reset()
        self._buckets = [[]]
        self._ticks = 0
        self._total = 0.0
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
        buckets[0].append(_Bucket(x, 0.0, 1, 1, x, x))
        self._total += x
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
            gap = b2.total / b2.n - b1.total / b1.n
            buckets[i + 1].append(
                _Bucket(
                    b1.total + b2.total,
                    b1.m2 + b2.m2 + gap * gap * b1.n * b2.n / (b1.n + b2.n),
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

    def _variance(self) -> float:
        n = 0
        mean = 0.0
        m2 = 0.0
        for level in self._buckets:
            for b in level:
                gap = b.total / b.n - mean
                n_new = n + b.n
                m2 += b.m2 + gap * gap * n * b.n / n_new
                mean += gap * b.n / n_new
                n = n_new
        return m2 / n if n else 0.0

    def _drift(self) -> bool:
        n = self._n
        if n < 2 * self.min_sub:
            return False
        r = self._max - self._min
        if r <= 1e-12:
            r = 1.0
        ln_n = math.log(n) if n > 1 else 1.0
        delta_prime = self.delta / ln_n if ln_n > 0.0 else self.delta
        lg = math.log(2.0 / delta_prime)
        var = self._variance()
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
                        m = left_n * n1 / (left_n + n1)
                        eps = math.sqrt(2.0 / m * var * lg) + 2.0 * r / (3.0 * m) * lg
                        if abs(left_sum / left_n - (total - left_sum) / n1) > eps:
                            return True
                first = False
                prev_total = b.total
                prev_n = b.n
        return False

    def update(self, x: float, t: float | None = None) -> "ADWIN":
        core = self._core
        if core is not None:
            core.update(x)
            self._drift_detected = core.drift_detected
            self.n_missing_ = core.n_missing
            return self
        self._drift_detected = False
        if not math.isfinite(x):
            self.n_missing_ += 1
            return self
        self._add(float(x))
        if self.max_window is not None and self._n > self.max_window:
            self._remove_oldest()
        self._ticks += 1
        if self._ticks % self.clock == 0:
            if self.reset_on_drift:
                if self._drift():
                    missing = self.n_missing_
                    self._reset()
                    self.n_missing_ = missing
                    self._drift_detected = True
            else:
                while self._drift():
                    self._drift_detected = True
                    self._remove_oldest()
        return self
