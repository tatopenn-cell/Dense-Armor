"""Incremental and exponentially weighted moments.

Two ways to summarize a stream of numbers without keeping the samples:

- **Welford / Chan / Pébay**: the incremental update maintains count,
  mean, variance, skewness and kurtosis with a fixed number of floats.
  Numerical stability is a theorem, not a hope: the second moment is
  accumulated as ``M2 = sum (x_i - mean)^2`` and updated incrementally,
  avoiding the cancellation that plagues ``sum(x^2) - n * mean^2``
  (Welford 1962).
- **West**: the exponentially weighted mean and variance give recent
  samples more weight, so the summary follows a slow drift of the
  signal instead of averaging over the whole past.

Two partial summaries with the same structure can be combined exactly
into the summary of the union (Chan et al. 1979; Pébay 2008), which is
how the same statistic is computed over many shards in a map-reduce
system.

References
----------
Welford, B. P. (1962). Note on a method for calculating corrected sums
    of squares and products. Technometrics 4(3), 419-420.
Chan, T. F., Golub, G. H., LeVeque, R. J. (1979). Updating formulae and
    a pairwise algorithm for computing sample variances. In Compstat.
Pébay, P. (2008). Formulas for robust, one-pass parallel computation of
    covariances and arbitrary-order statistical moments. Sandia Report
    SAND2008-6212.
West, D. H. D. (1979). Updating mean and variance estimates: an improved
    method. Communications of the ACM 22(9), 532-535.
"""

import math
from typing import Any

import numpy as np

from dense_armor.core.signals.stats.stable import stable_moments
from dense_armor.roles import Transformer


def _num_dtype(dtype, value):
    """Cast to the working dtype (numpy scalar) or to float."""
    if dtype is None:
        return float(value)
    return np.dtype(dtype).type(value)


class RunningMoments(Transformer):
    """Incremental mean, variance, skewness, kurtosis for one feature.

    The second, third and fourth central moments are kept in the
    "raw" form ``Mk = sum (x_i - mean)^k``. Each update adds one sample
    in constant time, with no accumulation of cancellation error.

    Args:
        feature: dict key to read. ``None`` (default) takes the smallest
            key, so the result does not depend on the order of the keys.

    Examples:
        >>> from dense_armor.core.signals.stats.moments import RunningMoments
        >>> m = RunningMoments()
        >>> for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        ...     _ = m.learn_one({"x": v})
        >>> round(m.mean, 6), round(m.var, 6)
        (3.0, 2.5)
        >>> round(m.skewness, 6)
        0.0

    References:
        Welford, B. P. (1962). Technometrics 4(3), 419-420.
        Pébay, P. (2008). Sandia Report SAND2008-6212.
    """

    _one_number = True

    def __init__(self, feature: str | None = None, dtype=None) -> None:
        self.feature = feature
        self.dtype = dtype
        self.n_ = 0
        self.mean_ = 0.0
        self.m2_ = 0.0
        self.m3_ = 0.0
        self.m4_ = 0.0
        self.min_: float | None = None
        self.max_: float | None = None
        self.n_missing_ = 0

    def _key(self, x: dict) -> str:
        return min(x) if self.feature is None else self.feature

    def _value(self, x: dict) -> float | None:
        try:
            v = float(x[self._key(x)])
        except (KeyError, TypeError, ValueError):
            return None
        return None if not math.isfinite(v) else v

    def learn_one(
        self, x: dict, y: Any = None, t: float | None = None
    ) -> "RunningMoments":
        """Update the summary with one sample from ``x``."""
        self._time_step(t)
        v = self._value(x)
        if v is None:
            self.n_missing_ += 1
            return self
        n_old = self.n_
        if n_old == 0:
            self.mean_ = v
            self.n_ = 1
            self.min_ = self.max_ = v
            return self
        n = n_old + 1
        d = v - self.mean_
        dn = d / n
        dn2 = dn * dn
        term = d * dn * n_old
        self.m4_ += (
            term * dn2 * (n * n - 3 * n + 3)
            + 6.0 * dn2 * self.m2_
            - 4.0 * dn * self.m3_
        )
        self.m3_ += term * dn * (n - 2) - 3.0 * dn * self.m2_
        self.m2_ += term
        self.mean_ += dn
        self.n_ = n
        if self.min_ is None or v < self.min_:
            self.min_ = v
        if self.max_ is None or v > self.max_:
            self.max_ = v
        return self

    def update(
        self, x: dict, y: Any = None, t: float | None = None
    ) -> "RunningMoments":
        """Alias of :meth:`learn_one`, natural name for a statistic."""
        return self.learn_one(x, y=y, t=t)

    @staticmethod
    def _block(arr, dtype=None):
        """Return (n, mean, m2, m3, m4) of a 1-D array, in one pass.

        When ``dtype`` is float32, ``mean`` and ``m2`` come from
        :func:`stable_moments` (shift + local centring + two-term
        cancellation), so the same float32 block that :func:`stable_var`
        handles keeps the same accuracy inside the estimator. ``m3`` and
        ``m4`` are computed from the shifted residuals in the same dtype.

        Args:
            arr: a 1-D numpy array of finite floats.
            dtype: numpy dtype for the accumulation, ``None`` for float64.

        Returns:
            ``(n, mean, m2, m3, m4)`` with ``m_k = sum (x - mean)^k`` and
            ``n`` the number of samples. ``n=0`` returns zeros.
        """

        work = np.dtype(dtype) if dtype is not None else np.dtype(float)
        a: np.ndarray = np.asarray(arr, dtype=work).ravel()
        n = int(a.size)
        if n == 0:
            return 0, 0.0, 0.0, 0.0, 0.0
        if work == np.float32:
            mean, m2 = stable_moments(a, axis=0)
            mean_f = float(mean)
            d = a - work.type(mean_f)
            d2 = d * d
            m2_f = float(m2) * n
            m3_f = float((d2 * d).sum())
            m4_f = float((d2 * d2).sum())
            return n, mean_f, m2_f, m3_f, m4_f
        shift = float(a.flat[0])
        if np.isfinite(shift):
            a_shifted = a - shift
            mean_shifted = float(a_shifted.mean())
            mean = mean_shifted + shift
            d = a_shifted - mean_shifted
        else:
            mean = float(a.mean())
            d = a - mean
        d2 = d * d
        m2 = float(d2.sum())
        m3 = float((d2 * d).sum())
        m4 = float((d2 * d2).sum())
        return n, mean, m2, m3, m4

    def _merge_into(
        self, n_b: int, mean_b: float, m2_b: float, m3_b: float, m4_b: float
    ) -> "RunningMoments":
        """Update ``self`` in place with a block of ``n_b`` samples.

        The formula is the same as :meth:`merge` (Chan et al. 1979,
        P\u00e9bay 2008), applied to ``self`` and the block, and written back
        into ``self`` so no new object is created per chunk.

        Args:
            n_b: number of samples in the block.
            mean_b: mean of the block.
            m2_b, m3_b, m4_b: central moments of the block.

        Returns:
            The estimator itself.
        """
        if n_b == 0:
            return self
        na = self.n_
        if na == 0:
            self.n_ = n_b
            self.mean_ = mean_b
            self.m2_ = m2_b
            self.m3_ = m3_b
            self.m4_ = m4_b
            return self
        n = na + n_b
        d = mean_b - self.mean_
        m2_a = self.m2_
        m3_a = self.m3_
        m4_a = self.m4_
        m2 = m2_a + m2_b + d * d * na * n_b / n
        m3 = (
            m3_a
            + m3_b
            + d**3 * na * n_b * (na - n_b) / (n * n)
            + 3.0 * d * (na * m2_b - n_b * m2_a) / n
        )
        m4 = (
            m4_a
            + m4_b
            + d**4 * na * n_b * (na * na - na * n_b + n_b * n_b) / (n**3)
            + 6.0 * d * d * (na * na * m2_b + n_b * n_b * m2_a) / (n * n)
            + 4.0 * d * (na * m3_b - n_b * m3_a) / n
        )
        self.m2_ = m2
        self.m3_ = m3
        self.m4_ = m4
        self.mean_ = self.mean_ + d * n_b / n
        self.n_ = n
        return self

    def learn_many(self, X, t=None) -> "RunningMoments":
        """Update the summary with a block of samples at once.

        The block is summarised in one numpy pass (Welford 1962 in vector
        form), then merged into the current state with the formula of
        Chan et al. (1979) and P\u00e9bay (2008), the same formula used by
        :meth:`merge` and by :meth:`_merge_into`. The result equals the
        loop over :meth:`learn_one` within floating-point tolerance.

        Args:
            X: a 1-D numpy array (or a list of floats) of values, or a
                dict of arrays when the estimator has a fixed ``feature``.
                In the dict form the key ``self.feature`` is read.
                Every NaN or infinite value is counted in
                ``n_missing_`` and skipped, as in :meth:`learn_one`.
            t: unused, kept for the Transformer signature.

        Returns:
            The estimator itself.
        """

        if isinstance(X, dict):
            if self.feature is None:
                key = min(X)
            else:
                key = self.feature
            arr = X[key]
        else:
            arr = X
        work = np.dtype(self.dtype) if self.dtype is not None else np.dtype(float)
        a: np.ndarray = np.asarray(arr, dtype=work).ravel()
        ok = np.isfinite(a)
        self.n_missing_ += int(a.size - np.count_nonzero(ok))
        a = a[ok]
        if a.size == 0:
            return self
        n_b, mean_b, m2_b, m3_b, m4_b = self._block(a, dtype=self.dtype)
        self._merge_into(n_b, mean_b, m2_b, m3_b, m4_b)
        lo = float(a.min())
        hi = float(a.max())
        self.min_ = lo if self.min_ is None else min(self.min_, lo)
        self.max_ = hi if self.max_ is None else max(self.max_, hi)
        return self

    @property
    def count(self) -> int:
        return self.n_

    @property
    def mean(self) -> float:
        return self.mean_

    @property
    def var(self) -> float:
        return self.m2_ / (self.n_ - 1) if self.n_ >= 2 else 0.0

    @property
    def std(self) -> float:
        return self.var**0.5

    @property
    def skewness(self) -> float:
        if self.n_ < 3 or self.m2_ == 0:
            return 0.0
        m3 = self.m3_ / self.n_
        m2 = self.m2_ / self.n_
        return m3 / (m2**1.5)

    @property
    def kurtosis(self) -> float:
        if self.n_ < 4 or self.m2_ == 0:
            return 0.0
        return self.n_ * self.m4_ / (self.m2_**2) - 3.0

    @property
    def min(self) -> float | None:
        return self.min_

    @property
    def max(self) -> float | None:
        return self.max_

    @property
    def ptp(self) -> float:
        if self.min_ is None or self.max_ is None:
            return 0.0
        return self.max_ - self.min_

    @property
    def n_missing(self) -> int:
        return self.n_missing_

    def merge(self, other: "RunningMoments") -> "RunningMoments":
        """Combine two partial summaries into the summary of the union.

        Uses the parallel formulae of Chan et al. (1979) for M2, extended
        to M3 and M4 by Pébay (2008). The result is exact: the merged
        summary is the same as if both halves had been fed into one
        instance.

        Args:
            other: a ``RunningMoments`` built on a disjoint set of samples.

        Returns:
            A new ``RunningMoments`` with the combined state.

        Raises:
            TypeError: if ``other`` is not a ``RunningMoments``.
        """
        if not isinstance(other, RunningMoments):
            raise TypeError(f"merge expects RunningMoments, got {type(other).__name__}")
        m = RunningMoments(feature=self.feature)
        m.n_missing_ = self.n_missing_ + other.n_missing_
        na, nb = self.n_, other.n_
        if na == 0:
            m.n_, m.mean_, m.m2_, m.m3_, m.m4_ = (
                other.n_,
                other.mean_,
                other.m2_,
                other.m3_,
                other.m4_,
            )
            m.min_, m.max_ = other.min_, other.max_
            return m
        if nb == 0:
            m.n_, m.mean_, m.m2_, m.m3_, m.m4_ = (
                self.n_,
                self.mean_,
                self.m2_,
                self.m3_,
                self.m4_,
            )
            m.min_, m.max_ = self.min_, self.max_
            return m
        n = na + nb
        d = other.mean_ - self.mean_
        m.n_ = n
        m.mean_ = self.mean_ + d * nb / n
        m.m2_ = self.m2_ + other.m2_ + d * d * na * nb / n
        m.m3_ = (
            self.m3_
            + other.m3_
            + d**3 * na * nb * (na - nb) / (n * n)
            + 3.0 * d * (na * other.m2_ - nb * self.m2_) / n
        )
        m.m4_ = (
            self.m4_
            + other.m4_
            + d**4 * na * nb * (na * na - na * nb + nb * nb) / (n**3)
            + 6.0 * d * d * (na * na * other.m2_ + nb * nb * self.m2_) / (n * n)
            + 4.0 * d * (na * other.m3_ - nb * self.m3_) / n
        )
        mins = [v for v in (self.min_, other.min_) if v is not None]
        maxs = [v for v in (self.max_, other.max_) if v is not None]
        m.min_ = min(mins) if mins else None
        m.max_ = max(maxs) if maxs else None
        return m

    def transform_one(self, x: dict, t: float | None = None) -> dict:
        """Return the current summary as a dict (``x`` is ignored)."""
        return {
            "count": self.n_,
            "mean": self.mean_,
            "var": self.var,
            "std": self.std,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
            "min": self.min_,
            "max": self.max_,
            "ptp": self.ptp,
            "n_missing": self.n_missing_,
        }


class RunningMomentsVector(Transformer):
    """One ``RunningMoments`` per channel, updated in a single call.

    Channels are the sorted keys of the first dict seen, or the explicit
    ``features`` list. Each channel keeps its own ``RunningMoments``;
    calling ``learn_one(x)`` updates all channels from the same dict, so
    synchronised joints move through the tracker in lockstep.

    Args:
        features: explicit channel order. ``None`` (default) sorts the
            keys of the first dict seen.

    Examples:
        >>> from dense_armor.core.signals.stats.moments import RunningMomentsVector
        >>> v = RunningMomentsVector()
        >>> for q in ([0.1, 0.2], [0.11, 0.19], [0.09, 0.21]):
        ...     _ = v.learn_one({"q0": q[0], "q1": q[1]})
        >>> {k: round(s["mean"], 4) for k, s in v.transform_one({}).items()}
        {'q0': 0.1, 'q1': 0.2}
    """

    def __init__(self, features: list[str] | None = None, dtype=None) -> None:
        self.features = features
        self.dtype = dtype
        self.channels_: dict[str, RunningMoments] | None = None

    def _ensure(self, x: dict) -> dict[str, RunningMoments]:
        if self.channels_ is None:
            keys = list(self.features) if self.features is not None else sorted(x)
            self.channels_ = {
                k: RunningMoments(feature=k, dtype=self.dtype) for k in keys
            }
        return self.channels_

    def learn_one(
        self, x: dict, y: Any = None, t: float | None = None
    ) -> "RunningMomentsVector":
        """Update all channels from a single dict of synchronised values."""
        self._time_step(t)
        channels = self._ensure(x)
        for st in channels.values():
            st.learn_one(x, t=t)
        return self

    def update(
        self, x: dict, y: Any = None, t: float | None = None
    ) -> "RunningMomentsVector":
        return self.learn_one(x, y=y, t=t)

    def learn_many(self, X, t=None) -> "RunningMomentsVector":
        """Update every channel from a dict of arrays at once.

        Args:
            X: a dict ``{channel: array_of_values}`` with the same
                channels the estimator has seen so far, or that the
                ``features`` argument fixes. A channel missing from
                ``X`` adds 1 to the ``n_missing_`` of that channel.
            t: unused, kept for the Transformer signature.

        Returns:
            The estimator itself.
        """
        channels = self._ensure(X)
        for k, st in channels.items():
            if k in X:
                st.learn_many(X[k], t=t)
            else:
                st.n_missing_ += 1
        return self

    def merge(self, other: "RunningMomentsVector") -> "RunningMomentsVector":
        """Combine two vector summaries channel by channel.

        Args:
            other: another ``RunningMomentsVector`` on the same channels
                and a disjoint set of samples.

        Returns:
            A new ``RunningMomentsVector`` with the merged state per channel.

        Raises:
            TypeError: if ``other`` is not a ``RunningMomentsVector``.
            ValueError: if either has never seen data, or if the channel
                keys differ.
        """
        if not isinstance(other, RunningMomentsVector):
            raise TypeError(
                f"merge expects RunningMomentsVector, got {type(other).__name__}"
            )
        if self.channels_ is None or other.channels_ is None:
            raise ValueError("merge requires both summaries to have seen data")
        keys = list(self.channels_.keys())
        if set(keys) != set(other.channels_.keys()):
            raise ValueError("merge requires the same channel keys")
        out = RunningMomentsVector(features=keys, dtype=self.dtype)
        out.channels_ = {k: self.channels_[k].merge(other.channels_[k]) for k in keys}
        return out

    def transform_one(self, x: dict, t: float | None = None) -> dict:
        if self.channels_ is None:
            return {}
        return {k: st.transform_one({}) for k, st in self.channels_.items()}


class EWStats(Transformer):
    """Exponentially weighted mean and variance, one sample at a time.

    Recent samples get more weight: the mean is
    ``mean_t = (1 - alpha) mean_{t-1} + alpha x_t`` and the variance
    follows West (1979) so that a slow drift of the signal is tracked
    instead of averaged over the whole past. ``alpha = 1`` copies the
    last value; small ``alpha`` (0.01 - 0.1) is the usual range.

    Args:
        alpha: weight of the new sample, in ``(0, 1]``.
        feature: dict key to read. ``None`` (default) takes the smallest
            key.

    Examples:
        >>> from dense_armor.core.signals.stats.moments import EWStats
        >>> e = EWStats(alpha=0.5)
        >>> for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        ...     _ = e.learn_one({"x": v})
        >>> round(e.mean, 6)
        4.0625

    References:
        West, D. H. D. (1979). Communications of the ACM 22(9), 532-535.
    """

    _one_number = True

    def __init__(
        self, alpha: float = 0.1, feature: str | None = None, dtype=None
    ) -> None:
        self.alpha = alpha
        self.feature = feature
        self.dtype = dtype
        self.mean_: float | None = None
        self.var_ = 0.0
        self.n_ = 0
        self.n_missing_ = 0

    def _key(self, x: dict) -> str:
        return min(x) if self.feature is None else self.feature

    def _value(self, x: dict) -> float | None:
        try:
            v = float(x[self._key(x)])
        except (KeyError, TypeError, ValueError):
            return None
        return None if not math.isfinite(v) else v

    def learn_one(self, x: dict, y: Any = None, t: float | None = None) -> "EWStats":
        """Update the exponentially weighted mean and variance."""
        self._time_step(t)
        v = self._value(x)
        if v is None:
            self.n_missing_ += 1
            return self
        w = _num_dtype(self.dtype, self.alpha)
        one = _num_dtype(self.dtype, 1.0)
        vv = _num_dtype(self.dtype, v)
        if self.mean_ is None:
            self.mean_ = float(vv)
            self.var_ = 0.0
        else:
            m = _num_dtype(self.dtype, self.mean_)
            var = _num_dtype(self.dtype, self.var_)
            d = vv - m
            self.mean_ = float(m + w * d)
            self.var_ = float((one - w) * (var + w * d * d))
        self.n_ += 1
        return self

    def update(self, x: dict, y: Any = None, t: float | None = None) -> "EWStats":
        return self.learn_one(x, y=y, t=t)

    @property
    def count(self) -> int:
        return self.n_

    @property
    def mean(self) -> float:
        return 0.0 if self.mean_ is None else self.mean_

    @property
    def var(self) -> float:
        return self.var_

    @property
    def std(self) -> float:
        return self.var_**0.5

    @property
    def n_missing(self) -> int:
        return self.n_missing_

    def transform_one(self, x: dict, t: float | None = None) -> dict:
        return {
            "count": self.n_,
            "mean": self.mean,
            "var": self.var,
            "std": self.std,
            "n_missing": self.n_missing_,
        }
