"""Online per-feature scalers, one sample at a time.

Each scaler is a :class:`~dense_armor.roles.Transformer`: ``learn_one``
updates the running state, ``transform_one`` uses the current state.
Scalars and vectors are both supported: a scalar keeps one statistic,
a vector keeps one statistic per joint. A feature never seen, or with
zero spread, passes through unchanged.

Features and joints are learned as they appear: a feature that shows up
later, or a vector longer than before, gets its statistics from that
sample on, and a shorter vector updates its first joints. A joint that has
no statistics yet passes through unchanged. A vector of another length
never raises and never warns.

The running mean and variance are updated incrementally with the
stable one-pass formulas of running moments. The exponentially
weighted mean and variance follow the recursive form of exponentially
weighted statistics, where recent samples carry more weight. The
rolling median and median absolute deviation come from a bounded FIFO
window. None of these carries a reference entry: the methods are
standard and the code documents them.
"""

from typing import Any

import numpy as np

from dense_armor._dtype import as_default_array, get_default_dtype
from dense_armor.core.signals.stats.moments import EWStats, RunningMoments
from dense_armor.core.signals.stats.robust import RollingMAD, RollingMedian
from dense_armor.roles import Transformer


def _as_dict(x: Any) -> dict:
    """Return ``x`` as a plain dict; unwrap a Signal via ``to_dict``."""
    if hasattr(x, "to_dict"):
        return dict(x.to_dict())
    return dict(x)


def _to_vec(v: Any) -> tuple[np.ndarray | None, bool]:
    """Return ``(values, is_scalar)`` or ``(None, True)`` if unsupported."""
    if isinstance(v, bool):
        return None, True
    if isinstance(v, (int, float)):
        return as_default_array([float(v)]), True
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return as_default_array([float(v)]), True
        try:
            return v.astype(get_default_dtype()).ravel(), False
        except (TypeError, ValueError):
            return None, True
    if isinstance(v, (list, tuple)):
        try:
            return as_default_array(v).ravel(), False
        except (TypeError, ValueError):
            return None, True
    return None, True


def _write_out(values: np.ndarray, is_scalar: bool) -> Any:
    return float(values[0]) if is_scalar else values.tolist()


_DEFAULT_EPS = 1e-12


def _positive_eps(eps: float) -> float:
    """``eps`` if it is positive, the default floor otherwise."""
    return eps if eps > 0.0 else _DEFAULT_EPS


def _grow_stats(stats: dict, x: dict, features: list[str] | None, make) -> None:
    """Give each feature of ``x`` one accumulator per joint, as they appear.

    A feature met for the first time, or a vector longer than before, gets
    the accumulators it lacks; the ones that exist are left alone. With
    ``features`` only those keys are followed; with ``None`` every key is.
    """
    keys = list(features) if features is not None else sorted(x)
    for k in keys:
        if k not in x:
            continue
        vec, _ = _to_vec(x[k])
        if vec is None:
            continue
        s_list = stats.setdefault(k, [])
        while len(s_list) < vec.size:
            s_list.append(make())


class StandardScaler(Transformer):
    """Per-feature standardization with running mean and std.

    ``z_i = (x_i - mean_i) / std_i`` for each feature and, when the
    value is a vector, for each joint. A feature (or a joint) seen
    fewer than twice, or whose std is below ``eps``, has no scale yet
    and is returned as ``0.0``, so a constant feature never reaches
    the next step with its raw value.

    Memory grows with the number of features (and per-feature joints):
    each feature keeps two floats, so the total is ``O(d)`` for ``d``
    scalar features.

    Args:
        features: the features to follow. ``None`` follows every feature
            that shows up, in sorted order.
        eps: std floor below which the feature is returned as ``0.0``.

    Nothing raises: a non-positive ``eps`` is replaced by ``1e-12``.

    Examples:
        >>> from dense_armor.core.signals.preprocessing.scale import StandardScaler
        >>> sc = StandardScaler()
        >>> for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        ...     _ = sc.learn_one({"x": v})
        >>> round(sc.transform_one({"x": 5.0})["x"], 4)
        1.2649
        >>> sc2 = StandardScaler()
        >>> for q in ([0.0, 1.0], [1.0, 2.0], [2.0, 3.0]):
        ...     _ = sc2.learn_one({"q": q})
        >>> [round(v, 4) for v in sc2.transform_one({"q": [2.0, 3.0]})["q"]]
        [1.0, 1.0]
    """

    budget_s = 1e-3
    memory_class = "O(1)"
    learn_many_columns = True

    def __init__(self, features: list[str] | None = None, eps: float = 1e-12) -> None:
        self.features = features
        self.eps = eps
        self.stats_: dict[str, list[RunningMoments]] | None = None

    def _ensure(self, x: dict) -> dict[str, list[RunningMoments]]:
        if self.stats_ is None:
            self.stats_ = {}
        _grow_stats(self.stats_, x, self.features, RunningMoments)
        return self.stats_

    def _update(self, d: dict, t: float | None) -> None:
        self._time_step(t)
        stats = self._ensure(d)
        for k, s_list in stats.items():
            if k not in d:
                continue
            vec, _ = _to_vec(d[k])
            if vec is None:
                continue
            for i in range(vec.size):
                s_list[i].learn_one({"_v": float(vec[i])})

    def learn_one(
        self, x: Any, y: Any = None, t: float | None = None
    ) -> "StandardScaler":
        """Update the running mean and std for each feature in ``x``."""
        self._update(_as_dict(x), t)
        return self

    def learn_many(self, X: Any, t: float | None = None) -> "StandardScaler":
        """Update the running mean and std with a block of samples at once.

        With a dict of arrays (one array per feature, one row per sample,
        or ``(n, d)`` for a vector feature) each column goes through
        :meth:`RunningMoments.learn_many`, which summarises the block in
        one numpy pass and merges it with the pairwise formula of Chan,
        Golub and LeVeque (1979), Eq. (2.1b), report page 4 (PDF page 8),
        and Pebay (2008), Eq. (1.3) and (1.4), PDF page 8. The state
        equals the one of the loop over
        :meth:`learn_one` within floating-point tolerance, and no sum of
        the samples is rebuilt, so a block of large values does not
        overflow the mean. With anything else (a list of dicts) the loop
        of :meth:`learn_one` is used. A NaN or infinite value is counted
        as missing and skipped, as in :meth:`learn_one`.

        Args:
            X: a dict of arrays, or an iterable of samples.
            t: unused, kept for the Transformer signature.

        Returns:
            The scaler itself.
        """
        if not isinstance(X, dict):
            return super().learn_many(X, t)
        cols = {k: as_default_array(v) for k, v in X.items()}
        cols = {k: (v[:, None] if v.ndim == 1 else v) for k, v in cols.items()}
        if not cols or min(v.shape[0] for v in cols.values()) == 0:
            return self
        first = {
            k: (float(v[0, 0]) if v.shape[1] == 1 else v[0].tolist())
            for k, v in cols.items()
        }
        stats = self._ensure(first)
        for k, s_list in stats.items():
            v = cols.get(k)
            if v is None:
                continue
            for j in range(v.shape[1]):
                s_list[j].learn_many(v[:, j])
        return self

    def transform_one(self, x: Any, t: float | None = None) -> dict:
        """Standardize each feature using the current state."""
        d = _as_dict(x)
        if self.stats_ is None:
            return d
        out = dict(d)
        for k, s_list in self.stats_.items():
            if k not in out:
                continue
            vec, is_scalar = _to_vec(out[k])
            if vec is None:
                continue
            res = vec.copy()
            for i in range(min(vec.size, len(s_list))):
                s = s_list[i]
                if s.count >= 2 and s.std > _positive_eps(self.eps):
                    res[i] = (vec[i] - s.mean) / s.std
                else:
                    res[i] = 0.0
            out[k] = _write_out(res, is_scalar)
        return out


class EWScaler(Transformer):
    """Per-feature standardization with exponentially weighted stats.

    Same shape as :class:`StandardScaler` but the mean and variance
    follow the recursive exponential weighting, so recent samples
    weigh more and a slow drift is tracked instead of averaged out.

    Memory grows with the number of features (``O(d)`` for ``d``
    scalar features); each feature keeps one mean and one variance.

    Args:
        alpha: weight of the new sample in ``(0, 1]``.
        features: explicit feature order.
        eps: std floor.

    Nothing raises: an ``alpha`` outside ``(0, 1]`` is clipped into it and a
    non-positive ``eps`` is replaced by ``1e-12``.

    Examples:
        >>> from dense_armor.core.signals.preprocessing.scale import EWScaler
        >>> sc = EWScaler(alpha=0.5)
        >>> for v in [1.0, 2.0, 3.0]:
        ...     _ = sc.learn_one({"x": v})
        >>> got = sc.transform_one({"x": 3.0})["x"]
        >>> round(got, 6)
        0.904534
    """

    budget_s = 1e-3
    memory_class = "O(1)"

    def __init__(
        self,
        alpha: float = 0.1,
        features: list[str] | None = None,
        eps: float = 1e-12,
    ) -> None:
        self.alpha = alpha
        self.features = features
        self.eps = eps
        self.stats_: dict[str, list[EWStats]] | None = None

    def _ensure(self, x: dict) -> dict[str, list[EWStats]]:
        if self.stats_ is None:
            self.stats_ = {}
        _grow_stats(
            self.stats_,
            x,
            self.features,
            lambda: EWStats(alpha=min(max(self.alpha, _DEFAULT_EPS), 1.0)),
        )
        return self.stats_

    def _update(self, d: dict, t: float | None) -> None:
        self._time_step(t)
        stats = self._ensure(d)
        for k, s_list in stats.items():
            if k not in d:
                continue
            vec, _ = _to_vec(d[k])
            if vec is None:
                continue
            for i in range(vec.size):
                s_list[i].learn_one({"_v": float(vec[i])})

    def learn_one(self, x: Any, y: Any = None, t: float | None = None) -> "EWScaler":
        """Update the exponentially weighted stats per feature."""
        self._update(_as_dict(x), t)
        return self

    def transform_one(self, x: Any, t: float | None = None) -> dict:
        """Standardize with the current exponentially weighted state."""
        d = _as_dict(x)
        if self.stats_ is None:
            return d
        out = dict(d)
        for k, s_list in self.stats_.items():
            if k not in out:
                continue
            vec, is_scalar = _to_vec(out[k])
            if vec is None:
                continue
            res = vec.copy()
            for i in range(min(vec.size, len(s_list))):
                s = s_list[i]
                if s.count >= 1 and s.std > _positive_eps(self.eps):
                    res[i] = (vec[i] - s.mean) / s.std
            out[k] = _write_out(res, is_scalar)
        return out


class RobustScaler(Transformer):
    """Robust per-feature standardization with rolling median and MAD.

    ``z_i = (x_i - median_i) / MAD_i`` for each feature and, when the
    value is a vector, for each joint. A feature with MAD below
    ``eps`` passes through unchanged.

    Memory grows with the number of features and the window length:
    each feature keeps ``window`` samples, so the total is ``O(d*w)``.

    Args:
        window: rolling window length in samples.
        features: explicit feature order.
        eps: MAD floor.

    Nothing raises: a ``window`` below 1 is taken as 1 and a non-positive
    ``eps`` is replaced by ``1e-12``.

    Examples:
        >>> from dense_armor.core.signals.preprocessing.scale import RobustScaler
        >>> sc = RobustScaler(window=5)
        >>> for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        ...     _ = sc.learn_one({"x": v})
        >>> round(sc.transform_one({"x": 5.0})["x"], 4)
        1.349
    """

    budget_s = 1e-3
    memory_class = "O(window)"

    def __init__(
        self,
        window: int = 20,
        features: list[str] | None = None,
        eps: float = 1e-12,
    ) -> None:
        self.window = window
        self.features = features
        self.eps = eps
        self.medians_: dict[str, list[RollingMedian]] | None = None
        self.mads_: dict[str, list[RollingMAD]] | None = None

    def _ensure(
        self, x: dict
    ) -> tuple[dict[str, list[RollingMedian]], dict[str, list[RollingMAD]]]:
        if self.medians_ is None or self.mads_ is None:
            self.medians_ = {}
            self.mads_ = {}
        _grow_stats(
            self.medians_,
            x,
            self.features,
            lambda: RollingMedian(window=max(1, int(self.window))),
        )
        _grow_stats(
            self.mads_,
            x,
            self.features,
            lambda: RollingMAD(window=max(1, int(self.window))),
        )
        return self.medians_, self.mads_

    def learn_one(
        self, x: Any, y: Any = None, t: float | None = None
    ) -> "RobustScaler":
        """Push one sample into both rolling windows per feature."""
        self._time_step(t)
        d = _as_dict(x)
        med, mad = self._ensure(d)
        for k, med_list in med.items():
            if k not in d:
                continue
            vec, _ = _to_vec(d[k])
            if vec is None:
                continue
            mad_list = mad[k]
            for i in range(vec.size):
                med_list[i].learn_one({"_v": float(vec[i])}, t=t)
                mad_list[i].learn_one({"_v": float(vec[i])}, t=t)
        return self

    def transform_one(self, x: Any, t: float | None = None) -> dict:
        """Center by the median and scale by the MAD."""
        d = _as_dict(x)
        if self.medians_ is None or self.mads_ is None:
            return d
        out = dict(d)
        for k, med_list in self.medians_.items():
            if k not in out:
                continue
            vec, is_scalar = _to_vec(out[k])
            if vec is None:
                continue
            mad_list = self.mads_[k]
            res = vec.copy()
            for i in range(min(vec.size, len(med_list))):
                med = med_list[i]
                mad = mad_list[i].value
                if med.count >= 1 and mad > _positive_eps(self.eps):
                    res[i] = (vec[i] - med.value) / mad
            out[k] = _write_out(res, is_scalar)
        return out


class MinMaxScaler(Transformer):
    """Rescale each feature to ``[0, 1]`` with running min and max.

    ``z_i = (x_i - min_i) / (max_i - min_i)`` for each feature and,
    when the value is a vector, for each joint. A feature with
    ``max == min`` passes through unchanged. The result is in ``[0, 1]``
    for a value inside the range seen so far; a value beyond it is not
    clipped and gives a result below 0 or above 1 (7.0 after 1 to 5 gives
    1.5).

    Memory grows with the number of features: each keeps one
    :class:`~dense_armor.core.signals.stats.moments.RunningMoments`, of
    which only the minimum and the maximum are read, so the total is
    ``O(d)`` for ``d`` scalar features.

    Args:
        features: explicit feature order.
        eps: spread floor below which the feature is left alone.

    Nothing raises: a non-positive ``eps`` is replaced by ``1e-12``.

    Examples:
        >>> from dense_armor.core.signals.preprocessing.scale import MinMaxScaler
        >>> sc = MinMaxScaler()
        >>> for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        ...     _ = sc.learn_one({"x": v})
        >>> sc.transform_one({"x": 5.0})["x"]
        1.0
    """

    budget_s = 1e-3
    memory_class = "O(1)"

    def __init__(self, features: list[str] | None = None, eps: float = 1e-12) -> None:
        self.features = features
        self.eps = eps
        self.stats_: dict[str, list[RunningMoments]] | None = None

    def _ensure(self, x: dict) -> dict[str, list[RunningMoments]]:
        if self.stats_ is None:
            self.stats_ = {}
        _grow_stats(self.stats_, x, self.features, RunningMoments)
        return self.stats_

    def learn_one(
        self, x: Any, y: Any = None, t: float | None = None
    ) -> "MinMaxScaler":
        """Update the running min and max for each feature."""
        self._time_step(t)
        d = _as_dict(x)
        stats = self._ensure(d)
        for k, s_list in stats.items():
            if k not in d:
                continue
            vec, _ = _to_vec(d[k])
            if vec is None:
                continue
            for i in range(vec.size):
                s_list[i].learn_one({"_v": float(vec[i])})
        return self

    def transform_one(self, x: Any, t: float | None = None) -> dict:
        """Shift and rescale each feature to ``[0, 1]``."""
        d = _as_dict(x)
        if self.stats_ is None:
            return d
        out = dict(d)
        for k, s_list in self.stats_.items():
            if k not in out:
                continue
            vec, is_scalar = _to_vec(out[k])
            if vec is None:
                continue
            res = vec.copy()
            for i in range(min(vec.size, len(s_list))):
                lo, hi = s_list[i].min, s_list[i].max
                if lo is None or hi is None:
                    continue
                spread = hi - lo
                if spread > _positive_eps(self.eps):
                    res[i] = (vec[i] - lo) / spread
            out[k] = _write_out(res, is_scalar)
        return out
