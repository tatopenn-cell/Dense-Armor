"""Opinion nodes: what one tool of the library sees in the stream.

An opinion node wraps one tool and answers for each sample with a
``Signal`` of two channels, ``score`` and ``flag`` (1.0 if the tool
objects, 0.0 if it does not). It never changes the sample and never
raises on a value: a sample it cannot read gives ``None``. The nodes
are meant to be the predecessors of a join (``fan_in = True``) in an
:class:`ExecutionDAG`, so that a later node can read all the opinions
together with the raw sample.

Choices stated explicitly:
    The nodes read one channel of the sample, ``feature``, or the one
    with the smallest key if it is ``None``. The score of a point
    detector is taken before the detector learns the sample. The
    ``flag`` of a point detector is ``score > threshold``, with the
    threshold of the detector if it has one, else 3.0. These are
    choices of this module.
"""

from __future__ import annotations

import copy
from collections import deque
from typing import Any

import numpy as np

from dense_armor.core.online.anomaly.streaming import _feature_value
from dense_armor.core.online.protect.arbiter import _detector_threshold
from dense_armor.roles import AnomalyDetector, Classifier, DriftDetector, Regressor, Signal
from dense_armor.roles._util import sum_budgets, worst_memory_class

_ERRORS = (ValueError, TypeError, KeyError, ArithmeticError)


def _opinion(score: float, flag: bool) -> Signal:
    return Signal([score, 1.0 if flag else 0.0], names=["score", "flag"], units=["score", ""])


class _Opinion:
    """Common part: the attribute that marks the node for ``ExecutionDAG``."""

    opinion = True

    def __init__(
        self, tool: Any, feature: str | None = None, features: Any = None
    ) -> None:
        if feature is not None and features is not None:
            raise ValueError("give feature or features, not both")
        if features is not None and len(list(features)) == 0:
            raise ValueError("features must not be empty")
        self.tool = tool
        self.feature = feature
        self.features = None if features is None else tuple(features)

    @property
    def budget_s(self) -> float | None:
        """What the tool costs for one sample."""
        return sum_budgets([(1.0, self.tool)])

    @property
    def memory_class(self) -> str:
        """The memory class of the tool."""
        return worst_memory_class([self.tool])

    def _value(self, x: Any) -> float | None:
        return _feature_value(x, self.feature)

    def _channels(self, x: Any) -> dict[str, float] | None:
        """The channels ``features`` of the sample, or all of them; ``None`` if one is not finite."""
        names = self.features if self.features is not None else tuple(x)
        out = {}
        for n in names:
            v = _feature_value(x, n)
            if v is None:
                return None
            out[n] = v
        return out or None


class AnomalyOpinion(_Opinion):
    """Opinion of a point detector (``score_one`` and ``learn_one``).

    Args:
        detector: e.g. ``HampelScorer``.
        threshold: the score above which the flag is 1; default the
            ``threshold`` of the detector, else 3.0.
        feature: the channel to read; default the smallest key.
        features: instead of ``feature``, the names of several channels,
            given to the detector as a dict, for a detector of several
            channels such as ``OnlineRobustMahalanobis``. A sample with a
            missing or non-finite channel gives ``None``.
        warmup: the first ``warmup`` samples only teach the detector and the
            answer is ``None``: a detector such as ``OnlineRobustMahalanobis``
            scores 0.0 until it has seen ``n_init`` samples, and that 0.0 is
            not an opinion. Default 0.

    Examples:
        >>> from dense_armor.core.online.anomaly.filters import HampelScorer
        >>> node = AnomalyOpinion(HampelScorer(radius=5))
        >>> for v in range(12):
        ...     _ = node({"x": float(v % 3)})
        >>> float(node({"x": 90.0})["flag"])
        1.0
    """

    def __init__(
        self, detector: Any, threshold: float | None = None, feature: str | None = None,
        features: Any = None, warmup: int = 0,
    ) -> None:
        super().__init__(detector, feature, features)
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")
        self.warmup = int(warmup)
        self._seen = 0
        self.threshold = _detector_threshold(detector, threshold, 3.0, 1e-9)

    def __call__(self, x: Any) -> Signal | None:
        if self.features is not None:
            payload = self._channels(x)
        else:
            v = self._value(x)
            payload = None if v is None else {"x": v}
        if payload is None:
            return None
        try:
            score = float(self.tool.score_one(payload))
            self.tool.learn_one(payload)
        except _ERRORS:
            return None
        self._seen += 1
        if self._seen <= self.warmup or np.isnan(score):
            return None
        return _opinion(score, score > self.threshold)


class DriftOpinion(_Opinion):
    """Opinion of a drift detector (``update`` and ``drift_detected``).

    The flag is the alarm of this sample. The score is the mass on the
    short run lengths if the detector exposes it (``short_run_mass_``,
    as ``BayesianOnlineChangepoint`` does), else the flag.

    Examples:
        >>> from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
        >>> node = DriftOpinion(BayesianOnlineChangepoint(prior_samples=20))
        >>> float(node({"x": 0.01})["flag"])
        0.0
    """

    def __call__(self, x: Any) -> Signal | None:
        v = self._value(x)
        if v is None:
            return None
        try:
            self.tool.update(v)
            flag = bool(self.tool.drift_detected)
        except _ERRORS:
            return None
        score = getattr(self.tool, "short_run_mass_", None)
        return _opinion(float(score) if score is not None else float(flag), flag)


class BandGuard:
    """A fixed band: the guard is violated outside ``[lower, upper]``.

    Args:
        lower: lowest allowed value, ``None`` for no limit.
        upper: highest allowed value, ``None`` for no limit.
        feature: the channel to read; default the smallest key.

    Raises:
        ValueError: if ``lower`` is above ``upper``, or, when called, if the
            sample has no finite value in ``feature``.
    """

    budget_s = 2.0e-5
    memory_class = "O(1)"

    def __init__(
        self, lower: float | None = None, upper: float | None = None,
        feature: str | None = None,
    ) -> None:
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"lower {lower} is above upper {upper}")
        self.lower, self.upper, self.feature = lower, upper, feature

    def __call__(self, x: Any) -> bool:
        v = _feature_value(x, self.feature)
        if v is None:
            raise ValueError("no finite value to compare with the band")
        below = self.lower is not None and v < self.lower
        above = self.upper is not None and v > self.upper
        return below or above


ORDER_CHANNELS = ("size", "price", "ref_price", "t", "side")


def order_from_sample(sample: Any, account: str = "default") -> dict[str, Any] | None:
    """The order that a sample carries, as the arguments of ``PreTradeChecker.check``.

    The channels are ``size``, ``price``, ``ref_price``, ``t`` and ``side``
    (positive is ``buy``, negative is ``sell``). A sample with none of them is
    not an order and gives ``None``. A sample with some of them gives an order
    in which the missing or unreadable values are ``nan`` and the side is
    ``"?"``: the checker refuses such an order, and the caller turns the refusal
    into ``invalid``. Nothing is raised here.
    """
    if sample is None:
        return None
    try:
        names = set(sample.names) if hasattr(sample, "names") else set(sample)
        if not names & set(ORDER_CHANNELS):
            return None
        vals: dict[str, float] = {}
        for n in ORDER_CHANNELS:
            try:
                vals[n] = float(sample[n]) if n in names else float("nan")
            except (TypeError, ValueError):
                vals[n] = float("nan")
    except (TypeError, ValueError, KeyError):
        return None
    side = "buy" if vals["side"] > 0 else "sell" if vals["side"] < 0 else "?"
    return {"account": account, "side": side, "size": vals["size"], "price": vals["price"],
            "ref_price": vals["ref_price"], "t": vals["t"]}


class PretradeGuard:
    """A limit guard for an order flow: True when ``PreTradeChecker`` would refuse the order.

    The order is read from the channels of the sample (see
    :func:`order_from_sample`) and checked on a **copy** of the checker, because
    an approval uses up the limits of the checker; the guard never changes it. An
    order the checker cannot read (a value that is not finite or not positive,
    ``t`` going back) counts as refused. A sample that is not an order raises
    ``ValueError``, which :class:`LimitsOpinion` turns into ``None``.

    Args:
        checker: a ``PreTradeChecker``.
        account: the account of the orders of the flow.
    """

    budget_s = 1.0e-3
    memory_class = "O(window)"

    def __init__(self, checker: Any, account: str = "default") -> None:
        self.checker = checker
        self.account = account

    def __call__(self, x: Any) -> bool:
        order = order_from_sample(x, self.account)
        if order is None:
            raise ValueError("the sample is not an order")
        try:
            return not copy.deepcopy(self.checker).check(**order).approved
        except (ValueError, TypeError, KeyError):
            return True


class PressureOpinion(_Opinion):
    """Opinion of the pressure valve: four robust detectors combined with Lagrange weights.

    ``pressure_valve`` takes the local centre and scale of four detectors
    (Chauvenet, sigma clipping, Hampel, Tukey) and combines them with the weights
    that minimise the variance under ``sum(w) = 1``, found with a Lagrange
    multiplier: ``w_k = (1 / s_k^2) / sum_j (1 / s_j^2)``. The pressure of a sample
    is its distance from the combined centre in units of the combined scale. Here the
    window is the last ``radius`` samples before the one that is scored, so the
    opinion is causal. The score is the pressure and the flag is pressure above the
    threshold of the valve. The first 5 samples only fill the window and give ``None``.

    Args:
        radius: samples of the window before the scored one (default 10).
        feature: the channel to read; default the smallest key.

    Examples:
        >>> node = PressureOpinion()
        >>> for v in (0.1, -0.2, 0.0, 0.2, -0.1, 0.1, 0.0, -0.1):
        ...     _ = node({"x": v})
        >>> float(node({"x": 9.0})["flag"])
        1.0
    """

    def __init__(self, radius: int = 10, feature: str | None = None) -> None:
        from dense_armor.core.online.anomaly.robust_filters import pressure_valve

        super().__init__(pressure_valve, feature)
        if radius < 3:
            raise ValueError(f"radius must be >= 3, got {radius}")
        self.radius = int(radius)
        self._win: deque = deque(maxlen=self.radius)

    @property
    def budget_s(self) -> float | None:
        return 2.0e-2

    @property
    def memory_class(self) -> str:
        return "O(window)"

    def __call__(self, x: Any) -> Signal | None:
        v = self._value(x)
        if v is None:
            return None
        try:
            if len(self._win) < 5:
                return None
            _, _, p, t = self.tool(np.append(np.asarray(self._win, dtype=float), v), radius=self.radius)
            score, thr = float(p[-1]), float(np.ravel(t)[-1])
        except _ERRORS:
            return None
        finally:
            self._win.append(v)
        if np.isnan(score):
            return None
        return _opinion(score, score > thr)


class LimitsOpinion(_Opinion):
    """Opinion of a limit guard: a callable that is True when a limit is violated.

    ``PhysicalLimitsGuard`` and :class:`BandGuard` are such guards. The
    node does not learn; the score is the flag. A sample the guard cannot
    read gives ``None``.
    """

    def __call__(self, x: Any) -> Signal | None:
        try:
            violated = bool(self.tool(x))
        except _ERRORS:
            return None
        return _opinion(float(violated), violated)


class RoleOpinion(_Opinion):
    """One opinion node for any estimator of the library, chosen by its role.

    The role is the base class of ``estimator``:

    * ``AnomalyDetector``: the score of ``score_one`` before ``learn_one``,
      as :class:`AnomalyOpinion`.
    * ``DriftDetector``: ``update`` and ``drift_detected``, as
      :class:`DriftOpinion`.
    * ``Classifier``: the surprise ``1 - p(y)``, with ``p`` the probability
      that ``predict_proba_one`` gave to the true label ``y``, taken before
      ``learn_one``. The flag is the surprise above ``threshold``, 0.5 by
      default: the model gave the true label less than half of its mass.
      A model that has not learned yet (empty probabilities) gives ``None``.
    * ``Regressor``: the absolute error ``|y - predict_one|``, taken before
      ``learn_one``. The score is its robust ``z`` on the 60 errors before
      it, ``(e - median) / (1.4826 MAD)``; the flag is the score above
      ``threshold``, 3.0 by default. Until 20 errors are known, or if the
      model does not predict yet, the answer is ``None``. If the scale is
      zero the score is ``0`` or ``inf``, as in ``HampelScorer``.

    A ``Classifier`` or a ``Regressor`` needs the true value ``y``: with
    :class:`ExecutionDAG` it is the entry of ``labels`` that has the name of
    the node. Without it the answer is ``None`` and the model does not learn.
    The channels given to a model are ``features``, or all the channels of
    the sample.

    The thresholds of the supervised roles are choices of this module and
    have not been measured.

    Args:
        estimator: the model.
        threshold: see above; for an anomaly detector the one of the
            detector, else 3.0.
        feature: the scalar channel of an anomaly or drift detector.
        features: the channels of a multichannel model.

    Raises:
        TypeError: if ``estimator`` has none of the four roles.
    """

    def __init__(
        self, estimator: Any, threshold: float | None = None,
        feature: str | None = None, features: Any = None,
    ) -> None:
        super().__init__(estimator, feature, features)
        self._inner: _Opinion | None = None
        self._errors: deque[float] = deque(maxlen=60)
        if isinstance(estimator, AnomalyDetector):
            self.role = "anomaly"
            self._inner = AnomalyOpinion(estimator, threshold, feature, features)
        elif isinstance(estimator, DriftDetector):
            self.role = "drift"
            self._inner = DriftOpinion(estimator, feature)
        elif isinstance(estimator, Classifier):
            self.role = "classifier"
            self.threshold = 0.5 if threshold is None else float(threshold)
        elif isinstance(estimator, Regressor):
            self.role = "regressor"
            self.threshold = 3.0 if threshold is None else float(threshold)
        else:
            raise TypeError(
                f"{type(estimator).__name__} is not an AnomalyDetector, a DriftDetector, "
                "a Classifier or a Regressor")
        self.supervised = self.role in ("classifier", "regressor")

    @property
    def budget_s(self) -> float | None:
        """A supervised model predicts and learns: twice its cost."""
        return sum_budgets([(2.0 if self.supervised else 1.0, self.tool)])

    def __call__(self, x: Any, y: Any = None) -> Signal | None:
        if self._inner is not None:
            return self._inner(x)
        if y is None:
            return None
        d = self._channels(x)
        if d is None:
            return None
        try:
            if self.role == "classifier":
                return self._classifier(d, y)
            return self._regressor(d, y)
        except _ERRORS:
            return None

    def _classifier(self, d: dict, y: Any) -> Signal | None:
        proba = self.tool.predict_proba_one(d)
        self.tool.learn_one(d, y)
        if not proba:
            return None
        score = 1.0 - float(proba.get(y, 0.0))
        return _opinion(score, score > self.threshold)

    def _regressor(self, d: dict, y: Any) -> Signal | None:
        target = float(y)
        if not np.isfinite(target):
            return None
        pred = self.tool.predict_one(d)
        self.tool.learn_one(d, target)
        if pred is None or not np.isfinite(float(pred)):
            return None
        err = abs(target - float(pred))
        past = np.fromiter(self._errors, dtype=float)
        self._errors.append(err)
        if past.size < 20:
            return None
        centre = float(np.median(past))
        scale = 1.4826 * float(np.median(np.abs(past - centre)))
        if scale > 1e-9:
            score = (err - centre) / scale
        else:
            score = float("inf") if err > centre + 1e-9 else 0.0
        return _opinion(score, score > self.threshold)
