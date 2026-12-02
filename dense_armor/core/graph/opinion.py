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

from typing import Any

import numpy as np

from dense_armor.core.online.anomaly.streaming import _feature_value
from dense_armor.core.online.protect.arbiter import _detector_threshold
from dense_armor.roles import Signal
from dense_armor.roles._util import sum_budgets, worst_memory_class

_ERRORS = (ValueError, TypeError, KeyError, ArithmeticError)


def _opinion(score: float, flag: bool) -> Signal:
    return Signal([score, 1.0 if flag else 0.0], names=["score", "flag"], units=["score", ""])


class _Opinion:
    """Common part: the attribute that marks the node for ``ExecutionDAG``."""

    opinion = True

    def __init__(self, tool: Any, feature: str | None = None) -> None:
        self.tool = tool
        self.feature = feature

    @property
    def budget_s(self) -> float | None:
        """What the tool costs for one sample."""
        return sum_budgets([(1.0, self.tool)])

    @property
    def memory_class(self) -> str:
        """The memory class of the tool."""
        return worst_memory_class([self.tool])

    def _value(self, x: Any) -> float | None:
        try:
            return _feature_value(x, self.feature)
        except _ERRORS:
            return None


class AnomalyOpinion(_Opinion):
    """Opinion of a point detector (``score_one`` and ``learn_one``).

    Args:
        detector: e.g. ``HampelScorer``.
        threshold: the score above which the flag is 1; default the
            ``threshold`` of the detector, else 3.0.
        feature: the channel to read; default the smallest key.

    Example:
        >>> from dense_armor.core.online.anomaly.filters import HampelScorer
        >>> node = AnomalyOpinion(HampelScorer(radius=5))
        >>> for v in range(12):
        ...     _ = node({"x": float(v % 3)})
        >>> float(node({"x": 90.0})["flag"])
        1.0
    """

    def __init__(
        self, detector: Any, threshold: float | None = None, feature: str | None = None
    ) -> None:
        super().__init__(detector, feature)
        self.threshold = _detector_threshold(detector, threshold, 3.0, 1e-9)

    def __call__(self, x: Any) -> Signal | None:
        v = self._value(x)
        if v is None:
            return None
        try:
            score = float(self.tool.score_one({"x": v}))
            self.tool.learn_one({"x": v})
        except _ERRORS:
            return None
        if np.isnan(score):
            return None
        return _opinion(score, score > self.threshold)


class DriftOpinion(_Opinion):
    """Opinion of a drift detector (``update`` and ``drift_detected``).

    The flag is the alarm of this sample. The score is the mass on the
    short run lengths if the detector exposes it (``short_run_mass_``,
    as ``BayesianOnlineChangepoint`` does), else the flag.

    Example:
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


class ArbiterOpinion(_Opinion):
    """Opinion of a ``StreamingArbiter``, one opinion among the others.

    The arbiter decides the label of a sample only after some later
    samples, so this opinion is about samples decided at this step, not
    about this one. ``score`` is the number of samples decided at this
    step as ``spike`` or ``regime``, ``flag`` is 1 if there is one, and
    the extra channel ``delay`` is the largest number of samples that
    were waited for. The budget, 11 ms, is about ten times the 99th
    percentile of an ``update`` (1.1 ms) measured on this host on 3,000
    samples; the budget of ``BandGuard``, 0.02 ms, is set the same way.
    """

    def __init__(self, arbiter: Any, feature: str | None = None) -> None:
        super().__init__(arbiter, feature)
        self._n = 0

    @property
    def budget_s(self) -> float | None:
        return 1.1e-2

    @property
    def memory_class(self) -> str:
        return "O(window)"

    def __call__(self, x: Any) -> Signal | None:
        v = self._value(x)
        if v is None:
            return None
        try:
            decided = self.tool.update(v)
        except _ERRORS:
            return None
        now = self._n
        self._n += 1
        bad = [i for i, lab, _ in decided if lab in ("spike", "regime")]
        delay = max((now - i for i, _, _ in decided), default=0)
        return Signal(
            [float(len(bad)), 1.0 if bad else 0.0, float(delay)],
            names=["score", "flag", "delay"], units=["score", "", "samples"])
