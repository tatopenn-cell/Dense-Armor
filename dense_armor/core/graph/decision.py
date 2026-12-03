"""Decision node: one label for each sample, with the opinions that produced it.

The node is a join (``fan_in = True``). It receives the raw sample and
the opinions of the opinion nodes (:mod:`dense_armor.core.graph.opinion`)
and answers with a ``Signal``. It never changes the raw value and it
never blocks the flow.

At sample ``t`` it cannot be known whether a deviation is a spike or a
change of regime. The node says ``deviating`` at once, with
``provisional = 1``, and the verdict, ``spike`` or ``regime``, comes
``k`` samples later, in the sample ``t + k``, with ``since = k``: it is
about the episode that began ``k`` samples before. The samples between
keep the label ``deviating``. After the verdict the labels go back to
``clean`` until a new episode begins; a ``regime`` is a new normal, not a
state that lasts.

Labels:
    ``clean``: no opinion objects. ``limit``: a limit opinion is 1; it has
    priority over the others. ``deviating``: an episode is open.
    ``spike`` and ``regime``: the verdict of the rule. ``unknown``: the
    raw value cannot be read, no opinion answered, or the rule cannot
    decide.

Choices stated explicitly:
    An episode begins at the first sample where the drift opinion is 1
    and no episode is open (``start_on = ("drift",)``). The anomaly
    opinion and the other opinions are in the output as instant opinions
    and do not start an episode; ``start_on = ("drift", "anomaly")`` lets
    the anomaly opinion start one too. The rule is an object
    (:class:`MedianZRule`) that can be replaced. The first rule has no
    learning; ``k = 5``, ``c = 1.5`` and the baseline of 60 samples are
    choices of this implementation, measured in the design on the
    drift alarm alone (a change of volatility from 0.01 to 0.03 seen in
    37 streams of 50, a wrong print of 10% called a regime in 6 days of
    29). With the anomaly opinion as a second start, the episodes in
    a calm stream go from 0.04 to 8.04 as ``spike`` and the false
    ``regime`` from 0.00 to 0.48 per stream, for 43 changes seen in
    50 streams against 36; a wrong print of 2% is then labelled 15 times
    in 29 against none.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from dense_armor.core.online.anomaly.streaming import _feature_value
from dense_armor.roles import Signal

LABELS = ("unknown", "clean", "limit", "deviating", "spike", "regime")


def label_of(signal: Signal | None) -> str | None:
    """The label of a decision signal as text, ``None`` for ``None``."""
    if signal is None:
        return None
    return LABELS[int(float(signal["label"]))]


class MedianZRule:
    """The first decision rule: look at the samples after the alarm.

    With ``z = (x - median) / (1.4826 * MAD)`` computed on the samples
    before the episode, the verdict is ``regime`` if the median of ``|z|``
    over the ``k`` samples after the first deviating one is above ``c``,
    and ``spike`` otherwise. Their median, not their mean, so that the
    reversal of a wrong print (one large sample after the first) does not
    move it. If the baseline has no spread (``MAD = 0``, a constant level), the
    verdict is ``spike`` when the median of the ``k`` samples is that level and
    ``regime`` when it is not. ``None`` if the baseline has fewer than ``min_pre``
    samples.

    Args:
        k: samples to wait. Default 5.
        c: threshold on the median of ``|z|``. Default 1.5.
        pre: samples before the episode used as baseline. Default 60.
        min_pre: fewest baseline samples to decide. Default 20.
    """

    def __init__(self, k: int = 5, c: float = 1.5, pre: int = 60, min_pre: int = 20) -> None:
        if k < 3:
            raise ValueError(f"k must be >= 3, got {k}")
        if c <= 0 or pre < min_pre or min_pre < 4:
            raise ValueError("c must be > 0 and pre >= min_pre >= 4")
        self.k, self.c, self.pre, self.min_pre = int(k), float(c), int(pre), int(min_pre)

    def verdict(self, before: np.ndarray, after: np.ndarray) -> str | None:
        """``"regime"``, ``"spike"``, or ``None`` if it cannot say."""
        if before.size < self.min_pre or after.size < self.k:
            return None
        centre = float(np.median(before))
        scale = 1.4826 * float(np.median(np.abs(before - centre)))
        if not scale > 0.0:
            return "spike" if float(np.median(after[: self.k])) == centre else "regime"
        z = float(np.median(np.abs(after[: self.k] - centre))) / scale
        return "regime" if z > self.c else "spike"


class DecisionNode:
    """Join node that labels each sample from the raw value and the opinions.

    Args:
        rule: the decision rule; default :class:`MedianZRule`.
        feature: the channel of ``raw`` to read; default the smallest key.
        raw: name of the predecessor that gives the raw sample.
        limits, anomaly, drift: names of the predecessors that give those
            opinions; a name that is not among the predecessors is
            ignored. Other predecessors are carried in the output as
            opinions but do not start an episode.
        start_on: the opinions whose flag starts an episode, a subset of
            ``("drift", "anomaly", "pressure")``; default ``("drift",)``. The other
            opinions are still in the output.
        known: the names of other opinions that ``start_on`` may name, as the ones that
            ``Orca(opinions=...)`` adds. Default ``()``.
        series: the name of an opinion whose ``score`` is the series that the
            rule looks at, in place of the raw value: for a sample of several
            channels, the score of a multichannel detector. Default ``None``,
            the raw value of ``feature``. With a series there is no corrected
            value, ``proposed`` is ``nan``, and a sample for which that opinion
            did not answer is ``unknown``.

    The output ``Signal`` has the channels ``raw``, ``label`` (an index
    in :data:`LABELS`, read it with :func:`label_of`), ``proposed`` (the
    median of the baseline for a ``spike``, ``nan`` otherwise),
    ``provisional`` (1 while ``deviating``), ``since`` (the samples the
    verdict looks back, 0 if none) and, for every opinion, ``<name>_score``
    and ``<name>_flag`` (``nan`` if it did not answer). ``last`` holds the
    same as text, and ``episodes`` the list of ``(index, verdict)``.

    Examples:
        >>> from dense_armor.core.graph.decision import DecisionNode, label_of
        >>> from dense_armor.roles import Signal
        >>> node = DecisionNode()
        >>> raw = Signal([0.01], names=["x"], units=[""])
        >>> hot = Signal([0.0, 1.0], names=["score", "flag"], units=["score", ""])
        >>> label_of(node({"raw": raw, "drift": hot}))
        'deviating'
        >>> node.last["provisional"]
        True

    The budget, 27 ms, is about ten times the 99th percentile of a call
    (2.7 ms, median 1.6 ms) measured on this host on 5,000 samples, most of
    it the building of the output ``Signal``.
    """

    fan_in = True
    budget_s = 2.7e-2
    memory_class = "O(window)"

    def __init__(
        self,
        rule: MedianZRule | None = None,
        feature: str | None = None,
        raw: str = "raw",
        limits: str = "limits",
        anomaly: str = "anomaly",
        drift: str = "drift",
        start_on: tuple[str, ...] = ("drift",),
        series: str | None = None,
        known: tuple[str, ...] = (),
    ) -> None:
        allowed = {"drift", "anomaly", "pressure"} | set(known)
        if not start_on or not set(start_on) <= allowed:
            raise ValueError(f"start_on must be a non-empty subset of {sorted(allowed)}: {start_on}")
        self.start_on = tuple(start_on)
        self.series = series
        self.rule = rule if rule is not None else MedianZRule()
        self.feature = feature
        self.raw, self.limits, self.anomaly, self.drift = raw, limits, anomaly, drift
        self._hist: deque[float] = deque(maxlen=self.rule.pre)
        self._pending: dict[str, Any] | None = None
        self._n = 0
        self.last: dict[str, Any] = {}
        self.episodes: list[tuple[int, str]] = []

    @staticmethod
    def _flag(op: Any) -> bool | None:
        if op is None:
            return None
        try:
            f = float(op["flag"])
        except (KeyError, TypeError, ValueError):
            return None
        return None if np.isnan(f) else f >= 0.5

    def __call__(self, inputs: dict[str, Signal | None]) -> Signal | None:
        raw = inputs.get(self.raw)
        v = None if raw is None else _feature_value(raw, self.feature)
        ops = {n: s for n, s in inputs.items() if n != self.raw}
        flags = {n: self._flag(s) for n, s in ops.items()}
        index = self._n
        label, proposed, since = "unknown", float("nan"), 0
        if self.series is None:
            seen = v
        else:
            sig = inputs.get(self.series)
            seen = None if sig is None else _feature_value(sig, "score")
        if seen is not None:
            self._n += 1
            label, proposed, since = self._step(seen, index, flags)
            if self.series is not None:
                proposed = float("nan")
        provisional = 1.0 if label == "deviating" else 0.0
        names = ["raw", "label", "proposed", "provisional", "since"]
        vals = [float("nan") if v is None else v, float(LABELS.index(label)),
                proposed, provisional, float(since)]
        for n, s in ops.items():
            for ch in ("score", "flag"):
                names.append(f"{n}_{ch}")
                try:
                    vals.append(float(s[ch]) if s is not None else float("nan"))
                except (KeyError, TypeError, ValueError):
                    vals.append(float("nan"))
        self.last = {"label": label, "proposed": proposed, "provisional": bool(provisional),
                     "since": since, "index": index, "opinions": dict(flags)}
        return Signal(vals, names=names, units=[""] * len(names))

    def _step(self, v: float, index: int, flags: dict[str, bool | None]) -> tuple[str, float, int]:
        limit = bool(flags.get(self.limits))
        alias = {"drift": self.drift, "anomaly": self.anomaly}
        trigger = any(bool(flags.get(alias.get(n, n))) for n in self.start_on)
        answered = any(f is not None for f in flags.values())
        label, proposed, since = ("clean" if answered else "unknown"), float("nan"), 0
        if self._pending is not None:
            self._pending["after"].append(v)
            if len(self._pending["after"]) >= self.rule.k:
                before = np.asarray(self._pending["before"], dtype=float)
                verdict = self.rule.verdict(before, np.asarray(self._pending["after"], dtype=float))
                label = verdict if verdict is not None else "unknown"
                since = self.rule.k
                if verdict == "spike":
                    proposed = float(np.median(before))
                self.episodes.append((self._pending["start"], label))
                self._pending = None
            else:
                label = "deviating"
        elif trigger:
            self._pending = {"start": index, "before": list(self._hist), "after": []}
            label = "deviating"
        self._hist.append(v)
        if limit:
            label = "limit"
        return label, proposed, since
