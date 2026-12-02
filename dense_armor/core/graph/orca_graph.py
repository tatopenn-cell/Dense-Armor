"""OrcaGraph: the tools of the library connected through the graph.

``OrcaGraph`` builds an :class:`ExecutionDAG` in which the raw sample
goes to several opinion nodes (anomaly, drift and, if given, limits and
arbiter) and, together with their opinions, to a
:class:`DecisionNode` that gives one label for the sample. It tells what
each tool sees; it does not clean the stream:

1. the raw value comes out of every call as it went in;
2. a correction, when there is one, is a field of the output
   (``proposed``) that only the caller applies;
3. no node blocks the flow;
4. a value that cannot be read gives ``unknown``, never an error;
5. every decision carries the opinions that produced it.

Choices stated explicitly:
    The default tools are ``HampelScorer(radius=10)`` for the anomaly
    opinion and ``BayesianOnlineChangepoint(lam=252, max_run_length=252,
    prior_samples=20)`` for the drift opinion: the values of the finance
    pipeline of this library, for daily returns. They are choices of this
    class. The provenance log is off by default, because it grows with
    every call; ``provenance=True`` keeps it.
"""

from __future__ import annotations

from typing import Any

from dense_armor.core.graph.decision import DecisionNode, MedianZRule, label_of
from dense_armor.core.graph.opinion import (
    AnomalyOpinion, ArbiterOpinion, DriftOpinion, LimitsOpinion)
from dense_armor.core.graph.provenance import Provenance
from dense_armor.core.graph.dag import ExecutionDAG
from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.anomaly.mahalanobis import OnlineRobustMahalanobis
from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
from dense_armor.roles import Signal


class _Identity:
    """The raw node: no method of an estimator, so the sample passes unchanged."""


class _NoLog(Provenance):
    def record(self, *args: Any, **kwargs: Any) -> None:
        return None


class OrcaGraph:
    """One label for each sample, from the opinions of several tools.

    Args:
        anomaly: a point detector (``score_one`` and ``learn_one``);
            default ``HampelScorer(radius=10)``.
        drift: a drift detector (``update`` and ``drift_detected``);
            default ``BayesianOnlineChangepoint(lam=252.0,
            max_run_length=252, prior_samples=20)``.
        limits: a guard, a callable that is True when a limit is
            violated (``BandGuard``, ``PhysicalLimitsGuard``), or ``None``
            for no limits node.
        arbiter: a ``StreamingArbiter`` added as one more opinion, or
            ``None``. Its opinion is about earlier samples and does not
            start an episode.
        rule: the decision rule; default :class:`MedianZRule`.
        feature: the channel of the sample to read; default the smallest key.
        provenance: keep the log of what each node did. Default ``False``.
        start_on: the opinions whose flag starts an episode; default
            ``("drift",)``: the anomaly opinion is an instant opinion in
            the answer only. ``("drift", "anomaly")`` lets it start one.
        advice: an :class:`~dense_armor.core.graph.advice.AdviceNode` after
            the decision, or ``None``. The answer then has its channels
            ``advice``, ``advice_value`` and ``advice_reason`` too.
        features: the names of the channels of a sample of several channels.
            The anomaly opinion is then ``OnlineRobustMahalanobis`` (or
            ``anomaly``, a detector of dicts) on these channels, with a warm-up
            of its ``n_init`` samples; the drift detector watches the score of
            the anomaly opinion, and the rule of the decision looks at that
            score. The answer has no corrected value (``proposed`` is ``nan``),
            and the first ``n_init`` samples are ``unknown``. Not with
            ``feature``.

    Example:
        >>> import numpy as np
        >>> from dense_armor.core.graph.orca_graph import OrcaGraph
        >>> g = OrcaGraph()
        >>> x = list(np.random.default_rng(0).normal(0, 0.01, 100))
        >>> labels = [g.label(v) for v in x]
        >>> labels[-1]
        'clean'
        >>> g.update(float("nan"))["label"] == 0.0
        True
    """

    def __init__(
        self,
        anomaly: Any = None,
        drift: Any = None,
        limits: Any = None,
        arbiter: Any = None,
        rule: MedianZRule | None = None,
        feature: str | None = None,
        provenance: bool = False,
        start_on: tuple[str, ...] = ("drift",),
        advice: Any = None,
        features: Any = None,
    ) -> None:
        if features is not None and feature is not None:
            raise ValueError("give feature or features, not both")
        multi = features is not None
        if multi:
            det = anomaly if anomaly is not None else OnlineRobustMahalanobis()
            nodes: dict[str, Any] = {
                "raw": _Identity(),
                "anomaly": AnomalyOpinion(
                    det, features=features, warmup=int(getattr(det, "n_init", 0))),
                "drift": DriftOpinion(
                    drift if drift is not None else BayesianOnlineChangepoint(
                        lam=252.0, max_run_length=252, prior_samples=20), feature="score"),
            }
        else:
            nodes = {
                "raw": _Identity(),
                "anomaly": AnomalyOpinion(
                    anomaly if anomaly is not None else HampelScorer(radius=10),
                    feature=feature),
                "drift": DriftOpinion(
                    drift if drift is not None else BayesianOnlineChangepoint(
                        lam=252.0, max_run_length=252, prior_samples=20), feature=feature),
            }
        if limits is not None:
            nodes["limits"] = LimitsOpinion(limits, feature=feature)
        if arbiter is not None:
            nodes["arbiter"] = ArbiterOpinion(arbiter, feature=feature)
        self.decision = DecisionNode(
            rule=rule, feature=feature, start_on=start_on,
            series="anomaly" if multi else None)
        nodes["decision"] = self.decision
        self.advice = advice
        edges = [("raw", n) for n in nodes if n not in ("raw", "decision")]
        if multi:
            edges.remove(("raw", "drift"))
            edges.append(("anomaly", "drift"))
        edges += [(n, "decision") for n in nodes if n not in ("raw", "decision")]
        edges.append(("raw", "decision"))
        if advice is not None:
            nodes["advice"] = advice
            edges.append(("decision", "advice"))
            edges.append(("raw", "advice"))
        self.dag = ExecutionDAG(
            nodes, edges, provenance=Provenance() if provenance else _NoLog())

    @staticmethod
    def _signal(x: Any) -> Signal:
        if isinstance(x, Signal):
            return x
        if isinstance(x, dict):
            return Signal(list(x.values()), names=[str(k) for k in x], units=[""] * len(x))
        return Signal([float(x)], names=["x"], units=[""])

    def update(self, x: Any) -> Signal | None:
        """Decide one sample: a number, a dict or a ``Signal``.

        Returns the decision ``Signal`` (see :class:`DecisionNode`).
        """
        try:
            s = self._signal(x)
        except (TypeError, ValueError):
            s = Signal([float("nan")], names=["x"], units=[""])
        return self.dag.run({"raw": s})["advice" if self.advice is not None else "decision"]

    def label(self, x: Any) -> str | None:
        """Like :meth:`update`, but the label as text."""
        return label_of(self.update(x))

    @property
    def last(self) -> dict[str, Any]:
        """What the last call decided, as text."""
        return self.decision.last

    @property
    def episodes(self) -> list[tuple[int, str]]:
        """The ``(index, verdict)`` of the episodes closed so far."""
        return self.decision.episodes

    @property
    def provenance(self) -> Provenance:
        return self.dag.provenance
