"""Orca: the tools of the library connected through the graph.

``Orca`` builds an :class:`ExecutionDAG` in which the raw sample
goes to several opinion nodes (anomaly, drift and, if given, limits) and, together with their opinions, to a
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

import copy
from typing import Any

import numpy as np

from dense_armor.core.graph.decision import DecisionNode, MedianZRule, label_of
from dense_armor.core.graph.opinion import (
    AnomalyOpinion, DriftOpinion, LimitsOpinion, PressureOpinion)
from dense_armor.core.graph.provenance import Provenance
from dense_armor.core.graph.dag import ExecutionDAG
from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.anomaly.mahalanobis import OnlineRobustMahalanobis
from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
from dense_armor.core.online.protect import arbiter as _arbiter
from dense_armor.core.online.protect.orca import _Forward
from dense_armor.roles import Signal


class _Identity:
    """The raw node: no method of an estimator, so the sample passes unchanged."""


class _NoLog(Provenance):
    def record(self, *args: Any, **kwargs: Any) -> None:
        return None


class Orca(_Forward):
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
        rule: the decision rule; default :class:`MedianZRule`.
        feature: the channel of the sample to read; default the smallest key.
        provenance: keep the log of what each node did. Default ``False``.
        start_on: the opinions whose flag starts an episode; default
            ``("drift",)``: the anomaly opinion is an instant opinion in
            the answer only. ``("drift", "anomaly")`` lets it start one.
        advice: an :class:`~dense_armor.core.graph.advice.AdviceNode` after
            the decision, or ``None``. The answer then has its channels
            ``advice``, ``advice_value`` and ``advice_reason`` too.
        pressure: add the pressure valve (:class:`PressureOpinion`) as one more
            opinion, in the answer only (``pressure_score``, ``pressure_flag``); it does not
            start an episode unless ``start_on`` has ``"pressure"``. Default ``True``.
        opinions: other opinions to add, ``{name: node}``, each a ``RoleOpinion`` or another
            opinion node. They are in the answer (``<name>_score``, ``<name>_flag``) and in
            ``last["opinions"]``, and ``start_on`` may name them. A node of a supervised role
            (a classifier, a regressor) needs the true value: ``update(x, y=...)``.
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
        >>> from dense_armor.core.graph.orca import Orca
        >>> g = Orca()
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
        rule: MedianZRule | None = None,
        feature: str | None = None,
        provenance: bool = False,
        start_on: tuple[str, ...] = ("drift",),
        advice: Any = None,
        features: Any = None,
        pressure: bool = True,
        opinions: dict[str, Any] | None = None,
        **forward: Any,
    ) -> None:
        _Forward.__init__(self, **forward)
        self._cfg = dict(
            anomaly=anomaly, drift=drift, limits=limits, rule=rule,
            feature=feature, provenance=provenance, start_on=start_on, advice=advice,
            features=features, pressure=pressure, opinions=opinions)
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
        if pressure:
            nodes["pressure"] = PressureOpinion(feature="score" if multi else feature)
        if limits is not None:
            nodes["limits"] = LimitsOpinion(limits, feature=feature)
        extra = dict(opinions or {})
        for name, node in extra.items():
            if name in nodes or name in ("raw", "decision", "advice"):
                raise ValueError(f"the name {name!r} is taken: choose another for this opinion")
            if not (getattr(node, "opinion", False) and callable(node)):
                raise TypeError(f"{name!r} is not an opinion node (use RoleOpinion or LimitsOpinion)")
            nodes[name] = node
        self.decision = DecisionNode(
            rule=rule, feature=feature, start_on=start_on,
            series="anomaly" if multi else None, known=tuple(extra))
        nodes["decision"] = self.decision
        self.advice = advice
        edges = [("raw", n) for n in nodes if n not in ("raw", "decision")]
        if multi:
            edges.remove(("raw", "drift"))
            edges.append(("anomaly", "drift"))
            if pressure:
                edges.remove(("raw", "pressure"))
                edges.append(("anomaly", "pressure"))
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

    def update(self, x: Any, y: Any = None) -> Signal | None:
        """Decide one sample: a number, a dict or a ``Signal``.

        ``y`` is the true value for the supervised opinions (a classifier or a regressor added
        with ``opinions``): one value for all of them, or a dict ``{name: value}``. Without
        it they give no opinion and do not learn.

        Returns the decision ``Signal`` (see :class:`DecisionNode`).
        """
        try:
            s = self._signal(x)
        except (TypeError, ValueError):
            s = Signal([float("nan")], names=["x"], units=[""])
        labels = None
        if y is not None:
            sup = [n for n, nd in self.dag.nodes.items() if getattr(nd, "supervised", False)]
            labels = dict(y) if isinstance(y, dict) else {n: y for n in sup}
        return self.dag.run({"raw": s}, labels=labels)["advice" if self.advice is not None else "decision"]

    def _fresh(self) -> "Orca":
        """A new graph with the settings of this one and its own copy of every tool."""
        return type(self)(**copy.deepcopy(self._cfg))

    def label(self, x: Any) -> str | None:
        """Like :meth:`update`, but the label as text."""
        return label_of(self.update(x))

    def protect_and_forward(
        self,
        ai_model_callable: Any,
        x_corrupted: Any,
        x_reference: Any = None,
        use_input_guard: bool = True,
        use_model_injection: bool = True,
        use_output_guard: bool = True,
        use_arbiter: bool = False,
        input: Any = None,
        output: Any = None,
    ) -> np.ndarray:
        """Run a model on an input that the graph has read, without changing your array.

        There are two positions, one before the model and one after it, and each holds an
        ``Orca``. ``input`` is the one that reads the tensor that goes in, and ``output`` the
        one that reads the response. Each can be an ``Orca``, for example the one that
        ``Armor().arm(...)`` returns, or an algorithm (it is armed with ``Armor().arm``), or
        ``None``: the position then uses a copy of this graph in which the anomaly opinion and the
        pressure valve also open episodes, as the point opinions did for the Arbiter. What passes a position is chosen by the
        ``Orca`` that holds it, with its algorithms, its ``rule`` and its ``limits``: each
        element of the first axis (a batch, one series per element, flattened) goes through
        a fresh copy of it, and a sample for which it proposes a value gets that value, while
        every other sample keeps its raw value. A ``spike`` is a verdict that comes after
        ``k`` samples, and its proposal replaces the sample where the episode began and each other
        sample of those ``k`` that is beyond the threshold ``c`` of the rule. In the
        input position a value that is not finite is the median of the 10 samples before it,
        and its label is ``unknown``. The array that you give is not changed. With ``output``
        the response of the model goes through that position; without it the output is
        checked as before (``use_output_guard``). ``use_arbiter`` is kept for the old calls
        and has no other effect, because the graph always decides.

        What the graph saw: ``labels_in_``, ``proposed_in_`` and ``episodes_in_`` for
        the raw input, ``labels_out_``, ``proposed_out_`` and ``episodes_out_`` for the
        output (one list per row), ``etichette_arbitro`` (the label of each input
        sample) and ``margine_ingresso`` (how far the copy is from the raw input).
        """
        raw = np.array(x_corrupted, dtype=float, copy=True)
        x_in = raw
        pos_in, pos_out = self._position(input), self._position(output)
        if use_input_guard:
            rows = raw.reshape(raw.shape[0], -1) if raw.ndim > 1 else raw[None, :]
            fixed, labs = [], []
            for row in rows:
                f, lab = pos_in._substitute(row)
                for k in np.flatnonzero(~np.isfinite(row)):
                    past = f[max(0, k - 10):k]
                    past = past[np.isfinite(past)]
                    f[k] = float(np.median(past)) if past.size else 0.0
                    lab[k] = "unknown"
                fixed.append(f)
                labs.append(lab)
            x_in = np.array(fixed).reshape(raw.shape)
        out = _Forward.protect_and_forward(
            self, ai_model_callable, x_in, x_reference=x_reference,
            use_input_guard=False, use_model_injection=use_model_injection,
            use_output_guard=use_output_guard, use_arbiter=False)
        if use_input_guard:
            self.etichette_arbitro = np.array(labs, dtype=object).reshape(raw.shape).astype(str)
            if x_reference is not None:
                shape_one = raw.shape[1:] if raw.ndim > 1 else raw.shape
                for lab in labs:
                    self._aggiorna_memoria_corruzione(np.asarray(lab), tuple(shape_one))
            self.incertezza_arbitro = np.zeros(raw.shape)
            self.incertezza_arbitro_media = 0.0
            self.margine_ingresso = np.abs(np.nan_to_num(x_in - raw))
            self.margine_ingresso_medio = float(np.mean(self.margine_ingresso))
            self.margine_ingresso_max = float(np.max(self.margine_ingresso))
        if output is not None:
            out = pos_out._through(out)
        self.labels_in_, self.proposed_in_, self.episodes_in_ = pos_in._read(raw)
        self.labels_out_, self.proposed_out_, self.episodes_out_ = pos_out._read(
            np.asarray(out, dtype=float))
        return out

    def classify_segments(self, x: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The labels of the Arbiter for a whole series.

        This is ``classify_segments`` of ``core.online.protect.arbiter``, which reads all the
        opinions of this graph (a fresh copy of it), and no longer one detector. Returns
        ``(labels, deviation, uncertainty)``.
        """
        return _arbiter.classify_segments(x, detector=self)

    def route_and_correct(self, x: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``route_and_correct`` of the Arbiter, reading all the opinions of this graph.

        A ``spike`` gets the median of the wide window of the Arbiter, the other samples keep
        their raw value. The array that you give is not changed. Returns
        ``(corrected, labels, uncertainty)``.
        """
        return _arbiter.route_and_correct(
            np.array(x, dtype=float, copy=True), detector=self)

    def _position(self, thing: Any) -> "Orca":
        """The ``Orca`` of a position of ``protect_and_forward``: this graph, one that you
        give, or an algorithm armed with ``Armor().arm``."""
        if thing is None:
            cfg = copy.deepcopy(self._cfg)
            cfg["start_on"] = tuple(dict.fromkeys((*cfg["start_on"], "anomaly", "pressure")))
            return type(self)(**cfg)
        if isinstance(thing, Orca):
            return thing
        from dense_armor.armor import Armor

        return Armor().arm(thing)

    def _substitute(self, row: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """One row through a fresh copy of this graph: the row with the proposals in place of
        the samples, and the label of each sample.

        A ``spike`` verdict proposes a value for the sample where the episode began, and the
        same value is in place of each other sample of the ``k`` that the rule looked at that
        is farther from the baseline than the threshold ``c`` of the rule, so that a spike of
        a few samples is replaced whole. The samples of a ``regime`` keep their raw value."""
        g = self._fresh()
        rule = g.decision.rule
        labels: list[str] = []
        proposals: dict[int, float] = {}
        seen = 0
        for i, v in enumerate(row):
            g.update(float(v))
            labels.append(g.last["label"])
            if len(g.episodes) > seen:
                seen = len(g.episodes)
                start, verdict = g.episodes[-1]
                window = range(start, min(start + rule.k, len(row)))
                p = float(g.last["proposed"])
                if verdict == "spike" and np.isfinite(p):
                    before = row[max(0, start - rule.pre):start]
                    before = before[np.isfinite(before)]
                    centre = float(np.median(before))
                    scale = 1.4826 * float(np.median(np.abs(before - centre)))
                    for j in window:
                        if np.isfinite(row[j]) and (j == start or abs(row[j] - centre) > rule.c * scale):
                            proposals[j] = p
                            labels[j] = "spike"
                        else:
                            labels[j] = "clean"
                else:
                    for j in window:
                        labels[j] = verdict
                if labels[i] in ("spike", "regime") and i not in window:
                    labels[i] = "clean"
        labels = ["clean" if lab == "deviating" else lab for lab in labels]
        out = np.array(row, dtype=float, copy=True)
        for i, p in proposals.items():
            if np.isfinite(row[i]):
                out[i] = p
        return out, labels

    def _through(self, a: Any) -> np.ndarray:
        """A tensor through this graph, row by row, with the shape that it had."""
        arr = np.array(a, dtype=float, copy=True)
        rows = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr[None, :]
        fixed = [self._substitute(row)[0] for row in rows]
        return np.array(fixed).reshape(arr.shape)

    def _read(self, a: np.ndarray):
        rows = a.reshape(a.shape[0], -1) if a.ndim > 1 else a[None, :]
        labels, proposed, episodes = [], [], []
        for row in rows:
            g = self._fresh()
            lab, prop = [], []
            for v in row:
                g.update(float(v))
                lab.append(g.last["label"])
                prop.append(float(g.last["proposed"]))
            labels.append(lab)
            proposed.append(prop)
            episodes.append(list(g.episodes))
        return labels, proposed, episodes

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
