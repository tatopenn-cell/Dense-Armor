"""Advice node: what to do about a verdict, without doing it.

:class:`AdviceNode` reads the answer of a
:class:`~dense_armor.core.graph.decision.DecisionNode` and adds three
channels to it: ``advice``, ``advice_value`` and ``advice_reason``. It
proposes; it never applies. The raw value, the label and every other channel
come out as they went in, no node blocks the flow, and a node that cannot
answer gives ``None``, never an error.

=========  ==========================================================
verdict    advice
=========  ==========================================================
spike      ``replace``: ``advice_value`` is the proposed value
regime     ``adapt``: the targets of the node are told to adapt
limit      the answer of a handler, for example ``reject`` or
           ``safe_command`` (see below)
=========  ==========================================================

A target of ``adapt`` is an object with a ``fire()`` method, such as
:class:`ExternalDrift`, a drift detector that the graph fires: it can be
given as the ``detector`` of a model that adapts on a drift, for example
``DriftAdaptiveClassifier``.

The handlers of ``limit`` get a ``context``, a dict given to the node apart
from the stream (a callable that returns a dict is also accepted, and is
called at every sample). Two handlers are here: :func:`pretrade_advice` and
:func:`cbf_advice`.

Choices stated explicitly:
    The codes of ``advice`` and ``advice_reason`` are the positions in
    :data:`ADVICE` and :data:`REASONS`. ``adapt`` is given once, at the sample
    of the verdict. These are choices of this module.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from dense_armor.core.graph.decision import label_of
from dense_armor.roles import DriftDetector, Signal

ADVICE = ("none", "replace", "adapt", "reject", "safe_command")
REASONS = ("", "invalid", "size", "price_band", "duplicate", "rate", "notional", "cbf")

_ERRORS = (ValueError, TypeError, KeyError, AttributeError, ArithmeticError)


def advice_of(signal: Signal | None) -> str | None:
    """The advice of an answer as text, ``None`` for ``None``."""
    if signal is None:
        return None
    return ADVICE[int(float(signal["advice"]))]


def reason_of(signal: Signal | None) -> str | None:
    """The reason of an advice as text, ``None`` for ``None``."""
    if signal is None:
        return None
    return REASONS[int(float(signal["advice_reason"]))]


class ExternalDrift(DriftDetector):
    """A drift detector that the graph fires, for a model that adapts on a drift.

    ``fire()`` makes ``drift_detected`` true after the next ``update``, for
    that step only; ``update(x)`` ignores ``x``. A model that feeds a detector
    at every sample and reads ``drift_detected`` after it, as
    ``DriftAdaptiveClassifier`` does, adapts at the sample after the verdict.

    Examples:
        >>> d = ExternalDrift()
        >>> d.update(0.0).drift_detected
        False
        >>> d.fire()
        >>> d.update(0.0).drift_detected, d.update(0.0).drift_detected
        (True, False)
    """

    budget_s = 1e-5
    memory_class = "O(1)"

    def __init__(self) -> None:
        super().__init__()
        self._fired = False
        self.n_fired_ = 0

    def fire(self) -> None:
        """Say that a drift has been decided outside."""
        self._fired = True
        self.n_fired_ += 1

    def update(self, x: float, t: float | None = None) -> ExternalDrift:
        self._drift_detected = self._fired
        self._fired = False
        return self

    def _reset(self) -> None:
        super()._reset()
        self._fired = False
        self.n_fired_ = 0

    def _unit_test_skips(self) -> set:
        return set()


def pretrade_advice(
    checker: Any, account: str = "default"
) -> Callable[[dict], tuple[str, float, str] | None]:
    """Handler of ``limit`` for a ``PreTradeChecker``.

    The order is the one in the stream: the channels ``size``, ``price``,
    ``ref_price``, ``t`` and ``side`` (positive ``buy``, negative ``sell``) of
    the raw sample, for the ``account`` given here. A context with ``order``, a
    dict with ``account``, ``side``, ``size``, ``price``, ``ref_price`` and ``t``,
    takes the place of the stream. The order is checked on a **copy** of the
    checker, because an approval changes its state (the open notional, the rate
    and the duplicates): advising must not use up the limits. A rejected order
    gives ``reject`` with the reason of the checker; an order that cannot be
    checked (a value that is not finite or not positive, ``t`` going back, the
    ``ValueError`` of the checker) gives ``reject`` with the reason ``invalid``,
    never an error; an approved order, or a sample that is not an order, gives
    no advice. The handler is also called on a sample the decision calls
    ``unknown``: an order with a price that is not finite is unreadable for the
    decision, and it is the order that this handler refuses as ``invalid``.
    """
    from dense_armor.core.graph.opinion import order_from_sample

    def handler(ctx: dict) -> tuple[str, float, str] | None:
        order = ctx.get("order")
        if not isinstance(order, dict):
            order = order_from_sample(ctx.get("sample"), account)
        if order is None:
            return None
        try:
            decision = copy.deepcopy(checker).check(**order)
        except (ValueError, TypeError, KeyError):
            return "reject", float("nan"), "invalid"
        if decision.approved:
            return None
        reason = decision.reason if decision.reason in REASONS else "invalid"
        return "reject", float("nan"), reason

    handler.on_unknown = True
    return handler


def cbf_advice() -> Callable[[dict], tuple[str, float, str] | None]:
    """Handler of ``limit`` for the control barrier filter of a robot.

    The context needs ``x``, ``u_des``, ``dt``, ``obstacle`` and ``safe_dist`` and
    may have ``alpha_gain`` and ``n_substeps``, the arguments of
    ``cbf_safety_filter_live``. The advice is ``safe_command`` and
    ``advice_value`` is the velocity to command for this tick. The keys are
    taken from the context, and the ones it lacks from the channels of the raw
    sample of the stream, so that ``x`` and ``u_des`` can be channels and ``dt``,
    ``obstacle`` and ``safe_dist`` the context. Without all of them there is no
    advice.
    """
    from dense_armor.core.robot.control.cbf_filter import cbf_safety_filter_live

    keys = ("x", "u_des", "dt", "obstacle", "safe_dist")

    def handler(ctx: dict) -> tuple[str, float, str] | None:
        ctx = {**(ctx.get("sample") or {}), **ctx}
        if any(k not in ctx for k in keys):
            return None
        extra = {k: ctx[k] for k in ("alpha_gain", "n_substeps") if k in ctx}
        value = float(cbf_safety_filter_live(*(ctx[k] for k in keys), **extra))
        if not np.isfinite(value):
            return None
        return "safe_command", value, "cbf"

    return handler


class AdviceNode:
    """Node that proposes what to do about the verdict of a decision node.

    Args:
        targets: the objects fired on a ``regime`` (each with ``fire()``).
        limit: the handler of ``limit``, ``ctx -> (advice, value, reason)`` or
            ``None``: :func:`pretrade_advice` or :func:`cbf_advice`.
        context: a dict for the handler, or a callable that returns one at
            every sample; kept apart from the stream. It can also be set with
            ``node.context = {...}`` between samples.

    The input is the ``Signal`` of the decision node, or, in a graph, the
    answers of the predecessors ``decision`` and ``raw`` (the node is a join):
    the handler of ``limit`` then finds the raw sample in ``ctx["sample"]``, a
    dict of its channels, so that an order in the stream needs no context. The
    output has all the channels of the decision and ``advice``,
    ``advice_value`` and ``advice_reason``.
    """

    opinion = True
    fan_in = True

    def __init__(
        self,
        targets: Any = (),
        limit: Callable[[dict], tuple[str, float, str] | None] | None = None,
        context: Any = None,
    ) -> None:
        self.targets = tuple(targets)
        self.limit = limit
        self.context = context
        self.n_regimes_ = 0

    @property
    def budget_s(self) -> float | None:
        return 1.0e-2

    @property
    def memory_class(self) -> str:
        return "O(1)"

    def _context(self) -> dict:
        try:
            ctx = self.context() if callable(self.context) else self.context
        except _ERRORS:
            return {}
        return ctx if isinstance(ctx, dict) else {}

    def __call__(self, x: Any) -> Signal | None:
        raw = None
        if isinstance(x, dict) and not isinstance(x, Signal):
            raw = x.get("raw")
            x = x.get("decision")
        if x is None or "label" not in x:
            return None
        try:
            label = label_of(x)
            advice, value, reason = "none", float("nan"), ""
            if label == "spike" and np.isfinite(float(x["proposed"])):
                advice, value = "replace", float(x["proposed"])
            elif label == "regime":
                self.n_regimes_ += 1
                for target in self.targets:
                    target.fire()
                advice = "adapt"
            elif self.limit is not None and (
                    label == "limit" or (label == "unknown" and getattr(self.limit, "on_unknown", False))):
                ctx = dict(self._context())
                if raw is not None:
                    ctx.setdefault("sample", {n: float(raw[n]) for n in raw.names})
                got = self.limit(ctx)
                if got is not None:
                    advice, value, reason = got
        except _ERRORS:
            return None
        names = list(x.names) + ["advice", "advice_value", "advice_reason"]
        vals = [float(x[n]) for n in x.names] + [
            float(ADVICE.index(advice)), value, float(REASONS.index(reason))]
        return Signal(vals, names=names, units=[""] * len(names))
