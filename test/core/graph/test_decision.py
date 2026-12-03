"""Tests for the decision node of the graph."""

import numpy as np
import pytest

from dense_armor.core.graph import ExecutionDAG
from dense_armor.core.graph.decision import LABELS, DecisionNode, MedianZRule, label_of
from dense_armor.core.graph.opinion import (
    AnomalyOpinion, BandGuard, DriftOpinion, LimitsOpinion)
from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
from dense_armor.roles import Signal


def _s(v, name="x"):
    return Signal([v], names=[name], units=[""])


def _op(flag, score=0.0):
    return Signal([score, float(flag)], names=["score", "flag"], units=["score", ""])


def _feed(node, xs, anomaly=None, drift=None, limits=None):
    out = []
    for i, v in enumerate(xs):
        ins = {"raw": _s(float(v))}
        if anomaly is not None:
            ins["anomaly"] = _op(anomaly(i))
        if drift is not None:
            ins["drift"] = _op(drift(i))
        if limits is not None:
            ins["limits"] = _op(limits(i))
        out.append(node(ins))
    return out


def _calm(n, seed=0, sd=0.01):
    return list(np.random.default_rng(seed).normal(0.0, sd, n))


def test_a_calm_stream_is_clean_and_the_raw_value_is_untouched():
    xs = _calm(100)
    outs = _feed(DecisionNode(), xs, anomaly=lambda i: 0, drift=lambda i: 0)
    assert {label_of(o) for o in outs} == {"clean"}
    for v, o in zip(xs, outs):
        assert float(o["raw"]) == float(Signal([v], names=["x"], units=[""])["x"])
        assert float(o["provisional"]) == 0.0


def test_a_wrong_print_is_deviating_then_a_spike_k_samples_later_with_a_proposal():
    xs = _calm(100) + [0.5, -0.5] + _calm(20, seed=1)
    node = DecisionNode(start_on=("drift", "anomaly"))
    outs = _feed(node, xs, anomaly=lambda i: i == 100, drift=lambda i: 0)
    labels = [label_of(o) for o in outs]
    assert labels[:100] == ["clean"] * 100
    assert labels[100:105] == ["deviating"] * 5 and all(
        float(o["provisional"]) == 1.0 for o in outs[100:105])
    assert labels[105] == "spike" and float(outs[105]["since"]) == 5.0
    assert float(outs[105]["proposed"]) == pytest.approx(float(np.median(xs[40:100])))
    assert labels[106:] == ["clean"] * (len(xs) - 106)
    assert node.episodes == [(100, "spike")]


def test_a_change_of_level_is_a_regime_and_has_no_proposal():
    xs = _calm(100) + list(np.random.default_rng(5).normal(0.1, 0.01, 30))
    outs = _feed(DecisionNode(), xs, drift=lambda i: i == 100)
    assert label_of(outs[105]) == "regime"
    assert np.isnan(float(outs[105]["proposed"]))


def test_a_limit_has_priority_and_does_not_hide_the_episode():
    xs = _calm(100) + [0.5] + _calm(10, seed=2)
    node = DecisionNode(start_on=("drift", "anomaly"))
    outs = _feed(node, xs, anomaly=lambda i: i == 100, limits=lambda i: i == 100)
    assert label_of(outs[100]) == "limit"
    assert label_of(outs[101]) == "deviating"


def test_unknown_when_nothing_can_be_read_or_decided():
    node = DecisionNode()
    assert label_of(node({"raw": _s(float("nan")), "anomaly": _op(0)})) == "unknown"
    assert label_of(node({"raw": None, "anomaly": None})) == "unknown"
    assert label_of(DecisionNode()({"raw": _s(1.0), "anomaly": None, "drift": None})) == "unknown"
    early = DecisionNode()
    outs = _feed(early, _calm(8) + [1.0] + _calm(6), drift=lambda i: i == 8)
    assert label_of(outs[13]) == "unknown"


def test_the_rule_is_replaceable_and_checks_its_arguments():
    class _Always:
        k, pre = 3, 10

        def verdict(self, before, after):
            return "regime"

    outs = _feed(DecisionNode(rule=_Always()), _calm(30) + [0.3] * 5, drift=lambda i: i == 30)
    assert label_of(outs[33]) == "regime"
    with pytest.raises(ValueError):
        MedianZRule(k=2)
    with pytest.raises(ValueError):
        MedianZRule(c=0)


def test_opinions_are_carried_in_the_output():
    out = DecisionNode()({"raw": _s(1.0), "anomaly": _op(1, 4.2), "other": None})
    assert float(out["anomaly_score"]) == pytest.approx(4.2)
    assert float(out["anomaly_flag"]) == 1.0 and np.isnan(float(out["other_flag"]))
    assert LABELS[int(float(out["label"]))] == "clean"
    both = DecisionNode(start_on=("drift", "anomaly"))
    assert label_of(both({"raw": _s(1.0), "anomaly": _op(1, 4.2)})) == "deviating"


def _graph(seed, vol_high=0.1):
    from pipelines.finance.regime import synthetic_two_regime
    x = synthetic_two_regime(n=700, seed=seed, change_at=500, vol_low=0.01, vol_high=vol_high)[0]

    class _Raw:
        def transform_one(self, s):
            return dict(s)

    dag = ExecutionDAG(
        {"raw": _Raw(),
         "anomaly": AnomalyOpinion(HampelScorer(radius=10)),
         "drift": DriftOpinion(BayesianOnlineChangepoint(
             lam=252.0, max_run_length=252, prior_samples=20)),
         "limits": LimitsOpinion(BandGuard(-1.0, 1.0)),
         "decision": DecisionNode()},
        [("raw", "anomaly"), ("raw", "drift"), ("raw", "limits"),
         ("anomaly", "decision"), ("drift", "decision"), ("limits", "decision"),
         ("raw", "decision")])
    return [label_of(dag.run({"raw": _s(float(v))})["decision"]) for v in x]


def test_the_graph_sees_a_change_of_volatility_as_a_regime():
    seen = sum("regime" in _graph(s)[500:610] for s in range(4))
    assert seen >= 3


def test_label_of_none_and_a_rule_that_cannot_decide():
    assert label_of(None) is None
    rule = MedianZRule()
    assert rule.verdict(np.zeros(60), np.ones(5)) == "regime"
    assert rule.verdict(np.zeros(60), np.array([9.0, 0.0, 0.0, 0.0, 9.0])) == "spike"
    assert rule.verdict(np.arange(10.0), np.ones(5)) is None
    assert rule.verdict(np.arange(60.0), np.ones(3)) is None


def test_an_opinion_without_a_flag_or_a_score_is_read_as_missing():
    odd = Signal([1.0], names=["other"], units=[""])
    out = DecisionNode()({"raw": _s(1.0), "anomaly": odd})
    assert label_of(out) == "unknown"
    assert np.isnan(float(out["anomaly_flag"])) and np.isnan(float(out["anomaly_score"]))
    nan_flag = Signal([0.0, float("nan")], names=["score", "flag"], units=["", ""])
    assert label_of(DecisionNode()({"raw": _s(1.0), "anomaly": nan_flag})) == "unknown"


def test_start_on_limits_which_opinion_opens_an_episode():
    xs = _calm(100) + [0.5, -0.5] + _calm(10, seed=1)
    only_drift = DecisionNode(start_on=("drift",))
    outs = _feed(only_drift, xs, anomaly=lambda i: i == 100, drift=lambda i: 0)
    assert {label_of(o) for o in outs} == {"clean"}
    assert float(outs[100]["anomaly_flag"]) == 1.0
    with pytest.raises(ValueError):
        DecisionNode(start_on=())
    with pytest.raises(ValueError):
        DecisionNode(start_on=("limits",))
