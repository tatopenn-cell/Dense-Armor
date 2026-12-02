"""Tests for the multichannel graph: warm-up of an opinion, series of the decision, OrcaGraph(features=)."""

import numpy as np
import pytest

from dense_armor.core.graph.decision import DecisionNode, label_of
from dense_armor.core.graph.opinion import AnomalyOpinion
from dense_armor.core.graph.orca_graph import OrcaGraph
from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.anomaly.mahalanobis import OnlineRobustMahalanobis
from dense_armor.roles import Signal


def _s(**kw):
    return Signal(list(kw.values()), names=list(kw), units=[""] * len(kw))


def _op(score, flag=0.0):
    return Signal([score, flag], names=["score", "flag"], units=["score", ""])


def test_an_opinion_with_a_warmup_only_learns_at_first():
    node = AnomalyOpinion(HampelScorer(radius=5), warmup=12)
    outs = [node(_s(x=float(k % 3))) for k in range(20)]
    assert all(o is None for o in outs[:12]) and all(o is not None for o in outs[12:])
    with pytest.raises(ValueError):
        AnomalyOpinion(HampelScorer(), warmup=-1)
    assert AnomalyOpinion(HampelScorer()).warmup == 0


def test_the_decision_can_look_at_the_score_of_an_opinion_instead_of_the_raw_value():
    rng = np.random.default_rng(0)
    node = DecisionNode(series="anomaly")
    labels = []
    for k in range(160):
        score = float(abs(rng.normal(1.0, 0.2))) + (5.0 if 100 <= k < 110 else 0.0)
        drift = 1.0 if k == 100 else 0.0
        out = node({"raw": _s(a=0.0), "anomaly": _op(score), "drift": _op(0.0, drift)})
        labels.append(label_of(out))
    assert labels[105] == "regime" and np.isnan(float(out["proposed"]))
    assert labels[:100] == ["clean"] * 100
    node = DecisionNode(series="anomaly")
    assert label_of(node({"raw": _s(a=1.0), "anomaly": None})) == "unknown"
    assert label_of(node({"raw": _s(a=1.0)})) == "unknown"
    spike = DecisionNode(series="anomaly")
    for k in range(100):
        spike({"raw": _s(a=0.0), "anomaly": _op(1.0 + 0.1 * (k % 3)), "drift": _op(0.0)})
    for k in range(6):
        out = spike({"raw": _s(a=0.0), "anomaly": _op(9.0 if k == 0 else 1.0),
                     "drift": _op(0.0, 1.0 if k == 0 else 0.0)})
    assert label_of(out) == "spike" and np.isnan(float(out["proposed"]))


def _row(rng, gain):
    v = 0.5 + 0.1 * rng.standard_normal()
    tau = 2.0 * v + 0.05 * rng.standard_normal()
    return {"v": v, "tau": tau, "i": gain * tau + 0.05 * rng.standard_normal()}


def test_orca_graph_on_several_channels_sees_a_change_of_relation():
    rng = np.random.default_rng(1)
    g = OrcaGraph(features=["v", "tau", "i"], anomaly=OnlineRobustMahalanobis(n_init=30))
    labels = [g.label(_row(rng, 1.5)) for _ in range(300)]
    assert set(labels[:30]) == {"unknown"} and "regime" not in labels
    for _ in range(60):
        g.update(_row(rng, 1.95))
    assert any(v == "regime" for _, v in g.episodes)
    assert g.dag.topological_order()[:3] == ["raw", "anomaly", "drift"]
    assert ("anomaly", "drift") in g.dag.edges and ("raw", "drift") not in g.dag.edges


def test_features_and_feature_are_exclusive_in_orca_graph():
    with pytest.raises(ValueError):
        OrcaGraph(features=["a", "b"], feature="a")
