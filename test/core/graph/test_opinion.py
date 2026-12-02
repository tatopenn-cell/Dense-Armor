"""Tests for the opinion nodes of the graph."""

import numpy as np
import pytest

from dense_armor.core.graph import ExecutionDAG
from dense_armor.core.graph.opinion import (
    AnomalyOpinion, ArbiterOpinion, BandGuard, DriftOpinion, LimitsOpinion)
from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
from dense_armor.core.online.protect.streaming_arbiter import StreamingArbiter
from dense_armor.roles import Signal


def _s(v):
    return Signal([v], names=["x"], units=[""])


def test_anomaly_opinion_scores_before_learning_and_flags_the_outlier():
    det = HampelScorer(radius=5)
    node = AnomalyOpinion(det)
    for v in range(12):
        out = node(_s(float(v % 3)))
    assert out.names == ["score", "flag"] and float(out["flag"]) == 0.0
    n = len(det._buffer)
    big = node(_s(90.0))
    assert float(big["flag"]) == 1.0 and float(big["score"]) > 3.0
    assert len(det._buffer) == min(n + 1, 10)


def test_nodes_give_none_for_a_value_they_cannot_read():
    nodes = [AnomalyOpinion(HampelScorer()), DriftOpinion(BayesianOnlineChangepoint()),
             LimitsOpinion(BandGuard(0, 1)), ArbiterOpinion(StreamingArbiter())]
    for node in nodes:
        assert node({"x": float("nan")}) is None
        assert node({}) is None
        assert node({"x": "text"}) is None


def test_drift_opinion_flags_the_alarm_of_the_step():
    rng = np.random.default_rng(1)
    node = DriftOpinion(BayesianOnlineChangepoint(lam=252.0, prior_samples=20))
    flags = [float(node(_s(float(v)))["flag"]) for v in
             np.concatenate([rng.normal(0, 0.01, 300), rng.normal(0, 0.03, 100)])]
    assert sum(flags[:300]) == 0 and sum(flags[300:]) >= 1


def test_limits_opinion_with_a_band_and_the_score_equals_the_flag():
    node = LimitsOpinion(BandGuard(lower=0.0, upper=10.0))
    assert float(node({"x": 5.0})["flag"]) == 0.0
    out = node({"x": 11.0})
    assert float(out["flag"]) == 1.0 and float(out["score"]) == 1.0
    assert float(node({"x": -1.0})["flag"]) == 1.0
    with pytest.raises(ValueError):
        BandGuard(lower=2.0, upper=1.0)


def test_arbiter_opinion_reports_the_samples_decided_at_a_step_with_the_delay():
    rng = np.random.default_rng(0)
    x = list(rng.normal(0, 1, 100)) + [50.0] + list(rng.normal(0, 1, 100))
    node = ArbiterOpinion(StreamingArbiter(radius=10, max_delay=200))
    outs = [node(_s(float(v))) for v in x]
    hits = [(i, o) for i, o in enumerate(outs) if float(o["flag"]) == 1.0]
    late = [(i, o) for i, o in hits if i > 100]
    assert late and float(late[0][1]["delay"]) == late[0][0] - 100
    assert all(float(o["delay"]) >= 0 for o in outs)


def test_the_nodes_declare_budget_and_memory():
    assert AnomalyOpinion(HampelScorer()).memory_class in ("O(window)", "O(1)", "unknown")
    assert DriftOpinion(BayesianOnlineChangepoint()).budget_s == pytest.approx(1.49e-2)
    assert LimitsOpinion(BandGuard(0, 1)).memory_class == "O(1)"
    assert ArbiterOpinion(StreamingArbiter()).budget_s is not None


def test_opinion_nodes_run_in_an_execution_dag_and_the_raw_sample_is_untouched():
    class _Join:
        fan_in = True

        def __call__(self, inputs):
            return _s(sum(float(v["flag"]) for v in inputs.values() if v is not None))

    class _Raw:
        def transform_one(self, x):
            return dict(x)

    dag = ExecutionDAG(
        {"raw": _Raw(), "band": LimitsOpinion(BandGuard(0, 1)),
         "hampel": AnomalyOpinion(HampelScorer(radius=3)), "j": _Join()},
        [("raw", "band"), ("raw", "hampel"), ("band", "j"), ("hampel", "j")])
    sample = _s(5.0)
    out = dag.run({"raw": sample})
    assert float(out["raw"]["x"]) == 5.0 and float(sample["x"]) == 5.0
    assert float(out["band"]["flag"]) == 1.0 and float(out["j"]["x"]) == 1.0


class _Broken:
    def score_one(self, x):
        raise ValueError("no")

    def learn_one(self, x):
        return None

    def update(self, x):
        raise ValueError("no")

    drift_detected = False

    def __call__(self, x):
        raise ValueError("no")


class _NanScore(_Broken):
    def score_one(self, x):
        return float("nan")


def test_a_tool_that_fails_gives_none_and_never_raises():
    assert AnomalyOpinion(_Broken())(_s(1.0)) is None
    assert AnomalyOpinion(_NanScore())(_s(1.0)) is None
    assert DriftOpinion(_Broken())(_s(1.0)) is None
    assert LimitsOpinion(_Broken())(_s(1.0)) is None
    assert ArbiterOpinion(_Broken())(_s(1.0)) is None


def test_the_arbiter_opinion_declares_its_memory():
    assert ArbiterOpinion(StreamingArbiter()).memory_class == "O(window)"
