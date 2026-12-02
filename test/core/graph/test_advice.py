"""Tests for the advice node and ExternalDrift."""

import math

import numpy as np
import pytest

from dense_armor.core.finance.pretrade import PreTradeChecker
from dense_armor.core.graph import ExecutionDAG
from dense_armor.core.graph.advice import (
    ADVICE, REASONS, AdviceNode, ExternalDrift, advice_of, cbf_advice, pretrade_advice,
    reason_of)
from dense_armor.core.graph.decision import LABELS
from dense_armor.core.graph.orca_graph import OrcaGraph
from dense_armor.core.online.drift.detector import CUSUMDriftDetector
from dense_armor.core.online.learn.online_classifiers import (
    DriftAdaptiveClassifier, OnlineGaussianNB)
from dense_armor.roles import Signal


def _decision(label, proposed=float("nan"), since=0):
    names = ["raw", "label", "proposed", "provisional", "since"]
    vals = [0.01, float(LABELS.index(label)), proposed, 0.0, float(since)]
    return Signal(vals, names=names, units=[""] * len(names))


def _checker():
    return PreTradeChecker(max_notional=1e6, max_size=100, price_band=0.05, max_orders=5,
                           window_s=1.0, duplicate_window_s=1.0)


ORDER = {"account": "a", "side": "buy", "size": 10, "price": 100.0, "ref_price": 100.0, "t": 1.0}


def test_external_drift_fires_once_after_the_next_update():
    d = ExternalDrift()
    assert not d.update(1.0).drift_detected
    d.fire()
    assert not d.drift_detected
    assert d.update(1.0).drift_detected
    assert not d.update(1.0).drift_detected
    assert d.n_fired_ == 1
    d.fire()
    d._reset()
    assert not d.update(1.0).drift_detected and d.n_fired_ == 0


def test_a_spike_gets_the_proposed_value_and_a_clean_sample_nothing():
    node = AdviceNode()
    out = node(_decision("spike", proposed=0.002, since=5))
    assert advice_of(out) == "replace"
    assert float(out["advice_value"]) == pytest.approx(0.002)
    assert float(out["raw"]) == pytest.approx(0.01) and float(out["proposed"]) == pytest.approx(0.002)
    clean = node(_decision("clean"))
    assert advice_of(clean) == "none" and math.isnan(float(clean["advice_value"]))
    assert reason_of(clean) == ""
    assert advice_of(node(_decision("spike"))) == "none"


def test_a_regime_fires_every_target_once_and_advises_adapt():
    a, b = ExternalDrift(), ExternalDrift()
    node = AdviceNode(targets=[a, b])
    assert advice_of(node(_decision("regime", since=5))) == "adapt"
    assert a.n_fired_ == 1 and b.n_fired_ == 1 and node.n_regimes_ == 1
    node(_decision("deviating"))
    assert a.n_fired_ == 1


def test_external_drift_makes_a_drift_adaptive_classifier_start_its_copy():
    det = ExternalDrift()
    clf = DriftAdaptiveClassifier(OnlineGaussianNB(alpha=0.01), det, smooth_window=5)
    rng = np.random.default_rng(0)
    for _ in range(50):
        clf.learn_one({"a": float(rng.normal(0.0, 0.3))}, 0)
        clf.learn_one({"a": float(rng.normal(2.0, 0.3))}, 1)
    assert clf._bg is None
    AdviceNode(targets=[det])(_decision("regime", since=5))
    clf.learn_one({"a": 0.0}, 0)
    assert clf._bg is not None


def test_pretrade_advice_rejects_with_the_reason_and_does_not_use_up_the_limits():
    chk = _checker()
    node = AdviceNode(limit=pretrade_advice(chk), context={"order": dict(ORDER, price=120.0)})
    out = node(_decision("limit"))
    assert advice_of(out) == "reject" and reason_of(out) == "price_band"
    assert chk.open_notional("a") == 0.0
    node.context = {"order": ORDER}
    assert advice_of(node(_decision("limit"))) == "none"
    assert chk.open_notional("a") == 0.0
    big = AdviceNode(limit=pretrade_advice(chk), context={"order": dict(ORDER, size=1000)})
    assert reason_of(big(_decision("limit"))) == "size"


def test_pretrade_advice_turns_an_order_that_cannot_be_checked_into_a_reject():
    chk = _checker()
    for bad in (dict(ORDER, size=-1), dict(ORDER, price=float("nan")), dict(ORDER, side="x"),
                {"account": "a"}):
        out = AdviceNode(limit=pretrade_advice(chk), context={"order": bad})(_decision("limit"))
        assert advice_of(out) == "reject" and reason_of(out) == "invalid"
    assert advice_of(AdviceNode(limit=pretrade_advice(chk), context={})(_decision("limit"))) == "none"
    assert advice_of(AdviceNode(limit=pretrade_advice(chk), context=7)(_decision("limit"))) == "none"


def test_cbf_advice_gives_the_safe_velocity_and_needs_its_context():
    from dense_armor.core.robot.control.cbf_filter import cbf_safety_filter_live

    ctx = {"x": 0.9, "u_des": 1.0, "dt": 0.01, "obstacle": 1.0, "safe_dist": 0.2}
    node = AdviceNode(limit=cbf_advice(), context=ctx)
    out = node(_decision("limit"))
    want = cbf_safety_filter_live(0.9, 1.0, 0.01, 1.0, 0.2)
    assert advice_of(out) == "safe_command" and reason_of(out) == "cbf"
    assert float(out["advice_value"]) == pytest.approx(want)
    assert float(out["advice_value"]) < 1.0
    assert advice_of(AdviceNode(limit=cbf_advice(), context={"x": 1.0})(_decision("limit"))) == "none"
    calls = []
    node = AdviceNode(limit=cbf_advice(), context=lambda: calls.append(1) or ctx)
    node(_decision("limit"))
    node(_decision("clean"))
    assert len(calls) == 1


def test_a_node_without_a_handler_or_a_decision_gives_none_or_no_advice():
    assert advice_of(AdviceNode()(_decision("limit"))) == "none"
    assert AdviceNode()(None) is None
    assert AdviceNode()(Signal([1.0], names=["x"], units=[""])) is None
    assert advice_of(None) is None and reason_of(None) is None
    boom = AdviceNode(targets=[object()])
    assert boom(_decision("regime")) is None


def test_the_codes_are_the_positions_in_the_tuples():
    assert ADVICE[0] == "none" and REASONS[0] == ""
    assert len(set(ADVICE)) == len(ADVICE) and len(set(REASONS)) == len(REASONS)


def test_orca_graph_with_an_advice_node_keeps_the_label_and_the_raw_value():
    drift = ExternalDrift()
    g = OrcaGraph(advice=AdviceNode(targets=[drift]))
    rng = np.random.default_rng(3)
    for v in list(rng.normal(0.0, 0.01, 150)) + list(rng.normal(0.1, 0.01, 40)):
        out = g.update(float(v))
    assert "advice" in out.names and g.label(0.1) in ("clean", "deviating", "regime", "spike")
    assert drift.n_fired_ >= 1
    plain = OrcaGraph()
    assert "advice" not in plain.update(0.01).names


def test_an_execution_dag_runs_the_advice_node_after_a_decision():
    class _Dec:
        def transform_one(self, s):
            return {"x": 1.0}

    dag = ExecutionDAG({"d": _Dec(), "advice": AdviceNode()}, [("d", "advice")])
    out = dag.run({"d": Signal([1.0], names=["x"], units=[""])})
    assert out["advice"] is None


def test_small_declarations_and_the_odd_cases():
    assert ExternalDrift()._unit_test_skips() == set()
    node = AdviceNode()
    assert node.budget_s > 0 and node.memory_class == "O(1)"

    class _Chk:
        def check(self, **kw):
            from dense_armor.core.finance.pretrade import Decision
            return Decision(False, "something new")

    out = AdviceNode(limit=pretrade_advice(_Chk()), context={"order": {}})(_decision("limit"))
    assert reason_of(out) == "invalid"

    def boom():
        raise ValueError("no")

    assert advice_of(AdviceNode(limit=cbf_advice(), context=boom)(_decision("limit"))) == "none"
