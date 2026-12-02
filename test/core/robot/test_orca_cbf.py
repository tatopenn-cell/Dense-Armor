"""Tests for cbf_advice reading x and u_des from the stream, and its closed-loop pipeline."""

import pytest

from dense_armor.core.graph.advice import AdviceNode, advice_of, cbf_advice, reason_of
from dense_armor.core.graph.decision import LABELS
from dense_armor.core.robot.control.cbf_filter import cbf_safety_filter_live
from dense_armor.roles import Signal
from pipelines.robot import orca_cbf as m

CTX = {"dt": 0.01, "obstacle": 1.0, "safe_dist": 0.2}


def _dec(label):
    names = ["raw", "label", "proposed", "provisional", "since"]
    return Signal([0.9, float(LABELS.index(label)), float("nan"), 0.0, 0.0], names=names,
                  units=[""] * 5)


def _raw(**kw):
    return Signal(list(kw.values()), names=list(kw), units=[""] * len(kw))


def test_cbf_advice_takes_x_and_u_des_from_the_stream_and_the_rest_from_the_context():
    node = AdviceNode(limit=cbf_advice(), context=CTX)
    out = node({"decision": _dec("limit"), "raw": _raw(x=0.9, u_des=1.0)})
    want = cbf_safety_filter_live(0.9, 1.0, 0.01, 1.0, 0.2)
    assert advice_of(out) == "safe_command" and reason_of(out) == "cbf"
    assert float(out["advice_value"]) == pytest.approx(want, rel=1e-5)
    assert advice_of(node({"decision": _dec("limit"), "raw": _raw(x=0.9)})) == "none"
    assert advice_of(node({"decision": _dec("limit"), "raw": None})) == "none"
    own = AdviceNode(limit=cbf_advice(), context=dict(CTX, x=0.5, u_des=0.1))
    out = own({"decision": _dec("limit"), "raw": _raw(x=0.9, u_des=1.0)})
    assert float(out["advice_value"]) == pytest.approx(
        cbf_safety_filter_live(0.5, 0.1, 0.01, 1.0, 0.2), rel=1e-5)


def test_the_loop_goes_through_the_obstacle_without_the_graph_and_stops_before_it_with_it():
    free = m.run(0, False)
    held = m.run(0, True)
    assert free["crossed"] and not held["crossed"]
    assert held["closest"] > 0.0 and held["above"] == 0
    assert held["advised"] == held["limit_steps"] > 0
