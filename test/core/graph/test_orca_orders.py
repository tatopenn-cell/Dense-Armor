"""Tests for the order flow: PretradeGuard, order_from_sample and the join of AdviceNode."""

import math

import pytest

from dense_armor.core.finance.pretrade import PreTradeChecker
from dense_armor.core.graph.advice import (
    AdviceNode, advice_of, cbf_advice, pretrade_advice, reason_of)
from dense_armor.core.graph.decision import LABELS
from dense_armor.core.graph.opinion import LimitsOpinion, PretradeGuard, order_from_sample
from dense_armor.core.graph.orca_graph import OrcaGraph
from dense_armor.roles import Signal

ORDER = dict(size=10.0, price=100.0, ref_price=100.0, t=1.0, side=1.0)


def _chk():
    return PreTradeChecker(max_notional=1e6, max_size=100, price_band=0.05, max_orders=5,
                           window_s=1.0, duplicate_window_s=1.0)


def _sig(d):
    return Signal(list(d.values()), names=list(d), units=[""] * len(d))


def _decision(label):
    names = ["raw", "label", "proposed", "provisional", "since"]
    return Signal([100.0, float(LABELS.index(label)), float("nan"), 0.0, 0.0],
                  names=names, units=[""] * 5)


def test_order_from_sample_reads_the_channels_and_never_raises():
    got = order_from_sample(ORDER, "acc")
    assert got == {"account": "acc", "side": "buy", "size": 10.0, "price": 100.0,
                   "ref_price": 100.0, "t": 1.0}
    assert order_from_sample(dict(ORDER, side=-1.0))["side"] == "sell"
    assert order_from_sample(dict(ORDER, side=0.0))["side"] == "?"
    assert order_from_sample({"x": 1.0}) is None and order_from_sample(None) is None
    part = order_from_sample({"size": 5.0})
    assert part["side"] == "?" and math.isnan(part["price"]) and part["size"] == 5.0
    assert order_from_sample(_sig(ORDER))["size"] == pytest.approx(10.0)
    assert math.isnan(order_from_sample({"size": "x", "price": 1.0})["size"])
    assert order_from_sample(7) is None


def test_pretrade_guard_is_true_for_a_refused_order_and_does_not_change_the_checker():
    chk = _chk()
    guard = PretradeGuard(chk)
    assert guard(ORDER) is False
    assert guard(dict(ORDER, price=130.0)) is True
    assert guard(dict(ORDER, size=500.0)) is True
    assert guard(dict(ORDER, size=-1.0)) is True
    assert guard(dict(ORDER, price=float("nan"))) is True
    assert chk.open_notional("default") == 0.0 and chk._last_t == -math.inf
    with pytest.raises(ValueError):
        guard({"x": 1.0})
    assert LimitsOpinion(guard)(_sig({"x": 1.0})) is None
    assert float(LimitsOpinion(guard)(_sig(ORDER))["flag"]) == 0.0
    assert float(LimitsOpinion(guard)(_sig(dict(ORDER, size=500.0)))["flag"]) == 1.0
    assert guard.budget_s > 0 and guard.memory_class


def test_the_advice_node_reads_the_order_in_the_stream_as_a_join():
    chk = _chk()
    node = AdviceNode(limit=pretrade_advice(chk))
    out = node({"decision": _decision("limit"), "raw": _sig(dict(ORDER, price=130.0))})
    assert advice_of(out) == "reject" and reason_of(out) == "price_band"
    ok = node({"decision": _decision("limit"), "raw": _sig(ORDER)})
    assert advice_of(ok) == "none"
    assert advice_of(node({"decision": _decision("limit"), "raw": None})) == "none"
    assert advice_of(node({"decision": None, "raw": _sig(ORDER)})) is None
    assert advice_of(node({"decision": _decision("limit"), "raw": _sig({"x": 1.0})})) == "none"
    assert chk.open_notional("default") == 0.0


def test_an_explicit_order_in_the_context_takes_the_place_of_the_stream():
    node = AdviceNode(limit=pretrade_advice(_chk()),
                      context={"order": dict(account="a", side="buy", size=1000.0, price=100.0,
                                             ref_price=100.0, t=1.0)})
    out = node({"decision": _decision("limit"), "raw": _sig(ORDER)})
    assert reason_of(out) == "size"


def test_an_order_with_a_price_that_is_not_finite_is_invalid_not_an_error():
    node = AdviceNode(limit=pretrade_advice(_chk()))
    out = node({"decision": _decision("unknown"), "raw": _sig(dict(ORDER, price=float("nan")))})
    assert advice_of(out) == "reject" and reason_of(out) == "invalid"
    assert advice_of(node({"decision": _decision("unknown"), "raw": _sig({"x": 1.0})})) == "none"
    cbf = AdviceNode(limit=cbf_advice(),
                     context={"x": 0.9, "u_des": 1.0, "dt": 0.01, "obstacle": 1.0, "safe_dist": 0.2})
    assert advice_of(cbf(_decision("unknown"))) == "none"
    assert advice_of(cbf(_decision("limit"))) == "safe_command"


def test_the_graph_rejects_the_wrong_orders_of_a_flow_and_leaves_the_checker_alone():
    chk = _chk()
    g = OrcaGraph(feature="price", limits=PretradeGuard(chk),
                  advice=AdviceNode(limit=pretrade_advice(chk)))
    got = []
    for k, d in enumerate([ORDER, dict(ORDER, t=2.0, price=130.0), dict(ORDER, t=3.0, size=500.0),
                           dict(ORDER, t=4.0, size=-1.0), dict(ORDER, t=5.0, price=float("nan")),
                           dict(ORDER, t=6.0)]):
        out = g.update(d)
        got.append((advice_of(out), reason_of(out)))
    assert got == [("none", ""), ("reject", "price_band"), ("reject", "size"),
                   ("reject", "invalid"), ("reject", "invalid"), ("none", "")]
    assert chk.open_notional("default") == 0.0
    plain = OrcaGraph(feature="price", advice=AdviceNode())
    assert advice_of(plain.update(ORDER)) == "none"


def test_the_order_flow_pipeline_agrees_with_the_checker_on_every_order():
    probe = float(_sig({"p": 97.01097661643482})["p"])
    if probe != 97.01097661643482:
        pytest.skip("needs float64 (JAX_ENABLE_X64): the checker compares prices exactly")
    from pipelines.finance import orca_orders as m

    r = m.run(0)
    assert r["orders"] == r["agree"] == r["state_same"] > 1000
    assert r["caught"] == r["wrong"] > 0 and r["none"] == 0
