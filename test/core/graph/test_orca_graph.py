"""Tests for OrcaGraph."""

import numpy as np
import pytest

from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca_graph import OrcaGraph
from dense_armor.core.online.protect.streaming_arbiter import StreamingArbiter
from dense_armor.roles import Signal


def _calm(n, seed=0):
    return list(np.random.default_rng(seed).normal(0.0, 0.01, n))


def test_the_raw_value_comes_out_as_it_went_in_and_nothing_is_blocked():
    g = OrcaGraph()
    for v in _calm(60) + [0.9, -0.9] + _calm(10, seed=1):
        out = g.update(float(v))
        assert out is not None
        assert float(out["raw"]) == float(Signal([float(v)], names=["x"], units=[""])["x"])


def test_a_wrong_print_is_a_spike_and_a_change_of_level_is_a_regime():
    g = OrcaGraph()
    for v in _calm(150) + [0.5, -0.5] + _calm(30, seed=1):
        g.update(float(v))
    assert any(v == "spike" and 150 <= s <= 152 for s, v in g.episodes)
    h = OrcaGraph()
    rng = np.random.default_rng(3)
    for v in _calm(150) + list(rng.normal(0.1, 0.01, 40)):
        h.update(float(v))
    assert any(v == "regime" and 150 <= s <= 156 for s, v in h.episodes)


def test_a_value_that_cannot_be_read_is_unknown_and_never_raises():
    g = OrcaGraph()
    for bad in (float("nan"), None, "text", {}, float("inf")):
        out = g.update(bad)
        assert out is not None and g.last["label"] == "unknown"


def test_limits_and_arbiter_are_optional_opinions():
    g = OrcaGraph(limits=BandGuard(-0.05, 0.05), arbiter=StreamingArbiter())
    for v in _calm(40):
        g.update(float(v))
    out = g.update(0.2)
    assert g.last["label"] == "limit"
    assert float(out["limits_flag"]) == 1.0 and "arbiter_flag" in out.names


def test_the_log_is_off_by_default_and_kept_on_request():
    quiet, loud = OrcaGraph(), OrcaGraph(provenance=True)
    for v in _calm(5):
        quiet.update(float(v))
        loud.update(float(v))
    assert quiet.provenance.records() == []
    assert len(loud.provenance.records()) == 5 * 4 and loud.provenance.verify()


def test_a_dict_and_a_signal_are_accepted():
    g = OrcaGraph(feature="b")
    out = g.update({"a": 5.0, "b": 0.01})
    assert float(out["raw"]) == pytest.approx(0.01)
    out = g.update(Signal([1.0, 0.02], names=["a", "b"], units=["", ""]))
    assert float(out["raw"]) == pytest.approx(0.02)


def test_label_gives_the_text_of_the_decision():
    g = OrcaGraph()
    assert g.label(0.01) in ("clean", "unknown")
    assert g.label(float("nan")) == "unknown"
