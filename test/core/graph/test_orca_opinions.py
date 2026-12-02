"""Tests for the opinions that can be added to Orca, and for y with the supervised ones."""

import numpy as np
import pytest

from dense_armor.core.graph.opinion import BandGuard, LimitsOpinion, RoleOpinion
from dense_armor.core.graph.orca import Orca
from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.learn.online_classifiers import OnlineGaussianNB


def _series(n=300, at=200):
    x = np.random.default_rng(0).normal(0.0, 1.0, n)
    x[at] = 12.0
    return x


def test_an_added_opinion_is_in_the_answer_and_in_the_opinions():
    g = Orca(opinions={"extra": RoleOpinion(HampelScorer(radius=5))})
    for v in _series():
        out = g.update(float(v))
    assert "extra_score" in out.names and "extra_flag" in out.names
    assert "extra" in g.last["opinions"]


def test_start_on_may_name_an_added_opinion_and_nothing_else_unknown():
    x = _series()
    g = Orca(opinions={"extra": RoleOpinion(HampelScorer(radius=5))}, start_on=("extra",), pressure=False)
    for v in x:
        g.update(float(v))
    assert any(start in (200, 201) for start, _ in g.episodes)
    with pytest.raises(ValueError):
        Orca(start_on=("nope",))


def test_a_taken_name_and_a_node_that_is_not_an_opinion_are_refused():
    with pytest.raises(ValueError):
        Orca(opinions={"anomaly": RoleOpinion(HampelScorer())})
    with pytest.raises(TypeError):
        Orca(opinions={"x": HampelScorer()})


def test_a_supervised_opinion_gets_y_and_learns():
    nb = OnlineGaussianNB()
    g = Orca(opinions={"nb": RoleOpinion(nb)}, pressure=False)
    rng = np.random.default_rng(1)
    for _ in range(60):
        label = int(rng.integers(0, 2))
        g.update({"a": float(rng.normal(3.0 * label, 0.5))}, y=label)
    assert float(g.update({"a": 0.0}, y=0)["nb_flag"]) in (0.0, 1.0)
    assert nb.predict_one({"a": 3.0}) == 1
    no_y = Orca(opinions={"nb": RoleOpinion(OnlineGaussianNB())}, pressure=False)
    out = no_y.update({"a": 1.0})
    assert np.isnan(float(out["nb_score"]))


def test_a_limit_guard_as_an_opinion_is_read():
    g = Orca(opinions={"band": LimitsOpinion(BandGuard(-5.0, 5.0))}, start_on=("band",), pressure=False)
    for v in _series():
        out = g.update(float(v))
    assert any(start in (200, 201) for start, _ in g.episodes)
    assert "band_flag" in out.names


def test_the_fresh_graphs_do_not_share_the_state_of_the_tools():
    det = HampelScorer(radius=5)
    g = Orca(opinions={"extra": RoleOpinion(det)})
    for v in _series(60, 30):
        g.update(float(v))
    lab, _, _ = g.classify_segments(_series(100, 50))
    assert lab.shape == (100,)
    n_before = len(g.dag.nodes["extra"].tool._ref_vals) if hasattr(g.dag.nodes["extra"].tool, "_ref_vals") else None
    g.classify_segments(_series(100, 50))
    if n_before is not None:
        assert len(g.dag.nodes["extra"].tool._ref_vals) == n_before
