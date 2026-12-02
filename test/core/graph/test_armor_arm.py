"""Tests for Armor.arm: what it arms, what it refuses, and that analizza is as before."""

import numpy as np
import pytest

from dense_armor import Armor
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca
from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
from dense_armor.core.online.learn.online_classifiers import OnlineGaussianNB


def _x():
    x = np.random.default_rng(0).normal(0.0, 1.0, 300)
    x[200] = 12.0
    return x


def test_arm_a_detector_and_a_guard_gives_one_orca_with_both():
    a = Armor()
    a.arm(HampelScorer(radius=5), name="hampel")
    orca = a.arm(BandGuard(-5.0, 5.0))
    assert isinstance(orca, Orca)
    for v in _x()[:201]:
        out = orca.update(float(v))
    assert orca.last["label"] == "limit"
    assert {"hampel", "limits"} <= set(orca.last["opinions"])
    assert "hampel_score" in out.names


def test_the_default_name_is_the_class_and_a_second_one_gets_a_number():
    a = Armor()
    a.arm(HampelScorer(radius=5))
    orca = a.arm(HampelScorer(radius=9))
    assert {"hampelscorer", "hampelscorer_2"} <= set(orca.dag.nodes)
    with pytest.raises(ValueError):
        a.arm(BayesianOnlineChangepoint(), name="hampelscorer")


def test_arm_a_drift_detector_and_a_classifier_with_y():
    a = Armor()
    a.arm(BayesianOnlineChangepoint(prior_samples=20), name="bocpd")
    orca = a.arm(OnlineGaussianNB(), name="nb")
    rng = np.random.default_rng(2)
    for _ in range(60):
        label = int(rng.integers(0, 2))
        out = orca.update({"a": float(rng.normal(3.0 * label, 0.5))}, y=label)
    assert "bocpd_flag" in out.names and "nb_flag" in out.names


def test_one_guard_at_a_time_and_other_things_are_refused():
    a = Armor()
    a.arm(BandGuard(-1.0, 1.0))
    with pytest.raises(ValueError):
        a.arm(BandGuard(-2.0, 2.0))
    with pytest.raises(TypeError):
        Armor().arm(lambda z: 2.0 * z)
    with pytest.raises(TypeError):
        Armor().arm(3.0)


def test_orca_options_pass_through_and_the_data_is_not_changed():
    x = _x()
    before = x.copy()
    orca = Armor().arm(HampelScorer(radius=5), orca={"pressure": False})
    assert "pressure" not in orca.dag.nodes
    for v in x:
        orca.update(float(v))
    assert np.array_equal(x, before)


def test_analizza_gives_the_same_numbers_as_before():
    rng = np.random.default_rng(42)
    x = 0.5 + 0.1 * rng.standard_normal(300)
    x[100], x[200] = 9999.0, float("nan")
    clean, K, anomalies = Armor(livello_ia=0.0).analizza(x)
    assert len(clean) == 300 and anomalies == [100, 200]
    assert round(float(clean[100]), 3) == 0.463 and K[100] == 1.0 and K[50] == 0.0
