"""Protected refuses a detector that nobody trains instead of protecting nothing."""

import numpy as np
import pytest

from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.anomaly.hst import HalfSpaceTrees
from dense_armor.core.online.anomaly.mahalanobis import OnlineRobustMahalanobis
from dense_armor.core.online.anomaly.ocsvm import OneClassSGD
from dense_armor.core.online.learn.online_dynamics import RecursiveLeastSquares
from dense_armor.roles import AnomalyGate, Protected


def _make(detector, **kw):
    return Protected(RecursiveLeastSquares(feature_keys=["one"]), AnomalyGate(detector, threshold=3.0), **kw)


@pytest.mark.parametrize(
    "detector", [lambda: HampelScorer(radius=10, feature="r"), HalfSpaceTrees, OneClassSGD, OnlineRobustMahalanobis]
)
def test_the_second_sample_with_a_detector_nobody_trains_is_an_error(detector):
    p = _make(detector())
    p.learn_one({"one": 1.0, "r": 1.0}, 1.0)
    with pytest.raises(RuntimeError, match="has learned nothing"):
        p.learn_one({"one": 1.0, "r": 1.1}, 1.1)


def test_train_detector_and_training_by_hand_are_accepted():
    r = np.random.default_rng(0)
    inside = _make(HampelScorer(radius=10, feature="r"), train_detector=True)
    by_hand = _make(HampelScorer(radius=10, feature="r"))
    for _ in range(30):
        v = float(r.normal())
        x = {"one": 1.0, "r": v}
        inside.learn_one(x, v)
        by_hand.learn_one(x, v)
        by_hand.detector.learn_one(x)


def test_a_detector_trained_before_is_accepted():
    detector = HampelScorer(radius=10, feature="r")
    for v in (1.0, 1.1, 0.9, 1.0, 1.05):
        detector.learn_one({"r": v})
    p = _make(detector)
    for _ in range(3):
        p.learn_one({"one": 1.0, "r": 1.0}, 1.0)


def test_a_fixed_rule_with_nothing_to_learn_is_accepted():
    from dense_armor.roles import AnomalyDetector

    class Limit(AnomalyDetector):
        def learn_one(self, x, t=None):
            return self

        def score_one(self, x, t=None):
            return abs(float(x["one"]))

    p = _make(Limit())
    for _ in range(5):
        p.learn_one({"one": 1.0}, 1.0)


class _Score:
    def __init__(self):
        self.threshold = 3.0

    def score_one(self, x, t=None):
        return 0.0


def test_a_detector_that_cannot_learn_is_accepted():
    p = Protected(RecursiveLeastSquares(feature_keys=["one"]), _Score())
    for _ in range(3):
        p.learn_one({"one": 1.0}, 1.0)


def test_a_detector_whose_learn_one_is_not_implemented_is_accepted():
    from dense_armor.roles import AnomalyDetector

    class Rule(AnomalyDetector):
        def score_one(self, x, t=None):
            return 0.0

    p = _make(Rule())
    p._require_a_taught_detector({"one": 1.0})
    p._require_a_taught_detector({"one": 1.0})
    assert p._detector_taught
