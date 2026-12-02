"""Tests for RoleOpinion, the channels of the opinion nodes and the labels of ExecutionDAG."""

import numpy as np
import pytest

from dense_armor.core.graph import ExecutionDAG
from dense_armor.core.graph.opinion import AnomalyOpinion, RoleOpinion
from dense_armor.core.online.anomaly.filters import HampelScorer
from dense_armor.core.online.anomaly.mahalanobis import OnlineRobustMahalanobis
from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
from dense_armor.core.online.learn.online_classifiers import OnlineGaussianNB
from dense_armor.core.online.linear.glm import LinearRegression
from dense_armor.core.online.optim import SGD
from dense_armor.roles import Signal


def _s(**kw):
    return Signal(list(kw.values()), names=list(kw), units=[""] * len(kw))


def test_the_role_decides_the_kind_of_opinion():
    assert RoleOpinion(HampelScorer()).role == "anomaly"
    assert RoleOpinion(BayesianOnlineChangepoint()).role == "drift"
    assert RoleOpinion(OnlineGaussianNB()).role == "classifier"
    assert RoleOpinion(LinearRegression(optimizer=SGD(lr=0.1))).role == "regressor"
    assert RoleOpinion(OnlineGaussianNB()).supervised
    assert not RoleOpinion(HampelScorer()).supervised
    with pytest.raises(TypeError):
        RoleOpinion(object())


def test_an_anomaly_role_gives_the_same_answer_as_the_anomaly_opinion():
    a, b = RoleOpinion(HampelScorer(radius=5)), AnomalyOpinion(HampelScorer(radius=5))
    for v in list(range(12)) + [90]:
        ra, rb = a(_s(x=float(v % 3 if v < 12 else v))), b(_s(x=float(v % 3 if v < 12 else v)))
        assert float(ra["flag"]) == float(rb["flag"])


def test_a_multichannel_detector_gets_the_dict_of_channels():
    det = OnlineRobustMahalanobis(n_init=30)
    node = AnomalyOpinion(det, features=["a", "b"])
    rng = np.random.default_rng(0)
    for _ in range(80):
        a = rng.normal()
        node(_s(a=a, b=a + 0.1 * rng.normal(), c=999.0))
    far = node(_s(a=3.0, b=-3.0, c=0.0))
    near = node(_s(a=0.5, b=0.5, c=0.0))
    assert float(far["flag"]) == 1.0 and float(near["flag"]) == 0.0
    assert node(_s(a=1.0, c=0.0)) is None and node(_s(a=1.0, b=float("nan"))) is None


def test_feature_and_features_are_exclusive_and_not_empty():
    with pytest.raises(ValueError):
        AnomalyOpinion(HampelScorer(), feature="a", features=["a", "b"])
    with pytest.raises(ValueError):
        AnomalyOpinion(HampelScorer(), features=[])


def test_a_classifier_opinion_is_the_surprise_on_the_true_label():
    node = RoleOpinion(OnlineGaussianNB(alpha=0.01))
    rng = np.random.default_rng(1)
    assert node(_s(a=0.0), 0) is None
    for _ in range(100):
        node(_s(a=float(rng.normal(0.0, 0.1))), 0)
        node(_s(a=float(rng.normal(3.0, 0.1))), 1)
    ok = node(_s(a=0.0), 0)
    wrong = node(_s(a=0.0), 1)
    assert float(ok["flag"]) == 0.0 and float(wrong["flag"]) == 1.0
    assert float(wrong["score"]) > float(ok["score"])
    assert node(_s(a=0.0)) is None


def test_a_regressor_opinion_flags_a_large_error_after_a_warm_up():
    node = RoleOpinion(LinearRegression(optimizer=SGD(lr=0.05), feature_keys=["a"]))
    rng = np.random.default_rng(2)
    outs = []
    for _ in range(120):
        a = float(rng.normal())
        outs.append(node(_s(a=a), 2.0 * a + float(rng.normal(0.0, 0.05))))
    assert outs[0] is None and outs[10] is None
    assert outs[-1] is not None and float(outs[-1]["flag"]) in (0.0, 1.0)
    bad = node(_s(a=0.5), 40.0)
    assert float(bad["flag"]) == 1.0 and float(bad["score"]) > 3.0
    assert node(_s(a=0.5), float("nan")) is None
    assert node(_s(a=float("nan")), 1.0) is None


def test_a_regressor_with_zero_error_scale_gives_zero_or_inf():
    class _Exact:
        pass

    from dense_armor.roles import Regressor

    class Const(Regressor):
        def learn_one(self, x, y, t=None):
            return self

        def predict_one(self, x, t=None, return_std=False):
            return 1.0

    node = RoleOpinion(Const())
    for _ in range(25):
        out = node(_s(a=0.0), 1.0)
    assert float(out["score"]) == 0.0 and float(out["flag"]) == 0.0
    jump = node(_s(a=0.0), 5.0)
    assert float(jump["score"]) == float("inf") and float(jump["flag"]) == 1.0


def test_execution_dag_passes_the_label_to_a_supervised_opinion_node():
    class _Raw:
        pass

    clf = OnlineGaussianNB(alpha=0.01)
    dag = ExecutionDAG({"raw": _Raw(), "clf": RoleOpinion(clf)}, [("raw", "clf")])
    out = dag.run({"raw": _s(a=0.0)}, labels={"clf": 0})
    assert out["clf"] is None
    for _ in range(60):
        dag.run({"raw": _s(a=0.0)}, labels={"clf": 0})
        dag.run({"raw": _s(a=3.0)}, labels={"clf": 1})
    out = dag.run({"raw": _s(a=0.0)}, labels={"clf": 1})
    assert float(out["clf"]["flag"]) == 1.0
    assert dag.run({"raw": _s(a=0.0)})["clf"] is None


def test_a_supervised_opinion_declares_twice_the_budget_of_its_model():
    node = RoleOpinion(OnlineGaussianNB())
    base = getattr(node.tool, "budget_s", None)
    if base is None:
        assert node.budget_s is None
    else:
        assert node.budget_s == pytest.approx(2.0 * base)


def test_a_model_that_fails_or_does_not_predict_yet_gives_none():
    from dense_armor.roles import Classifier, Regressor

    class Broken(Classifier):
        def learn_one(self, x, y, t=None):
            return self

        def predict_proba_one(self, x, t=None):
            raise ValueError("no")

    class Silent(Regressor):
        def learn_one(self, x, y, t=None):
            return self

        def predict_one(self, x, t=None, return_std=False):
            return None

    assert RoleOpinion(Broken())(_s(a=0.0), 1) is None
    assert RoleOpinion(Silent())(_s(a=0.0), 1.0) is None
