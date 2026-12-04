"""A sample with NaN or infinity does not poison a model."""

import importlib

import numpy as np
import pytest

from dense_armor.checks.check_estimator import check_non_finite_does_not_poison


def _cls(path):
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(f"dense_armor.core.{module}"), name)


MODELS = [
    "online.learn.online_classifiers.OnlineGaussianNB",
    "online.learn.online_classifiers.OnlineSoftmaxRegression",
    "online.learn.online_dynamics.RecursiveLeastSquares",
    "signals.stats.moments.RunningMoments",
    "signals.stats.moments.EWStats",
    "signals.stats.dependence.RunningCovariance",
    "signals.stats.dependence.RunningCorrelation",
    "signals.stats.student_t.StudentT",
    "signals.stats.quantiles.TDigest",
    "signals.stats.quantiles.DDSketch",
    "signals.stats.mixture.OnlineGaussianMixture",
    "online.timeseries.garch.GARCH11",
]


@pytest.mark.parametrize("path", MODELS)
def test_the_model_answers_finite_numbers_after_a_bad_sample(path):
    cls = _cls(path)
    check_non_finite_does_not_poison(cls(**next(iter(cls._unit_test_params()))))


@pytest.mark.parametrize(
    "path, y",
    [
        ("online.learn.online_classifiers.OnlineGaussianNB", 1),
        ("online.learn.online_classifiers.OnlineSoftmaxRegression", 1),
        ("online.learn.online_dynamics.RecursiveLeastSquares", 1.0),
    ],
)
def test_the_bad_sample_is_counted(path, y):
    m = _cls(path)()
    m.learn_one({"a": 1.0}, y)
    for bad_x, bad_y in (({"a": float("nan")}, y), ({"a": float("inf")}, y), ({"a": None}, y), ({"a": 1.0}, float("nan"))):
        m.learn_one(bad_x, bad_y)
    assert m.n_missing == 4


@pytest.mark.parametrize(
    "path", ["online.forest.arf.AdaptiveRandomForestClassifier", "online.bayes.complement.ComplementNB"]
)
def test_a_nan_label_does_not_become_a_class(path):
    m = _cls(path)()
    for i in range(10):
        m.learn_one({"a": float(i % 3)}, i % 2)
    m.learn_one({"a": 1.0}, float("nan"))
    assert m.n_missing == 1
    assert set(m.predict_proba_one({"a": 1.0})) == {0, 1}


def test_the_other_wrappers_skip_a_nan_target():
    from dense_armor.core.online.ensemble.ewa import ExponentiallyWeightedAverageRegressor
    from dense_armor.core.online.learn.calibration import OnlinePlattScaling
    from dense_armor.core.online.learn.online_classifiers import DriftAdaptiveClassifier, OnlineGaussianNB
    from dense_armor.core.online.learn.online_dynamics import RecursiveLeastSquares

    for model in (
        ExponentiallyWeightedAverageRegressor([RecursiveLeastSquares()]),
        OnlinePlattScaling(OnlineGaussianNB()),
        DriftAdaptiveClassifier(**next(iter(DriftAdaptiveClassifier._unit_test_params()))),
    ):
        model.learn_one({"a": 1.0}, 1)
        model.learn_one({"a": 1.0}, float("nan"))
        assert model.n_missing == 1


def test_an_array_with_a_hole_is_not_usable():
    from dense_armor.roles._util import not_usable

    assert not_usable(np.array([1.0, np.nan])) and not_usable(None) and not_usable({"a": np.inf})
    assert not not_usable({"a": "red", "b": 2}) and not not_usable(np.array([1, 2]))
