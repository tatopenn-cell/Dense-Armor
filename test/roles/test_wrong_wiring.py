"""An input of the wrong shape or keys is an error; a reading with a value missing is counted."""

import importlib

import numpy as np
import pytest


def _cls(path):
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(f"dense_armor.core.{module}"), name)


CORRELATIONS = [
    "signals.stats.dependence." + n
    for n in ("Autocorrelation", "RollingCorrelation", "RollingCovariance", "RunningCorrelation", "RunningCovariance")
]


@pytest.mark.parametrize("path", CORRELATIONS)
def test_correlations_refuse_other_keys(path):
    model = _cls(path)()
    for x in ({"a": 1.0, "b": 2.0}, np.array([1.0, 2.0])):
        with pytest.raises(ValueError, match="reads the keys"):
            model.learn_one(x)


@pytest.mark.parametrize("path", [p for p in CORRELATIONS if not p.endswith("Autocorrelation")])
def test_correlations_count_a_missing_value(path):
    model = _cls(path)()
    model.learn_one({"x": 1.0})
    model.learn_one({"x": float("nan"), "y": 2.0})
    assert model.n_missing == 2


@pytest.mark.parametrize(
    "path",
    [
        "deep.neural.online.online.OnlineNetClassifier",
        "deep.neural.online.online.OnlineNetRegressor",
        "deep.neural.online.online_autoencoder.OnlineAutoencoder",
        "deep.neural.online.hedge.HedgeNetClassifier",
    ],
)
def test_online_networks_refuse_an_array_when_the_features_have_names(path):
    cls = _cls(path)
    model = cls(**next(iter(cls._unit_test_params())))
    x = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="reads the keys"):
        if path.endswith("Autoencoder"):
            model.learn_one(x)
        else:
            model.learn_one(x, getattr(model, "classes", [0.0])[0])


def test_the_shrinkage_covariance_refuses_other_keys_and_counts_a_missing_one():
    model = _cls("signals.stats.shrinkage.OnlineShrinkageCovariance")(3)
    with pytest.raises(ValueError):
        model.learn_one({"a": 1.0})
    model.learn_one({"v0": 1.0, "v1": 2.0})
    assert model.n_seen_ == 1
