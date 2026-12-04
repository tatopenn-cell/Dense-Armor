"""The linear models learn the features as they appear in the stream."""

import pickle

import numpy as np
import pytest

from dense_armor.core.online.linear.glm import LinearRegression, LogisticRegression
from dense_armor.core.online.optim import SGD, Adam
from dense_armor.core.online.optim.adagrad import AdaGrad
from dense_armor.core.online.optim.ftrl import FTRLProximal
from dense_armor.core.online.optim.newton import OnlineNewtonStep
from dense_armor.core.online.optim.rmsprop import RMSProp

OPTIMIZERS = [SGD(lr=0.01), Adam(lr=0.01)]


def _sparse(n, seed=0):
    r = np.random.default_rng(seed)
    w = np.array([2.0, -1.0, 3.0, 0.5, -2.0, 1.0])
    for _ in range(n):
        on = sorted(r.choice(6, 2, replace=False))
        x = {f"f{i}": float(r.normal()) for i in on}
        yield x, float(sum(w[int(k[1:])] * v for k, v in x.items()))


@pytest.mark.parametrize("cls", [LinearRegression, LogisticRegression])
def test_a_feature_that_appears_later_gets_a_weight(cls):
    m = cls(SGD(lr=0.1))
    m.learn_one({"a": 1.0}, 1)
    m.learn_one({"a": 1.0, "b": 2.0}, 0)
    assert m._keys == ["a", "b"]
    assert m._w.size == 3
    assert m._w[2] != 0.0


def test_a_sparse_stream_is_learned_with_every_feature():
    m = LinearRegression(SGD(lr=0.05))
    errors = []
    for x, y in _sparse(6000):
        errors.append(abs(m.predict_one(x) - y))
        m.learn_one(x, y)
    assert len(m._keys) == 6
    assert np.mean(errors[-500:]) < 0.2


def test_given_features_stay_fixed():
    m = LinearRegression(SGD(lr=0.1), feature_keys=["a"])
    m.learn_one({"a": 1.0, "b": 2.0}, 1.0)
    m.learn_one({"b": 2.0, "c": 1.0}, 1.0)
    assert m._w.size == 2


def test_a_new_feature_that_is_not_finite_waits():
    m = LinearRegression(SGD(lr=0.1))
    m.learn_one({"a": 1.0}, 1.0)
    m.learn_one({"a": 1.0, "b": float("nan")}, 1.0)
    assert m._keys == ["a"] and m.n_missing == 0
    m.learn_one({"a": 1.0, "b": 3.0}, 1.0)
    assert m._keys == ["a", "b"]


@pytest.mark.parametrize(
    "make", [lambda: SGD(lr=0.01), lambda: Adam(lr=0.01), AdaGrad, RMSProp, FTRLProximal, OnlineNewtonStep]
)
def test_every_optimizer_grows_with_the_weights(make):
    try:
        m = LinearRegression(make())
    except TypeError:
        pytest.skip("needs arguments")
    for x, y in _sparse(200):
        m.learn_one(x, y)
    assert m._w.size == len(m._keys) + 1
    assert np.isfinite(m._w).all()
    assert pickle.loads(pickle.dumps(m)).predict_one({"f0": 1.0}) == m.predict_one({"f0": 1.0})


@pytest.mark.parametrize("make", [lambda: SGD(lr=0.01), lambda: Adam(lr=0.01)])
def test_a_feature_from_the_start_is_learned_as_before(make):
    stream = [({"a": float(v), "b": float(-v)}, float(v)) for v in np.random.default_rng(1).normal(size=200)]
    free, fixed = LinearRegression(make()), LinearRegression(make(), feature_keys=["a", "b"])
    for x, y in stream:
        free.learn_one(x, y)
        fixed.learn_one(x, y)
    assert free._w.tobytes() == fixed._w.tobytes()
