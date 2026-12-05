"""#572: ``compile=True`` on the online networks."""

import copy
import pickle

import jax
import numpy as np
import pytest

from dense_armor.core.deep.neural.layers import Dense, Dropout
from dense_armor.core.deep.neural.losses import (
    MSE,
    BCEWithLogits,
    SoftmaxCrossEntropy,
)
from dense_armor.core.deep.neural.online import (
    OnlineNetClassifier,
    OnlineNetRegressor,
)
from dense_armor.core.online.optim import SGD, Adam

KEY = jax.random.PRNGKey(0)
X = np.random.default_rng(0).normal(size=(30, 3))


def _make(kind, compile):
    options = {"weight_decay": 0.01, "clip_norm": 1.0, "compile": compile}
    keys = ("a", "b", "c")
    if kind == "regressor":
        return OnlineNetRegressor(Dense(3, 1, KEY), MSE(), Adam(0.05), keys, **options)
    outputs, loss = (
        (1, BCEWithLogits()) if kind == "bce" else (2, SoftmaxCrossEntropy())
    )
    return OnlineNetClassifier(
        Dense(3, outputs, KEY), loss, SGD(0.1, momentum=0.9), [0, 1], keys, **options
    )


def _run(net, rows):
    for row in rows:
        net.learn_one(dict(zip("abc", map(float, row))), int(row.sum() > 0))
    return [np.asarray(p.value) for p in net.model_.params()]


@pytest.mark.parametrize("kind", ["regressor", "bce", "softmax"])
def test_compiled_matches_eager_and_survives_a_copy(kind):
    eager = _run(_make(kind, False), X)
    net = _make(kind, True)
    _run(net, X[:15])
    saved = copy.deepcopy(net.state_dict())
    for other in (
        pickle.loads(pickle.dumps(net)),
        _make(kind, True).load_state_dict(saved),
    ):
        for got, want in zip(_run(other, X[15:]), eager):
            np.testing.assert_allclose(got, want, atol=1e-4)
    for got, want in zip(_run(net, X[15:]), eager):
        np.testing.assert_allclose(got, want, atol=1e-4)


def test_compile_refuses_a_stateful_layer():
    with pytest.raises(ValueError, match="Dropout"):
        OnlineNetRegressor(Dropout(0.5, KEY), MSE(), SGD(0.1), compile=True)
