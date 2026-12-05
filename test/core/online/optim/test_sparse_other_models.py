"""``sparse=True`` of the linear regression, FwFM and HOFM gives the dense results."""

import copy
import pickle

import numpy as np
import pytest

from dense_armor.core.online.facto.fwfm import FwFMClassifier, FwFMRegressor
from dense_armor.core.online.facto.hofm import HOFMClassifier, HOFMRegressor
from dense_armor.core.online.linear.glm import LinearRegression
from dense_armor.core.online.optim import (
    SGD,
    AdaGrad,
    Adam,
    FTRLProximal,
    PerCoordinateFTRL,
)

KEYS = [f"h{i}" for i in range(120)]
FIELDS = {k: f"f{i % 4}" for i, k in enumerate(KEYS)}
OPTIMIZERS = {
    "ftrl": lambda: FTRLProximal(alpha=0.3, l1=0.01, l2=0.1),
    "adagrad": lambda: AdaGrad(lr=0.1),
    "sgd": lambda: SGD(lr=0.02),
    "percoord": lambda: PerCoordinateFTRL(alpha=0.2, l2=0.1),
}
MODELS = {
    "linear": lambda o, **kw: LinearRegression(o, feature_keys=KEYS, **kw),
    "fwfm": lambda o, **kw: FwFMClassifier(o, FIELDS, k=3, feature_keys=KEYS, **kw),
    "fwfm_r": lambda o, **kw: FwFMRegressor(o, FIELDS, k=3, feature_keys=KEYS, **kw),
    "hofm": lambda o, **kw: HOFMClassifier(o, m=3, k=2, feature_keys=KEYS, **kw),
    "hofm_r": lambda o, **kw: HOFMRegressor(o, m=3, k=2, feature_keys=KEYS, **kw),
}


def _stream(n):
    rng = np.random.default_rng(0)
    for i in range(n):
        x = {
            KEYS[j]: float(rng.choice([1.0, -0.5, 0.5, 0.0])) for j in rng.choice(30, 5)
        }
        x["unknown"] = 2.0
        if i % 19 == 4:
            x = {"unknown": 1.0, KEYS[0]: 0.0}
        if i % 23 == 7:
            x[KEYS[1]] = float("nan")
        yield x, int(rng.random() < 0.4)


def _out(model, x):
    if hasattr(model, "predict_proba_one"):
        return model.predict_proba_one(x).get(1, 0.5)
    return model.predict_one(x)


def _parameters(model):
    return model._w if isinstance(model, LinearRegression) else model._theta


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("kind", MODELS)
def test_same_predictions_and_parameters(kind, optimizer):
    dense = MODELS[kind](OPTIMIZERS[optimizer](), sparse=False)
    sparse = MODELS[kind](OPTIMIZERS[optimizer]())
    assert sparse.is_sparse and not dense.is_sparse
    for i, (x, y) in enumerate(_stream(80)):
        clean = {k: v for k, v in x.items() if np.isfinite(v)}
        assert _out(sparse, clean) == pytest.approx(_out(dense, clean), abs=1e-4)
        dense.learn_one(x, y)
        sparse.learn_one(x, y)
        if i == 30:
            sparse = pickle.loads(pickle.dumps(sparse))
        if i == 55:
            sparse = copy.deepcopy(sparse)
    assert sparse.n_missing == dense.n_missing
    np.testing.assert_allclose(_parameters(sparse), _parameters(dense), atol=1e-4)
    assert _parameters(sparse).dtype == _parameters(dense).dtype


@pytest.mark.parametrize("kind", MODELS)
def test_it_is_dense_where_it_cannot_be_sparse_and_old_states_load(kind):
    model = MODELS[kind](Adam())
    assert not model.is_sparse
    model.learn_one({"h1": 1.0}, 1)
    name = "_w" if kind == "linear" else "_theta"
    old = {
        k: v
        for k, v in vars(model).items()
        if k not in ("_store", "_stale", "sparse", "_sparse")
    }
    old[name] = getattr(model, name)
    other = type(model).__new__(type(model))
    other.__setstate__(old)
    assert not other.is_sparse
    assert _out(other, {"h1": 1.0}) == _out(model, {"h1": 1.0})
