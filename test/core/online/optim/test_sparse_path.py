"""#588: ``sparse=True`` gives the results of the dense path."""

import copy
import pickle

import numpy as np
import pytest

from dense_armor.core.online.facto.fm import FMClassifier, FMRegressor
from dense_armor.core.online.linear.glm import LogisticRegression
from dense_armor.core.online.optim import SGD, AdaGrad, Adam, FTRLProximal

KEYS = [f"h{i}" for i in range(300)]
OPTIMIZERS = {
    "ftrl": lambda: FTRLProximal(alpha=0.5, beta=0.5, l1=0.05, l2=0.1),
    "adagrad": lambda: AdaGrad(lr=0.2),
    "sgd": lambda: SGD(lr=0.1),
}


def _stream(n, regression=False):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        x = {
            KEYS[j]: float(rng.choice([1.0, 2.0, -0.5, 0.0])) for j in rng.choice(40, 6)
        }
        x["unknown"] = 3.0
        y = float(rng.normal()) if regression else int(rng.random() < 0.3)
        if i % 17 == 5:
            x[KEYS[1]] = float("nan")
        rows.append((x, y))
    return rows


def _out(model, x):
    if isinstance(model, FMRegressor):
        return model.predict_one(x)
    return model.predict_proba_one(x).get(1, 0.5)


def _models(kind, optimizer):
    make = OPTIMIZERS[optimizer]
    for sparse in (False, True):
        if kind == "logistic":
            yield LogisticRegression(make(), feature_keys=KEYS, sparse=sparse)
        elif kind == "logistic_no_intercept":
            yield LogisticRegression(
                make(), feature_keys=KEYS, intercept=False, sparse=sparse
            )
        else:
            cls = FMClassifier if kind == "fm" else FMRegressor
            yield cls(make(), k=3, feature_keys=KEYS, sparse=sparse, init_scale=0.1)


def _weights(model):
    return model._w if isinstance(model, LogisticRegression) else model._theta


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize(
    "kind", ["logistic", "logistic_no_intercept", "fm", "fm_regressor"]
)
def test_same_predictions_and_weights(kind, optimizer):
    dense, sparse = _models(kind, optimizer)
    rows = _stream(150, regression=kind == "fm_regressor")
    for i, (x, y) in enumerate(rows):
        if i:
            clean = {k: v for k, v in x.items() if np.isfinite(v)}
            assert _out(sparse, clean) == pytest.approx(_out(dense, clean), abs=1e-5)
        dense.learn_one(x, y)
        sparse.learn_one(x, y)
        if i == 70:
            sparse = pickle.loads(pickle.dumps(sparse))
        if i == 100:
            sparse = copy.deepcopy(sparse)
    assert sparse.n_missing == dense.n_missing > 0
    np.testing.assert_allclose(_weights(sparse), _weights(dense), atol=1e-5)
    assert _weights(sparse).dtype == _weights(dense).dtype


def test_a_state_saved_before_the_sparse_path_still_loads():
    model = next(iter(_models("logistic", "sgd")))
    model.learn_one({"h1": 1.0}, 1)
    old = {
        k: v
        for k, v in vars(model).items()
        if k not in ("_store", "_stale", "sparse", "_sparse", "_index")
    }
    old["_w"] = model._w
    other = LogisticRegression.__new__(LogisticRegression)
    other.__setstate__(old)
    assert other.predict_proba_one({"h1": 1.0}) == model.predict_proba_one({"h1": 1.0})


@pytest.mark.parametrize(
    "make",
    [
        lambda: LogisticRegression(Adam(), feature_keys=KEYS, sparse=True),
        lambda: LogisticRegression(SGD(lr=0.1, momentum=0.9), feature_keys=KEYS),
        lambda: LogisticRegression(SGD(lr=0.1), l2=0.1, feature_keys=KEYS),
        lambda: LogisticRegression(SGD(lr=0.1)),
        lambda: FMClassifier(Adam()),
        lambda: FMClassifier(SGD(lr=0.1), l2=0.1),
        lambda: FMClassifier(SGD(lr=0.1), sparse=False),
    ],
)
def test_where_it_cannot_be_sparse_it_is_dense_and_works(make):
    model = make()
    assert not model.is_sparse
    model.learn_one({"h1": 1.0}, 1)
    assert 0.0 <= model.predict_proba_one({"h1": 1.0})[1] <= 1.0


def test_the_sparse_path_is_the_default():
    assert LogisticRegression(SGD(lr=0.1), feature_keys=KEYS).is_sparse
    assert FMClassifier(FTRLProximal()).is_sparse
    assert FMRegressor(AdaGrad()).is_sparse


@pytest.mark.parametrize("sparse", [True, False])
def test_pickle_adds_no_attribute(sparse):
    for model in (
        LogisticRegression(SGD(lr=0.1), feature_keys=KEYS, sparse=sparse),
        FMClassifier(SGD(lr=0.1), sparse=sparse),
    ):
        model.learn_one({"h1": 1.0}, 1)
        assert set(vars(pickle.loads(pickle.dumps(model)))) == set(vars(model))


def test_a_factorization_machine_saved_before_the_sparse_path_still_loads():
    model = FMClassifier(SGD(lr=0.1), sparse=False)
    model.learn_one({"h1": 1.0}, 1)
    old = {
        k: v
        for k, v in vars(model).items()
        if k not in ("_theta_store", "_stale", "sparse", "_sparse")
    }
    old["_theta"] = model._theta
    other = FMClassifier.__new__(FMClassifier)
    other.__setstate__(old)
    assert not other.is_sparse
    assert other.predict_proba_one({"h1": 1.0}) == model.predict_proba_one({"h1": 1.0})
