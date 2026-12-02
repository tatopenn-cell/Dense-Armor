"""The batch classes stop at once with a clear error; the online ones never raise."""

import warnings

import numpy as np
import pytest

from dense_armor.ml.base import NotFittedError
from dense_armor.ml.linear import LinearRegression, LogisticRegression
from dense_armor.ml.neighbors import KNNClassifier
from dense_armor.ml.preprocessing import StandardScaler
from dense_armor.ml.proba import Gaussian


def _table(n=40, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, (n, d))
    return X, (X[:, 0] > 0).astype(int), X @ np.arange(1.0, d + 1.0)


@pytest.mark.parametrize("cls,method", [
    (LinearRegression, "predict"), (LogisticRegression, "predict"),
    (LogisticRegression, "predict_proba"), (KNNClassifier, "predict"),
    (StandardScaler, "transform")])
def test_a_class_that_is_not_fitted_raises_a_clear_error(cls, method):
    X, _, _ = _table()
    with pytest.raises(NotFittedError, match=f"{cls.__name__} is not fitted: call fit before {method}"):
        getattr(cls(), method)(X)


def test_the_error_is_a_value_error_and_an_attribute_error_and_the_one_of_sklearn():
    X, _, _ = _table()
    try:
        LinearRegression().predict(X)
    except Exception as e:
        assert isinstance(e, ValueError) and isinstance(e, AttributeError)
        sk = pytest.importorskip("sklearn.exceptions")
        assert isinstance(e, sk.NotFittedError)


def test_fit_sets_the_number_of_features_and_another_number_is_refused():
    X, y, t = _table()
    m = LinearRegression().fit(X, t)
    assert m.n_features_in_ == 3 and m.predict(X).shape == (40,)
    with pytest.raises(ValueError, match="X has 2 features, but LinearRegression is expecting 3 features as input"):
        m.predict(X[:, :2])
    s = StandardScaler().fit(X)
    with pytest.raises(ValueError, match="expecting 3 features"):
        s.transform(X[:, :2])
    m.fit(X[:, :2], t)
    assert m.n_features_in_ == 2 and m.predict(X[:, :2]).shape == (40,)


def test_a_class_restored_from_its_state_is_fitted():
    X, _, t = _table()
    a = LinearRegression().fit(X, t)
    b = LinearRegression()
    b.coef_, b.intercept_ = a.coef_, a.intercept_
    assert np.allclose(b.predict(X), a.predict(X))


def test_dropped_non_finite_values_are_counted_and_warned_about():
    x = np.r_[np.random.default_rng(0).normal(0.0, 1.0, 30), np.nan]
    with pytest.warns(UserWarning, match="1 non-finite value"):
        g = Gaussian().fit(x)
    assert g.n_missing_ == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Gaussian().fit(x[:30])
