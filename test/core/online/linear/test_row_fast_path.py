import math

import numpy as np
import pytest

from dense_armor._dtype import as_default_array, get_default_dtype, set_default_dtype
from dense_armor.core.online.linear.glm import LinearRegression, LogisticRegression, _as_float
from dense_armor.core.online.optim import SGD


def _reference_row(model, x):
    keys = model._keys if model._keys is not None else sorted(x)
    xv = as_default_array([_as_float(x.get(k, 0.0)) for k in keys])
    if model.intercept:
        return np.concatenate([[1.0], xv])
    return xv


SAMPLES = [
    {"a": 1.0, "b": -2.5, "c": 0.125},
    {"a": 1.0},
    {"a": 1e39, "b": 1.0, "c": 2.0},
    {"a": -1e39, "b": 1.0, "c": 2.0},
    {"a": 3.4028235e38, "b": 1.0, "c": 2.0},
    {"a": float("nan"), "b": 1.0, "c": 2.0},
    {"a": float("inf"), "b": 1.0, "c": 2.0},
    {"a": None, "b": "x", "c": 2.0},
    {"a": 0.1, "b": 1e-45, "c": 1e-300},
]


@pytest.mark.parametrize("cls", [LinearRegression, LogisticRegression])
@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_the_row_is_the_same_array_as_before(cls, intercept, dtype):
    old = get_default_dtype()
    set_default_dtype(dtype)
    try:
        m = cls(optimizer=SGD(lr=0.01), intercept=intercept, feature_keys=["a", "b", "c"])
        for x in SAMPLES:
            got = m._row(x)
            ref = _reference_row(m, x)
            assert got.dtype == ref.dtype
            assert got.tobytes() == ref.tobytes() or (
                np.array_equal(got, ref, equal_nan=True)
            )
    finally:
        set_default_dtype(old)


def test_the_weights_after_a_stream_are_the_same_as_with_the_reference_row():
    rng = np.random.default_rng(0)
    xs = [{"a": float(v[0]), "b": float(v[1])} for v in rng.normal(size=(300, 2))]
    ys = [x["a"] - 2 * x["b"] for x in xs]
    m = LinearRegression(optimizer=SGD(lr=0.01))
    for x, y in zip(xs, ys):
        m.learn_one(x, y)
    ref = LinearRegression(optimizer=SGD(lr=0.01))
    ref._row = lambda x, r=ref: _reference_row(r, x)
    for x, y in zip(xs, ys):
        ref.learn_one(x, y)
    assert m._w.tobytes() == ref._w.tobytes()
    assert not any(math.isnan(w) for w in m._w)
