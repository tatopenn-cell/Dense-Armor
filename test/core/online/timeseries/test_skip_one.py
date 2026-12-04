"""A skipped step moves time without using the measurement."""

import numpy as np
import pytest

from dense_armor.core.online.timeseries.ar import OnlineAR, OnlineVAR
from dense_armor.core.online.timeseries.kalman import InnovationAdaptiveKalman, KalmanFilter, VBAdaptiveKalman
from dense_armor.roles import AnomalyDetector, AnomalyGate, Protected

F = np.array([[1.0, 1.0], [0.0, 1.0]])
H = np.array([[1.0, 0.0]])


@pytest.mark.parametrize("cls", [KalmanFilter, VBAdaptiveKalman, InnovationAdaptiveKalman])
def test_a_filter_only_predicts_on_a_skipped_step(cls):
    k = cls(F=F, H=H, Q=0.01 * np.eye(2), R=0.1 * np.eye(1))
    for t in range(30):
        k.learn_one(np.array([float(t)]))
    x, p = k._x.copy(), k._P.copy()
    k.skip_one({"z": 1e9})
    assert np.allclose(k._x, F @ x)
    assert np.trace(k._P) > np.trace(p)


def _sine(model, n=60):
    for t in range(n):
        model.learn_one({"v": float(np.sin(t / 3))})
    return model


def test_the_lags_move_and_there_is_no_forecast_until_the_gap_is_gone():
    m = _sine(OnlineAR(order=3, feature="v"))
    coef = m.coef_.copy()
    m.skip_one()
    for step in range(3):
        assert m.predict_one({}) is None
        assert np.isnan(m.transform_one({"v": 0.1})["residual"])
        m.learn_one({"v": 0.1 * step})
        assert np.array_equal(m.coef_, coef)
    assert np.isfinite(m.predict_one({}))


def test_a_value_that_is_not_finite_moves_the_lags_too():
    m = _sine(OnlineAR(order=2, feature="v"))
    last = float(m._hist[-1])
    m.learn_one({"v": float("nan")})
    assert m.n_missing == 1
    assert float(m._hist[0]) == pytest.approx(last)
    assert m.predict_one({}) is None


def test_the_vector_model_does_the_same():
    m = OnlineVAR(order=2)
    for t in range(40):
        m.learn_one({"a": float(np.sin(t / 3)), "b": float(np.cos(t / 3))})
    m.skip_one()
    assert m.predict_one({}) is None
    assert all(np.isnan(v) for v in m.transform_one({"a": 0.0, "b": 1.0}).values())
    m.learn_one({"a": 0.0, "b": 1.0})
    m.learn_one({"a": 0.1, "b": 0.9})
    assert set(m.predict_one({})) == {"a", "b"}


class _Big(AnomalyDetector):
    def learn_one(self, x, t=None):
        return self

    def score_one(self, x, t=None):
        return abs(float(x["v"]))


def test_protected_calls_skip_one_and_keeps_the_last_good_forecast():
    m = _sine(OnlineAR(order=2, feature="v"))
    p = Protected(m, AnomalyGate(_Big(), threshold=10.0))
    p.learn_one({"v": 0.2})
    good = p.predict_one({"v": 0.2})
    coef = m.coef_.copy()
    p.learn_one({"v": 1e6})
    assert np.isnan(m._hist[-1])
    assert np.array_equal(m.coef_, coef)
    p.predict_one({"v": 0.2})
    assert p.predict_one({"v": 1e6}) == good


@pytest.mark.parametrize("cls", [OnlineAR, OnlineVAR])
def test_a_skipped_step_before_the_first_sample_does_nothing(cls):
    m = cls(order=2)
    m.skip_one()
    assert m._hist is None
