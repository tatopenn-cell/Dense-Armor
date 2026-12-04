"""OnlineVAR stays finite whatever the scale of the channels."""

import numpy as np
import pytest

from dense_armor.core.online.timeseries.ar import OnlineVAR


def _run(model, scale, n=600, seed=0):
    r = np.random.default_rng(seed)
    for v in r.uniform(0.0, 1.0, (n, 2)) * scale:
        model.learn_one({"a": float(v[0]), "b": float(v[1])})
    return model


@pytest.mark.parametrize("scale", [4.0, 100.0, 1e4])
@pytest.mark.parametrize("order", [1, 3])
def test_the_coefficients_stay_finite(scale, order):
    m = _run(OnlineVAR(order=order), scale)
    assert np.isfinite(m._a).all()
    p = m.predict_one({"a": 0.0, "b": 0.0})
    assert all(np.isfinite(v) and abs(v) < 10 * scale for v in p.values())


def test_on_small_data_the_step_is_the_one_before():
    m = OnlineVAR(order=1, alpha=0.1)
    ref_phi = np.zeros((2, 2))
    ref_r = np.zeros((2, 2))
    ref_a = np.zeros((2, 2))
    hist = np.zeros(2)
    r = np.random.default_rng(1)
    for t, v in enumerate(r.uniform(-0.3, 0.3, (200, 2)).astype(np.float32)):
        m.learn_one({"a": float(v[0]), "b": float(v[1])})
        ref_phi = ref_phi + np.outer(hist, hist)
        ref_r = ref_r + np.outer(v, hist)
        ref_a = ref_a - 0.1 / (1.0 + t) * (ref_a @ ref_phi.T - ref_r)
        hist = v
    assert np.allclose(m._a, ref_a, rtol=1e-5, atol=1e-7)
