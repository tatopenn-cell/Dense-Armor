"""ADWIN with ``max_window=None``: the window is cut only when a change is found."""

import numpy as np
import pytest

from dense_armor.core.online.drift import adwin as adwin_module
from dense_armor.core.online.drift.adwin import ADWIN


@pytest.fixture(autouse=True)
def _python_window(monkeypatch):
    """These tests read the buckets of the Python window; the compiled core is checked by test_adwin_core."""
    monkeypatch.setattr(adwin_module, "_FAST", False)


def _feed(det, values):
    flags = []
    for i, v in enumerate(values):
        det.update(float(v))
        if det.drift_detected:
            flags.append(i)
    return flags


def test_a_window_of_200_is_bounded_and_the_default_is_not():
    values = np.random.default_rng(0).normal(0.0, 1.0, 3000)
    bounded = ADWIN(max_window=200)
    free = ADWIN()
    _feed(bounded, values)
    _feed(free, values)
    assert bounded._n <= 200
    assert free._n > 1000


def test_the_unbounded_window_keeps_its_buckets_logarithmic():
    det = ADWIN(max_window=None)
    _feed(det, np.random.default_rng(1).normal(0.0, 1.0, 20000))
    assert sum(len(level) for level in det._buckets) < 120


def test_max_window_too_small_still_raises():
    with pytest.raises(ValueError):
        ADWIN(max_window=4, min_sub=2)


def test_default_sees_a_step_in_noisy_data():
    rng = np.random.default_rng(0)
    stream = np.r_[rng.normal(0, 2.5, 500), rng.normal(3, 2.5, 500)]
    det = ADWIN()
    assert det.max_window is None
    alarms = []
    for i, v in enumerate(stream):
        det.update(float(v))
        if det.drift_detected:
            alarms.append(i)
    assert alarms and alarms[0] >= 500


def test_extreme_spikes_before_a_step_do_not_hide_it():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 1, 500), rng.normal(0, 1, 500), rng.normal(4, 2.5, 500)]
    x[[100, 250, 400]] = [25.0, -30.0, 40.0]
    det = ADWIN()
    alarms = _feed(det, x)
    assert alarms and alarms[0] >= 1000


def test_the_threshold_does_not_depend_on_the_scale_or_the_offset():
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(0, 1, 300), rng.normal(4, 1, 300)]
    first = [
        _feed(ADWIN(), x * scale + offset)[0]
        for scale, offset in ((1.0, 0.0), (1e-4, 0.0), (1e6, 0.0), (1.0, 1e9))
    ]
    assert len(set(first)) == 1


def test_bucket_variance_equals_the_variance_of_the_window():
    rng = np.random.default_rng(2)
    x = rng.normal(100.0, 3.0, 500)
    det = ADWIN()
    _feed(det, x)
    window = x[len(x) - det._n :]
    assert det._variance() == pytest.approx(float(np.var(window)), rel=1e-9)
