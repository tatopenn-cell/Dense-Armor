import math

import numpy as np

from dense_armor.core.online.drift.adwin import ADWIN


def _step(seed=0, shift=4.0):
    r = np.random.default_rng(seed)
    return np.concatenate([r.normal(0, 1, 300), r.normal(shift, 1, 300)])


def _flags(det, x):
    return [i for i, v in enumerate(x) if det.update(float(v)).drift_detected]


def test_reset_on_drift_is_the_default():
    assert ADWIN().reset_on_drift is True


def test_one_step_gives_one_flag_by_default():
    for seed in range(5):
        f = _flags(ADWIN(), _step(seed))
        assert len(f) == 1
        assert 300 <= f[0] < 330


def test_without_reset_the_step_gives_a_burst_that_starts_at_the_same_value():
    x = _step(0)
    on = _flags(ADWIN(), x)
    off = _flags(ADWIN(reset_on_drift=False), x)
    assert off[0] == on[0]
    assert len(off) > 1


def test_the_flag_is_visible_on_the_update_that_resets_the_window():
    det = ADWIN()
    for i, v in enumerate(_step(0)):
        det.update(float(v))
        if det.drift_detected:
            assert det._n == 0
            break
    else:
        raise AssertionError("no flag")


def test_the_missing_count_survives_the_reset():
    det = ADWIN()
    for _ in range(3):
        det.update(math.nan)
    _flags(det, _step(0))
    assert det.n_missing == 3


def test_the_detector_sees_a_second_step_after_the_reset():
    r = np.random.default_rng(1)
    x = np.concatenate([r.normal(0, 1, 300), r.normal(4, 1, 300), r.normal(0, 1, 300)])
    f = _flags(ADWIN(), x)
    assert any(300 <= i < 340 for i in f)
    assert any(600 <= i < 640 for i in f)
