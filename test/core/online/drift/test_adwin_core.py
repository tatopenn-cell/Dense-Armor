"""ADWIN with the flat core (the Python version of the compiled code) gives the same results."""

import copy
import pickle
import struct

import numpy as np
import pytest

from dense_armor.core.online.drift import adwin as adwin_module
from dense_armor.core.online.drift._adwin_core import FlatADWIN
from dense_armor.core.online.drift.adwin import ADWIN


def _stream(seed, n=1500):
    r = np.random.default_rng(seed)
    out = list(r.normal(0, 1, n // 3)) + list(r.normal(3, 1, n // 3)) + list(r.normal(0, 2, n - 2 * (n // 3)))
    out[100] = float("nan")
    out[600] = 1e5
    return out


def _fast(monkeypatch, **kw):
    monkeypatch.setattr(adwin_module, "_FAST", True)
    return ADWIN(**kw)


def _plain(monkeypatch, **kw):
    monkeypatch.setattr(adwin_module, "_FAST", False)
    return ADWIN(**kw)


def _bits(v):
    return struct.pack("d", float(v))


@pytest.mark.parametrize("max_window", [None, 200, 64])
@pytest.mark.parametrize("clock", [1, 5])
@pytest.mark.parametrize("reset", [True, False])
def test_the_flat_core_gives_the_same_flags_and_state(monkeypatch, max_window, clock, reset):
    kw = dict(max_window=max_window, clock=clock, reset_on_drift=reset)
    ref = _plain(monkeypatch, **kw)
    fast = _fast(monkeypatch, **kw)
    assert fast._core is not None and ref._core is None
    for x in _stream(1):
        ref.update(x)
        fast.update(x)
        assert ref.drift_detected == fast.drift_detected
        assert ref.n_missing == fast.n_missing
    state = fast._core.state()
    assert state[0] == ref._n
    assert _bits(state[1]) == _bits(ref._total)
    assert _bits(state[2]) == _bits(ref._variance())


def test_the_flat_core_survives_a_copy_a_pickle_and_the_state_dict(monkeypatch):
    fast = _fast(monkeypatch)
    for x in _stream(2)[:700]:
        fast.update(x)
    for twin in (copy.deepcopy(fast), pickle.loads(pickle.dumps(fast))):
        assert twin._core.state() == fast._core.state()
    fresh = _fast(monkeypatch)
    fresh.load_state_dict(fast.state_dict())
    assert fresh._core.state() == fast._core.state()
    rest = _stream(2)[700:]
    twin = copy.deepcopy(fast)
    for x in rest:
        fast.update(x)
        twin.update(x)
        assert fast.drift_detected == twin.drift_detected


def test_reset_empties_the_flat_core(monkeypatch):
    fast = _fast(monkeypatch)
    for x in _stream(3)[:500]:
        fast.update(x)
    fast._reset()
    assert fast._core.state()[0] == 0
    assert fast.n_missing == 0
    assert fast.drift_detected is False


def test_the_flat_core_alone_rejects_a_non_number():
    with pytest.raises(TypeError):
        FlatADWIN().update("a")


def test_two_flat_cores_with_the_same_state_are_equal():
    a = FlatADWIN()
    b = FlatADWIN()
    for x in _stream(4)[:300]:
        a.update(x)
        b.update(x)
    assert a == b
    assert a == pickle.loads(pickle.dumps(a))
    b.update(7.0)
    assert a != b
    assert a != 3


def test_a_window_longer_than_the_32_bit_products_gives_the_same_state(monkeypatch):
    values = np.random.default_rng(5).normal(0.0, 1.0, 150_000)
    ref = _plain(monkeypatch, clock=1000)
    fast = _fast(monkeypatch, clock=1000)
    for x in values:
        ref.update(float(x))
        fast.update(float(x))
        assert ref.drift_detected == fast.drift_detected
    state = fast._core.state()
    assert state[0] == ref._n
    assert state[0] > 100_000
    assert _bits(state[1]) == _bits(ref._total)
    assert _bits(state[2]) == _bits(ref._variance())
