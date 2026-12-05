"""``recurrent_init`` and ``forget_bias`` of the recurrent layers."""

import jax
import numpy as np
import pytest

from dense_armor.core.deep.neural.layers.init import orthogonal, xavier_normal
from dense_armor.core.deep.neural.layers.recurrent import GRU, LSTM, RNN

KEY = jax.random.PRNGKey(0)
RECURRENT = {RNN: ("U",), GRU: ("U_r", "U_z", "U"), LSTM: ("R_z", "R_i", "R_f", "R_o")}
SPLITS = {RNN: (2, (1,)), GRU: (9, (3, 4, 5)), LSTM: (8, (4, 5, 6, 7))}


@pytest.mark.parametrize("cls", RECURRENT)
def test_the_default_draws_what_it_drew_before(cls):
    layer = cls(5, 7, KEY)
    total, used = SPLITS[cls]
    keys = jax.random.split(KEY, total)
    for name, i in zip(RECURRENT[cls], used):
        np.testing.assert_array_equal(
            getattr(layer, name).value, xavier_normal(keys[i], (7, 7))
        )


@pytest.mark.parametrize("cls", RECURRENT)
def test_recurrent_init_sets_the_recurrent_matrices_only(cls):
    plain = cls(5, 7, KEY)
    layer = cls(5, 7, KEY, recurrent_init=orthogonal)
    for p, q, name in zip(layer.params(), plain.params(), range(99)):
        if any(p is getattr(layer, n) for n in RECURRENT[cls]):
            m = np.asarray(p.value)
            np.testing.assert_allclose(m.T @ m, np.eye(7), atol=1e-5)
        else:
            np.testing.assert_array_equal(p.value, q.value)
    assert layer.forward(np.ones((4, 5), np.float32)).shape == (4, 7)


def test_forget_bias():
    assert np.all(np.asarray(LSTM(3, 4, KEY).b_f.value) == 0.0)
    layer = LSTM(3, 4, KEY, forget_bias=1.0)
    assert np.all(np.asarray(layer.b_f.value) == 1.0)
    assert np.all(np.asarray(layer.b_i.value) == 0.0)
