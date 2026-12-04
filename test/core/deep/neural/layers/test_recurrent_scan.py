"""Under jax.jit the recurrent layers run one scanned step and give the eager results."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dense_armor.core.deep.neural.layers.recurrent import GRU, LSTM, RNN

MAKE = {
    "rnn": lambda k: RNN(3, 5, k),
    "relu": lambda k: RNN(3, 5, k, activation="relu"),
    "gru": lambda k: GRU(3, 5, k),
    "lstm": lambda k: LSTM(3, 5, k),
    "lstm_no_peepholes": lambda k: LSTM(3, 5, k, peepholes=False),
}


def _jitted(layer):
    params = layer.params()

    def f(values, x, g):
        for p, v in zip(params, values):
            p.value, p.grad = v, jnp.zeros_like(v)
        y = layer.forward(x)
        dx = layer.backward(g)
        return y, dx, [p.grad for p in params]

    return jax.jit(f), [p.value for p in params]


@pytest.mark.parametrize("name", list(MAKE))
def test_jit_gives_the_eager_outputs_and_gradients(name):
    r = np.random.default_rng(0)
    x = jnp.asarray(r.normal(size=(2, 7, 3)), jnp.float32)
    g = jnp.asarray(r.normal(size=(2, 7, 5)), jnp.float32)
    eager = MAKE[name](jax.random.PRNGKey(0))
    y = eager.forward(x)
    dx = eager.backward(g)
    other = MAKE[name](jax.random.PRNGKey(0))
    run, values = _jitted(other)
    yj, dxj, grads = run(values, x, g)
    np.testing.assert_allclose(yj, y, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dxj, dx, rtol=1e-4, atol=1e-5)
    for a, p in zip(grads, eager.params()):
        np.testing.assert_allclose(a, p.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", list(MAKE))
def test_the_traced_program_does_not_grow_with_the_sequence(name):
    def lines(steps):
        layer = MAKE[name](jax.random.PRNGKey(0))
        run, values = _jitted(layer)
        x = jnp.zeros((2, steps, 3))
        g = jnp.zeros((2, steps, 5))
        return run.lower(values, x, g).as_text().count("\n")

    assert lines(32) == lines(4)


def test_outside_jit_the_cache_stays_a_list():
    layer = LSTM(3, 5, jax.random.PRNGKey(0))
    layer.forward(jnp.zeros((2, 6, 3)))
    assert isinstance(layer._cache, list) and len(layer._cache) == 6
