"""#587: per-coordinate FTRL-Proximal, McMahan and others (2013), Algorithm 1."""

import copy
import pickle

import jax.numpy as jnp
import numpy as np
import pytest

from dense_armor.core.online.facto.fm import FMClassifier, FMRegressor
from dense_armor.core.online.linear.glm import LogisticRegression
from dense_armor.core.online.optim import PerCoordinateFTRL


def test_one_step_by_hand():
    opt = PerCoordinateFTRL(alpha=0.5, beta=1.0, l1=0.5, l2=1.0)
    w = opt.step(np.zeros(3), np.array([2.0, 0.4, 0.0]))
    # z = g, n = g^2; |z| <= l1 gives 0; else -(2 - 0.5) / ((1 + 2) / 0.5 + 1)
    np.testing.assert_allclose(w, [-1.5 / 7.0, 0.0, 0.0])


def test_without_penalties_it_is_gradient_descent_with_its_rate():
    rng = np.random.default_rng(0)
    opt = PerCoordinateFTRL(alpha=0.3, beta=1.0)
    w, v, n = np.zeros(5), np.zeros(5), np.zeros(5)
    for _ in range(500):
        g = rng.normal(size=5) * (rng.random(5) < 0.4)
        w = opt.step(w, g)
        n += g * g
        v = v - 0.3 / (1.0 + np.sqrt(n)) * g
        np.testing.assert_allclose(w, v, atol=1e-12)


def test_pure_form_matches_the_object():
    rng = np.random.default_rng(1)
    opt = PerCoordinateFTRL(alpha=0.5, beta=1.0, l1=0.1, l2=0.2)
    w = np.zeros(4, dtype=np.float32)
    state, pure = opt.init_state(4), jnp.zeros(4)
    for _ in range(50):
        g = rng.normal(size=4).astype(np.float32)
        w = opt.step(w, g)
        state, pure = opt.update(state, pure, jnp.asarray(g))
    np.testing.assert_allclose(np.asarray(pure), w, atol=1e-5)


@pytest.mark.parametrize("l1", [0.0, 0.3])
@pytest.mark.parametrize("kind", [LogisticRegression, FMClassifier, FMRegressor])
def test_sparse_and_dense_give_the_same(kind, l1):
    keys = [f"h{i}" for i in range(200)]
    extra = {} if kind is LogisticRegression else {"k": 3, "init_scale": 0.1}
    dense, sparse = (
        kind(
            PerCoordinateFTRL(alpha=0.3, l1=l1, l2=0.1),
            feature_keys=keys,
            sparse=s,
            **extra,
        )
        for s in (False, True)
    )
    assert sparse.is_sparse and not dense.is_sparse
    rng = np.random.default_rng(0)
    for i in range(200):
        x = {keys[j]: float(rng.choice([1.0, -0.5, 2.0])) for j in rng.choice(50, 5)}
        y = int(rng.random() < 0.3)
        if i:
            if kind is FMRegressor:
                assert sparse.predict_one(x) == pytest.approx(
                    dense.predict_one(x), abs=1e-5
                )
            else:
                assert sparse.predict_proba_one(x)[1] == pytest.approx(
                    dense.predict_proba_one(x)[1], abs=1e-5
                )
        dense.learn_one(x, y)
        sparse.learn_one(x, y)
        if i == 90:
            sparse = pickle.loads(pickle.dumps(sparse))
        if i == 130:
            sparse = copy.deepcopy(sparse)
    name = "_w" if kind is LogisticRegression else "_theta"
    np.testing.assert_allclose(getattr(sparse, name), getattr(dense, name), atol=1e-5)


@pytest.mark.parametrize("seed", range(3))
def test_factorization_machine_learns_an_interaction(seed):
    m = FMClassifier(
        PerCoordinateFTRL(alpha=0.1),
        k=4,
        feature_keys=[f"h{i}" for i in range(8)],
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    for _ in range(2000):
        a, b = int(rng.integers(2)), int(rng.integers(2))
        m.learn_one({"h0": 2.0 * a - 1.0, "h1": 2.0 * b - 1.0}, int(a == b))
    same = m.predict_proba_one({"h0": 1.0, "h1": 1.0})[1]
    other = m.predict_proba_one({"h0": 1.0, "h1": -1.0})[1]
    assert same > 0.95 and other < 0.05


def test_l1_gives_zero_weights():
    rng = np.random.default_rng(0)
    keys = [f"h{i}" for i in range(20)]
    zeros = []
    for l1 in (0.0, 5.0):
        m = LogisticRegression(PerCoordinateFTRL(alpha=0.5, l1=l1), feature_keys=keys)
        for _ in range(800):
            x = {k: float(rng.integers(2)) for k in keys}
            m.learn_one(x, int(x["h0"] or x["h1"]))
        zeros.append(int(np.sum(m._w == 0.0)))
        assert (
            abs(m._w[1]) > 0.0 and abs(m._w[2]) > 0.0
        )  # h0 and h1, the ones that count
    assert zeros[0] == 0 and zeros[1] > 0


@pytest.mark.parametrize(
    "kw", [{"alpha": 0.0}, {"beta": -1.0}, {"l1": -1.0}, {"l2": -1.0}]
)
def test_bad_parameters(kw):
    with pytest.raises(ValueError):
        PerCoordinateFTRL(**kw)


def test_equality_and_repr():
    a = PerCoordinateFTRL(alpha=0.2, beta=0.5, l1=0.1, l2=0.3)
    b = PerCoordinateFTRL(alpha=0.2, beta=0.5, l1=0.1, l2=0.3)
    a.step(np.zeros(2), np.ones(2))
    assert a == b and a != PerCoordinateFTRL(alpha=0.3) and a != "a"
    assert repr(a) == "PerCoordinateFTRL(alpha=0.2, beta=0.5, l1=0.1, l2=0.3)"
