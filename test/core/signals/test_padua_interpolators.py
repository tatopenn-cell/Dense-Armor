"""Tests for the Padua interpolators: the points and weights of Caliari, De Marchi, Sommariva and Vianello (2008) in
two variables, and the stack of Padua curves with Leja heights in three."""

import doctest
import pickle

import numpy as np
import pytest

from dense_armor.core.signals import padua as padua_module
from dense_armor.core.signals.padua import Padua2DInterpolator, Padua3DStackInterpolator

BOX2 = (0.0, 2.0, -1.0, 3.0)
BOX3 = (0.0, 1.0, -1.0, 2.0, 0.5, 3.0)


def poly2(n, seed=0):
    """A polynomial of total degree n in two variables, and its exact integral over BOX2."""
    c = np.random.default_rng(seed).normal(size=(n + 1, n + 1))
    c = np.where(np.add.outer(np.arange(n + 1), np.arange(n + 1)) <= n, c, 0.0)
    a1, b1, a2, b2 = BOX2

    def f(x, y):
        return np.einsum(
            "ij,...i,...j->...",
            c,
            np.power.outer(x, np.arange(n + 1)),
            np.power.outer(y, np.arange(n + 1)),
        )

    i = np.arange(n + 1)
    m1 = (b1 ** (i + 1) - a1 ** (i + 1)) / (i + 1)
    m2 = (b2 ** (i + 1) - a2 ** (i + 1)) / (i + 1)
    return f, float(m1 @ c @ m2)


def poly3(n, seed=0):
    """A polynomial of total degree n in three variables, and its exact integral over BOX3."""
    rng = np.random.default_rng(seed)
    idx = [
        (i, j, k)
        for i in range(n + 1)
        for j in range(n + 1 - i)
        for k in range(n + 1 - i - j)
    ]
    c = rng.normal(size=len(idx))
    a1, b1, a2, b2, a3, b3 = BOX3

    def f(x, y, z):
        return sum(ci * x**i * y**j * z**k for ci, (i, j, k) in zip(c, idx))

    def m(i, a, b):
        return (b ** (i + 1) - a ** (i + 1)) / (i + 1)

    exact = sum(
        ci * m(i, a1, b1) * m(j, a2, b2) * m(k, a3, b3) for ci, (i, j, k) in zip(c, idx)
    )
    return f, float(exact)


# ── two variables ─────────────────────────────────────────────────────────────


def test_cosine_sums_match_the_matrix_product():
    rng = np.random.default_rng(1)
    for last in (1, 2, 7, 12):
        g = rng.normal(size=(4, last + 1))
        m = np.cos(np.pi * np.outer(np.arange(last + 1), np.arange(last + 1)) / last)
        assert np.allclose(padua_module._cosine_sums(g, last, 1), g @ m, atol=1e-13)
        assert np.allclose(
            padua_module._cosine_sums(g.T, last, 0), (g @ m).T, atol=1e-13
        )


@pytest.mark.parametrize("family", [0, 1, 2, 3])
def test_nodes_count_distinct_and_inside(family):
    n = 9
    f = Padua2DInterpolator(degree=n, family=family, domain=BOX2)
    p = f.nodes()
    assert p.shape == ((n + 1) * (n + 2) // 2, 2) and f.n_nodes == len(p)
    assert len({tuple(r) for r in np.round(p, 12)}) == len(p)
    assert p[:, 0].min() == BOX2[0] and p[:, 0].max() == BOX2[1]
    assert p[:, 1].min() == BOX2[2] and p[:, 1].max() == BOX2[3]


def test_the_four_families_are_the_rotations_of_the_first():
    n = 6
    p0 = Padua2DInterpolator(n, 0).nodes()
    p1 = Padua2DInterpolator(n, 1).nodes()
    p2 = Padua2DInterpolator(n, 2).nodes()
    assert np.allclose(p1, np.column_stack([-p0[:, 1], p0[:, 0]]), atol=1e-15)
    assert np.allclose(p2, -p0, atol=1e-15)


def test_the_first_family_lies_on_the_generating_curve():
    """The points are on the curve (-cos((n+1)t), -cos(nt)), t in [0, pi] (the poster)."""
    n = 7
    t = np.linspace(0, np.pi, 200001)
    curve = np.column_stack([-np.cos((n + 1) * t), -np.cos(n * t)])
    for p in Padua2DInterpolator(n, 0).nodes():
        assert np.min(np.hypot(*(curve - p).T)) < 1e-3


@pytest.mark.parametrize("family", [0, 1, 2, 3])
def test_polynomial_of_degree_n_is_reproduced_on_a_rectangle(family):
    n = 11
    g, exact = poly2(n, seed=family)
    f = Padua2DInterpolator(n, family, BOX2).fit(g)
    q = np.random.default_rng(5).uniform(
        [BOX2[0], BOX2[2]], [BOX2[1], BOX2[3]], size=(400, 2)
    )
    scale = np.abs(g(q[:, 0], q[:, 1])).max()
    assert np.abs(f.predict(q) - g(q[:, 0], q[:, 1])).max() < 1e-11 * scale
    assert np.abs(f.predict(f.nodes()) - g(*f.nodes().T)).max() < 1e-11 * scale
    assert f.integrate() == pytest.approx(exact, rel=1e-11)


def test_smooth_function_and_the_integral_to_machine_precision():
    f = Padua2DInterpolator(24, 0, BOX2).fit(lambda x, y: np.exp(x + y))
    exact = (np.exp(2) - 1) * (np.exp(3) - np.exp(-1))
    assert f.integrate() == pytest.approx(exact, rel=1e-13)
    q = np.random.default_rng(2).uniform([0, -1], [2, 3], size=(300, 2))
    assert np.abs(f.predict(q) / np.exp(q.sum(axis=1)) - 1).max() < 1e-12


@pytest.mark.parametrize("family", [0, 1, 2, 3])
def test_cubature_weights(family):
    n = 14
    f = Padua2DInterpolator(n, family, BOX2)
    w = f.cubature_weights()
    area = (BOX2[1] - BOX2[0]) * (BOX2[3] - BOX2[2])
    assert w.sum() == pytest.approx(area, rel=1e-13)
    g, exact = poly2(n, seed=9)
    assert float(w @ g(*f.nodes().T)) == pytest.approx(exact, rel=1e-11)
    f.fit(lambda x, y: np.exp(x + y))
    assert float(w @ np.exp(f.nodes().sum(axis=1))) == pytest.approx(
        f.integrate(), rel=1e-13
    )
    assert (w < 0).any() and np.abs(w).sum() < 1.01 * area


def test_cubature_weights_match_the_formula_of_the_poster():
    """lambda = w * sum_j m'_j Theta_j(node), evaluated directly, against the transform."""
    n = 9
    f = Padua2DInterpolator(n, 0)
    p = f.nodes()
    mu = padua_module._moments(n)
    p1, p2 = padua_module._phi(p[:, 0], n), padua_module._phi(p[:, 1], n)
    expected = np.zeros(len(p))
    for j1 in range(n + 1):
        for j2 in range(n + 1 - j1):
            m = mu[j1] * mu[j2] / (2.0 if (j1, j2) == (n, 0) else 1.0)
            expected += m * p1[:, j1] * p2[:, j2]
    j, k = np.meshgrid(np.arange(n + 1), np.arange(n + 2), indexing="ij")
    j, k = j[(j + k) % 2 == 1], k[(j + k) % 2 == 1]
    e1, e2 = (j == 0) | (j == n), (k == 0) | (k == n + 1)
    w = np.where(e1 & e2, 0.5, np.where(e1 | e2, 1.0, 2.0)) / (n * (n + 1))
    assert np.allclose(f.cubature_weights(), w * expected, atol=1e-14)


def test_predict_shapes_and_the_outside_of_the_rectangle():
    f = Padua2DInterpolator(8, 0, BOX2).fit(lambda x, y: x * y)
    x1, x2 = np.linspace(0, 2, 5), np.linspace(-1, 3, 4)[:, None]
    assert f.predict(x1, x2).shape == (4, 5)
    assert np.allclose(f.predict(x1, x2), x1 * x2, atol=1e-12)
    assert f.predict(np.array([[1.0, 1.0], [3.0, 1.0], [1.0, 4.0]])).shape == (3,)
    out = f.predict(np.array([[1.0, 1.0], [3.0, 1.0], [1.0, 4.0]]))
    assert out[0] == pytest.approx(1.0) and np.isnan(out[1]) and np.isnan(out[2])
    assert f.predict(np.array([0.5, 0.5])[None, :]).shape == (1,)
    assert f.predict(np.zeros((0, 2))).shape == (0,)


def test_values_as_an_array_or_a_function_and_the_errors():
    f = Padua2DInterpolator(6)
    p = f.nodes()
    a = f.fit(np.sin(p[:, 0] + p[:, 1])).coef_.copy()
    b = f.fit(lambda x, y: np.sin(x + y)).coef_
    assert np.array_equal(a, b)
    assert np.allclose(f.fit(2.5).predict([[0.1, 0.2], [-0.4, 0.9]]), 2.5, atol=1e-12)
    with pytest.raises(ValueError):
        f.fit(np.ones(3))
    with pytest.raises(ValueError):
        Padua2DInterpolator(5).predict(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        Padua2DInterpolator(5).integrate()
    with pytest.raises(ValueError):
        f.predict(np.zeros((2, 3)))
    for bad in (
        dict(degree=0),
        dict(family=4),
        dict(domain=(1.0, 0.0, 0.0, 1.0)),
        dict(domain=(0.0, np.inf, 0.0, 1.0)),
        dict(domain=(0.0, 1.0)),
    ):
        with pytest.raises(ValueError):
            Padua2DInterpolator(**bad)


def test_root_contract_clone_params_state_and_pickle():
    f = Padua2DInterpolator(degree=7, family=2, domain=BOX2).fit(
        lambda x, y: np.cos(x) * y
    )
    assert f.get_params() == {"degree": 7, "family": 2, "domain": BOX2}
    c = f.clone()
    assert c.coef_ is None and c.get_params() == f.get_params()
    g = pickle.loads(pickle.dumps(f))
    q = np.array([[0.3, 0.2], [1.7, 2.5]])
    assert np.array_equal(g.predict(q), f.predict(q))
    state = f.state_dict()
    h = Padua2DInterpolator(degree=7, family=2, domain=BOX2)
    h.load_state_dict(state)
    assert np.array_equal(h.predict(q), f.predict(q))


def test_float64_whatever_the_default_dtype_and_jax_input():
    from dense_armor import get_default_dtype

    assert str(get_default_dtype()) == "float32"
    f = Padua2DInterpolator(10).fit(lambda x, y: np.exp(x * y))
    assert f.coef_.dtype == np.float64 and f.predict([[0.2, 0.3]]).dtype == np.float64
    jnp = pytest.importorskip("jax.numpy")
    out = f.predict(jnp.asarray([[0.2, 0.3], [0.5, -0.5]]))
    assert isinstance(out, np.ndarray) and np.allclose(
        out, np.exp([0.06, -0.25]), atol=1e-8
    )


# ── three variables ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("rotations", ["cycle", "fixed"])
def test_stack_nodes(rotations):
    n = 8
    f = Padua3DStackInterpolator(n, BOX3, rotations)
    p = f.nodes()
    assert p.shape == ((n + 1) * (n + 2) * (n + 3) // 6, 3) == (f.n_nodes, 3)
    assert len({tuple(r) for r in np.round(p, 12)}) == len(p)
    assert p.min(axis=0)[0] >= BOX3[0] and p.max(axis=0)[0] <= BOX3[1]
    assert p.min(axis=0)[2] >= BOX3[4] and p.max(axis=0)[2] <= BOX3[5]
    assert p[0, 2] == BOX3[5]
    layers = np.unique(p[:, 2])
    assert len(layers) == n + 1


@pytest.mark.parametrize("rotations", ["cycle", "fixed"])
@pytest.mark.parametrize("n", [3, 6, 9])
def test_stack_reproduces_a_polynomial_of_degree_n_on_a_box(n, rotations):
    g, exact = poly3(n, seed=n)
    f = Padua3DStackInterpolator(n, BOX3, rotations).fit(g)
    q = np.random.default_rng(4).uniform(BOX3[::2], BOX3[1::2], size=(300, 3))
    scale = np.abs(g(*q.T)).max()
    assert np.abs(f.predict(q) - g(*q.T)).max() < 1e-9 * scale
    assert np.abs(f.predict(f.nodes()) - g(*f.nodes().T)).max() < 1e-9 * scale
    assert f.integrate() == pytest.approx(exact, rel=1e-9)
    assert float(f.cubature_weights() @ g(*f.nodes().T)) == pytest.approx(
        exact, rel=1e-9
    )


def test_stack_weights_equal_the_dense_solve_and_sum_to_the_volume():
    n = 8
    f = Padua3DStackInterpolator(n, BOX3)
    p = f.nodes()
    w = f.cubature_weights()
    vol = float(np.prod(np.diff(np.reshape(BOX3, (3, 2)), axis=1)))
    assert w.sum() == pytest.approx(vol, rel=1e-13)
    a1, b1, a2, b2, a3, b3 = BOX3
    u = np.column_stack(
        [
            (2 * p[:, 0] - a1 - b1) / (b1 - a1),
            (2 * p[:, 1] - a2 - b2) / (b2 - a2),
            (2 * p[:, 2] - a3 - b3) / (b3 - a3),
        ]
    )
    f1 = [padua_module._phi(u[:, i], n) for i in range(3)]
    cols = [
        f1[0][:, i] * f1[1][:, j] * f1[2][:, k]
        for i in range(n + 1)
        for j in range(n + 1 - i)
        for k in range(n + 1 - i - j)
    ]
    v = np.column_stack(cols)
    mu = padua_module._moments(n)
    m = np.array(
        [
            mu[i] * mu[j] * mu[k]
            for i in range(n + 1)
            for j in range(n + 1 - i)
            for k in range(n + 1 - i - j)
        ]
    )
    dense = np.linalg.solve(v.T, m) * vol / 8.0
    assert np.abs(w - dense).max() < 1e-12


def test_stack_integral_of_exp_reaches_machine_precision_at_degree_20():
    f = Padua3DStackInterpolator(20).fit(lambda x, y, z: np.exp(x + y + z))
    exact = (2 * np.sinh(1.0)) ** 3
    w = f.cubature_weights()
    assert abs(float(w @ np.exp(f.nodes().sum(axis=1))) - exact) / exact < 3e-15
    assert abs(f.integrate() - exact) / exact < 3e-15
    q = np.random.default_rng(3).uniform(-1, 1, size=(500, 3))
    assert np.abs(f.predict(q) - np.exp(q.sum(axis=1))).max() < 5e-13


def test_stack_predict_shapes_outside_and_three_arguments():
    f = Padua3DStackInterpolator(7, BOX3).fit(lambda x, y, z: x + y * z)
    x, y, z = (
        np.array([0.2, 0.9]),
        np.array([0.0, 1.0])[:, None],
        np.array([1.0, 2.5])[:, None, None],
    )
    out = f.predict(x, y, z)
    assert out.shape == (2, 2, 2) and np.allclose(out, x + y * z, atol=1e-11)
    pts = np.array([[0.5, 0.5, 1.0], [2.0, 0.5, 1.0], [0.5, 0.5, 4.0]])
    o = f.predict(pts)
    assert o[0] == pytest.approx(1.0) and np.isnan(o[1]) and np.isnan(o[2])


def test_stack_values_errors_and_root_contract():
    f = Padua3DStackInterpolator(5)
    p = f.nodes()
    assert np.array_equal(
        f.fit(np.sin(p.sum(axis=1))).coef_,
        f.fit(lambda x, y, z: np.sin(x + y + z)).coef_,
    )
    with pytest.raises(ValueError):
        f.fit(np.ones(4))
    for call in (
        lambda: Padua3DStackInterpolator(5).predict(np.zeros((1, 3))),
        lambda: Padua3DStackInterpolator(5).integrate(),
    ):
        with pytest.raises(ValueError):
            call()
    for bad in (
        dict(degree=0),
        dict(rotations="spin"),
        dict(domain=(0.0, 1.0, 0.0, 1.0, 1.0, 0.0)),
        dict(domain=(0.0, 1.0)),
    ):
        with pytest.raises(ValueError):
            Padua3DStackInterpolator(**bad)
    c = f.clone()
    assert c.coef_ is None and c.get_params() == f.get_params()
    g = pickle.loads(pickle.dumps(f))
    q = np.array([[0.1, 0.2, 0.3]])
    assert np.array_equal(g.predict(q), f.predict(q))
    h = Padua3DStackInterpolator(5)
    h.load_state_dict(f.state_dict())
    assert np.array_equal(h.predict(q), f.predict(q))


def test_the_leja_heights_start_at_one_and_are_distinct():
    z = padua_module._leja(10)
    assert (
        z[0] == 1.0
        and z[1] == pytest.approx(-1.0)
        and z[2] == pytest.approx(0.0, abs=1e-3)
    )
    assert len(set(np.round(z, 12))) == 11 and np.abs(z).max() <= 1.0


def test_module_docstring_examples():
    r = doctest.testmod(padua_module, optionflags=doctest.ELLIPSIS)
    assert r.failed == 0 and r.attempted >= 2


# ── practical examples ────────────────────────────────────────────────────────


def test_example_volatility_surface_in_strike_and_maturity():
    """A smooth implied-volatility surface sigma(K, T) is rebuilt from 91 quotes, its total variance integrated."""

    def sigma(k, t):
        return (
            0.2
            + 0.05 * np.exp(-t)
            + 0.0004 * (k - 100.0) ** 2 / 100.0 * np.exp(-t / 2)
            - 0.0002 * (k - 100.0)
        )

    surface = Padua2DInterpolator(degree=12, family=0, domain=(80.0, 120.0, 0.25, 2.0))
    quotes = sigma(*surface.nodes().T)
    assert len(quotes) == 91
    surface.fit(quotes)
    k, t = np.meshgrid(np.linspace(80, 120, 41), np.linspace(0.25, 2.0, 15))
    assert np.abs(surface.predict(k, t) - sigma(k, t)).max() < 1e-9
    xs, ws = np.polynomial.legendre.leggauss(30)
    gk, gt = np.meshgrid(20 * xs + 100, 0.875 * xs + 1.125)
    reference = float(
        np.einsum("i,j,ij->", 20 * ws, 0.875 * ws, sigma(gk, gt) ** 2 * gt)
    )
    total_variance = float(
        surface.cubature_weights() @ (quotes**2 * surface.nodes()[:, 1])
    )
    refit = Padua2DInterpolator(degree=12, domain=(80.0, 120.0, 0.25, 2.0)).fit(
        lambda kk, tt: sigma(kk, tt) ** 2 * tt
    )
    assert refit.integrate() == pytest.approx(reference, rel=1e-8)
    assert total_variance == pytest.approx(reference, rel=1e-8)


def test_example_three_dimensional_field_for_a_drone():
    """A smooth field over a 20 m x 10 m x 5 m volume is rebuilt from 1771 samples (degree 20) and integrated."""

    def field(x, y, z):
        return np.exp(-((x - 12.0) ** 2 + (y - 4.0) ** 2) / 60.0 - z / 5.0) * (
            1.0 + 0.3 * np.sin(x / 4.0)
        )

    box = (0.0, 20.0, 0.0, 10.0, 0.0, 5.0)
    f = Padua3DStackInterpolator(degree=20, domain=box)
    assert f.n_nodes == 1771
    f.fit(field)
    q = np.random.default_rng(6).uniform(box[::2], box[1::2], size=(1000, 3))
    assert np.abs(f.predict(q) - field(*q.T)).max() < 1e-7
    gx, wx = np.polynomial.legendre.leggauss(40)
    ax, ay, az = 10 * gx + 10, 5 * gx + 5, 2.5 * gx + 2.5
    X, Y, Z = np.meshgrid(ax, ay, az, indexing="ij")
    reference = float(
        np.einsum("i,j,k,ijk->", 10 * wx, 5 * wx, 2.5 * wx, field(X, Y, Z))
    )
    assert f.integrate() == pytest.approx(reference, rel=1e-8)
    assert float(f.cubature_weights() @ field(*f.nodes().T)) == pytest.approx(
        reference, rel=1e-8
    )
