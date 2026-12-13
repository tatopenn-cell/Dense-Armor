"""The Boost.Math bridge: the compiled backend when it is installed, the NumPy interpolator when it is not.

The compiled module (``boost.math.interpolators``, the nanobind bindings of Boost.Math) is not a dependency, so
most tests install a stand-in in ``sys.modules`` that has the three functions of the bindings and counts the
calls; one test runs against the real module when the machine has it.
"""

import pickle
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from dense_armor.bridges import boost_math
from dense_armor.bridges.boost_math import (
    BoostPadua2DInterpolator,
    boost_math_available,
)
from dense_armor.core.signals.padua import Padua2DInterpolator, _Layer

BOX = (0.0, 2.0, -1.0, 3.0)
MODULE = "boost.math.interpolators"


class FakeInterpolant:
    """The object returned by ``padua_interpolant``: callable on arrays, with ``integrate``."""

    def __init__(self, calls, n, values, family, domain):
        calls["interpolant"] += 1
        self._f = Padua2DInterpolator(n, family, domain).fit(values)
        self.calls = calls

    def __call__(self, x1, x2):
        self.calls["call"] += 1
        return self._f.predict(x1, x2)

    def integrate(self):
        self.calls["integrate"] += 1
        return self._f.integrate()


def make_fake(calls):
    mod = types.ModuleType(MODULE)

    def padua_points(n, family=0, domain=None):
        calls["points"] += 1
        d = BOX if domain is None else domain
        p = Padua2DInterpolator(n, family, d).nodes()
        return p[:, 0].copy(), p[:, 1].copy(), _Layer(n, 0).w

    def padua_lebesgue_weights(n, family=0, domain=None):
        calls["weights"] += 1
        return Padua2DInterpolator(n, family, domain).cubature_weights()

    def padua_interpolant(n, values, family=0, domain=None):
        return FakeInterpolant(calls, n, values, family, domain)

    mod.padua_points = padua_points
    mod.padua_lebesgue_weights = padua_lebesgue_weights
    mod.padua_interpolant = padua_interpolant
    return mod


@pytest.fixture
def calls():
    return {"points": 0, "weights": 0, "interpolant": 0, "call": 0, "integrate": 0}


@pytest.fixture
def with_boost(monkeypatch, calls):
    """A stand-in for boost.math.interpolators in sys.modules."""
    monkeypatch.setitem(sys.modules, "boost", types.ModuleType("boost"))
    monkeypatch.setitem(sys.modules, "boost.math", types.ModuleType("boost.math"))
    monkeypatch.setitem(sys.modules, MODULE, make_fake(calls))


@pytest.fixture
def without_boost(monkeypatch):
    """The module is not importable, whether or not the machine has it."""
    monkeypatch.setitem(sys.modules, MODULE, None)


def f2(x, y):
    return np.exp(0.3 * x) * np.cos(y) + x * y


def test_without_the_module_the_numpy_interpolator_runs(without_boost):
    assert not boost_math_available()
    b = BoostPadua2DInterpolator(degree=10, family=2, domain=BOX)
    assert b.active_backend == "python"
    ref = Padua2DInterpolator(degree=10, family=2, domain=BOX).fit(f2)
    b.fit(f2)
    q = np.random.default_rng(0).uniform([0, -1], [2, 3], size=(50, 2))
    assert np.array_equal(b.predict(q), ref.predict(q))
    assert b.integrate() == ref.integrate()
    assert np.array_equal(b.nodes(), ref.nodes())
    assert np.array_equal(b.cubature_weights(), ref.cubature_weights())
    assert b.coef_ is not None and b.values_ is None


def test_import_of_the_bridge_never_fails_without_the_package():
    code = r"""
import sys

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "boost":
            raise ModuleNotFoundError(f"blocked: {name}")
        return None

sys.meta_path.insert(0, _Block())

import numpy as np
from dense_armor.bridges.boost_math import BoostPadua2DInterpolator, boost_math_available

assert not boost_math_available()
f = BoostPadua2DInterpolator(degree=8).fit(lambda x, y: np.exp(x + y))
assert f.active_backend == "python"
assert abs(f.integrate() - (np.e - 1 / np.e) ** 2) < 1e-6
print("OK")
"""
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, r.stderr[-400:]
    assert "OK" in r.stdout


def test_with_the_module_the_work_is_delegated(with_boost, calls):
    assert boost_math_available()
    b = BoostPadua2DInterpolator(degree=12, family=1, domain=BOX)
    assert b.active_backend == "boost"
    nodes = b.nodes()
    assert calls["points"] == 1
    b.fit(f2)
    assert calls["interpolant"] == 1 and b.coef_ is None and b.values_ is not None
    ref = Padua2DInterpolator(degree=12, family=1, domain=BOX).fit(f2)
    assert np.allclose(nodes, ref.nodes(), atol=1e-15)
    q = np.random.default_rng(1).uniform([0, -1], [2, 3], size=(40, 2))
    assert np.allclose(b.predict(q), ref.predict(q), atol=1e-13)
    assert calls["call"] == 1
    assert b.integrate() == pytest.approx(ref.integrate(), rel=1e-13)
    assert calls["integrate"] == 1
    w = b.cubature_weights()
    assert calls["weights"] == 1
    assert np.allclose(w, ref.cubature_weights(), atol=1e-14)
    assert float(w @ f2(*nodes.T)) == pytest.approx(b.integrate(), rel=1e-11)


def test_predict_outside_the_rectangle_is_nan_and_not_sent_to_the_backend(
    with_boost, calls
):
    b = BoostPadua2DInterpolator(degree=8, domain=BOX).fit(f2)
    out = b.predict(np.array([[1.0, 1.0], [5.0, 1.0], [1.0, -3.0]]))
    assert (
        out[0] == pytest.approx(f2(1.0, 1.0), abs=1e-4)
        and np.isnan(out[1])
        and np.isnan(out[2])
    )
    b.predict(np.array([[5.0, 1.0]]))
    assert calls["call"] == 1
    x1, x2 = np.linspace(0, 2, 5), np.linspace(-1, 3, 3)[:, None]
    assert b.predict(x1, x2).shape == (3, 5)


def test_backend_python_ignores_the_module(with_boost, calls):
    b = BoostPadua2DInterpolator(degree=8, backend="python").fit(f2)
    b.predict(np.array([[0.1, 0.2]]))
    b.integrate()
    b.cubature_weights()
    assert b.active_backend == "python" and sum(calls.values()) == 0


def test_backend_boost_without_the_module_is_a_clear_error(without_boost):
    b = BoostPadua2DInterpolator(degree=8, backend="boost")
    with pytest.raises(ModuleNotFoundError, match="boost.math.interpolators"):
        b.fit(f2)
    with pytest.raises(ModuleNotFoundError):
        b.cubature_weights()
    assert (
        BoostPadua2DInterpolator(degree=8, backend="auto").fit(f2).active_backend
        == "python"
    )


def test_a_module_without_the_padua_functions_is_not_used(monkeypatch):
    partial = types.ModuleType(MODULE)
    partial.pchip = lambda *a: None
    monkeypatch.setitem(sys.modules, "boost", types.ModuleType("boost"))
    monkeypatch.setitem(sys.modules, "boost.math", types.ModuleType("boost.math"))
    monkeypatch.setitem(sys.modules, MODULE, partial)
    assert not boost_math_available()
    assert BoostPadua2DInterpolator(degree=6).fit(f2).active_backend == "python"


def test_the_backend_is_chosen_when_a_method_runs(monkeypatch, calls):
    monkeypatch.setitem(sys.modules, MODULE, None)
    b = BoostPadua2DInterpolator(degree=8)
    assert b.active_backend == "python"
    monkeypatch.setitem(sys.modules, "boost", types.ModuleType("boost"))
    monkeypatch.setitem(sys.modules, "boost.math", types.ModuleType("boost.math"))
    monkeypatch.setitem(sys.modules, MODULE, make_fake(calls))
    assert b.active_backend == "boost"


def test_fitted_with_the_module_then_used_without_it(with_boost, monkeypatch):
    b = BoostPadua2DInterpolator(degree=9, domain=BOX).fit(f2)
    expected = b.predict(np.array([[0.7, 0.2]]))
    monkeypatch.setitem(sys.modules, MODULE, None)
    assert b.active_backend == "python"
    assert b.predict(np.array([[0.7, 0.2]])) == pytest.approx(expected, abs=1e-12)
    assert b.coef_ is not None


def test_parameters_clone_and_pickle(with_boost, calls):
    b = BoostPadua2DInterpolator(degree=7, family=3, domain=BOX, backend="auto")
    assert b.get_params() == {
        "degree": 7,
        "family": 3,
        "domain": BOX,
        "backend": "auto",
    }
    assert b.clone().get_params() == b.get_params()
    b.fit(f2)
    g = pickle.loads(pickle.dumps(b))
    assert g._cpp is None
    q = np.array([[0.5, 0.5], [1.5, 2.0]])
    assert np.allclose(g.predict(q), b.predict(q), atol=1e-13)
    assert g._cpp is not None
    for bad in (dict(backend="gpu"), dict(degree=0), dict(family=5)):
        with pytest.raises(ValueError):
            BoostPadua2DInterpolator(**bad)
    with pytest.raises(ValueError):
        BoostPadua2DInterpolator(degree=5).predict(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        BoostPadua2DInterpolator(degree=5).integrate()


def test_against_the_real_compiled_module_when_it_is_installed():
    """Runs only on a machine with the nanobind bindings of Boost.Math built with the Padua functions."""
    bi = pytest.importorskip(MODULE)
    if not boost_math_available():
        pytest.skip("boost.math.interpolators has no Padua functions")
    for family in range(4):
        b = BoostPadua2DInterpolator(
            degree=16, family=family, domain=BOX, backend="boost"
        ).fit(f2)
        ref = Padua2DInterpolator(degree=16, family=family, domain=BOX).fit(f2)
        q = np.random.default_rng(family).uniform([0, -1], [2, 3], size=(200, 2))
        assert np.allclose(
            np.sort(b.nodes(), axis=0), np.sort(ref.nodes(), axis=0), atol=1e-13
        )
        assert np.allclose(b.predict(q), ref.predict(q), atol=1e-11)
        assert b.integrate() == pytest.approx(ref.integrate(), rel=1e-12)
        assert np.allclose(b.cubature_weights(), ref.cubature_weights(), atol=1e-12)
    assert bi is not None and boost_math.boost_math_available()
