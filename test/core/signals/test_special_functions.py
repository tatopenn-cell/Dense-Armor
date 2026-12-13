"""Tests for the Hurwitz zeta function, the Lerch transcendent and the polylogarithm in double-double arithmetic: values against
tables computed at 800 bits (written below as complex numbers), identities, the way that answers, the cancellation case, the NaN
returns, and the classes."""

import doctest
import pickle

import numpy as np
import pytest

from dense_armor.core.signals import special as special_module
from dense_armor.core.signals.special import (
    HurwitzZeta,
    LerchTranscendent,
    Polylogarithm,
    gamma,
    hurwitz_zeta,
    lerch_erdelyi,
    lerch_phi,
    polylog,
)

HURWITZ = [
    ((2 + 0j), (1 + 0j), (1.6449340668482264 + 0j)),
    ((0.5 + 14j), (1 + 0j), (0.02224114260999359 - 0.10325812326645006j)),
    ((3 + 4j), (0.3 + 2j), (29.43693103445683 - 26.668838871888124j)),
    ((-5 + 3j), (2.5 + 0j), (-2.5228664842638233 + 7.118884702465113j)),
    ((10 + 0j), (0.1 + 0j), (10000000000.38615 + 0j)),
    ((1.5 + 0.3j), (50 + 10j), (-0.06236394127651889 - 0.2484944813583189j)),
    ((2 + 1j), (5000 + 30j), (-0.0001413235422971397 - 1.650586014792778e-05j)),
    ((-12 + 7j), (0.8 + 0.4j), (-1569.624908888559 - 1670.5202428535763j)),
]

HURWITZ_NEAR_ONE = [
    ((1e-20 + 0j), (1.5 + 0j), (1e20 + 0j)),
    ((1e-08 + 1e-08j), (0.7 + 0.2j), (50000001.10025083 - 50000000.534833044j)),
    ((1e-30 + 0j), (0.05 + 0j), (9.999999999999999e29 + 0j)),
    ((-0.3 + 0.2j), (3 + 1j), (-3.5324467594352624 - 1.9424549362621086j)),
]

GAMMA = [
    ((2.5 + 1j), (0.7747621045510836 + 0.7076312043795926j)),
    ((-1.3 + 4j), (-3.475633215303303e-05 - 0.00036429028075611055j)),
    ((0.2 - 9j), (-5.999653136479152e-07 + 7.237396926203812e-07j)),
    ((7 + 30j), (3.569051078018161e-11 - 4.765685716891487e-12j)),
    ((0.5 + 0j), (1.772453850905516 + 0j)),
    ((-2.5 + 0.5j), (-0.33387520352243233 - 0.20645730796360842j)),
    ((40 + 20j), (7.460747568884714e43 - 1.3825747242309294e44j)),
]

LERCH = [
    (
        (0.3 + 0.2j),
        (2.5 + 1j),
        1.5,
        (0.3749269660829285 - 0.15484631169079402j),
        "direct",
    ),
    (
        (-0.52 - 0.16j),
        (-18 + 16j),
        0.68,
        (-2381584495164.8257 + 3793787792726.0674j),
        "hasse_dd",
    ),
    (
        (-0.8 + 0.1j),
        (1.2 + 0.3j),
        0.7,
        (1.2315256408118063 + 0.22450208457162227j),
        "hasse_dd",
    ),
    (
        (1.5 + 0.5j),
        (3 + 1j),
        300.0,
        (-5.24554914082677e-08 + 1.1154776875637572e-08j),
        "uniform_ml",
    ),
    (
        (0.9738781193857448 - 0.002166189303361286j),
        (3.02481449257876 - 0.9625839426879694j),
        0.5811971532560356,
        (4.73055068636665 - 2.389971266973982j),
        "erdelyi",
    ),
]

POLYLOG = [
    ((2 + 0j), (0.5 + 0j), (0.5822405264650125 + 0j), "direct"),
    ((2.5 + 1j), (-2 + 1j), (-1.8390604581159855 + 0.4494923652684168j), "hasse_dd"),
    ((3 + 0.5j), 3j, (-0.8574324904483834 + 2.7365124758268426j), "inversion"),
    ((2 + 0j), (-5 + 0j), (-2.7492791260608085 + 0j), "inversion"),
    (
        (1.5 - 0.5j),
        (-1.5 - 2j),
        (-1.5508848120182843 - 0.8173810188430797j),
        "inversion",
    ),
]


def rel(a, b):
    return abs(a - b) / abs(b)


@pytest.mark.parametrize(("z", "ref"), GAMMA)
def test_gamma_against_the_table(z, ref):
    assert rel(gamma(z), ref) < 1e-14


@pytest.mark.parametrize(("s", "a", "ref"), HURWITZ)
def test_hurwitz_against_the_table(s, a, ref):
    value, kappa, est, _ = hurwitz_zeta(s, a)
    assert rel(value, ref) < 1e-14
    assert kappa > 0.99
    assert est >= 1.2e-16
    assert rel(value, ref) <= est


@pytest.mark.parametrize(("eps", "a", "ref"), HURWITZ_NEAR_ONE)
def test_hurwitz_near_the_pole_takes_the_offset_exactly(eps, a, ref):
    value = HurwitzZeta().near_one(eps, a)
    assert rel(value, ref) < 1e-14


def test_hurwitz_one_plus_tiny_is_one_in_a_double():
    assert 1.0 + 1e-20 == 1.0
    assert np.isnan(HurwitzZeta().predict(1.0 + 1e-20, 1.5))
    assert rel(HurwitzZeta().near_one(1e-20, 1.5), 1e20) < 1e-14


def test_hurwitz_known_values_and_identities():
    h = HurwitzZeta()
    assert abs(h.predict(2.0, 1.0) - np.pi**2 / 6) < 1e-15
    for a in (0.25, 1.5, 7.0):
        assert abs(h.predict(0.0, a) - (0.5 - a)) < 1e-14 * max(1.0, a)
        assert abs(h.predict(-1.0, a) + (a * a - a + 1.0 / 6) / 2) < 1e-14 * max(
            1.0, a * a
        )
        for s in (2.0, 2.5 + 1j):
            lhs = h.predict(s, a) - h.predict(s, a + 1.0)
            assert abs(lhs - a ** (-s)) < 1e-14 * abs(a ** (-s))
    assert abs(h.predict(0.5, 0.5) - (np.sqrt(2.0) - 1.0) * h.predict(0.5, 1.0)) < 1e-14


def test_hurwitz_nan_returns():
    h = HurwitzZeta()
    assert np.isnan(h.predict(1.0, 2.0))
    assert np.isnan(h.predict(2.0, -1.0))
    assert np.isnan(h.predict(2.0, 0.0))
    assert np.isnan(h.predict(500.0, 1.0))
    assert np.isnan(h.predict(-95.0 + 90.0j, 30.0 + 3.0j))
    assert np.isnan(h.predict(np.nan, 1.0))
    assert np.isnan(h.predict(2.0, np.inf))


def test_hurwitz_cancellation_is_refused_and_a_loose_tolerance_answers():
    value, est, kappa = HurwitzZeta().estimate(-30.0 + 25.0j, 2.0 + 1.0j)
    assert np.isnan(value)
    assert kappa > 1e18
    assert est > 1e-10
    loose = HurwitzZeta(tol=1e-8)
    assert not np.isnan(loose.predict(-30.0 + 25.0j, 2.0 + 1.0j))


def test_hurwitz_every_point_with_nonnegative_real_part_is_answered():
    rng = np.random.default_rng(0)
    s = rng.uniform(0.0, 40.0, 60) + 1j * rng.uniform(-40.0, 40.0, 60)
    a = rng.uniform(0.1, 20.0, 60) + 1j * rng.uniform(-5.0, 5.0, 60)
    out = HurwitzZeta().predict(s, a)
    assert not np.any(np.isnan(out))


@pytest.mark.parametrize(("z", "s", "a", "ref", "branch"), LERCH)
def test_lerch_against_the_table_and_the_branch(z, s, a, ref, branch):
    value, est, kappa, name = LerchTranscendent().estimate(z, s, a)
    assert name == branch
    assert rel(value, ref) < 1e-9 if branch == "uniform_ml" else rel(value, ref) < 1e-13
    assert rel(value, ref) <= est + 1e-15
    assert kappa > 0.99


def test_lerch_cancellation_case_is_not_answered_by_the_direct_series():
    z, s, a = -0.52 - 0.16j, -18.0 + 16.0j, 0.68
    direct = special_module.lerch_direct(z, s, a)
    assert direct is not None
    assert direct[2] > 1e6
    assert direct[1] > 1e-10
    value, branch, est, kappa, _ = lerch_phi(z, s, a)
    assert branch == "hasse_dd"
    assert kappa > 1e6
    assert est < 1e-10


def test_lerch_erdelyi_called_directly():
    z, s, a, ref, _ = LERCH[-1]
    value, est, kappa, terms = lerch_erdelyi(z, s, a)
    assert rel(value, ref) < 1e-13
    assert terms > 10


def test_lerch_recurrence_in_a():
    f = LerchTranscendent()
    for z, s, a in ((0.3 + 0.2j, 2.5 + 1j, 1.5), (-0.6 + 0.2j, 1.5 + 0.5j, 0.7)):
        lhs = f.predict(z, s, a)
        rhs = a ** (-s) + z * f.predict(z, s, a + 1.0)
        assert rel(lhs, rhs) < 1e-13


def test_lerch_nan_returns():
    f = LerchTranscendent()
    assert np.isnan(f.predict(2.0, 2.0, 1.0))
    assert np.isnan(f.predict(1.0, 2.0, 1.0))
    assert np.isnan(f.predict(0.5, 2.0, 0.0))
    assert np.isnan(f.predict(0.5, 2.0, -1.0))
    assert np.isnan(f.predict(0.5, 2.0, 1.0 + 1.0j))
    assert f.estimate(2.0, 2.0, 1.0)[3] == "none"
    assert f.estimate(0.0, 2.0, 3.0)[3] == "direct"
    assert rel(f.predict(0.0, 2.0, 3.0), 1.0 / 9.0) < 1e-15


@pytest.mark.parametrize(("s", "z", "ref", "branch"), POLYLOG)
def test_polylog_against_the_table_and_the_branch(s, z, ref, branch):
    value, est, kappa, name = Polylogarithm().estimate(s, z)
    assert name == branch
    assert rel(value, ref) < 1e-13
    assert rel(value, ref) <= est + 1e-15


def test_polylog_known_values_and_the_inversion_relation():
    li = Polylogarithm()
    assert abs(li.predict(2.0, 0.5) - (np.pi**2 / 12 - np.log(2.0) ** 2 / 2)) < 1e-15
    assert abs(li.predict(1.0, 0.5) - np.log(2.0)) < 1e-15
    for z in (-2.0 + 1.0j, 1.5 + 2.0j, -5.0):
        total = li.predict(2.0, z) + li.predict(2.0, 1.0 / z)
        expected = -(np.pi**2) / 6 - 0.5 * np.log(-z) ** 2
        assert abs(total - expected) < 1e-13 * abs(expected)


def test_polylog_cut_and_nan():
    li = Polylogarithm()
    assert np.isnan(li.predict(2.0, 2.0))
    assert np.isnan(li.predict(2.0, 1.0))
    assert li.estimate(2.0, 2.0)[3] == "none"


def test_function_forms_return_tuples():
    out = lerch_phi(0.5, 2.0, 1.0)
    assert len(out) == 5
    assert out[1] == "direct"
    out = polylog(2.0, -5.0)
    assert out[1] == "inversion"
    assert len(hurwitz_zeta(2.0, 1.0)) == 4


def test_classes_broadcast_and_return_scalars():
    h = HurwitzZeta()
    assert np.ndim(h.predict(2.0, 1.0)) == 0
    out = h.predict(np.array([2.0, 3.0, 4.0]), 1.0)
    assert out.shape == (3,)
    assert np.isrealobj(out)
    out2 = h.predict(np.array([[2.0 + 1.0j], [3.0 + 0.0j]]), np.array([1.0, 2.0, 3.0]))
    assert out2.shape == (2, 3)
    assert np.iscomplexobj(out2)
    jax = pytest.importorskip("jax.numpy")
    assert abs(h.predict(jax.asarray([2.0]), 1.0)[0] - np.pi**2 / 6) < 1e-15
    assert LerchTranscendent().predict(np.array([0.1, 0.2]), 2.0, 1.0).shape == (2,)
    assert Polylogarithm().predict(2.0, np.array([0.1, 0.2, 0.3])).shape == (3,)


def test_estimate_returns_infinite_where_nan():
    value, est, kappa = HurwitzZeta().estimate(np.array([2.0, 1.0]), 1.0)
    assert np.isnan(value[1])
    assert np.isinf(est[1]) and np.isinf(kappa[1])
    assert est[0] < 1e-15


@pytest.mark.parametrize("cls", [HurwitzZeta, LerchTranscendent, Polylogarithm])
def test_parameters_are_stored_cloned_and_pickled(cls):
    obj = cls(tol=1e-6)
    assert obj.tol == 1e-6
    clone = obj.clone() if hasattr(obj, "clone") else cls(**obj._get_params())
    assert clone.tol == 1e-6
    assert pickle.loads(pickle.dumps(obj)).tol == 1e-6


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), "x", None])
def test_bad_tolerance_raises_at_the_first_call(bad):
    with pytest.raises(ValueError, match="tol"):
        HurwitzZeta(tol=bad).predict(2.0, 1.0)
    with pytest.raises(ValueError, match="tol"):
        LerchTranscendent(tol=bad).predict(0.5, 2.0, 1.0)
    with pytest.raises(ValueError, match="tol"):
        Polylogarithm(tol=bad).predict(2.0, 0.5)


def test_a_tighter_tolerance_refuses_more():
    h = HurwitzZeta(tol=1e-14)
    assert np.isnan(h.predict(-20.0 + 10.0j, 2.0 + 1.0j))
    assert not np.isnan(HurwitzZeta().predict(-20.0 + 10.0j, 2.0 + 1.0j))


def test_no_dependency_outside_numpy():
    source = open(special_module.__file__, encoding="utf-8").read()
    assert "flint" not in source
    assert "import scipy" not in source


def test_docstring_examples():
    results = doctest.testmod(special_module, optionflags=doctest.ELLIPSIS)
    assert results.failed == 0
    assert results.attempted >= 6


def test_digamma_and_its_nan():
    assert abs(special_module.digamma(1.5)[0] - 0.03648997397857652) < 1e-15
    assert np.isnan(special_module.digamma(-1.0)[0])


def test_hurwitz_total_zero_is_refused(monkeypatch):
    zero = ((0.0, 0.0), (0.0, 0.0))
    monkeypatch.setattr(
        special_module, "hurwitz_regular", lambda *a, **k: (zero, 1.0, 3)
    )
    value, kappa, est, _ = hurwitz_zeta(3.0, 1.0)
    assert np.isnan(value)
    assert np.isinf(kappa) and np.isinf(est)


def test_hurwitz_regular_gives_up_and_overflow_is_caught(monkeypatch):
    assert special_module.hurwitz_regular(3.0, -1.0) is None
    assert special_module.hurwitz_regular(500.0, 1.0) is None

    def boom(*a, **k):
        raise OverflowError

    monkeypatch.setattr(special_module, "hurwitz_regular", boom)
    assert np.isnan(hurwitz_zeta(3.0, 1.0)[0])
    monkeypatch.setattr(special_module, "hurwitz_regular", lambda *a, **k: None)
    assert np.isnan(hurwitz_zeta(3.0, 1.0)[0])
    assert np.isnan(special_module.digamma(1.5)[0])


def test_lerch_direct_does_not_converge_or_sums_to_zero():
    assert special_module.lerch_direct(0.99 + 0j, 0j, 1.0, max_k=5) is None
    assert special_module.lerch_direct(-1.0 + 0j, 0j, 1.0, max_k=2) is None


def test_gamma_out_of_range_returns_nan():
    assert np.isnan(gamma(0j))
    assert np.isnan(gamma(-1000.0 + 0j))
    assert np.isnan(gamma(200.0 + 0j))
    assert np.isnan(gamma(1000.0 + 0j))
    assert np.isnan(gamma(-5.0 + 900.0j))
    assert abs(gamma(0.5 + 0j) - np.sqrt(np.pi)) < 1e-15


def test_erdelyi_refuses_what_it_cannot_do(monkeypatch):
    z, s, a = LERCH[-1][:3]
    assert lerch_erdelyi(2.0 + 0j, s, a) is None
    assert lerch_erdelyi(z, s, 500.0) is None
    monkeypatch.setattr(
        special_module, "hurwitz_zeta", lambda *a, **k: (complex("nan"), 0.0, 0.0, 0)
    )
    assert lerch_erdelyi(z, s, a) is None
    monkeypatch.undo()
    monkeypatch.setattr(special_module, "gamma", lambda *a, **k: complex("nan"))
    assert lerch_erdelyi(z, s, a) is None
    monkeypatch.undo()
    assert lerch_erdelyi(z, s, a, max_k=3) is None


def test_erdelyi_positive_integer_order_with_nan_digamma(monkeypatch):
    monkeypatch.setattr(special_module, "digamma", lambda a: (complex("nan"), 0.0))
    assert lerch_erdelyi(1.0 + 0.2j, 2.0 + 0j, 1.0) is None


def test_inversion_refuses(monkeypatch):
    assert special_module.polylog_inversion(2.0 + 0j, 0.5 + 0j) is None
    assert special_module.polylog_inversion(2.0 + 0j, 2.0 + 0j) is None
    monkeypatch.setattr(special_module, "gamma", lambda *a, **k: 0j)
    assert special_module.polylog_inversion(3.0 + 0.5j, 3j) is None
    monkeypatch.undo()
    monkeypatch.setattr(
        special_module,
        "lerch_phi",
        lambda *a, **k: (complex("nan"), "none", np.inf, np.inf, 0),
    )
    assert special_module.polylog_inversion(3.0 + 0.5j, 3j) is None


def test_hasse_refuses_what_it_cannot_do():
    assert special_module.lerch_hasse_dd(0.5 + 0j, 2.0 + 0j, -1.0) is None
    assert special_module.lerch_hasse_dd(2.0 + 0j, 2.0 + 0j, 1.0) is None
    assert special_module.lerch_hasse_dd(-0.8 + 0.1j, 2.0 + 0j, 1.0 + 1j) is None
    assert special_module.lerch_hasse_dd(-0.8 + 0.1j, 2.0 + 0j, 1.0, max_n=5) is None


def test_uniform_ml_refuses_small_a_and_large_s():
    assert special_module.lerch_uniform_ml(1.5 + 0.5j, 3.0 + 0j, 10.0) is None
    assert special_module.lerch_uniform_ml(1.5 + 0.5j, 300.0 + 0j, 300.0) is None
    assert special_module.lerch_uniform_ml(0.9 + 0j, 3.0 + 1j, 300.0) is None


def test_selector_reports_the_best_estimate_when_none_is_good(monkeypatch):
    f = LerchTranscendent(tol=1e-30)
    value, est, kappa, way = f.estimate(0.3 + 0.2j, 2.5 + 1.0j, 1.5)
    assert np.isnan(value)
    assert way == "none"
    assert est > 1e-30
    monkeypatch.setattr(special_module, "lerch_direct", lambda *a, **k: None)
    assert lerch_phi(0.3 + 0.2j, 2.5 + 1.0j, 1.5)[1] in ("hasse_dd", "none")


def test_polylog_returns_the_inversion_estimate_when_it_is_too_loose():
    out = polylog(3.0 + 0.5j, 3j, tol=1e-30)
    assert np.isnan(out[0])
    assert out[1] == "none"


def test_hurwitz_regular_gives_up_when_n_is_too_large():
    assert special_module.hurwitz_regular(-300.0 + 300.0j, 0.01 + 0j) is None
