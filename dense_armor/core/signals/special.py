"""The Hurwitz zeta function, the Lerch transcendent and the polylogarithm for complex arguments, in double-double arithmetic.

Pure Python and NumPy, with no other dependency: the double-double arithmetic (a number is a pair of floats whose sum is
exact, about 32 digits), the Euler-Maclaurin formula for the Hurwitz zeta function ``zeta(s, a)`` with the regular limit
at the pole ``s = 1``, a complex gamma function (the Stirling series after a shift), and a selector between five ways of
computing the Lerch transcendent ``Phi(z, s, a)`` and the polylogarithm ``Li_s(z)``. Each way has an estimate of its own
relative error from the cancellation index ``kappa`` (the sum of the absolute values of the terms over the absolute
value of their sum), and the result is NaN where no way has an estimated error of at most ``tol``; there is no slower
fallback. The estimates are empirical (they held on every answered point of the blind tests of the paper), not proved
bounds. The classes are :class:`HurwitzZeta`, :class:`LerchTranscendent` and :class:`Polylogarithm`.

The functions return tuples: ``hurwitz_zeta(s, a)`` gives ``(value, kappa, estimate, terms)`` and ``lerch_phi`` and
``polylog`` give ``(value, branch, estimate, kappa, terms)``, with NaN and the branch ``"none"`` where there is no answer.

References:
    Pennacchio, S. (2026). *The Hurwitz zeta function and the Lerch transcendent for complex arguments in double-double
    arithmetic, in C++17, with an estimate of their own error.*
    https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/hurwitz_lerch/

    Johansson, F. (2013). *Rigorous high-precision computation of the Hurwitz zeta function and its derivatives.*
    arXiv:1309.2877.
"""

from __future__ import annotations

import cmath
import math
from fractions import Fraction
from typing import Any

import numpy as np

from dense_armor.roles import Root

__all__ = [
    "HurwitzZeta",
    "LerchTranscendent",
    "Polylogarithm",
    "gamma",
    "hurwitz_zeta",
    "lerch_phi",
    "polylog",
]

EPS = 2.220446049250313e-16
EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992

# ---------------------------------------------------------------------------
# double-double arithmetic: a number is a pair (hi, lo) of floats with hi + lo exact, abs(lo) <= ulp(hi) / 2
# ---------------------------------------------------------------------------


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def split(a):
    t = 134217729.0 * a
    hi = t - (t - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(a, b):
    s1, s2 = two_sum(a[0], b[0])
    t1, t2 = two_sum(a[1], b[1])
    s2 += t1
    s1, s2 = quick_two_sum(s1, s2)
    s2 += t2
    return quick_two_sum(s1, s2)


def dd_neg(a):
    return (-a[0], -a[1])


def dd_sub(a, b):
    return dd_add(a, dd_neg(b))


def dd_mul(a, b):
    p1, p2 = two_prod(a[0], b[0])
    p2 += a[0] * b[1] + a[1] * b[0]
    return quick_two_sum(p1, p2)


def dd_mul_d(a, b):
    p1, p2 = two_prod(a[0], b)
    p2 += a[1] * b
    return quick_two_sum(p1, p2)


def dd_div(a, b):
    q1 = a[0] / b[0]
    r = dd_sub(a, dd_mul_d(b, q1))
    q2 = r[0] / b[0]
    r = dd_sub(r, dd_mul_d(b, q2))
    q3 = r[0] / b[0]
    q1, q2 = quick_two_sum(q1, q2)
    return dd_add((q1, q2), (q3, 0.0))


LN2 = (0.6931471805599453, 2.3190468138462996e-17)
TWO_PI = (6.283185307179586, 2.4492935982947064e-16)


def dd_exp(x):
    k = round(x[0] / LN2[0])
    r = dd_mul_d(dd_sub(x, dd_mul_d(LN2, float(k))), 1.0 / 512.0)
    p = dd_mul(r, r)
    s = dd_add(r, dd_mul_d(p, 0.5))
    p = dd_mul(p, r)
    t = dd_div(p, (6.0, 0.0))
    s = dd_add(s, t)
    for n in range(4, 10):
        p = dd_mul(p, r)
        t = dd_div(p, (float(math.factorial(n)), 0.0))
        s = dd_add(s, t)
    for _ in range(9):
        s = dd_add(dd_mul_d(s, 2.0), dd_mul(s, s))
    s = dd_add(s, (1.0, 0.0))
    return (math.ldexp(s[0], k), math.ldexp(s[1], k))


def dd_log(x):
    y = (math.log(x[0]), 0.0)
    e = dd_exp(dd_neg(y))
    return dd_add(y, dd_sub(dd_mul(x, e), (1.0, 0.0)))


def dd_sincos(x):
    k = round(x[0] / TWO_PI[0])
    r = dd_sub(x, dd_mul_d(TWO_PI, float(k)))
    r = dd_mul_d(r, 1.0 / 16.0)
    r2 = dd_mul(r, r)
    sn, cs = r, (1.0, 0.0)
    term_s, term_c = r, (1.0, 0.0)
    for n in range(1, 16):
        term_c = dd_div(dd_mul(term_c, r2), (float((2 * n - 1) * (2 * n)), 0.0))
        term_c = dd_neg(term_c)
        term_s = dd_div(dd_mul(term_s, r2), (float((2 * n) * (2 * n + 1)), 0.0))
        term_s = dd_neg(term_s)
        cs = dd_add(cs, term_c)
        sn = dd_add(sn, term_s)
    for _ in range(4):
        sn, cs = (
            dd_mul_d(dd_mul(sn, cs), 2.0),
            dd_sub((1.0, 0.0), dd_mul_d(dd_mul(sn, sn), 2.0)),
        )
    return sn, cs


# complex double-double: a pair (re, im) of double-double numbers


def c_add(a, b):
    return (dd_add(a[0], b[0]), dd_add(a[1], b[1]))


def c_sub(a, b):
    return (dd_sub(a[0], b[0]), dd_sub(a[1], b[1]))


def c_mul(a, b):
    return (
        dd_sub(dd_mul(a[0], b[0]), dd_mul(a[1], b[1])),
        dd_add(dd_mul(a[0], b[1]), dd_mul(a[1], b[0])),
    )


def c_div(a, b):
    den = dd_add(dd_mul(b[0], b[0]), dd_mul(b[1], b[1]))
    num = c_mul(a, (b[0], dd_neg(b[1])))
    return (dd_div(num[0], den), dd_div(num[1], den))


def c_abs(a):
    return math.hypot(a[0][0], a[1][0])


NAN = complex(float("nan"), float("nan"))
KAPPA_MAX = 2.0**106
JMAX = 60


def _bernoulli(n_max):
    b = [Fraction(0)] * (n_max + 1)
    b[0] = Fraction(1)
    for m in range(1, n_max + 1):
        b[m] = -sum(math.comb(m + 1, k) * b[k] for k in range(m)) / (m + 1)
    return b


def _dd_of(fr):
    hi = float(fr)
    return (hi, float(fr - Fraction(hi)))


_B = _bernoulli(2 * JMAX + 2)
COEF = [None] + [_dd_of(_B[2 * j] / math.factorial(2 * j)) for j in range(1, JMAX + 1)]

ZERO = (0.0, 0.0)
ONE = (1.0, 0.0)
C_ONE = (ONE, ZERO)
C_ZERO = (ZERO, ZERO)


def c_neg(a):
    return (dd_neg(a[0]), dd_neg(a[1]))


def c_real(a, x):
    return (dd_mul(a[0], x), dd_mul(a[1], x))


def dd_atan2(y, x):
    t0 = math.atan2(y[0], x[0])
    sn, cs = dd_sincos((t0, 0.0))
    num = dd_add(dd_mul(y, cs), dd_neg(dd_mul(x, sn)))
    den = dd_add(dd_mul(x, cs), dd_mul(y, sn))
    return dd_add((t0, 0.0), dd_div(num, den))


def c_log(w):
    r2 = dd_add(dd_mul(w[0], w[0]), dd_mul(w[1], w[1]))
    return (dd_mul_d(dd_log(r2), 0.5), dd_atan2(w[1], w[0]))


def c_exp(z):
    e = dd_exp(z[0])
    sn, cs = dd_sincos(z[1])
    return (dd_mul(e, cs), dd_mul(e, sn))


def c_dd(x):
    x = complex(x)
    return ((x.real, 0.0), (x.imag, 0.0))


def _phi(x):
    """sum_{n>=0} x^n / (n+1)!, the series of (exp(x) - 1) / x, for a complex double-double x with abs(x) < 0.5."""
    total, term = C_ONE, C_ONE
    for n in range(1, 40):
        term = c_div(c_mul(term, x), c_dd(n + 1))
        total = c_add(total, term)
        if c_abs(term) < 1e-34:
            break
    return total


def hurwitz_regular(s, a, eps=None, split=True):
    """zeta(s, a) - 1/(s - 1) as a complex double-double, with the cancellation index of the terms of the formula.

    With `eps` given, s = 1 + eps is taken exactly (in double-double), so that s - 1 = eps is not lost to rounding when
    abs(eps) < 1e-16. With `split` false the pole term w^(1-s)/(s-1) is kept whole and the result is zeta(s, a) itself, which
    avoids a cancellation between 1/(s-1) and the regular part when abs(s - 1) is large. Returns (regular part, sum of the
    absolute values of the terms, number of terms) or None.
    """
    a = complex(a)
    if eps is not None:
        eps = complex(eps)
        s = 1.0 + eps
        s_dd = ((two_sum(1.0, eps.real)), (eps.imag, 0.0))
        eps_dd = c_dd(eps)
    else:
        s = complex(s)
        s_dd = c_dd(s)
        eps_dd = c_sub(s_dd, C_ONE)
    if a.real <= 0.0 or abs(s) > 400.0:
        return None
    a_dd = c_dd(a)
    eps = eps_dd
    n = max(10, int(abs(s) / 2.0) + 4)
    partial, k_done, abs_sum = C_ZERO, 0, 0.0
    for attempt in range(14):
        while k_done < n:
            w_k = c_add(a_dd, c_dd(k_done))
            t = c_exp(c_mul(c_neg(s_dd), c_log(w_k)))
            partial = c_add(partial, t)
            abs_sum += c_abs(t)
            k_done += 1
        w = c_add(a_dd, c_dd(n))
        lw = c_log(w)
        w_pow = c_exp(c_mul(c_neg(s_dd), lw))
        x = c_neg(c_mul(eps, lw))
        if not split:
            pole = c_div(c_mul(w, w_pow), eps)
        elif c_abs(x) < 0.5:
            pole = c_neg(c_mul(lw, _phi(x)))
        else:
            pole = c_div(c_sub(c_mul(w, w_pow), C_ONE), eps)
        total = c_add(partial, pole)
        abs_pole = c_abs(pole)
        half = c_real(w_pow, (0.5, 0.0))
        total = c_add(total, half)
        winv = c_div(C_ONE, w)
        winv2 = c_mul(winv, winv)
        poch = s_dd
        wodd = winv
        extra = 0.0
        converged = False
        prev = float("inf")
        used = 0
        for j in range(1, JMAX + 1):
            term = c_mul(c_real(c_mul(poch, w_pow), COEF[j]), wodd)
            m = c_abs(term)
            if m > prev * 1.0 and j > 3:
                break
            total = c_add(total, term)
            extra += m
            used = j
            prev = m
            if m <= 1e-33 * max(c_abs(total), 1e-300):
                converged = True
                break
            poch = c_mul(
                poch, c_mul(c_add(s_dd, c_dd(2 * j - 1)), c_add(s_dd, c_dd(2 * j)))
            )
            wodd = c_mul(wodd, winv2)
        if converged:
            return total, abs_sum + abs_pole + c_abs(half) + extra, n + used
        n = int(n * 1.6) + 4
        if n > 6000:
            return None
    return None


def hurwitz_zeta(s, a, eps=None, tol=1e-10):
    """zeta(s, a) for complex s != 1 and complex a with Re a > 0; with `eps`, s = 1 + eps exactly (see hurwitz_regular).

    Returns (value, kappa, estimated relative error, terms). The value is NaN (and kappa, error and terms follow) when
    Re a <= 0, s = 1, the series does not converge, kappa is above 2^106 (every bit of the double-double is lost) or the
    estimated relative error is above `tol`.
    """
    a = complex(a)
    s = complex(s) if eps is None else 1.0 + complex(eps)
    if not all(math.isfinite(x) for x in (a.real, a.imag, s.real, s.imag)):
        return NAN, float("inf"), float("inf"), 0
    if (eps is None and s == 1.0) or (eps is not None and complex(eps) == 0.0):
        return NAN, float("inf"), float("inf"), 0
    eps_dd = c_dd(eps) if eps is not None else c_sub(c_dd(s), C_ONE)
    split = c_abs(eps_dd) < 0.5
    try:
        r = hurwitz_regular(s, a, eps, split)
    except OverflowError:
        return NAN, float("inf"), float("inf"), 0
    if r is None:
        return NAN, float("inf"), float("inf"), 0
    reg, abs_sum, terms = r
    pole = c_div(C_ONE, eps_dd) if split else C_ZERO
    z = c_add(reg, pole)
    zabs = c_abs(z)
    if zabs == 0.0:
        return NAN, float("inf"), float("inf"), terms
    kappa = (abs_sum + c_abs(pole)) / zabs
    est = 2e-29 * kappa + 1.2e-16
    if kappa > KAPPA_MAX or est > tol:
        return NAN, kappa, est, terms
    value = complex(z[0][0] + z[0][1], z[1][0] + z[1][1])
    return value, kappa, est, terms


def digamma(a):
    """psi(a) = -(zeta(s, a) - 1/(s - 1)) at s = 1, for Re a > 0; returns (value, kappa)."""
    r = hurwitz_regular(1.0, a)
    if r is None:
        return NAN, float("inf")
    reg, abs_sum, terms = r
    zabs = c_abs(reg)
    return complex(-(reg[0][0] + reg[0][1]), -(reg[1][0] + reg[1][1])), (
        abs_sum / zabs if zabs else float("inf")
    )


# ---------------------------------------------------------------------------
# the ways of computing the Lerch transcendent; each returns (value, estimated relative error, cancellation index, terms) or None
# ---------------------------------------------------------------------------


def lerch_direct(z, s, a, max_k=600, window=5):
    ar = a.real if isinstance(a, complex) else a
    total, zk, streak, abs_sum = 0j, 1.0 + 0j, 0, 0.0
    big = 0.0
    for k in range(max_k):
        big = math.log(ar + k)
        term = zk * cmath.exp(-s * big)
        total += term
        abs_sum += abs(term)
        if k > int(abs(s)) + 5 and abs(term) <= 1e-17 * abs(total):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
        zk *= z
    else:
        return None
    if total == 0:
        return None
    kappa = abs_sum / abs(total)
    est = EPS * kappa * (4.0 + abs(s) * big + (k + 1))
    return total, est, kappa, k + 1


# ---------------------------------------------------------------------------
# the complex gamma function in double-double: the Stirling series after a shift, the reflection formula for Re z < 1/2
# ---------------------------------------------------------------------------

PI_DD = (float.fromhex("0x1.921fb54442d18p+1"), float.fromhex("0x1.1a62633145c07p-53"))
HALF_LN_2PI = (
    float.fromhex("0x1.d67f1c864beb5p-1"),
    float.fromhex("-0x1.65b5a1b7ff5dfp-55"),
)
_GAMMA_FACT = []
_f = (1.0, 0.0)
for _k in range(1, 21):
    if _k >= 2:
        _f = dd_mul_d(_f, float((2 * _k - 3) * (2 * _k - 2)))
    _GAMMA_FACT.append(dd_mul(COEF[_k], _f))


def c_gamma(z):
    """Gamma(z) for a complex double-double z, or None when the value leaves the range of a double."""
    if z[0][0] < 0.5:
        w = (dd_sub(ONE, z[0]), dd_neg(z[1]))
        gw = c_gamma(w)
        if gw is None:
            return None
        sn, cs = dd_sincos(dd_mul(PI_DD, z[0]))
        t = dd_mul(PI_DD, z[1])
        if abs(t[0]) > 700.0:
            return None
        e = dd_exp(t)
        ei = dd_div(ONE, e)
        ch = dd_mul_d(dd_add(e, ei), 0.5)
        sh = dd_mul_d(dd_sub(e, ei), 0.5)
        den = c_mul((dd_mul(sn, ch), dd_mul(cs, sh)), gw)
        if c_abs(den) == 0.0:
            return None
        inv = c_div(C_ONE, den)
        return (dd_mul(PI_DD, inv[0]), dd_mul(PI_DD, inv[1]))
    w, prod, shifts = z, C_ONE, 0
    while w[0][0] < 20.0:
        prod = c_mul(prod, w)
        w = c_add(w, C_ONE)
        shifts += 1
    lw = c_log(w)
    half = ((0.5, 0.0), ZERO)
    s = c_sub(c_mul(c_sub(w, half), lw), w)
    s = c_add(s, (HALF_LN_2PI, ZERO))
    winv = c_div(C_ONE, w)
    winv2 = c_mul(winv, winv)
    wp = winv
    for k in range(20):
        s = c_add(s, c_real(wp, _GAMMA_FACT[k]))
        wp = c_mul(wp, winv2)
    try:
        g = c_exp(s)
    except OverflowError:
        return None
    if not math.isfinite(g[0][0]) or not math.isfinite(g[1][0]):
        return None
    return c_div(g, prod) if shifts else g


def _to_complex(c):
    return complex(c[0][0] + c[0][1], c[1][0] + c[1][1])


def gamma(z):
    """Gamma(z) for a complex z, as a complex double, or NaN when the value is out of range."""
    r = c_gamma(c_dd(z))
    return NAN if r is None else _to_complex(r)


def lerch_erdelyi(z, s, a, max_k=120):
    ln_z = cmath.log(z)
    if abs(a * ln_z) > 2.0 or abs(z - 1.0) > 0.45:
        return None
    neg_ln_z = -ln_z
    is_pos_int = (
        abs(s.imag) < 1e-14 and s.real >= 1.0 and abs(s.real - round(s.real)) < 1e-13
    )
    m = int(round(s.real)) if is_pos_int else -1
    total, lnk, abs_sum = 0j, 1.0 + 0j, 0.0
    for k in range(max_k):
        if is_pos_int and k == m - 1:
            harmonic = sum(1.0 / j for j in range(1, m))
            psi, _ = digamma(complex(a))
            if psi != psi:
                return None
            term = lnk * (harmonic - EULER_GAMMA - psi - cmath.log(neg_ln_z))
        else:
            zeta_k = hurwitz_zeta(s - k, complex(a))[0]
            if zeta_k != zeta_k:
                return None
            term = zeta_k * lnk
        total += term
        abs_sum += abs(term)
        if k > max(m + 8, 15) and abs(term) <= 1e-17 * abs(total):
            break
        lnk *= ln_z / (k + 1)
    else:
        return None
    if not is_pos_int:
        g = gamma(1.0 - s)
        if g != g:
            return None
        g = g * cmath.exp((s - 1.0) * cmath.log(neg_ln_z))
        total += g
        abs_sum += abs(g)
    if total == 0 or not (math.isfinite(total.real) and math.isfinite(total.imag)):
        return None
    kappa = abs_sum / abs(total)
    est = EPS * kappa * (4.0 + (k + 1))
    return cmath.exp(-a * ln_z) * total, est, kappa, k + 1


def polylog_inversion(s, z):
    """Li_s(z) for abs(z) > 1 from Li_s(1/z) and a Hurwitz zeta of complex second argument:

        Li_s(z) = -(-1)^s Li_s(1/z) + (2 pi i)^s / Gamma(s) * zeta(1 - s, 1/2 + ln(-z) / (2 pi i)),

    with the principal branches, z not on [1, inf). Returns (value, estimated relative error, cancellation index,
    terms) or None. The Hurwitz zeta and the gamma function are the ones of this module, in double-double.
    """
    if abs(z) <= 1.0 or (z.imag == 0.0 and z.real >= 1.0):
        return None
    zi = 1.0 / z
    sub = lerch_phi(zi, s, 1.0)
    if sub[1] == "none":
        return None
    li_inv = zi * sub[0]
    lz = cmath.log(-z)
    ac = 0.5 + lz / complex(0, 2 * math.pi)
    zt, _, zt_est, _ = hurwitz_zeta(1.0 - s, ac)
    g = gamma(s)
    if g == 0 or not all(math.isfinite(x) for x in (g.real, g.imag, zt.real, zt.imag)):
        return None
    big_a = -cmath.exp(1j * math.pi * s) * li_inv
    big_b = cmath.exp(s * cmath.log(2j * math.pi)) / g * zt
    total = big_a + big_b
    if total == 0 or not (math.isfinite(total.real) and math.isfinite(total.imag)):
        return None
    kappa = (abs(big_a) + abs(big_b)) / abs(total)
    est = (
        EPS * kappa * (6.0 + 3.0 * abs(s))
        + sub[2] * abs(big_a) / abs(total)
        + zt_est * abs(big_b) / abs(total)
    )
    return total, est, kappa, sub[4]


def lerch_hasse_dd(z, s, a, max_n=170):
    w_ratio = abs(z / (1.0 - z))
    if w_ratio > 0.72 or a.imag != 0.0 or a.real <= 0.0:
        return None
    ar = a.real
    one_minus_z = (two_sum(1.0, -z.real), (-z.imag, 0.0))
    w = c_div(((-z.real, 0.0), (-z.imag, 0.0)), one_minus_z)
    pref = c_div(((1.0, 0.0), (0.0, 0.0)), one_minus_z)
    wabs = c_abs(w)
    d = []
    total = ((0.0, 0.0), (0.0, 0.0))
    wn = ((1.0, 0.0), (0.0, 0.0))
    fabs = []
    sum_abs = 0.0
    streak = 0
    for n in range(max_n):
        arg = two_sum(ar, float(n))
        lg = dd_log(arg)
        re = dd_mul_d(lg, -s.real)
        im = dd_mul_d(lg, -s.imag)
        ex = dd_exp(re)
        sn, cs = dd_sincos(im)
        fn = (dd_mul(ex, cs), dd_mul(ex, sn))
        d.append(fn)
        fabs.append(c_abs(fn))
        for j in range(n - 1, -1, -1):
            d[j] = c_sub(d[j], d[j + 1])
        term = c_mul(wn, d[0])
        total = c_add(total, term)
        s_n = 0.0
        c = 1.0
        for k in range(n + 1):
            s_n += c * fabs[k]
            c = c * (n - k) / (k + 1)
        sum_abs += (wabs**n) * s_n
        tt = c_abs(term)
        tot = c_abs(total)
        if n > 10 and tt <= 1e-17 * tot:
            streak += 1
            if streak >= 3:
                break
        else:
            streak = 0
        wn = c_mul(wn, w)
    else:
        return None
    val = c_mul(pref, total)
    value = complex(val[0][0] + val[0][1], val[1][0] + val[1][1])
    tot = c_abs(total)
    if tot == 0.0:
        return None
    kappa = sum_abs / tot
    est = 1e-27 * kappa + 2.0 * EPS
    return value, est, kappa, n + 1


def eulerian_scaled_ml(k, w, J=80):
    log_w = cmath.log(w)
    wm1 = w - 1.0
    s_ml = (wm1 / log_w) ** (k + 1)
    for j in range(1, J + 1):
        s_ml += (wm1 / (log_w + 2j * math.pi * j)) ** (k + 1)
        s_ml += (wm1 / (log_w - 2j * math.pi * j)) ** (k + 1)
    return s_ml / w


def lerch_uniform_ml(z, s, a, K_max=40, window=4):
    if abs(a) < 250.0 or abs(s) > 0.25 * abs(a):
        return None
    mu = s / a
    emu = cmath.exp(mu)
    w = emu / z
    r = z / (emu - z)
    pref = (emu / (emu - z)) * cmath.exp(-s * cmath.log(a))
    P = [1.0 + 0j, 0.0 + 0j]
    for k in range(1, K_max):
        P.append(k * (P[k] + s * P[k - 1]))
    total, rk, streak = 1.0 + 0j, r, 0
    for k in range(2, K_max):
        rk *= r
        sign = -1.0 if (k % 2 == 1) else 1.0
        term = sign * P[k] * (rk / (a**k)) * eulerian_scaled_ml(k, w, J=80)
        total += term
        if abs(term) <= 1e-17 * abs(total):
            streak += 1
            if streak >= window:
                break
        else:
            streak = 0
    else:
        return None
    return pref * total, 3e-11, 1.0, k


def lerch_phi(z, s, a, tol=1e-10):
    """Phi(z, s, a) for a > 0 real. Returns (value, branch, estimated relative error, cancellation index, terms).

    The value is NaN, with the branch "none", when no branch has an estimated error of at most `tol`, and for z on the
    cut [1, inf).
    """
    z, s, a = complex(z), complex(s), complex(a)
    if a.imag != 0.0 or a.real <= 0.0:
        return NAN, "none", float("inf"), float("inf"), 0
    if z.imag == 0.0 and z.real >= 1.0:
        return NAN, "none", float("inf"), float("inf"), 0
    if z == 0:
        return cmath.exp(-s * math.log(a.real)), "direct", EPS, 1.0, 1
    best = None
    tried = []
    if abs(z) <= 0.72:
        tried.append(("direct", lerch_direct))
    if abs(z - 1.0) <= 0.45 and abs(a * cmath.log(z)) <= 2.0:
        tried.append(("erdelyi", lerch_erdelyi))
    if abs(z / (1.0 - z)) <= 0.72:
        tried.append(("hasse_dd", lerch_hasse_dd))
    if abs(a) >= 250.0 and abs(s) <= 0.25 * abs(a):
        tried.append(("uniform_ml", lerch_uniform_ml))
    for name, fn in tried:
        r = fn(z, s, a)
        if r is None:
            continue
        if best is None or r[1] < best[1][1]:
            best = (name, r)
        if r[1] <= tol:
            return r[0], name, r[1], r[2], r[3]
    if best is not None:
        return NAN, "none", best[1][1], best[1][2], best[1][3]
    return NAN, "none", float("inf"), float("inf"), 0


def polylog(s, z, tol=1e-10):
    """Li_s(z) = z Phi(z, s, 1), with the same return as lerch_phi (the value is z times the value of Phi).

    For abs(z) > 1, where no branch of Phi answers, the inversion formula of `polylog_inversion` is tried.
    """
    s, z = complex(s), complex(z)
    v, branch, est, kappa, terms = lerch_phi(z, s, 1.0, tol)
    if branch != "none":
        return z * v, branch, est, kappa, terms
    r = polylog_inversion(s, z)
    if r is not None and r[1] <= tol:
        return r[0], "inversion", r[1], r[2], r[3]
    return (
        NAN,
        "none",
        (r[1] if r is not None else est),
        (r[2] if r is not None else kappa),
        terms,
    )


# ---------------------------------------------------------------------------
# the public classes
# ---------------------------------------------------------------------------


def _check_tol(tol: Any) -> float:
    try:
        t = float(tol)
    except (TypeError, ValueError):
        raise ValueError(f"tol must be a positive number, got {tol!r}") from None
    if not (t > 0.0 and math.isfinite(t)):
        raise ValueError(f"tol must be a positive number, got {tol!r}")
    return t


def _broadcast(*arrays: Any) -> tuple[np.ndarray, ...]:
    out = np.broadcast_arrays(*[np.asarray(a, dtype=np.complex128) for a in arrays])
    return tuple(out)


class HurwitzZeta(Root):
    """The Hurwitz zeta function ``zeta(s, a) = sum_{k >= 0} (a + k)^(-s)`` for complex ``s`` and ``a``, in double-double.

    The function is computed by the Euler-Maclaurin formula in double-double arithmetic (about 32 digits) and
    rounded to a double. Near the pole ``s = 1`` the regular part ``zeta(s, a) - 1/(s - 1)`` is computed (at
    ``s = 1`` it is ``-psi(a)``); ``near_one`` takes the offset ``eps = s - 1`` exactly, so it works for
    ``abs(eps)`` below ``1e-16``. Every value comes with an estimate of its relative error,
    ``2e-29 kappa + 1.2e-16``, from the cancellation index ``kappa`` (the sum of the absolute values of the
    terms over the absolute value of their sum). A point whose estimate is above ``tol``, whose ``kappa`` is
    above ``2^106``, where the series does not converge, or with ``Re a <= 0``, ``s = 1`` or ``abs(s) > 400``,
    gives NaN: there is no slower fallback. In practice every point with ``Re s >= 0`` is answered and
    most points with ``Re s`` below ``-60`` are NaN.

    The estimate is empirical: it held on every answered point of the blind tests of the paper below, and it is
    not a proved bound.

    Args:
        tol: the largest estimated relative error that is answered, default ``1e-10``.

    Raises:
        ValueError: on ``tol`` that is not a positive number (at the first call).

    Examples:
        >>> import numpy as np
        >>> from dense_armor.core.signals.special import HurwitzZeta
        >>> z = HurwitzZeta()
        >>> bool(abs(z.predict(2.0, 1.0) - np.pi**2 / 6) < 1e-15)
        True
        >>> bool(np.isnan(z.predict(1.0, 1.0)))
        True

    References:
        Pennacchio, S. (2026). *The Hurwitz zeta function and the Lerch transcendent for complex arguments in
        double-double arithmetic, in C++17, with an estimate of their own error.*
        https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/hurwitz_lerch/

        Johansson, F. (2013). *Rigorous high-precision computation of the Hurwitz zeta function and its
        derivatives.* arXiv:1309.2877. The Euler-Maclaurin formula and its remainder bound (Theorem 1).
    """

    budget_s: float = 5e-2
    memory_class: str = "O(n)"

    def __init__(self, tol: float = 1e-10) -> None:
        self.tol = tol

    def _eval(
        self, s: Any, a: Any, eps: Any = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tol = _check_tol(self.tol)
        if eps is None:
            s_, a_ = _broadcast(s, a)
            e_ = np.zeros(s_.shape, dtype=np.complex128)
        else:
            e_, a_ = _broadcast(eps, a)
            s_ = 1.0 + e_
        val = np.full(s_.shape, np.nan + 1j * np.nan)
        est = np.full(s_.shape, np.inf)
        kap = np.full(s_.shape, np.inf)
        for idx in np.ndindex(s_.shape):
            v, k, e, _ = hurwitz_zeta(
                complex(s_[idx]),
                complex(a_[idx]),
                eps=(complex(e_[idx]) if eps is not None else None),
                tol=tol,
            )
            val[idx], kap[idx], est[idx] = v, k, e
        return val, est, kap

    def predict(self, s: Any, a: Any = 1.0) -> np.ndarray:
        """``zeta(s, a)`` for complex ``s`` and ``a`` (arrays broadcast), NaN where it is not answered.

        Returns a real array when every input is real and every answered value has no imaginary part,
        otherwise a complex array; a scalar input gives a NumPy scalar.
        """
        val = self._eval(s, a)[0]
        return _simplify(val, s, a)

    def near_one(self, eps: Any, a: Any = 1.0) -> np.ndarray:
        """``zeta(1 + eps, a)`` with the offset ``eps`` taken exactly, NaN where it is not answered."""
        val = self._eval(None, a, eps=eps)[0]
        return _simplify(val, eps, a)

    def estimate(
        self, s: Any, a: Any = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(value, estimated relative error, cancellation index)``; the last two are infinite where the value is NaN."""
        return self._eval(s, a)


def _simplify(val: np.ndarray, *inputs: Any) -> np.ndarray:
    real_in = all(np.isrealobj(np.asarray(x)) for x in inputs)
    if real_in and not np.any(np.abs(val.imag) > 0.0):
        val = val.real
    return val[()] if val.ndim == 0 else val


class LerchTranscendent(Root):
    """The Lerch transcendent ``Phi(z, s, a) = sum_{k >= 0} z^k (a + k)^(-s)`` for complex ``z`` and ``s`` and real ``a > 0``.

    A selector chooses by the regime of the arguments and by the cancellation index between five ways of
    computing the function: the defining series (``abs(z) <= 0.72``), an expansion in ``ln z`` with Hurwitz zeta,
    gamma and digamma coefficients (around ``z = 1``), Hasse's series in double-double (``abs(z / (1 - z)) <= 0.72``),
    a uniform expansion for large ``a`` (``a >= 250``, ``abs(s) <= 0.25 a``) and, for the polylogarithm only, an
    inversion formula for ``abs(z) > 1`` (see :class:`Polylogarithm`). It takes the first way whose estimated
    relative error is at most ``tol``; if there is none, or ``z`` is on the cut ``[1, inf)``, or ``a <= 0`` or not
    real, the value is NaN. The share of answered points is 40 % to 93 % on the samples of the paper (about half of
    the disc ``abs(z) <= 3`` is NaN), and no answered point had an error above ``1e-10`` or above its estimate; the
    estimates are empirical, not bounds.

    Args:
        tol: the largest estimated relative error that is answered, default ``1e-10``.

    Raises:
        ValueError: on ``tol`` that is not a positive number (at the first call).

    Examples:
        >>> from dense_armor.core.signals.special import LerchTranscendent
        >>> import numpy as np
        >>> f = LerchTranscendent()
        >>> bool(abs(f.predict(0.5, 2.0, 1.0) - 1.164481052930025) < 1e-12)
        True
        >>> bool(np.isnan(f.predict(2.0, 2.0, 1.0)))
        True

    References:
        Pennacchio, S. (2026). *The Hurwitz zeta function and the Lerch transcendent for complex arguments in
        double-double arithmetic, in C++17, with an estimate of their own error.*
        https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/hurwitz_lerch/

        Erdelyi, A., Magnus, W., Oberhettinger, F. and Tricomi, F. G. (1953). *Higher Transcendental Functions*,
        Volume I, Section 1.11. Hasse, H. (1930). *Ein Summierungsverfahren fuer die Riemannsche zeta-Reihe.*
        Mathematische Zeitschrift 32, 458-464. These are the sources of the series; they were not read for this
        class.
    """

    budget_s: float = 1e-1
    memory_class: str = "O(n)"

    def __init__(self, tol: float = 1e-10) -> None:
        self.tol = tol

    def _eval(
        self, z: Any, s: Any, a: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tol = _check_tol(self.tol)
        z_, s_, a_ = _broadcast(z, s, a)
        val = np.full(z_.shape, np.nan + 1j * np.nan)
        est = np.full(z_.shape, np.inf)
        kap = np.full(z_.shape, np.inf)
        branch = np.full(z_.shape, "none", dtype=object)
        for idx in np.ndindex(z_.shape):
            v, br, e, k, _ = lerch_phi(
                complex(z_[idx]), complex(s_[idx]), complex(a_[idx]), tol
            )
            val[idx], branch[idx], est[idx], kap[idx] = v, br, e, k
        return val, est, kap, branch

    def predict(self, z: Any, s: Any, a: Any = 1.0) -> np.ndarray:
        """``Phi(z, s, a)`` (arrays broadcast), NaN where no way is good enough."""
        val = self._eval(z, s, a)[0]
        return _simplify(val, z, s, a)

    def estimate(
        self, z: Any, s: Any, a: Any = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(value, estimated relative error, cancellation index, name of the way that answered)``; the name is ``"none"`` where the value is NaN."""
        return self._eval(z, s, a)


class Polylogarithm(Root):
    """The polylogarithm ``Li_s(z) = z Phi(z, s, 1)`` for complex ``s`` and ``z``.

    The ways of :class:`LerchTranscendent` are tried with ``a = 1``; for ``abs(z) > 1``, where none answers, the
    inversion formula ``Li_s(z) = -(-1)^s Li_s(1/z) + (2 pi i)^s / Gamma(s) zeta(1 - s, 1/2 + ln(-z) / (2 pi i))``
    is used, with the Hurwitz zeta function and the gamma function in double-double. It raises the share of answered
    points on the sample of the paper from 49 % to 84 % (81 % on the C++ sample). NaN on the cut ``[1, inf)`` and
    where no way has an estimated error of at most ``tol``.

    Args:
        tol: the largest estimated relative error that is answered, default ``1e-10``.

    Raises:
        ValueError: on ``tol`` that is not a positive number (at the first call).

    Examples:
        >>> from dense_armor.core.signals.special import Polylogarithm
        >>> import numpy as np
        >>> li = Polylogarithm()
        >>> bool(abs(li.predict(2.0, 0.5) - 0.5822405264650125) < 1e-12)
        True

    References:
        Pennacchio, S. (2026). *The Hurwitz zeta function and the Lerch transcendent for complex arguments in
        double-double arithmetic, in C++17, with an estimate of their own error.*
        https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/hurwitz_lerch/
    """

    budget_s: float = 1e-1
    memory_class: str = "O(n)"

    def __init__(self, tol: float = 1e-10) -> None:
        self.tol = tol

    def _eval(
        self, s: Any, z: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tol = _check_tol(self.tol)
        s_, z_ = _broadcast(s, z)
        val = np.full(z_.shape, np.nan + 1j * np.nan)
        est = np.full(z_.shape, np.inf)
        kap = np.full(z_.shape, np.inf)
        branch = np.full(z_.shape, "none", dtype=object)
        for idx in np.ndindex(z_.shape):
            v, br, e, k, _ = polylog(complex(s_[idx]), complex(z_[idx]), tol)
            val[idx], branch[idx], est[idx], kap[idx] = v, br, e, k
        return val, est, kap, branch

    def predict(self, s: Any, z: Any) -> np.ndarray:
        """``Li_s(z)`` (arrays broadcast), NaN where it is not answered."""
        val = self._eval(s, z)[0]
        return _simplify(val, s, z)

    def estimate(
        self, s: Any, z: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(value, estimated relative error, cancellation index, name of the way that answered)``."""
        return self._eval(s, z)
