# Special functions: how do I compute the Hurwitz zeta function, the Lerch transcendent or a polylogarithm, and know when to trust the answer?

A model sometimes needs `sum_k (a + k)^(-s)` for a complex `s`: a spectral density, a partition function, a Zipf-like weight with a complex exponent. In double precision most of the plane is lost to cancellation: the terms are large and nearly opposite, and the result keeps few digits. The three classes of this page compute the Hurwitz zeta function `HurwitzZeta`, the Lerch transcendent `LerchTranscendent` and the polylogarithm `Polylogarithm` in double-double arithmetic (about 32 digits inside, a double out), and each answer comes with an estimate of its own relative error. When no way of computing the function is good enough, the answer is NaN: there is no slow fallback. They are batch tools: there is no `learn_one`.

The steps below go from the Riemann zeta function to a polylogarithm outside the unit disc, each one on the one before.

## 1. The Riemann zeta function, as a special case

`HurwitzZeta().predict(s, a)` is `zeta(s, a) = sum_{k >= 0} (a + k)^(-s)`, continued to every `s` except the pole at `s = 1`. With `a = 1` it is the Riemann zeta function.

```python
from dense_armor.core.signals.special import HurwitzZeta

z = HurwitzZeta()
print(repr(z.predict(2.0, 1.0)))
```

```
np.float64(1.6449340668482264)
```

The value is `pi^2 / 6`, to the last digit of a double. Real inputs give a real result; complex `s` or `a` give a complex one, and arrays are broadcast.

## 2. An estimate of the error with every value

`estimate` returns the value, an estimate of its relative error and the cancellation index `kappa`, the sum of the absolute values of the terms that were added over the absolute value of their sum.

```python
from dense_armor.core.signals.special import HurwitzZeta

value, est, kappa = HurwitzZeta().estimate(0.5 + 14j, 1.0)
print(value, est, kappa)
```

```
(0.02224114260999359-0.10325812326645006j) 1.200000000015652e-16 78.25971533208475
```

The terms are 78 times larger than the result, which costs nothing visible: the double-double has digits to spare. The estimate is `2e-29 kappa + 1.2e-16`, the first term for the double-double and the second for the rounding of the result to a double. It is not a proved bound: it held on every answered point of the blind tests of the paper (Details).

## 3. Near the pole

At `s = 1` the function is infinite, and near it `zeta(1 + eps, a)` is about `1/eps`. In a double `1 + 1e-20` is `1`, so `s` cannot carry a small offset. `near_one` takes the offset `eps` itself.

```python
from dense_armor.core.signals.special import HurwitzZeta

z = HurwitzZeta()
print(1 + 1e-20 == 1.0, z.predict(1 + 1e-20, 1.5))
print(repr(z.near_one(1e-20, 1.5)))
```

```
True nan
(1e+20+0j)
```

The first call has `s = 1` exactly and is NaN. The second is `1/eps` with the regular part `-psi(a)` added, which is below the last digit of a double here.

## 4. NaN where the answer would be wrong

For a large negative `Re s` the terms cancel so much that even double-double cannot keep the digits. The class then returns NaN and says why:

```python
from dense_armor.core.signals.special import HurwitzZeta

value, est, kappa = HurwitzZeta().estimate(-30 + 25j, 2 + 1j)
print(value, est, kappa)
```

```
(nan+nanj) 3.1615163934248323e-10 1.5807575967124163e+19
```

The terms are `1.6e19` times larger than the result, so the estimate, `3.2e-10`, is above the tolerance `1e-10` and no value is given. A looser `tol`, `HurwitzZeta(tol=1e-8)`, answers this point. The same rule refuses `Re a <= 0`, `abs(s) > 400` and a series that does not converge. In practice the answer depends on `Re s`: in the blind test every point with `Re s` from 0 to 100 and `abs(Im s)` up to 100 was answered, about 11 % of the points with `Re s` in `[-20, 0)` were NaN, and almost all those below `-60`.

## 5. The Lerch transcendent

`LerchTranscendent().predict(z, s, a)` is `Phi(z, s, a) = sum_{k >= 0} z^k (a + k)^(-s)` for complex `z` and `s` and real `a > 0`; it contains the Hurwitz zeta function at `z = 1`. A selector chooses between the defining series, an expansion in `ln z` for `z` near 1, Hasse's series in double-double and a uniform expansion for large `a`, and takes the first one whose estimated error is at most `tol`. `estimate` also returns the name of the way that answered.

```python
from dense_armor.core.signals.special import LerchTranscendent

f = LerchTranscendent()
value, est, kappa, way = f.estimate(-0.52 - 0.16j, -18 + 16j, 0.68)
print(value, est, kappa, way)
```

```
(-2381584495164.8257+3793787792726.0674j) 4.441266550646943e-16 37445214.63164286 hasse_dd
```

For this point the defining series is not used, because it loses digits: its own cancellation index is `2.7e7` and its estimated error `1.8e-6`, above the tolerance, so the selector takes Hasse's series, which has an estimated error of `4e-16`. A point on the cut `z >= 1`, with `a <= 0` or a non-real `a`, is NaN with the name `"none"`.

## 6. The polylogarithm, also outside the unit disc

`Polylogarithm().predict(s, z)` is `Li_s(z) = z Phi(z, s, 1)`. For `abs(z) > 1`, where none of the ways of the previous step answers, an inversion formula writes `Li_s(z)` with `Li_s(1/z)` and a Hurwitz zeta function of complex second argument, which is what the first steps computed.

```python
from dense_armor.core.signals.special import Polylogarithm

value, est, kappa, way = Polylogarithm().estimate(3.0 + 0.5j, 3j)
print(value, est, kappa, way)
```

```
(-0.8574324904483814+2.736512475826842j) 3.897354879729499e-15 1.0461896194121925 inversion
```

On the cut (`z` real and at least 1) the function is not defined and is NaN: `Polylogarithm().predict(2.0, 2.0)` is NaN with the way `"none"`.

## Details

### References

- Pennacchio, S. (2026). *The Hurwitz zeta function and the Lerch transcendent for complex arguments in double-double arithmetic, in C++17, with an estimate of their own error.* [Paper](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/hurwitz_lerch/). The algorithm, the estimate, the blind tests and the limits of this page; the classes here are its Python version.
- Johansson, F. (2013). *Rigorous high-precision computation of the Hurwitz zeta function and its derivatives.* arXiv:1309.2877. The Euler-Maclaurin formula and the bound of its remainder (Theorem 1), against which the paper checks the remainder of the code.
- Erdelyi, A., Magnus, W., Oberhettinger, F. and Tricomi, F. G. (1953). *Higher Transcendental Functions*, Volume I, Section 1.11, and Hasse, H. (1930). *Ein Summierungsverfahren fuer die Riemannsche zeta-Reihe*, Mathematische Zeitschrift 32, 458-464: the sources of the expansion in `ln z` and of Hasse's series. They were not read for this page.

### Choices stated explicitly

- **Method.** The Hurwitz zeta function is computed by the Euler-Maclaurin formula with up to 60 Bernoulli terms in double-double arithmetic (`exp`, `log`, `sin` and `cos` written for it); for `abs(s - 1) < 0.5` the pole is split off and the regular part is summed. The complex gamma function needed by the expansion in `ln z` and by the inversion is the Stirling series after a shift to `Re z >= 20`, and the reflection formula for `Re z < 1/2`, also in double-double.
- **Parameters.** `tol` is stored as given. A `tol` that is not a positive finite number raises `ValueError` at the first call. The evaluation methods do not raise on a point: an unusable point is NaN.
- **Dtype.** The classes compute in float64 (double-double inside) whatever the default dtype of the library is, and return NumPy arrays. A JAX array is accepted as input and converted with `numpy.asarray`; they are not differentiable through JAX.

### Measured behaviour

Against values computed at 800 bits, on points that no constant was fitted to (paper): for the Hurwitz zeta function 4,500 points of five domains gave no answered value with an error above `1e-10` and none above its estimate (the largest error 4.2e-12, at large `abs(s)`); for the Lerch transcendent and the polylogarithm 1,699 points gave the same, with 42 %, 40 % and 93 % of the points answered in the three domains of the Lerch transcendent and 81 % for the polylogarithm. A call takes about 10 ms for the Hurwitz zeta function and 20 to 50 ms for the double-double ways of the Lerch transcendent in this Python version (the paper has the C++17 version at 0.1 ms). The remainder of the Euler-Maclaurin formula is bounded, at the number of terms that the code used, by the bound of Johansson and by a tighter one that follows from its proof for complex `a` (the paper, Section 4): the tighter bound is below `4e-21` of the value on 586 of 593 tested points of the five domains. On the other 7 points the theorems do not apply (the order of the formula is too small for `Re s`) and the remainder was measured, at most `3e-35` of the value. The tighter bound was tested against the true remainder, and is not proved in a published paper.

### Not covered

- **The estimate is empirical.** It held on every answered point of the samples, and nothing proves it; the arithmetic and the cancellation are not covered by a bound in any domain.
- **A part of the plane is NaN, by design.** For the Hurwitz zeta function that is most of `Re s < -60` and a share of `Re s` between `-60` and `0`; for the Lerch transcendent about half of the disc `abs(z) <= 3` (the polylogarithm is better, 81 % in the sample, thanks to the inversion). No answer is better than a wrong one here; a caller must handle NaN.
- **The expansion in `ln z` answers few points.** Its coefficients are Hurwitz zeta values `zeta(s - k, a)` for `k` up to about 30, and some of them are NaN, so in the samples this way answered only a small share of the points.
- **Domain.** `Re a > 0` and `abs(s) <= 400` for the Hurwitz zeta function; `a` real and positive for the Lerch transcendent (complex `a` is not supported); `float64` only.
- **The uniform expansion for large `a`** is accurate to about `2e-11`, not to the last digit, and does not converge for every `z` (for example not at `z = 0.9`, `a = 300`).
- **Speed.** About 10 ms for the Hurwitz zeta function per point, and much more at large `abs(s)`: not for a control loop. The paper has the C++17 version.
