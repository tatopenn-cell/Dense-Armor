# Boost.Math bridge: how do I use the compiled Padua points of Boost.Math, and what happens when they are not installed?

Boost.Math has a C++ implementation of the Padua points, and its Python bindings (built with nanobind) expose it as `boost.math.interpolators`. `BoostPadua2DInterpolator` is the two-variable Padua interpolator of Dense-Armor ([`Padua2DInterpolator`](../signals/padua.md)) with one difference: when the compiled module is installed it does the work, and when it is not, it runs the NumPy code with the same results. The bridge never fails at import, and it needs no `pip` extra.

The bindings are not a pip package. They are the `nanobind/` directory of Boost.Math, built with CMake; the Padua functions (`padua_points`, `padua_lebesgue_weights`, `padua_interpolant`) are added by pull request 1715 of Boost.Math. The bridge tests for them by importing `boost.math.interpolators` and checking that the three functions exist.

## 1. Without the compiled module

The bridge chooses the backend when a method runs, and `backend="auto"` is the default. Without the module the object is a `Padua2DInterpolator`.

```python
import numpy as np
from dense_armor.bridges.boost_math import BoostPadua2DInterpolator, boost_math_available

f = BoostPadua2DInterpolator(degree=16, family=1, domain=(0.0, 2.0, -1.0, 3.0))
f.fit(lambda x, y: np.exp(0.3 * x) * np.cos(y) + x * y)
print(boost_math_available(), f.active_backend)
print(f"{f.integrate():.10f}", f.coef_ is not None)
```

```
False python
10.6926884278 True
```

`boost_math_available()` is false and the active backend is `python`: the coefficients are in `coef_` as in the parent class. The methods are the ones of the parent: `nodes()`, `fit`, `predict`, `integrate` and `cubature_weights()`.

## 2. With the compiled module

With `boost.math.interpolators` importable, the same code runs on the C++ backend, and the same methods return the same numbers. `nodes()` comes from `padua_points`, `fit` builds a `padua_interpolant` that `predict` and `integrate` call, and `cubature_weights()` comes from `padua_lebesgue_weights`. A point outside the rectangle gives `nan`, as in the NumPy class (the bridge does not send it to the backend). The values go to the backend as given, in the order of `nodes()`, and `values_` keeps them, so a pickled object rebuilds the C++ interpolant when it is used again.

Measured on a machine that had the bindings built from the branch of pull request 1715, comparing `backend="boost"` with the NumPy class, family 1, on the rectangle `(0, 2, -1, 3)` and 2000 random points:

```
n 20 backend boost fit boost 0.0180 s numpy 0.0030 s max predict diff 2.22e-15 integral diff 5.33e-15 weights diff 6.94e-17
n 80 backend boost fit boost 0.0012 s numpy 0.0022 s max predict diff 2.30e-15 integral diff 3.55e-15 weights diff 7.81e-18
n 320 backend boost fit boost 0.0381 s numpy 0.0355 s max predict diff 3.55e-15 integral diff 3.55e-15 weights diff 1.03e-18
```

The two backends agree to a few units of 1e-15 in the predictions and the integrals. The time is about the same: the C++ code is 1.8 times faster at degree 80 and about equal at degree 320; at degree 20 the compiled code is slower (18 ms against 3 ms), probably the start-up of the first call, which was not investigated. The bridge is there for the same interface and for the check between the two implementations, not for speed.

## 3. Choosing the backend

```python
BoostPadua2DInterpolator(degree=16, backend="python")  # always NumPy
BoostPadua2DInterpolator(degree=16, backend="boost")   # the compiled module, or an error
BoostPadua2DInterpolator(degree=16, backend="auto")    # the compiled module if it is there
```

With `backend="boost"` and no compiled module, a method raises `ModuleNotFoundError` with a message that says how to build the bindings. An object fitted with the compiled module and used after the module is gone computes the NumPy coefficients from `values_` on the first call.

## Details

### References

- Boost.Math, pull request 1715: `boost/math/interpolators/padua.hpp` and its nanobind bindings. The functions and their arguments (`padua_points(n, family, domain)`, `padua_lebesgue_weights(n, family, domain)`, `padua_interpolant(n, values, family, domain)`, with `__call__`, `integrate`) are the ones of the branch read for this page.
- Caliari, M., De Marchi, S., Sommariva, A. and Vianello, M. (2008). *Near-optimal interpolation and quadrature in two variables: the Padua points.* Poster, 5th European Congress of Mathematics.

### Choices stated explicitly

- **No extra.** The module is optional in the sense that the bridge works without it. There is nothing to `pip install`; `dense-armor[...]` has no `boost` extra.
- **An error inside the compiled module is not hidden.** `"auto"` falls back to NumPy when the module is missing or lacks the three functions, not when a call of the compiled module fails: that error propagates.
- **Tested with a stand-in.** The tests install a stand-in for the module in `sys.modules` to check the delegation, the fallback and the pickling, and run the same checks against the real module when the machine has it.

### Measured cost

The table of section 2, on one machine and one session. The times vary from one run to the next.

### Not covered

- **Three variables.** Boost.Math has no stack of Padua curves: `Padua3DStackInterpolator` runs in NumPy only.
- **Other platforms.** The comparison was run with the bindings built on Linux with one compiler; the Windows and macOS builds of the bindings were not tried.
- **The state of the pull request.** The page does not say whether the Padua functions are in a released Boost.Math: check the version you build.
