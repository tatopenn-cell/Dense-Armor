"""Optional bridge to the Padua points of Boost.Math (the nanobind bindings, ``boost.math.interpolators``).

``BoostPadua2DInterpolator`` is a :class:`~dense_armor.core.signals.padua.Padua2DInterpolator` that hands the
two-variable computation to the compiled backend when it is installed: the nodes, the interpolant, its
integral and the cubature weights come from ``padua_points``, ``padua_interpolant`` and
``padua_lebesgue_weights`` of ``boost.math.interpolators``. Without the compiled module it runs the pure
NumPy implementation, with the same results, and importing this module never fails.

The backend is not on PyPI: it is the ``nanobind/`` directory of Boost.Math (pull request 1715 adds the Padua
functions), built with CMake. There is no extra to install, so this bridge has no ``pip install dense-armor[...]``.

The backend is chosen when a method runs, not at import, so installing the module later is enough. With
``backend="auto"`` (the default) the compiled module is used if it imports and has the three functions;
a failure inside a call of the compiled module is not hidden: it propagates.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from dense_armor.core.signals.padua import Padua2DInterpolator, _points, _values

__all__ = ["BoostPadua2DInterpolator", "boost_math_available"]

_NEEDED = ("padua_points", "padua_lebesgue_weights", "padua_interpolant")


def _binding() -> Any:
    """The module ``boost.math.interpolators`` if it imports and has the Padua functions, else ``None``."""
    try:
        mod = importlib.import_module("boost.math.interpolators")
    except (
        Exception
    ):  # a missing package, or a compiled module that fails while it loads
        return None
    return mod if all(hasattr(mod, name) for name in _NEEDED) else None


def boost_math_available() -> bool:
    """True if ``boost.math.interpolators`` imports and has ``padua_points``, ``padua_interpolant`` and ``padua_lebesgue_weights``."""
    return _binding() is not None


class BoostPadua2DInterpolator(Padua2DInterpolator):
    """The two-variable Padua interpolator, computed by Boost.Math when it is installed.

    It has the methods and the results of :class:`~dense_armor.core.signals.padua.Padua2DInterpolator`; only
    the place where the work is done changes.

    Args:
        degree: the degree ``n``, an integer of at least 1.
        family: 0, 1, 2 or 3, the rotation of the first family by that many times 90 degrees.
        domain: ``(a1, b1, a2, b2)``, the rectangle; default the square.
        backend: ``"auto"`` (Boost.Math if it is installed, NumPy otherwise), ``"boost"`` (Boost.Math, and
            a ``ModuleNotFoundError`` if it is missing) or ``"python"`` (always NumPy).

    Raises:
        ValueError: as the parent class, and on a ``backend`` that is not one of the three.
        ModuleNotFoundError: from the methods, with ``backend="boost"`` and no compiled module.

    Examples:
        >>> import numpy as np
        >>> from dense_armor.bridges.boost_math import BoostPadua2DInterpolator
        >>> f = BoostPadua2DInterpolator(degree=10, backend="python").fit(lambda x, y: np.cos(x) * y)
        >>> f.active_backend
        'python'
    """

    def __init__(
        self,
        degree: int = 10,
        family: int = 0,
        domain: tuple = (-1.0, 1.0, -1.0, 1.0),
        backend: str = "auto",
    ) -> None:
        self.backend = backend
        super().__init__(degree, family, domain)
        self.values_: np.ndarray | None = None
        self._cpp: Any = None

    def _check(self) -> None:
        super()._check()
        if self.backend not in ("auto", "boost", "python"):
            raise ValueError(
                f"backend must be 'auto', 'boost' or 'python', got {self.backend!r}"
            )

    def _module(self) -> Any:
        """The compiled module to use, or ``None`` for NumPy."""
        if self.backend == "python":
            return None
        mod = _binding()
        if mod is None and self.backend == "boost":
            raise ModuleNotFoundError(
                "backend='boost' needs boost.math.interpolators with the Padua functions: "
                "build the nanobind bindings of Boost.Math (the nanobind/ directory), or use backend='auto'"
            )
        return mod

    @property
    def active_backend(self) -> str:
        """``"boost"`` if the next call uses the compiled module, ``"python"`` otherwise."""
        return "python" if self._module() is None else "boost"

    def _args(self) -> tuple[int, int, tuple[float, float, float, float]]:
        self._check()
        a1, b1, a2, b2 = (float(v) for v in self.domain)
        return int(self.degree), int(self.family), (a1, b1, a2, b2)

    def nodes(self) -> np.ndarray:
        """The ``(N, 2)`` array of the nodes in the rectangle, in the order of ``fit``."""
        mod = self._module()
        if mod is None:
            return super().nodes()
        n, fam, dom = self._args()
        x1, x2, _ = mod.padua_points(n, fam, dom)
        return np.stack(
            [np.asarray(x1, dtype=np.float64), np.asarray(x2, dtype=np.float64)], axis=1
        )

    def fit(self, values: Any, y: Any = None) -> BoostPadua2DInterpolator:  # type: ignore[override]
        """Build the interpolant of ``values``, a function of ``(x1, x2)`` or the ``N`` values at ``nodes()``."""
        mod = self._module()
        if mod is None:
            super().fit(values, y)
            self.values_ = None
            self._cpp = None
            return self
        n, fam, dom = self._args()
        v = _values(values, self.nodes(), self.n_nodes, "BoostPadua2DInterpolator")
        self.values_ = v
        self.coef_ = None
        self._cpp = mod.padua_interpolant(n, v, fam, dom)
        return self

    def _interpolant(self, mod: Any) -> Any:
        cpp = self._cpp
        if cpp is None:
            n, fam, dom = self._args()
            cpp = self._cpp = mod.padua_interpolant(n, self.values_, fam, dom)
        return cpp

    def _fitted(self) -> bool:
        return self.values_ is not None or self.coef_ is not None

    def _use(self) -> Any:
        """The module for a call on the fitted interpolant, or ``None`` after making sure NumPy has the coefficients."""
        mod = self._module() if self.values_ is not None else None
        if mod is None and self.coef_ is None and self.values_ is not None:
            Padua2DInterpolator.fit(self, self.values_)
        return mod

    def predict(self, x1: Any, x2: Any = None) -> np.ndarray:
        """The interpolant at points of the rectangle; ``nan`` at a point outside it."""
        if not self._fitted():
            raise ValueError("BoostPadua2DInterpolator.predict needs fit first")
        mod = self._use()
        if mod is None:
            return super().predict(x1, x2)
        p, shape = _points(x1, x2, 2, "BoostPadua2DInterpolator")
        a1, b1, a2, b2 = (float(v) for v in self.domain)
        inside = (p[:, 0] >= a1) & (p[:, 0] <= b1) & (p[:, 1] >= a2) & (p[:, 1] <= b2)
        out = np.full(len(p), np.nan)
        if inside.any():
            out[inside] = np.asarray(
                self._interpolant(mod)(p[inside, 0], p[inside, 1]), dtype=np.float64
            )
        return out.reshape(shape)

    def integrate(self) -> float:
        """The integral of the interpolant over the rectangle."""
        if not self._fitted():
            raise ValueError("BoostPadua2DInterpolator.integrate needs fit first")
        mod = self._use()
        if mod is None:
            return super().integrate()
        return float(self._interpolant(mod).integrate())

    def cubature_weights(self) -> np.ndarray:
        """The weights of the cubature for the Lebesgue measure at ``nodes()``."""
        mod = self._module()
        if mod is None:
            return super().cubature_weights()
        n, fam, dom = self._args()
        return np.asarray(mod.padua_lebesgue_weights(n, fam, dom), dtype=np.float64)

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["_cpp"] = None
        return state
