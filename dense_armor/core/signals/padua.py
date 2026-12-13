"""Padua points: interpolation and cubature on a rectangle, and the stack of Padua curves on a box.

The Padua points of degree ``n`` are ``(n+1)(n+2)/2`` points of the square ``[-1, 1]^2``, the first
known near-optimal set for interpolating with polynomials of total degree ``n`` (Caliari, De Marchi,
Sommariva and Vianello, 2008). :class:`Padua2DInterpolator` builds the interpolant in ``O(n^2 log n)``
operations with discrete cosine transforms computed by the FFT, evaluates it at any points, and gives
the cubature weights for the Lebesgue measure.

:class:`Padua3DStackInterpolator` is the three-variable construction of Pennacchio (2026): ``n + 1``
layers, the layer ``i`` holding the Padua points of degree ``n - i`` at a height ``z_i`` taken from a
Leja sequence, each layer rotated by ``90 * (i mod 4)`` degrees. The interpolant is written in the
Newton form in ``z``, so the reconstruction goes layer by layer with the two-variable formulas, and the
cubature weights come from the same recursion run backwards.

Both classes compute in float64 whatever the default dtype of the library is, and return NumPy arrays.
They accept NumPy and JAX arrays as input (a JAX array is converted with ``numpy.asarray``); they are
not differentiable through JAX.

References:
    Caliari, M., De Marchi, S., Sommariva, A. and Vianello, M. (2008). *Near-optimal interpolation and
    quadrature in two variables: the Padua points.* Poster, 5th European Congress of Mathematics,
    Amsterdam. The points, the weights ``w``, the interpolant with the halved coefficient ``(n, 0)`` and
    the cubature weights ``lambda`` are the ones of the poster.

    Pennacchio, S. (2026). *The Padua points in two variables, a fast implementation, and stacks of
    Padua curves in three variables.* https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/padua_points/
    The cosine sums by the FFT, the stack with Leja heights and the layer-by-layer reconstruction and
    weights are the ones of that paper.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dense_armor.roles import Root

__all__ = ["Padua2DInterpolator", "Padua3DStackInterpolator"]

_CHUNK = 20000


def _cosine_sums(g: np.ndarray, last: int, axis: int) -> np.ndarray:
    """``y[m] = sum_{j=0}^{last} g[j] cos(pi j m / last)`` along ``axis``, by one real FFT of length ``2 last``.

    The sequence ``g[0], ..., g[last], g[last-1], ..., g[1]`` has the real transform
    ``g[0] + (-1)^m g[last] + 2 sum_{0<j<last} g[j] cos(pi j m / last)``, so the two end values are
    doubled and the result halved.
    """
    g = np.moveaxis(np.asarray(g, dtype=np.float64), axis, -1)
    ext = np.empty(g.shape[:-1] + (2 * last,))
    ext[..., 0] = 2.0 * g[..., 0]
    ext[..., last] = 2.0 * g[..., last]
    if last > 1:
        ext[..., 1:last] = g[..., 1:last]
        ext[..., last + 1 :] = g[..., last - 1 : 0 : -1]
    y = 0.5 * np.fft.rfft(ext, axis=-1).real
    return np.moveaxis(y, -1, axis)


def _phi(x: np.ndarray, d: int) -> np.ndarray:
    """``phi_0 = 1`` and ``phi_k = sqrt(2) T_k(x)`` for ``k = 0..d``, as columns, by the three-term recurrence."""
    t = np.empty((x.size, d + 1))
    t[:, 0] = 1.0
    if d >= 1:
        t[:, 1] = x
    for k in range(2, d + 1):
        t[:, k] = 2.0 * x * t[:, k - 1] - t[:, k - 2]
    t[:, 1:] *= np.sqrt(2.0)
    return t


def _moments(d: int) -> np.ndarray:
    """The integrals over ``[-1, 1]`` of ``phi_k``: 2 for ``k = 0``, 0 for odd ``k``, ``2 sqrt(2) / (1 - k^2)`` for even ``k``."""
    mu = np.zeros(d + 1)
    mu[0] = 2.0
    k = np.arange(2, d + 1, 2)
    mu[k] = 2.0 * np.sqrt(2.0) / (1.0 - k.astype(np.float64) ** 2)
    return mu


def _tri(d: int) -> np.ndarray:
    i = np.arange(d + 1)
    return (i[:, None] + i[None, :]) <= d


def _rotate(f: int, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation of ``f`` times 90 degrees counterclockwise: ``(x, y) -> (-y, x)`` once."""
    if f == 1:
        return -y, x
    if f == 2:
        return -x, -y
    if f == 3:
        return y, -x
    return x, y


def _unrotate(f: int, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if f == 1:
        return y, -x
    if f == 2:
        return -x, -y
    if f == 3:
        return -y, x
    return x, y


def _leja(n: int) -> np.ndarray:
    """``n + 1`` points of ``[-1, 1]``: ``z_0 = 1`` and each next point maximises the product of the distances
    to the previous ones, searched on 4001 Chebyshev-spaced candidates."""
    c = np.cos(np.linspace(0.0, np.pi, 4001))
    z = [1.0]
    d = np.abs(c - 1.0)
    while len(z) < n + 1:
        k = int(np.argmax(d))
        z.append(float(c[k]))
        d = d * np.abs(c - c[k])
    return np.array(z)


class _Layer:
    """The Padua points of degree ``m`` in the family ``fam`` of the square, with the formulas of the poster."""

    def __init__(self, m: int, fam: int) -> None:
        self.m = m
        self.fam = fam
        if m == 0:
            self.x = np.zeros(1)
            self.y = np.zeros(1)
            return
        jj: np.ndarray = np.repeat(np.arange(m + 1), m + 2).reshape(m + 1, m + 2)
        kk = np.tile(np.arange(m + 2), (m + 1, 1))
        self.odd = (jj + kk) % 2 == 1
        j, k = jj[self.odd], kk[self.odd]
        e1 = (j == 0) | (j == m)
        e2 = (k == 0) | (k == m + 1)
        self.w = np.where(e1 & e2, 0.5, np.where(e1 | e2, 1.0, 2.0)) / (m * (m + 1))
        self.x, self.y = _rotate(
            fam, np.cos(j * np.pi / m), np.cos(k * np.pi / (m + 1))
        )
        self.s = np.where(np.arange(m + 1) == 0, 1.0, np.sqrt(2.0))
        self.mask = _tri(m)

    def coefficients(self, g: np.ndarray) -> np.ndarray:
        """The ``(m+1) x (m+1)`` matrix of the coefficients ``c'_j`` of the interpolant of the values ``g`` at the nodes."""
        m = self.m
        if m == 0:
            return np.array([[g[0]]])
        f = np.zeros((m + 1, m + 2))
        f[self.odd] = self.w * g
        c = _cosine_sums(_cosine_sums(f, m, 0), m + 1, 1)[:, : m + 1]
        c = np.where(self.mask, self.s[:, None] * c * self.s[None, :], 0.0)
        c[m, 0] /= 2.0
        return c

    def adjoint(self, a: np.ndarray) -> np.ndarray:
        """The transpose of :meth:`coefficients`: from a matrix ``a`` to the vector ``y`` with ``<a, c> = <y, g>``."""
        m = self.m
        if m == 0:
            return np.array([a[0, 0]])
        a = np.where(self.mask, a, 0.0)
        a[m, 0] /= 2.0
        b = np.zeros((m + 1, m + 2))
        b[:, : m + 1] = self.s[:, None] * a * self.s[None, :]
        gm = _cosine_sums(_cosine_sums(b, m + 1, 1), m, 0)
        return self.w * gm[self.odd]


def _evaluate(c: np.ndarray, fam: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The polynomial of coefficients ``c`` (in the frame of the family ``fam``) at the points ``(x, y)`` of the square."""
    d = c.shape[0] - 1
    u, v = _unrotate(fam, x, y)
    return ((_phi(u, d) @ c) * _phi(v, d)).sum(axis=1)


def _evaluate_adjoint(
    w: np.ndarray, fam: int, x: np.ndarray, y: np.ndarray, d: int
) -> np.ndarray:
    u, v = _unrotate(fam, x, y)
    return np.where(_tri(d), (_phi(u, d) * w[:, None]).T @ _phi(v, d), 0.0)


def _values(values: Any, nodes: np.ndarray, n_nodes: int, who: str) -> np.ndarray:
    """The values at the nodes: an array of ``n_nodes`` numbers, or a function of the columns of ``nodes``."""
    if callable(values):
        v = np.asarray(
            values(*[nodes[:, i] for i in range(nodes.shape[1])]), dtype=np.float64
        )
    else:
        v = np.asarray(values, dtype=np.float64)
    v = np.broadcast_to(v, (n_nodes,)) if v.ndim == 0 else v
    if v.shape != (n_nodes,):
        raise ValueError(
            f"{who}.fit needs {n_nodes} values, one per node, got shape {v.shape}"
        )
    return np.array(v)


def _to_square(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (2.0 * x - (lo + hi)) / (hi - lo)


def _from_square(t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * t
    return np.where(t == 1.0, hi, np.where(t == -1.0, lo, x))


def _points(
    points: Any, x2: Any, dim: int, who: str
) -> tuple[np.ndarray, tuple[int, ...]]:
    """The points as a ``(M, dim)`` array and the shape of the result; either an array ``(..., dim)`` or ``dim`` arrays."""
    if x2 is None:
        p = np.asarray(points, dtype=np.float64)
        if p.ndim == 0 or p.shape[-1] != dim:
            raise ValueError(
                f"{who}.predict needs points of shape (..., {dim}), got {p.shape}"
            )
        return p.reshape(-1, dim), p.shape[:-1]
    cols = np.broadcast_arrays(*[np.asarray(a, dtype=np.float64) for a in (points, x2)])
    return np.stack([c.ravel() for c in cols], axis=1), cols[0].shape


class Padua2DInterpolator(Root):
    """Interpolation and cubature at the Padua points of a rectangle, built with cosine transforms by the FFT.

    The nodes are the ``(n+1)(n+2)/2`` Padua points of degree ``n`` of the chosen family, mapped to the
    rectangle ``[a1, b1] x [a2, b2]``. ``fit`` takes the values at the nodes and computes the
    coefficients of the interpolant, a polynomial of total degree ``n``, in ``O(n^2 log n)`` operations.
    ``predict`` evaluates it at any points in ``O(n^2)`` operations each, and ``integrate`` returns its
    integral over the rectangle from the coefficients. ``cubature_weights`` returns the weights of the
    cubature formula for the Lebesgue measure ``dx1 dx2`` at the nodes, which is exact for the polynomials
    of total degree at most ``n``: the nodes and weights to discretise an integral equation.

    The cubature weights are not all positive; their absolute values add up to the area of the rectangle
    in the limit of large ``n``, as the poster states, and to a little more for a finite ``n``.

    Args:
        degree: the degree ``n``, an integer of at least 1.
        family: 0, 1, 2 or 3, the rotation of the first family by that many times 90 degrees.
        domain: ``(a1, b1, a2, b2)``, the rectangle; default the square ``(-1, 1, -1, 1)``.

    Raises:
        ValueError: on ``degree < 1``, a ``family`` not in 0..3, or a ``domain`` that is not a finite
            rectangle with ``a < b`` on both sides. ``fit`` raises it on a wrong number of values.

    Examples:
        >>> import numpy as np
        >>> from dense_armor.core.signals.padua import Padua2DInterpolator
        >>> f = Padua2DInterpolator(degree=20, domain=(0.0, 2.0, -1.0, 3.0))
        >>> _ = f.fit(lambda x, y: np.exp(x + y))
        >>> bool(abs(f.integrate() - (np.exp(2) - 1) * (np.exp(3) - np.exp(-1))) < 1e-9)
        True
    """

    budget_s: float = 5e-2
    memory_class: str = "O(n^2)"

    def __init__(
        self, degree: int = 10, family: int = 0, domain: tuple = (-1.0, 1.0, -1.0, 1.0)
    ) -> None:
        self.degree = degree
        self.family = family
        self.domain = domain
        self.coef_: np.ndarray | None = None
        self._check()

    def _check(self) -> None:
        if int(self.degree) < 1:
            raise ValueError(f"degree must be >= 1, got {self.degree}")
        if int(self.family) not in (0, 1, 2, 3):
            raise ValueError(f"family must be 0, 1, 2 or 3, got {self.family}")
        d = np.asarray(self.domain, dtype=np.float64)
        if (
            d.shape != (4,)
            or not np.all(np.isfinite(d))
            or not (d[0] < d[1] and d[2] < d[3])
        ):
            raise ValueError(
                f"domain must be (a1, b1, a2, b2) with finite a < b on both sides, got {self.domain}"
            )

    def _layer(self) -> _Layer:
        self._check()
        return _Layer(int(self.degree), int(self.family))

    @property
    def n_nodes(self) -> int:
        """The number of nodes, ``(n+1)(n+2)/2``."""
        n = int(self.degree)
        return (n + 1) * (n + 2) // 2

    def nodes(self) -> np.ndarray:
        """The ``(N, 2)`` array of the nodes in the rectangle, in the order of ``fit``."""
        L = self._layer()
        a1, b1, a2, b2 = (float(v) for v in self.domain)
        return np.stack([_from_square(L.x, a1, b1), _from_square(L.y, a2, b2)], axis=1)

    def fit(self, values: Any, y: Any = None) -> Padua2DInterpolator:  # type: ignore[override]
        """Compute the coefficients of the interpolant of ``values``.

        Args:
            values: the ``N`` values at ``nodes()``, or a function ``f(x1, x2)`` of two arrays that is called
                once with the columns of ``nodes()``.
            y: not used; it is there for the signature ``fit(X, y)``.

        Returns:
            self.
        """
        L = self._layer()
        v = _values(values, self.nodes(), self.n_nodes, "Padua2DInterpolator")
        self.coef_ = L.coefficients(v)
        return self

    def predict(self, x1: Any, x2: Any = None) -> np.ndarray:
        """The interpolant at points of the rectangle; ``nan`` at a point outside it.

        Args:
            x1: an array of shape ``(..., 2)`` of points, or the first coordinates.
            x2: the second coordinates, broadcast with ``x1``; ``None`` if ``x1`` holds the points.

        Returns:
            An array of the shape of the points without the last axis (the broadcast shape for two arguments).
        """
        c = getattr(self, "coef_", None)
        if c is None:
            raise ValueError("Padua2DInterpolator.predict needs fit first")
        p, shape = _points(x1, x2, 2, "Padua2DInterpolator")
        a1, b1, a2, b2 = (float(v) for v in self.domain)
        u, v = _to_square(p[:, 0], a1, b1), _to_square(p[:, 1], a2, b2)
        inside = (np.abs(u) <= 1.0 + 1e-12) & (np.abs(v) <= 1.0 + 1e-12)
        out = np.full(len(p), np.nan)
        idx = np.nonzero(inside)[0]
        fam = int(self.family)
        for s in range(0, len(idx), _CHUNK):
            k = idx[s : s + _CHUNK]
            out[k] = _evaluate(
                c, fam, np.clip(u[k], -1.0, 1.0), np.clip(v[k], -1.0, 1.0)
            )
        return out.reshape(shape)

    def integrate(self) -> float:
        """The integral of the interpolant over the rectangle, from the coefficients in ``O(n^2)`` operations."""
        c = getattr(self, "coef_", None)
        if c is None:
            raise ValueError("Padua2DInterpolator.integrate needs fit first")
        mu = _moments(c.shape[0] - 1)
        a1, b1, a2, b2 = (float(v) for v in self.domain)
        return float(np.sum(c * np.outer(mu, mu)) * (b1 - a1) * (b2 - a2) / 4.0)

    def cubature_weights(self) -> np.ndarray:
        """The weights of the cubature for the Lebesgue measure at ``nodes()``, in ``O(n^2 log n)`` operations.

        The weight of a node is ``w * sum_j m'_j Theta_j(node)`` of the poster, scaled by the area of the
        rectangle over 4; the sum of the weights is the area.
        """
        L = self._layer()
        n = L.m
        mu = _moments(n)
        a1, b1, a2, b2 = (float(v) for v in self.domain)
        return L.adjoint(np.outer(mu, mu)) * (b1 - a1) * (b2 - a2) / 4.0


class Padua3DStackInterpolator(Root):
    """Interpolation and cubature on a box by a stack of Padua curves with Leja heights.

    The nodes are ``N = (n+1)(n+2)(n+3)/6`` points of the box ``[a1, b1] x [a2, b2] x [a3, b3]``: the layer
    ``i = 0..n`` holds the Padua points of degree ``n - i`` at the height ``z_i``, where ``z_0, ..., z_n`` is
    a Leja sequence of ``[-1, 1]`` mapped to ``[a3, b3]``, and, with ``rotations="cycle"``, the layer is
    rotated by ``90 * (i mod 4)`` degrees. The interpolant is a polynomial of total degree ``n`` and the set
    is unisolvent for any distinct heights.

    ``fit`` reconstructs the interpolant layer by layer in the Newton form in ``z``: the layer ``i`` gives a
    polynomial of degree ``n - i`` in the other two variables once the lower terms are subtracted, with the
    two-variable formulas, so it never builds or solves the ``N x N`` matrix. The cost is a few matrix
    products per pair of layers, ``O(n^6)`` operations in the worst case, against ``O(n^9)`` for a dense
    solve. ``cubature_weights`` runs the same recursion backwards and returns the weights of the cubature
    for the Lebesgue measure at the nodes, exact for the polynomials of total degree at most ``n``.

    Measured on ``exp(x + y + z)`` in the cube ``[-1, 1]^3`` (Pennacchio, 2026): the integral by the weights
    has an error of 3.6e-15 at ``n = 20`` and at most 1.4e-14 up to ``n = 30``. The weights are not
    positive: their absolute values add up to 27 to 61 for ``n`` from 20 to 30 in a cube of volume 8, so the
    cubature is not stable in the sense that the sum of the absolute weights tends to the volume, and the
    error above is that of one smooth function.

    Args:
        degree: the degree ``n``, an integer of at least 1.
        domain: ``(a1, b1, a2, b2, a3, b3)``, the box; default the cube ``[-1, 1]^3``.
        rotations: ``"cycle"`` for the rotation ``90 * (i mod 4)`` of the layer ``i``, or ``"fixed"`` for no rotation.

    Raises:
        ValueError: on ``degree < 1``, a ``rotations`` that is not ``"cycle"`` or ``"fixed"``, or a ``domain``
            that is not a finite box with ``a < b`` on the three sides. ``fit`` raises it on a wrong number of values.

    Examples:
        >>> import numpy as np
        >>> from dense_armor.core.signals.padua import Padua3DStackInterpolator
        >>> f = Padua3DStackInterpolator(degree=16)
        >>> _ = f.fit(lambda x, y, z: np.exp(x + y + z))
        >>> bool(abs(f.integrate() - (2 * np.sinh(1.0)) ** 3) < 1e-9)
        True
    """

    budget_s: float = 2.0
    memory_class: str = "O(n^3)"

    def __init__(
        self,
        degree: int = 10,
        domain: tuple = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0),
        rotations: str = "cycle",
    ) -> None:
        self.degree = degree
        self.domain = domain
        self.rotations = rotations
        self.coef_: np.ndarray | None = None
        self._check()

    def _check(self) -> None:
        if int(self.degree) < 1:
            raise ValueError(f"degree must be >= 1, got {self.degree}")
        if self.rotations not in ("cycle", "fixed"):
            raise ValueError(
                f"rotations must be 'cycle' or 'fixed', got {self.rotations!r}"
            )
        d = np.asarray(self.domain, dtype=np.float64)
        if (
            d.shape != (6,)
            or not np.all(np.isfinite(d))
            or not (d[0] < d[1] and d[2] < d[3] and d[4] < d[5])
        ):
            raise ValueError(
                f"domain must be (a1, b1, a2, b2, a3, b3) with finite a < b on the three sides, got {self.domain}"
            )

    def _stack(self) -> tuple[list[_Layer], np.ndarray, np.ndarray]:
        """The layers, the heights in ``[-1, 1]`` and the table ``omega[i, k] = prod_{r<k} (z_i - z_r)``."""
        self._check()
        n = int(self.degree)
        z = _leja(n)
        layers = [
            _Layer(n - i, (i % 4) if self.rotations == "cycle" else 0)
            for i in range(n + 1)
        ]
        om = np.ones((n + 1, n + 1))
        for q in range(1, n + 1):
            om[:, q] = om[:, q - 1] * (z - z[q - 1])
        return layers, z, om

    @property
    def n_nodes(self) -> int:
        """The number of nodes, ``(n+1)(n+2)(n+3)/6``."""
        n = int(self.degree)
        return (n + 1) * (n + 2) * (n + 3) // 6

    def nodes(self) -> np.ndarray:
        """The ``(N, 3)`` array of the nodes in the box, in the order of ``fit``: layer by layer."""
        layers, z, _ = self._stack()
        a1, b1, a2, b2, a3, b3 = (float(v) for v in self.domain)
        pts = [
            np.stack(
                [
                    _from_square(L.x, a1, b1),
                    _from_square(L.y, a2, b2),
                    np.full(L.x.size, _from_square(z[i], a3, b3)),
                ],
                axis=1,
            )
            for i, L in enumerate(layers)
        ]
        return np.vstack(pts)

    def fit(self, values: Any, y: Any = None) -> Padua3DStackInterpolator:  # type: ignore[override]
        """Reconstruct the interpolant of ``values`` layer by layer.

        Args:
            values: the ``N`` values at ``nodes()``, or a function ``f(x1, x2, x3)`` of three arrays that is
                called once with the columns of ``nodes()``.
            y: not used; it is there for the signature ``fit(X, y)``.

        Returns:
            self.
        """
        layers, z, om = self._stack()
        n = int(self.degree)
        v = _values(values, self.nodes(), self.n_nodes, "Padua3DStackInterpolator")
        coef = np.zeros((n + 1, n + 1, n + 1))
        start = 0
        for i, L in enumerate(layers):
            g = v[start : start + L.x.size].copy()
            start += L.x.size
            for q in range(i):
                g -= om[i, q] * _evaluate(
                    coef[q, : n - q + 1, : n - q + 1], layers[q].fam, L.x, L.y
                )
            coef[i, : n - i + 1, : n - i + 1] = L.coefficients(g / om[i, i])
        self.coef_ = coef
        return self

    def predict(self, x1: Any, x2: Any = None, x3: Any = None) -> np.ndarray:
        """The interpolant at points of the box; ``nan`` at a point outside it.

        Args:
            x1: an array of shape ``(..., 3)`` of points, or the first coordinates.
            x2: the second coordinates, with ``x3``; ``None`` if ``x1`` holds the points.
            x3: the third coordinates, broadcast with ``x1`` and ``x2``.

        Returns:
            An array of the shape of the points without the last axis (the broadcast shape for three arguments).
        """
        coef = getattr(self, "coef_", None)
        if coef is None:
            raise ValueError("Padua3DStackInterpolator.predict needs fit first")
        if x2 is None:
            p, shape = _points(x1, None, 3, "Padua3DStackInterpolator")
        else:
            cols = np.broadcast_arrays(
                *[np.asarray(a, dtype=np.float64) for a in (x1, x2, x3)]
            )
            p, shape = np.stack([c.ravel() for c in cols], axis=1), cols[0].shape
        layers, z, _ = self._stack()
        n = int(self.degree)
        a1, b1, a2, b2, a3, b3 = (float(v) for v in self.domain)
        u = np.stack(
            [
                _to_square(p[:, 0], a1, b1),
                _to_square(p[:, 1], a2, b2),
                _to_square(p[:, 2], a3, b3),
            ],
            axis=1,
        )
        inside = np.all(np.abs(u) <= 1.0 + 1e-12, axis=1)
        u = np.clip(u, -1.0, 1.0)
        out = np.full(len(p), np.nan)
        idx = np.nonzero(inside)[0]
        for s in range(0, len(idx), _CHUNK):
            k = idx[s : s + _CHUNK]
            zz = u[k, 2]
            om = np.ones(len(k))
            acc = np.zeros(len(k))
            for i, L in enumerate(layers):
                if i:
                    om = om * (zz - z[i - 1])
                acc += om * _evaluate(
                    coef[i, : n - i + 1, : n - i + 1], L.fam, u[k, 0], u[k, 1]
                )
            out[k] = acc
        return out.reshape(shape)

    def _volume_ratio(self) -> float:
        a1, b1, a2, b2, a3, b3 = (float(v) for v in self.domain)
        return (b1 - a1) * (b2 - a2) * (b3 - a3) / 8.0

    def integrate(self) -> float:
        """The integral of the interpolant over the box, from the coefficients."""
        coef = getattr(self, "coef_", None)
        if coef is None:
            raise ValueError("Padua3DStackInterpolator.integrate needs fit first")
        n = int(self.degree)
        big = self._heights_integrals()
        tot = 0.0
        for i in range(n + 1):
            d = n - i
            mu = _moments(d)
            tot += big[i] * float(np.sum(coef[i, : d + 1, : d + 1] * np.outer(mu, mu)))
        return tot * self._volume_ratio()

    def _heights_integrals(self) -> np.ndarray:
        """The integrals over ``[-1, 1]`` of the Newton polynomials ``omega_i(z)``, by Gauss-Legendre quadrature."""
        n = int(self.degree)
        _, z, _ = self._stack()
        q, wq = np.polynomial.legendre.leggauss(n // 2 + 1)
        om = np.ones_like(q)
        big = np.empty(n + 1)
        for i in range(n + 1):
            if i:
                om = om * (q - z[i - 1])
            big[i] = float(np.sum(wq * om))
        return big

    def cubature_weights(self) -> np.ndarray:
        """The weights of the cubature for the Lebesgue measure at ``nodes()``, by the recursion run backwards.

        The integral of the interpolant of ``f`` over the box is ``cubature_weights() @ f(nodes())``; the sum
        of the weights is the volume of the box.
        """
        layers, z, om = self._stack()
        n = int(self.degree)
        big = self._heights_integrals()
        a = []
        for i in range(n + 1):
            mu = _moments(n - i)
            a.append(big[i] * np.where(_tri(n - i), np.outer(mu, mu), 0.0))
        nu: list[np.ndarray] = [np.empty(0)] * (n + 1)
        for i in range(n, -1, -1):
            L = layers[i]
            y = L.adjoint(a[i])
            nu[i] = y / om[i, i]
            for q in range(i):
                a[q] = a[q] - (om[i, q] / om[i, i]) * _evaluate_adjoint(
                    y, layers[q].fam, L.x, L.y, n - q
                )
        return np.concatenate(nu) * self._volume_ratio()
