"""Autoregressive models learned one sample at a time.

``OnlineAR`` predicts the next value of one channel from its last
``order`` values with recursive least squares with forgetting
(:class:`~dense_armor.core.online.learn.online_dynamics.RecursiveLeastSquares`).

``OnlineVAR`` extends the same idea to several channels at once with
TIRSO, Procedure 2 of Zaman et al. (2019): at every sample it takes one
proximal-gradient step on the exponentially weighted quadratic loss of
the stacked history, followed by a group-lasso shrinkage of the
cross-channel blocks. ``group_lambda=0.0`` disables the shrinkage.

Differences from Procedure 2 that are kept on purpose:

- ``Phi`` and ``r`` are accumulated as ``lam * Phi + g g'`` and
  ``lam * r + y g'``, without the factor ``mu = 1 - gamma`` of
  equations (21a) and (21b); ``lam = 1.0`` is allowed (with ``mu = 0``
  the paper's recursion would be zero).
- The recursion starts at the first sample with a zero history. The
  paper starts at ``t = P``, after ``P`` samples have filled ``g[t]``.
- The step size is ``alpha / (1 + t)``. Theorem 3 (page 8) needs the
  step ``O(1 / sqrt(t0 2^(m-1)))`` in doubling windows and gives
  ``O(L B^2 sqrt(T))``; Theorem 4 (page 8) needs ``alpha_t = 1 / (beta t)``
  with ``beta`` a lower bound of ``lambda_min(Phi[t])`` and gives a
  logarithmic bound. The default schedule here is neither, so no regret
  bound is claimed for it.
- The step is also never above ``1 / ||Phi||``, the largest sum of the
  absolute values of a row, which bounds the largest eigenvalue: a
  gradient step on this quadratic is then stable for any scale of the
  data. This bound is a choice of this implementation, not of the paper.

References:
    Zaman, B., Lopez Ramos, L. M., Romero, D., Beferull-Lozano, B.
    (2019). Online topology identification from vector autoregressive
    time series. arXiv:1904.01864. Equations (19) and (21) define the
    weighted loss and the recursions of ``Phi`` and ``r``; equations
    (24) and (25) are the group-lasso update; Procedure 2 is on page 7
    and initialises ``Phi[P - 1] = sigma^2 I`` (``sigma2`` here);
    Theorems 3 and 4 are on page 8 under assumptions A1, A2, A3 (bounded
    samples, bounded minimum and maximum eigenvalue of ``Phi``).
"""

from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np

from dense_armor._dtype import as_default_array, get_default_dtype
from dense_armor.core.online.learn.online_dynamics import RecursiveLeastSquares
from dense_armor.roles import Transformer


class OnlineAR(Transformer):
    """Online univariate autoregressive model of order ``order``.

    The model predicts the next value of the channel from its last
    ``order`` values with recursive least squares with a forgetting
    factor. The coefficients in ``coef_`` run from the oldest lag to the
    newest: ``coef_[-1]`` multiplies the latest value.

    Call order: ``predict_one`` returns the forecast of the sample that
    comes next, so ``transform_one(x)`` is the residual of ``x`` only
    when it is called before ``learn_one(x)``. After ``learn_one(x)`` it
    compares ``x`` with the forecast of the following sample.

    Args:
        order: number of past values used in the prediction.
        lam: forgetting factor in ``(0, 1]``. ``1.0`` weights all past
            samples equally; smaller values track a changing signal.
        delta: initial value of the inverse-Hessian matrix.
        feature: key of the channel to read from a dict. If ``None``,
            the smallest key is used.

    Examples:
        >>> import numpy as np
        >>> from dense_armor.core.online.timeseries import OnlineAR
        >>> rng = np.random.default_rng(0)
        >>> ar = OnlineAR(order=2, lam=1.0)
        >>> for _ in range(50):
        ...     _ = ar.learn_one({"x": float(rng.normal())})
        >>> abs(ar.predict_one({"x": 0.0})) < 5.0
        True
    """

    _one_number = True

    budget_s: float | None = 1e-3
    memory_class: str = "O(order^2)"

    def __init__(
        self,
        order: int = 1,
        lam: float = 1.0,
        delta: float = 1e6,
        feature: str | None = None,
    ) -> None:
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}")
        if not 0.0 < lam <= 1.0:
            raise ValueError(f"lam must be in (0, 1], got {lam}")
        self.order = int(order)
        self.lam = float(lam)
        self.delta = float(delta)
        self.feature = feature
        self._key: str | None = None
        self._hist: np.ndarray | None = None
        self._rls: RecursiveLeastSquares | None = None
        self._n: int = 0
        self.n_missing_: int = 0

    @property
    def n_missing(self) -> int:
        """Count of samples skipped because of a missing or bad value."""
        return self.n_missing_

    @property
    def coef_(self) -> np.ndarray:
        """Coefficients from the oldest lag to the newest."""
        if self._rls is None or self._rls._w is None:
            return np.zeros(self.order, dtype=get_default_dtype())
        return as_default_array(self._rls._w).copy()

    def _key_of(self, x: dict) -> str:
        if self.feature is not None:
            return self.feature
        if self._key is None:
            self._key = min(x)
        return self._key

    def _init(self) -> None:
        self._hist = np.zeros(self.order, dtype=get_default_dtype())
        keys = [f"h{j:04d}" for j in range(self.order)]
        self._rls = RecursiveLeastSquares(
            lam=self.lam, delta=self.delta, feature_keys=keys
        )

    def _hist_dict(self) -> dict:
        assert self._hist is not None
        return {f"h{j:04d}": float(v) for j, v in enumerate(self._hist)}

    def _read(self, x: Any) -> float | None:
        if not isinstance(x, dict):
            return None
        try:
            v = x[self._key_of(x)]
            f = float(v)
            return f if np.isfinite(f) else None
        except (TypeError, ValueError, KeyError, IndexError):
            return None

    def learn_one(self, x: dict, y: Any = None, t: float | None = None) -> "OnlineAR":
        """One sample: update the coefficients, then push it to the history."""
        v = self._read(x)
        if v is None:
            self.n_missing_ += 1
            if x is None or isinstance(x, dict):
                self._push(np.nan)
            return self
        if self._rls is None:
            self._init()
        assert self._hist is not None
        assert self._rls is not None
        if self._n >= self.order and np.isfinite(self._hist).all():
            self._rls.learn_one(self._hist_dict(), v)
        self._push(v)
        return self

    def _push(self, v: float) -> None:
        """Move the lags by one step; ``nan`` marks a step without a value."""
        if self._hist is None:
            return
        self._hist = np.concatenate([self._hist[1:], [v]]).astype(self._hist.dtype)
        self._n += 1

    def skip_one(self, x: Any = None, t: float | None = None) -> "OnlineAR":
        """Let one step pass without using ``x``.

        The lags move and the missing step is marked: until it has left
        them the coefficients are not updated and there is no forecast.
        """
        self._time_step(t)
        self._push(np.nan)
        return self

    def predict_one(self, x: dict, t: float | None = None) -> float | None:
        """Forecast the next sample from the current history.

        0.0 before ``order`` samples; ``None`` while one of the lags is a
        missing step.
        """
        if self._rls is None or self._n < self.order:
            return 0.0
        assert self._hist is not None
        if not np.isfinite(self._hist).all():
            return None
        return float(self.coef_ @ self._hist)

    def transform_one(self, x: dict, t: float | None = None) -> dict:
        """Residual of ``x`` against the forecast; call it before ``learn_one``."""
        v = self._read(x)
        forecast = None if v is None else self.predict_one(x)
        if forecast is None:
            return {"residual": float("nan")}
        return {"residual": v - forecast}

    def init_state(self, dim: int = 1) -> tuple:
        """Return the initial ``(hist, w, P, n)`` state."""
        d = self.order
        return (
            jnp.zeros(d),
            jnp.zeros(d),
            jnp.eye(d) * self.delta,
            jnp.int32(0),
        )

    def step(self, state: tuple, v: Any) -> tuple:
        """One pure step, for ``jax.lax.scan``."""
        hist, w, P, n = state
        xv = jnp.asarray(v).reshape(-1)[:1]
        pred = jnp.dot(w, hist)
        Px = P @ hist
        K = Px / (self.lam + jnp.dot(hist, Px))
        err = xv[0] - pred
        w_new = w + K * err
        P_new = (P - jnp.outer(K, Px)) / self.lam
        P_new = 0.5 * (P_new + P_new.T)
        upd = n < self.order
        w_upd = jnp.where(upd, w, w_new)
        P_upd = jnp.where(upd, P, P_new)
        hist_new = jnp.concatenate([hist[1:], xv])
        return (hist_new, w_upd, P_upd, n + 1), pred


class OnlineVAR(Transformer):
    """Online vector autoregressive model, TIRSO of Zaman et al. 2019.

    Every sample is a dict of ``N`` channels; the model predicts the
    whole vector at time ``t`` from the previous ``order`` vectors. Each
    sample updates the weighted autocorrelation ``Phi`` and
    cross-correlation ``r`` of the stacked history (equations 21a and
    21b, see the module docstring for the differences) and takes one
    proximal-gradient step of size ``alpha / (1 + t)`` on the loss of
    equation (19), followed by the group-lasso shrinkage of equation
    (25) on the cross-channel blocks when ``group_lambda > 0``.

    Memory is constant in the stream length and quadratic in
    ``N * order`` (the matrix ``Phi``).

    Stability: the step is ``alpha / (1 + t)``, lowered to ``1 / ||Phi||``
    (the largest sum of the absolute values of a row of ``Phi``) when it
    would be above it, so the recursion does not diverge whatever the scale
    of the channels. Where ``alpha / (1 + t)`` is already below that value
    the result is the same as with the step alone. On data of large scale
    the lowered step learns slowly; channels of about unit variance are
    still the right input.

    Args:
        order: number of past vectors used in the prediction.
        lam: forgetting factor in ``(0, 1]``.
        group_lambda: group-lasso strength. ``0.0`` disables it.
        alpha: base step size, used as ``alpha / (1 + t)`` at sample
            ``t``.
        sigma2: initial ridge, ``Phi`` starts at ``sigma2 * I`` as in
            Procedure 2 of the source. ``0.0`` starts from zero.
        feature_keys: explicit channel order. ``None`` sorts the keys
            of the first dict seen.

    Examples:
        >>> from dense_armor.core.online.timeseries import OnlineVAR
        >>> var = OnlineVAR(order=1, lam=1.0, feature_keys=["a", "b"])
        >>> for i in range(30):
        ...     _ = var.learn_one({"a": float(i), "b": float(2 * i)})
        >>> out = var.predict_one({"a": 29.0, "b": 58.0})
        >>> sorted(out.keys())
        ['a', 'b']
    """

    budget_s: float | None = 1e-3
    memory_class: str = "O((N * order)^2)"

    def __init__(
        self,
        order: int = 1,
        lam: float = 1.0,
        group_lambda: float = 0.0,
        alpha: float = 1.0,
        sigma2: float = 0.0,
        feature_keys: Sequence[str] | None = None,
    ) -> None:
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}")
        if not 0.0 < lam <= 1.0:
            raise ValueError(f"lam must be in (0, 1], got {lam}")
        if group_lambda < 0.0:
            raise ValueError(f"group_lambda must be >= 0, got {group_lambda}")
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if sigma2 < 0.0:
            raise ValueError(f"sigma2 must be >= 0, got {sigma2}")
        self.order = int(order)
        self.lam = float(lam)
        self.group_lambda = float(group_lambda)
        self.alpha = float(alpha)
        self.sigma2 = float(sigma2)
        self.feature_keys = feature_keys
        self._keys: list | None = None
        self._hist: np.ndarray | None = None
        self._phi: np.ndarray | None = None
        self._r: np.ndarray | None = None
        self._a: np.ndarray | None = None
        self._t: int = 0
        self.n_missing_: int = 0

    @property
    def n_missing(self) -> int:
        """Count of samples skipped because of a missing or bad value."""
        return self.n_missing_

    def _resolve_keys(self, x: dict) -> list:
        if self._keys is not None:
            return self._keys
        if self.feature_keys is not None:
            self._keys = list(self.feature_keys)
        else:
            self._keys = sorted(x)
        return self._keys

    def _vec(self, x: dict) -> np.ndarray | None:
        if not isinstance(x, dict):
            return None
        keys = self._resolve_keys(x)
        try:
            v = as_default_array([float(x[k]) for k in keys], copy=True)
        except (TypeError, ValueError, KeyError):
            return None
        if not np.all(np.isfinite(v)):
            return None
        return v

    def _init(self, n: int) -> None:
        np_dim = n * self.order
        self._hist = np.zeros((self.order, n), dtype=get_default_dtype())
        self._phi = self.sigma2 * np.eye(np_dim, dtype=get_default_dtype())
        self._r = np.zeros((n, np_dim), dtype=get_default_dtype())
        self._a = np.zeros((n, np_dim), dtype=get_default_dtype())

    def learn_one(self, x: dict, y: Any = None, t: float | None = None) -> "OnlineVAR":
        """One sample: predict, update, push to history."""
        v = self._vec(x)
        if v is None:
            self.n_missing_ += 1
            if x is None or isinstance(x, dict):
                self._push_missing()
            return self
        if self._phi is None:
            self._init(v.size)
        assert self._hist is not None
        assert self._phi is not None
        assert self._r is not None
        assert self._a is not None
        g = self._hist.flatten()
        if not np.isfinite(g).all():
            self._hist = np.concatenate([self._hist[1:], v[None, :]])
            return self
        self._phi = self.lam * self._phi + np.outer(g, g)
        self._r = self.lam * self._r + np.outer(v, g)
        grad = self._a @ self._phi.T - self._r
        step = self.alpha / (1.0 + self._t)
        curvature = float(np.abs(self._phi).sum(axis=1).max())
        if curvature * step > 1.0:
            step = 1.0 / curvature
        a_f = self._a - step * grad
        if self.group_lambda > 0.0:
            n_ch = v.size
            a_new = a_f.copy()
            for n in range(n_ch):
                for npc in range(n_ch):
                    if n == npc:
                        continue
                    lo = npc * self.order
                    hi = lo + self.order
                    blk = a_f[n, lo:hi]
                    norm = float(np.linalg.norm(blk))
                    if norm > 0.0:
                        scale = max(
                            0.0,
                            1.0 - step * self.group_lambda / norm,
                        )
                        a_new[n, lo:hi] = blk * scale
            self._a = a_new
        else:
            self._a = a_f
        self._hist = np.concatenate([self._hist[1:], v[None, :]])
        self._t += 1
        return self

    def _push_missing(self) -> None:
        """Move the lags by one step, marking it as missing."""
        if self._hist is None:
            return
        gap = np.full((1, self._hist.shape[1]), np.nan, dtype=self._hist.dtype)
        self._hist = np.concatenate([self._hist[1:], gap])

    def skip_one(self, x: Any = None, t: float | None = None) -> "OnlineVAR":
        """Let one step pass without using ``x``, as :meth:`OnlineAR.skip_one`."""
        self._time_step(t)
        self._push_missing()
        return self

    def predict_one(self, x: dict, t: float | None = None) -> dict | None:
        """Forecast the whole vector one step ahead, ``None`` while a lag is missing."""
        keys = (
            self._keys
            if self._keys is not None
            else (list(self.feature_keys) if self.feature_keys is not None else None)
        )
        if keys is None:
            keys = sorted(x) if isinstance(x, dict) else None
        if keys is None:
            return {}
        if self._a is None or self._hist is None:
            return {k: 0.0 for k in keys}
        g = self._hist.flatten()
        if not np.isfinite(g).all():
            return None
        y_hat = self._a @ g
        return {k: float(y_hat[i]) for i, k in enumerate(keys)}

    def transform_one(self, x: dict, t: float | None = None) -> dict:
        """One-step-ahead residual for every channel."""
        v = self._vec(x)
        if v is None:
            return {}
        keys = self._resolve_keys(x)
        pred = self.predict_one(x, t)
        if pred is None:
            return {k: float("nan") for k in keys}
        return {k: float(v[i]) - pred[k] for i, k in enumerate(keys)}
