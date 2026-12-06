"""Online linear and logistic regression, one gradient step per sample.

The learning-rate policy is delegated to an optimizer from
dense_armor.core.online.optim. The model computes the gradient of the loss
on the current sample, hands it to the optimizer, and stores the
returned weights. The model keeps only the weights and the feature
order.

Both classes come in two forms:

- the object form learn_one(x, y) / predict_one(x), which keeps the
  weights on self;
- the pure form init_state(dim) / step(state, v) -> (state, out), a
  pure function of its arguments, ready for jax.jit and jax.lax.scan.

The two forms share the same optimizer, so a stream processed inside a
jax.lax.scan loop produces exactly the same weights as the same stream
processed one learn_one at a time.

References:
    Orabona, F. (2019). A Modern Introduction to Online Learning.
    Chapter 2 (Online Gradient Descent), Chapter 4 (AdaGrad),
    Chapter 7 (Follow-the-Regularized-Leader, Online Newton Step).
    Kingma, D. P., Ba, J. (2014). Adam: a method for stochastic
    optimization. arXiv:1412.6980, Algorithm 1.
"""

import math
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from dense_armor._dtype import as_default_array, get_default_dtype
from dense_armor.core.online.optim._grow import grow_state
from dense_armor.core.online.optim._sparse import (
    SparseParameters,
    current,
    use_sparse,
)
from dense_armor.roles import Classifier, Regressor


def _as_float(v) -> float:
    """float(v), or NaN when v is None or not a number, so that the sample is skipped and counted."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


_F32 = np.dtype(np.float32)
_F32_EDGE = 3.4028235677973366e38


def _nan_in_input(xv, y) -> bool:
    """True if any feature in xv or the target y is NaN or infinite."""
    if not np.isfinite(xv).all():
        return True
    try:
        yv = float(y)
    except (TypeError, ValueError):
        return True
    return not bool(np.isfinite(yv))


def _add_new_features(model: Any, x: Any) -> bool:
    """Give a weight of 0 to every feature of ``x`` that ``model`` has not seen.

    Only without ``feature_keys``, and only for finite values: a new
    feature with a value that cannot be used waits for the next sample.
    True if a weight was added.
    """
    if model.feature_keys is not None or model._w is None or model._keys is None:
        return False
    d = model._as_dict(x)
    known = set(model._keys)
    new = [k for k in d if k not in known and np.isfinite(_as_float(d[k]))]
    if not new:
        return False
    old = model._w.size
    model._keys = model._keys + sorted(new)
    model._w = np.concatenate([model._w, np.zeros(len(new), dtype=model._w.dtype)])
    grow_state(model.optimizer, old, old + len(new))
    return True


class _SparseLinear(SparseParameters):
    """The weights of a linear model, with the row of a sample in sparse form."""

    _parameters = "_w"

    @property
    def _w(self) -> np.ndarray | None:
        return self._read()

    @_w.setter
    def _w(self, value: np.ndarray | None) -> None:
        self._write(value)

    def _sparse_row(self, x) -> tuple[np.ndarray, np.ndarray]:
        """The coordinates and values of the row that are not 0 by absence."""
        x = self._as_dict(x)
        if self._index is None:
            keys = self._resolve_keys(x)
            self._index = {key: i for i, key in enumerate(keys)}
        shift = 1 if self.intercept else 0
        found = sorted(
            (self._index[k], _as_float(v)) for k, v in x.items() if k in self._index
        )
        vals = [v for _, v in found]
        if get_default_dtype() == _F32 and all(
            -_F32_EDGE < v < _F32_EDGE or v != v for v in vals
        ):
            xv = np.array(vals, dtype=_F32)
        else:
            xv = as_default_array(vals)
        idx = np.array([i + shift for i, _ in found], dtype=np.intp)
        if self.intercept:
            idx = np.concatenate([np.zeros(1, dtype=np.intp), idx])
            xv = np.concatenate([np.ones(1, dtype=np.float64), xv.astype(np.float64)])
        return idx, xv


class LinearRegression(_SparseLinear, Regressor):
    """Online linear regression with squared loss.

    Prediction: y_hat = b + w^T x (b = 0 when intercept is False).
    Loss on one sample: L = (y_hat - y)^2 + (l2 / 2) * ||w||^2.
    Gradient with respect to the augmented weight vector:
    2 * (y_hat - y) * [1, x] + l2 * w.
    The penalty acts on the whole augmented weight vector,
    intercept included, when intercept is True.

    Args:
        optimizer: any optimizer from dense_armor.core.online.optim.
        l2: L2 regularization strength, 0.0 for none.
        intercept: if True, prepend a constant 1 to the features and
            learn a bias together with the weights.
        feature_keys: explicit list of feature keys, fixed. None takes the
            features as they appear: the sorted keys of the first dict, and
            then every new key with a finite value gets a weight that starts
            at 0. A key missing from a sample counts as 0.
        sparse: if True, the default, a sample costs in proportion to the
            features it has, with the same results up to rounding. This is
            possible with ``l2=0`` and ``AdaGrad``, ``FTRLProximal``,
            ``PerCoordinateFTRL`` or ``SGD`` without momentum, and
            needs ``feature_keys``; in any
            other case the dense path is taken. ``False`` keeps the dense path.
            ``is_sparse`` says which one runs.

    Examples:
        >>> from dense_armor.core.online.optim import SGD
        >>> from dense_armor.core.online.linear.glm import LinearRegression
        >>> reg = LinearRegression(optimizer=SGD(lr=0.5), intercept=False)
        >>> for _ in range(50):
        ...     _ = reg.learn_one({"x": 1.0}, 3.0)
        >>> round(reg.predict_one({"x": 1.0}), 3)
        3.0

    Notes:
        The pure form ``step(state, v)`` uses the same gradient and the
        same optimizer update as the object form. The two forms agree
        on the same stream up to the dtype of the JAX backend: with
        JAX in 32-bit mode (the default) the pure form is float32 and
        the object form float64, with X64 enabled both are float64.
        The difference is measured in
        test/core/online/optim/test_glm_object_vs_pure.py: below 1e-5 over 30
        samples with ``intercept=True`` and Adam.

    """

    budget_s: float = 1e-3
    memory_class: str = "O(1)"

    def __init__(
        self,
        optimizer: Any,
        l2: float = 0.0,
        intercept: bool = True,
        feature_keys: Sequence[str] | None = None,
        sparse: bool = True,
    ) -> None:
        self.optimizer = optimizer
        self.l2 = float(l2)
        self.intercept = bool(intercept)
        self.feature_keys = feature_keys
        self._sparse = use_sparse(
            sparse, optimizer, float(l2), keys_ok=feature_keys is not None
        )
        self.sparse = sparse
        self._keys: list | None = None
        self._index: dict | None = None
        self._w = None
        self.n_missing_: int = 0

    @property
    def n_missing(self) -> int:
        return self.n_missing_

    @staticmethod
    def _as_dict(x):
        if isinstance(x, dict):
            return x
        to_dict = getattr(x, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        raise TypeError(
            f"expected a dict or an object with to_dict(), got {type(x).__name__}"
        )

    def _resolve_keys(self, x) -> list:
        x = self._as_dict(x)
        if self._keys is not None:
            return self._keys
        if self.feature_keys is not None:
            self._keys = list(self.feature_keys)
        else:
            self._keys = sorted(x)
        return self._keys

    def _row(self, x) -> np.ndarray:
        x = self._as_dict(x)
        keys = self._keys if self._keys is not None else self._resolve_keys(x)
        vals = [_as_float(x.get(k, 0.0)) for k in keys]
        if get_default_dtype() == _F32 and all(
            -_F32_EDGE < v < _F32_EDGE or v != v for v in vals
        ):
            xv = np.array(vals, dtype=_F32)
        else:
            xv = as_default_array(vals)
        if self.intercept:
            row = np.empty(xv.size + 1, dtype=np.float64)
            row[0] = 1.0
            row[1:] = xv
            return row
        return xv

    def _ensure_weights(self, n: int) -> None:
        if self._w is None:
            self._w = np.zeros(n, dtype=get_default_dtype())

    def learn_one(self, x: dict, y: Any, t: float | None = None) -> "LinearRegression":
        """One gradient step on the squared loss of a single sample.

        Args:
            x: feature dict. A key missing from the dict counts as 0.0
                (sparse input); a NaN, infinite, None or non-numeric
                value, or ``x=None``, skips the sample and adds 1 to
                ``n_missing``.
            y: target scalar.
            t: optional timestamp, currently unused.

        Returns:
            self.
        """
        if x is None:
            self.n_missing_ += 1
            return self
        if self._sparse:
            self._learn_sparse(x, y)
            return self
        xv = self._row(x)
        if _nan_in_input(xv, y):
            self.n_missing_ += 1
            return self
        if _add_new_features(self, x):
            xv = self._row(x)
        self._ensure_weights(xv.size)
        assert self._w is not None
        pred = float(self._w @ xv)
        err = pred - float(y)
        grad = 2.0 * err * xv
        if self.l2 > 0.0:
            grad = grad + self.l2 * self._w
        self._w = self.optimizer.step(self._w, grad)
        return self

    def _learn_sparse(self, x, y) -> None:
        idx, xv = self._sparse_row(x)
        if _nan_in_input(xv, y):
            self.n_missing_ += 1
            return
        assert self._keys is not None
        if self._store is None:
            self._ensure_weights(len(self._keys) + int(self.intercept))
        w = current(self.optimizer, self._store, idx)
        err = float(w @ xv) - float(y)
        self._step_on(idx, 2.0 * err * xv)

    def predict_one(
        self,
        x: dict,
        t: float | None = None,
        return_std: bool = False,
    ) -> float | None:
        """Predict the target of a single sample.

        Before any ``learn_one`` call the prediction is 0.0. Returns
        ``None`` when the result is not a finite number (a model that
        has diverged), so the metrics skip it and count it.
        """
        if self._store is None:
            return 0.0
        if self._sparse:
            idx, xv = self._sparse_row(x)
            y = float(current(self.optimizer, self._store, idx) @ xv)
        else:
            y = float(self._w @ self._row(x))
        return y if math.isfinite(y) else None

    def init_state(self, dim: int = 1) -> tuple:
        """Return the initial (weights, optimizer_state) pytree.

        Args:
            dim: number of features, not counting the intercept.

        Returns:
            The initial state, ready for step().
        """
        n = dim + (1 if self.intercept else 0)
        w = jnp.zeros(n)
        opt_state = self.optimizer.init_state(n)
        return w, opt_state

    def step(self, state: tuple, v: Any) -> tuple:
        """One pure gradient step.

        Args:
            state: the (weights, optimizer_state) pair from init_state
                or from a previous step.
            v: one sample. Either a dict with the feature keys plus a
                "y" entry, or a bare scalar (the check passes a scalar
                and the model treats it as a one-feature regression).

        Returns:
            The new state and the prediction w^T x before the update.
        """
        w, opt_state = state
        if isinstance(v, dict):
            keys = self._keys if self._keys is not None else self.feature_keys
            if keys is None:
                keys = sorted(k for k in v if k != "y")
            feats = jnp.asarray([v[k] for k in keys])
            y = jnp.asarray(v.get("y", 0.0))
        else:
            feats = jnp.asarray(v).reshape(1)
            y = jnp.asarray(0.0)
        if self.intercept:
            xv = jnp.concatenate([jnp.ones(1, dtype=feats.dtype), feats])
        else:
            xv = feats
        pred = jnp.dot(w, xv)
        has_nan = ~jnp.isfinite(y) | ~jnp.all(jnp.isfinite(xv))
        err = pred - y
        grad = 2.0 * err * xv
        if self.l2 > 0.0:
            grad = grad + self.l2 * w
        new_opt_state, new_w = self.optimizer.update(opt_state, w, grad)
        new_state = jax.lax.cond(
            has_nan,
            lambda: (w, opt_state),
            lambda: (new_w, new_opt_state),
        )
        return new_state, pred


class LogisticRegression(_SparseLinear, Classifier):
    """Online binary logistic regression with log loss.

    Prediction: p(y=1|x) = sigma(b + w^T x) with
    sigma(z) = 1 / (1 + exp(-z)).
    Loss on one sample with target y in {0, 1}:
    L = -y log p - (1 - y) log(1 - p) + (l2 / 2) * ||w||^2.
    Gradient with respect to the augmented weight vector:
    (sigma(z) - y) * [1, x] + l2 * w.
    The penalty acts on the whole augmented weight vector,
    intercept included, when intercept is True.

    Args:
        optimizer: any optimizer from dense_armor.core.online.optim.
        l2: L2 regularization strength, 0.0 for none.
        intercept: if True, prepend a constant 1 to the features.
        feature_keys: explicit list of feature keys, fixed. None takes the
            features as they appear: the sorted keys of the first dict, and
            then every new key with a finite value gets a weight that starts
            at 0. A key missing from a sample counts as 0.
        sparse: if True, the default, a sample costs in proportion to the
            features it has, with the same results up to rounding. This is
            possible with ``l2=0`` and ``AdaGrad``, ``FTRLProximal``,
            ``PerCoordinateFTRL`` or ``SGD`` without momentum, and
            needs ``feature_keys``; in any other case the dense path is taken.
            ``False`` keeps the dense path. ``is_sparse`` says which one runs.

    Examples:
        >>> from dense_armor.core.online.optim import SGD
        >>> from dense_armor.core.online.linear.glm import LogisticRegression
        >>> clf = LogisticRegression(optimizer=SGD(lr=0.5), intercept=False)
        >>> clf.predict_proba_one({"x": 1.0})
        {}
        >>> for _ in range(20):
        ...     _ = clf.learn_one({"x": 1.0}, 1)
        >>> bool(clf.predict_proba_one({"x": 1.0})[1] > 0.5)
        True

    Notes:
        The pure form ``step(state, v)`` uses the same gradient and the
        same optimizer update as the object form. The two forms agree
        on the same stream up to the dtype of the JAX backend: with
        JAX in 32-bit mode (the default) the pure form is float32 and
        the object form float64, with X64 enabled both are float64.
        The difference is measured in
        test/core/online/optim/test_glm_object_vs_pure.py: below 1e-5 over 30
        samples with ``intercept=True`` and Adam.

    """

    budget_s: float = 5e-3
    memory_class: str = "O(1)"

    def __init__(
        self,
        optimizer: Any,
        l2: float = 0.0,
        intercept: bool = True,
        feature_keys: Sequence[str] | None = None,
        sparse: bool = True,
    ) -> None:
        self._sparse = use_sparse(
            sparse, optimizer, float(l2), keys_ok=feature_keys is not None
        )
        self.optimizer = optimizer
        self.l2 = float(l2)
        self.intercept = bool(intercept)
        self.feature_keys = feature_keys
        self.sparse = sparse
        self._keys: list | None = None
        self._index: dict | None = None
        self._w = None
        self.n_missing_: int = 0

    def _learn_sparse(self, x, y) -> None:
        idx, xv = self._sparse_row(x)
        if _nan_in_input(xv, y):
            self.n_missing_ += 1
            return
        assert self._keys is not None
        if self._store is None:
            self._ensure_weights(len(self._keys) + int(self.intercept))
        w = current(self.optimizer, self._store, idx)
        z = float(w @ xv)
        p = 1.0 / (1.0 + np.exp(-z))
        yv = 1.0 if float(y) != 0.0 else 0.0
        grad = (p - yv) * xv
        self._step_on(idx, grad)

    @property
    def n_missing(self) -> int:
        return self.n_missing_

    @staticmethod
    def _as_dict(x):
        if isinstance(x, dict):
            return x
        to_dict = getattr(x, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        raise TypeError(
            f"expected a dict or an object with to_dict(), got {type(x).__name__}"
        )

    def _resolve_keys(self, x) -> list:
        x = self._as_dict(x)
        if self._keys is not None:
            return self._keys
        if self.feature_keys is not None:
            self._keys = list(self.feature_keys)
        else:
            self._keys = sorted(x)
        return self._keys

    def _row(self, x) -> np.ndarray:
        x = self._as_dict(x)
        keys = self._keys if self._keys is not None else self._resolve_keys(x)
        vals = [_as_float(x.get(k, 0.0)) for k in keys]
        if get_default_dtype() == _F32 and all(
            -_F32_EDGE < v < _F32_EDGE or v != v for v in vals
        ):
            xv = np.array(vals, dtype=_F32)
        else:
            xv = as_default_array(vals)
        if self.intercept:
            row = np.empty(xv.size + 1, dtype=np.float64)
            row[0] = 1.0
            row[1:] = xv
            return row
        return xv

    def _ensure_weights(self, n: int) -> None:
        if self._w is None:
            self._w = np.zeros(n, dtype=get_default_dtype())

    def learn_one(
        self, x: dict, y: Any, t: float | None = None
    ) -> "LogisticRegression":
        """One gradient step on the log loss of a single sample.

        Args:
            x: feature dict. A key missing from the dict counts as 0.0
                (sparse input); a NaN, infinite, None or non-numeric
                value, or ``x=None``, skips the sample and adds 1 to
                ``n_missing``.
            y: target in {0, 1}. Any nonzero value is treated as 1.
            t: optional timestamp, currently unused.

        Returns:
            self.
        """
        if x is None:
            self.n_missing_ += 1
            return self
        if self._sparse:
            self._learn_sparse(x, y)
            return self
        xv = self._row(x)
        if _nan_in_input(xv, y):
            self.n_missing_ += 1
            return self
        if _add_new_features(self, x):
            xv = self._row(x)
        self._ensure_weights(xv.size)
        assert self._w is not None
        z = float(self._w @ xv)
        p = 1.0 / (1.0 + np.exp(-z))
        yv = 1.0 if float(y) != 0.0 else 0.0
        grad = (p - yv) * xv
        if self.l2 > 0.0:
            grad = grad + self.l2 * self._w
        self._w = self.optimizer.step(self._w, grad)
        return self

    def predict_proba_one(self, x: dict, t: float | None = None) -> dict:
        """Return {0: 1 - p, 1: p} with p = sigma(w^T x).

        Before any learn_one call the distribution is empty: the model
        has no weights yet and refuses to guess.
        """
        if self._store is None:
            return {}
        if self._sparse:
            idx, xv = self._sparse_row(x)
            z = float(current(self.optimizer, self._store, idx) @ xv)
        else:
            z = float(self._w @ self._row(x))
        p = 1.0 / (1.0 + np.exp(-z))
        return {0: 1.0 - p, 1: p}

    def predict_one(
        self,
        x: dict,
        t: float | None = None,
        return_std: bool = False,
    ) -> Any:
        """Return the class with the larger probability.

        Before any learn_one call the model returns None.
        """
        proba = self.predict_proba_one(x, t)
        if not proba:
            return None
        return 1 if proba[1] >= proba[0] else 0

    def init_state(self, dim: int = 1) -> tuple:
        """Return the initial (weights, optimizer_state) pytree.

        Args:
            dim: number of features, not counting the intercept.

        Returns:
            The initial state, ready for step().
        """
        n = dim + (1 if self.intercept else 0)
        w = jnp.zeros(n)
        opt_state = self.optimizer.init_state(n)
        return w, opt_state

    def step(self, state: tuple, v: Any) -> tuple:
        """One pure gradient step.

        Args:
            state: the (weights, optimizer_state) pair.
            v: one sample, either a dict with the feature keys plus a
                "y" entry, or a bare scalar.

        Returns:
            The new state and the probability sigma(w^T x) before the
            update.
        """
        w, opt_state = state
        if isinstance(v, dict):
            keys = self._keys if self._keys is not None else self.feature_keys
            if keys is None:
                keys = sorted(k for k in v if k != "y")
            feats = jnp.asarray([v[k] for k in keys])
            y = jnp.asarray(v.get("y", 0.0))
        else:
            feats = jnp.asarray(v).reshape(1)
            y = jnp.asarray(0.0)
        if self.intercept:
            xv = jnp.concatenate([jnp.ones(1, dtype=feats.dtype), feats])
        else:
            xv = feats
        z = jnp.dot(w, xv)
        p = jax.nn.sigmoid(z)
        has_nan = ~jnp.isfinite(y) | ~jnp.all(jnp.isfinite(xv))
        yb = jnp.where(y != 0.0, 1.0, 0.0)
        grad = (p - yb) * xv
        if self.l2 > 0.0:
            grad = grad + self.l2 * w
        new_opt_state, new_w = self.optimizer.update(opt_state, w, grad)
        new_state = jax.lax.cond(
            has_nan,
            lambda: (w, opt_state),
            lambda: (new_w, new_opt_state),
        )
        return new_state, p
