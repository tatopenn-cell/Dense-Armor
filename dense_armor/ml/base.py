"""Base class of the machine learning algorithms of Dense-Armor.

A class implements the algorithm of the paper on the whole dataset:
``fit`` takes the whole array and the results are attributes with a trailing
underscore. The online class of the library, with ``learn_one``, is the
other side of the pair, and ``benchmarks/ml`` saves the difference.

Two rules, one for each side:

* the online class never raises on a value it cannot use: it answers ``None`` or a neutral
  value, because a loop that learns one sample at a time cannot stop;
* the batch class, here, stops at once with a clear error: a class that is not fitted, or a
  table with another number of columns than the one it was fitted on, raises
  :class:`NotFittedError` or ``ValueError`` with a message that says what was wrong.
"""

from __future__ import annotations

import functools
import types
import warnings

import numpy as np

from dense_armor._dtype import as_default_array
from dense_armor.ml._sklearn_compat import SklearnCompat
from dense_armor.roles import Root


class NotFittedError(ValueError, AttributeError):
    """Raised by ``predict`` or ``transform`` of a class that has not been fitted.

    It is a ``ValueError`` and an ``AttributeError`` at once, as the error of scikit-learn
    is: code that caught the ``AttributeError`` of a missing ``coef_`` still catches it.

    Examples:
        >>> from dense_armor.ml.linear import LinearRegression
        >>> try:
        ...     LinearRegression().predict([[1.0]])
        ... except NotFittedError as e:
        ...     print(e)
        LinearRegression is not fitted: call fit before predict
    """


_SK_ERROR: type | None = None


def _not_fitted(message: str) -> Exception:
    """The error to raise: ours, and also the one of scikit-learn when it is installed.

    scikit-learn is imported here, only when the error is about to be raised, so
    ``import dense_armor.ml`` still works without it. With scikit-learn the error is an
    instance of both classes, and its tools (``check_is_fitted``, ``Pipeline``) catch it.
    """
    global _SK_ERROR
    if _SK_ERROR is None:
        try:
            from sklearn.exceptions import NotFittedError as sk
        except ImportError:
            _SK_ERROR = NotFittedError
        else:
            _SK_ERROR = type("NotFittedError", (NotFittedError, sk), {"__module__": __name__})
    return _SK_ERROR(message)


_FIT = ("fit", "partial_fit")
_NEEDS_FIT = ("predict", "predict_proba", "predict_log_proba", "decision_function",
              "transform", "score_samples")


def _n_columns(X) -> int | None:
    """The number of columns of a table, or ``None`` if ``X`` is not a 2-D table."""
    shape = getattr(X, "shape", None)
    if shape is not None:
        return int(shape[1]) if isinstance(shape, tuple) and len(shape) == 2 else None
    if isinstance(X, (list, tuple)) and X and isinstance(X[0], (list, tuple, np.ndarray)):
        try:
            a = np.asarray(X)
        except (ValueError, TypeError):
            return None
        return int(a.shape[1]) if a.ndim == 2 else None
    return None


def _is_fitted(obj) -> bool:
    if getattr(obj, "_is_fitted", False):
        return True
    return any(k.endswith("_") and not k.startswith("__") for k in vars(obj))


def _after_fit(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        out = fn(self, *args, **kwargs)
        self._is_fitted = True
        X = args[0] if args else next(iter(kwargs.values()), None)
        n = _n_columns(X)
        if n is not None and (fn.__name__ == "fit" or not hasattr(self, "n_features_in_")):
            self.n_features_in_ = n
        return out

    wrapper._armed = True
    return wrapper


def _needs_fit(fn):
    name = fn.__name__

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not _is_fitted(self):
            raise _not_fitted(
                f"{type(self).__name__} is not fitted: call fit before {name}")
        k = getattr(self, "n_features_in_", None)
        if k is not None:
            X = args[0] if args else next(iter(kwargs.values()), None)
            n = _n_columns(X)
            if n is not None and n != k:
                raise ValueError(
                    f"X has {n} features, but {type(self).__name__} is expecting {k} features as input")
        return fn(self, *args, **kwargs)

    wrapper._armed = True
    return wrapper


class MLBase(SklearnCompat, Root):
    """Root of the classes: parameters, ``clone`` and ``state_dict``.

    Examples:
        >>> class Mean(MLBase):
        ...     def fit(self, X, y=None):
        ...         self.mean_ = float(np.mean(X))
        ...         return self
        >>> Mean().fit([1.0, 2.0, 3.0]).mean_
        2.0
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in _FIT:
            fn = cls.__dict__.get(name)
            if isinstance(fn, types.FunctionType) and not getattr(fn, "_armed", False):
                setattr(cls, name, _after_fit(fn))
        for name in _NEEDS_FIT:
            fn = cls.__dict__.get(name)
            if isinstance(fn, types.FunctionType) and not getattr(fn, "_armed", False):
                setattr(cls, name, _needs_fit(fn))

    def fit(self, X, y=None):  # type: ignore[override]
        """Learn from the whole dataset; returns ``self``."""
        raise NotImplementedError


def require_y(y) -> None:
    """Raise ``ValueError`` when a ``fit`` that needs a target gets ``None``.

    Examples:
        >>> require_y([0, 1])
        >>> require_y(None)
        Traceback (most recent call last):
        ...
        ValueError: this class requires y to be passed, but the target y is None
    """
    if y is None:
        raise ValueError("this class requires y to be passed, but the target y is None")


def _warn_dropped(n: int) -> None:
    if n:
        warnings.warn(
            f"{n} non-finite value(s) were dropped before fitting; "
            "the count is in n_missing_",
            UserWarning, stacklevel=4)


def finite(x) -> tuple[np.ndarray, int]:
    """Return the finite values of ``x`` as float64 and the number dropped.

    Examples:
        >>> finite([1.0, float("nan"), 3.0])[1]
        1
    """
    a = as_default_array(x).ravel()
    ok = np.isfinite(a)
    dropped = int((~ok).sum())
    _warn_dropped(dropped)
    return a[ok], dropped


def finite_pairs(x, y) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the pairs where both values are finite and the number dropped.

    Examples:
        >>> a, b, k = finite_pairs([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])
        >>> a.tolist(), k
        ([1.0, 3.0], 1)
    """
    a = as_default_array(x).ravel()
    b = as_default_array(y).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    dropped = int((~ok).sum())
    _warn_dropped(dropped)
    return a[ok], b[ok], dropped
