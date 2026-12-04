"""Classifier role."""

import functools
import math
import types
from typing import Any

import numpy as np

from dense_armor.roles._util import call_with_t
from dense_armor.roles.estimator import Estimator


def _bad_label(y: Any) -> bool:
    return isinstance(y, (float, np.floating)) and not math.isfinite(y)


def _checked_label(learn):
    """``learn_one`` that skips a label that is ``NaN`` or infinite."""

    @functools.wraps(learn)
    def wrapper(self, x=None, *args, **kwargs):
        y = args[0] if args else kwargs.get("y")
        if _bad_label(y):
            if "n_missing_" in self.__dict__:
                self.n_missing_ += 1
            else:
                self._labels_skipped += 1
            return self
        return learn(self, x, *args, **kwargs)

    wrapper._label_checked = True
    return wrapper


class Classifier(Estimator):
    """Supervised classifier.

    ``predict_one`` returns ``None`` and ``predict_proba_one`` returns
    ``{}`` until the first ``learn_one``, for every classifier.

    A label that is ``NaN`` or infinite never reaches ``learn_one`` of a
    subclass: the sample is skipped and counted in ``n_missing``, so that it
    does not become a class. Any other label passes as it is.
    """

    _supervised = True
    _labels_skipped = 0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        learn = cls.__dict__.get("learn_one")
        if isinstance(learn, types.FunctionType) and not getattr(learn, "_label_checked", False):
            cls.learn_one = _checked_label(learn)

    @property
    def n_missing(self) -> int:
        """Samples skipped; a subclass with its own counter overrides this."""
        return getattr(self, "n_missing_", 0) + self._labels_skipped

    @property
    def _multiclass(self) -> bool:
        return False

    def learn_one(self, x: dict, y: Any, t: float | None = None) -> 'Classifier':
        raise NotImplementedError

    def predict_proba_one(self, x: dict, t: float | None = None) -> dict[Any, float]:
        raise NotImplementedError(
            f"{type(self).__name__} does not provide probabilities"
        )

    def predict_one(self, x: dict, t: float | None = None):
        proba = call_with_t(self.predict_proba_one, x, t=t)
        if not proba:
            return None
        return max(proba, key=proba.get)

    def learn_many(self, X, y, t=None) -> 'Classifier':
        for i in range(len(X)):
            call_with_t(self.learn_one, X[i], y[i], t=t)
        return self

    def predict_many(self, X, t=None):
        return [call_with_t(self.predict_one, x, t=t) for x in X]

    def predict_proba_many(self, X, t=None):
        return [call_with_t(self.predict_proba_one, x, t=t) for x in X]
