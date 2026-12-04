"""Small internal helpers shared by the role base classes."""

import inspect
from typing import Any

import numpy as np


def accepts_kwarg(fn: Any, name: str) -> bool:
    """True if ``fn`` declares ``name`` or a ``**kwargs`` catch-all."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if name in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def call_with_t(fn, *args, t=None, **kwargs):
    """Call ``fn(*args, t=t, **kwargs)`` only if it accepts ``t``."""
    if t is None or not accepts_kwarg(fn, "t"):
        return fn(*args, **kwargs)
    return fn(*args, t=t, **kwargs)


def call_learn_one(fn, x, y=None, t=None):
    """Call ``fn(x[, y][, t=t])``, passing ``y`` and ``t`` only if declared.

    ``y`` goes in only when it is not ``None`` and ``fn`` declares a ``y``
    parameter, so an unsupervised ``learn_one(x, t=None)`` never receives
    the label in place of the timestamp.
    """
    if y is not None and accepts_kwarg(fn, "y"):
        return call_with_t(fn, x, y, t=t)
    return call_with_t(fn, x, t=t)


def sum_budgets(weighted):
    """Sum ``weight * part.budget_s`` over ``(weight, part)`` pairs.

    The budget of a wrapper or a pipeline is what its parts cost for one
    sample. Returns ``None`` as soon as one part declares no ``budget_s``:
    a total that is missing a term would be too low, and the real-time
    check would accept a loop that can miss its deadline.
    """
    total = 0.0
    for weight, part in weighted:
        budget = getattr(part, "budget_s", None)
        if budget is None:
            return None
        total += weight * budget
    return total


def worst_memory_class(parts):
    """The largest ``memory_class`` of the parts.

    ``"O(window)"`` if any part is, ``"O(1)"`` if all are, and
    ``"unknown"`` if a part declares anything else or nothing.
    """
    classes = [getattr(p, "memory_class", "unknown") for p in parts]
    if any(c not in ("O(1)", "O(window)") for c in classes):
        return "unknown"
    return "O(window)" if "O(window)" in classes else "O(1)"


def as_dict(x):
    """A 1-D array, list or tuple of numbers as ``{"f0": v0, "f1": v1, ...}``.

    Anything else (a dict, a scalar, a string, a 2-D array, a list that
    holds a non-number) comes back unchanged and never raises, so a caller
    that passes a dict keeps the exact same object.
    """
    if isinstance(x, np.ndarray):
        if x.ndim != 1 or x.dtype.kind not in "iufb":
            return x
        return {f"f{i}": float(v) for i, v in enumerate(x)}
    if isinstance(x, (list, tuple)):
        ok = (int, float, np.integer, np.floating)
        if x and all(isinstance(v, ok) and not isinstance(v, bool) for v in x):
            return {f"f{i}": float(v) for i, v in enumerate(x)}
    return x


def count_numbers(x) -> int:
    """How many numbers ``x`` holds if it is an array or a numeric list or tuple, else 0."""
    if isinstance(x, np.ndarray):
        return int(x.size) if x.dtype.kind in "iufb" else 0
    if isinstance(x, (list, tuple)):
        ok = (int, float, np.integer, np.floating)
        if all(isinstance(v, ok) and not isinstance(v, bool) for v in x):
            return len(x)
    return 0


def require_some_key(owner: str, x, keys) -> None:
    """Raise if the dict ``x`` has entries and none of the keys that ``owner`` reads.

    A dict that has some of the keys is a reading with values missing, which
    the caller counts; a dict with none of them is wired to the wrong input.
    """
    if isinstance(x, dict) and x and keys and not any(k in x for k in keys):
        raise ValueError(f"{owner} reads the keys {list(keys)} and got {list(x)[:5]}")


def not_usable(value) -> bool:
    """True for ``None`` and for a number that is not finite.

    A dict or an array is checked value by value; a value that is not a number,
    such as a category, is usable.
    """
    if value is None:
        return True
    if isinstance(value, dict):
        return any(not_usable(v) for v in value.values())
    if isinstance(value, np.ndarray):
        return value.dtype.kind == "f" and not bool(np.isfinite(value).all())
    if isinstance(value, (float, np.floating)):
        return not bool(np.isfinite(value))
    return False
