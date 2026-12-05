"""One optimizer step on a few coordinates, with the results of the dense step.

``AdaGrad`` and ``SGD`` without momentum leave a coordinate whose gradient is 0 as it is, so
only the active ones are touched. ``FTRLProximal`` moves every coordinate at every step,
because its rate depends on the step count, but the weight is a function of the accumulator
``z`` and of the step count alone: only ``z`` is updated, and a weight is computed when read.
``PerCoordinateFTRL`` updates ``z`` and ``n`` of the active coordinates only, and its
weights are likewise computed when read.
"""

from typing import Any

import numpy as np

from dense_armor.core.online.optim.adagrad import AdaGrad
from dense_armor.core.online.optim.ftrl import FTRLProximal
from dense_armor.core.online.optim.ftrl_per_coordinate import PerCoordinateFTRL
from dense_armor.core.online.optim.sgd import SGD


def use_sparse(sparse: bool, optimizer: Any, l2: float, keys_ok: bool = True) -> bool:
    """Whether a model takes the sparse path.

    It does when asked to and the results are those of the dense path: no
    penalty in the model, ``AdaGrad``, ``FTRLProximal``,
    ``PerCoordinateFTRL`` or ``SGD`` without momentum, and the keys that the model needs. Otherwise the dense path is
    taken, with no error.
    """
    if not sparse or l2 > 0.0 or not keys_ok:
        return False
    if type(optimizer) is SGD:
        return optimizer.momentum == 0.0
    return type(optimizer) in (AdaGrad, FTRLProximal, PerCoordinateFTRL)


def _wide(array: np.ndarray, update: np.ndarray) -> np.ndarray:
    """``array`` in the dtype that the dense step would give it."""
    dtype = np.result_type(array, update)
    return array if array.dtype == dtype else array.astype(dtype)


def _ftrl(opt: Any, z: np.ndarray) -> np.ndarray:
    eta = opt.alpha / (opt._t**opt.beta)
    return -np.sign(z) * np.maximum(np.abs(z) - opt.l1, 0.0) / (1.0 / eta + opt.l2)


def current(opt: Any, weights: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """The weights at ``idx`` after the steps done so far."""
    if type(opt) is FTRLProximal and opt._t > 0:
        return _ftrl(opt, opt._z[idx])
    if type(opt) is PerCoordinateFTRL and opt._z.size:
        return opt.weights(opt._z[idx], opt._n[idx])
    return weights[idx]


def materialise(opt: Any, weights: np.ndarray) -> np.ndarray:
    """The whole vector of weights."""
    if type(opt) is FTRLProximal and opt._t > 0:
        return _ftrl(opt, opt._z)
    if type(opt) is PerCoordinateFTRL and opt._z.size:
        return opt.weights(opt._z, opt._n)
    return weights


def sparse_step(
    opt: Any, weights: np.ndarray, idx: np.ndarray, grad: np.ndarray
) -> np.ndarray:
    """One step with ``grad`` on the distinct coordinates ``idx``, 0 elsewhere."""
    if type(opt) is FTRLProximal:
        if opt._z.size == 0:
            opt._z = np.zeros_like(weights)
        opt._z = _wide(opt._z, grad)
        opt._z[idx] += grad
        opt._t += 1
        return _wide(weights, grad)
    if type(opt) is PerCoordinateFTRL:
        at = current(opt, weights, idx)
        if opt._z.size == 0:
            opt._z = np.zeros_like(weights)
            opt._n = np.zeros_like(weights)
        opt._z, opt._n = _wide(opt._z, grad), _wide(opt._n, grad)
        n = opt._n[idx] + grad * grad
        sigma = (np.sqrt(n) - np.sqrt(opt._n[idx])) / opt.alpha
        opt._z[idx] = opt._z[idx] + grad - sigma * at
        opt._n[idx] = n
        return _wide(weights, grad)
    weights = _wide(weights, grad)
    if type(opt) is AdaGrad:
        if opt._G.size == 0:
            opt._G = np.zeros_like(weights)
        opt._G = _wide(opt._G, grad)
        opt._G[idx] += grad * grad
        weights[idx] -= opt.lr * grad / (np.sqrt(opt._G[idx]) + opt.eps)
    else:
        weights[idx] -= opt.lr * grad
    return weights


class SparseParameters:
    """Keeps the parameters in ``_store`` and brings them up to date when read.

    A model using it declares in ``_parameters`` the name under which its code
    reads them. It goes before the estimator base class.
    """

    _parameters = "_theta"
    _stale = False
    _sparse = False
    optimizer: Any

    @property
    def is_sparse(self) -> bool:
        """True when the sparse path is the one in use."""
        return self._sparse

    def _read(self) -> np.ndarray | None:
        if self._stale:
            self._store = materialise(self.optimizer, self._store)
            self._stale = False
        return self._store

    def _write(self, value: np.ndarray | None) -> None:
        self._store = value
        self._stale = False

    def _step_on(self, idx: np.ndarray, grad: np.ndarray) -> None:
        self._store = sparse_step(self.optimizer, self._store, idx, grad)
        self._stale = True

    def __setstate__(self, state: dict) -> None:
        if self._parameters in state:
            state = dict(state, _store=state[self._parameters], _stale=False)
            del state[self._parameters]
            state.setdefault("sparse", False)
            state.setdefault("_sparse", False)
        super().__setstate__(state)  # type: ignore[misc]
