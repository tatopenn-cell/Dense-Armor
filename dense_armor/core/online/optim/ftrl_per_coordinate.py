"""Per-coordinate FTRL-Proximal, Algorithm 1 of McMahan and others (2013)."""

from typing import Any

import jax.numpy as jnp
import numpy as np

from dense_armor._dtype import get_default_dtype


class PerCoordinateFTRL:
    """FTRL-Proximal with a learning rate for every coordinate, and L1 and L2.

    Algorithm 1 of McMahan and others (2013). Two accumulators per coordinate,
    ``z`` and ``n``, both 0 at the start. For a gradient ``g`` taken at the
    weights ``w``::

        sigma = (sqrt(n + g^2) - sqrt(n)) / alpha
        z     = z + g - sigma * w
        n     = n + g^2
        w     = 0                                       if |z| <= l1
        w     = -(z - sign(z) * l1)
                / ((beta + sqrt(n)) / alpha + l2)       otherwise

    A coordinate whose gradient is 0 keeps its ``z`` and ``n``, so its weight
    does not depend on how many steps were done. This is the difference from
    :class:`~dense_armor.core.online.optim.FTRLProximal`, whose rate
    ``alpha / t^beta`` is one for all coordinates.

    With ``l1 = l2 = 0`` and weights that start at 0 the iterates are those of
    gradient descent with rate ``alpha / (beta + sqrt(sum of g^2))``.

    Weights that start away from 0, such as the factors of a factorization
    machine, are a case the paper does not treat. As the weights are computed
    from ``z`` and ``n``, a coordinate not yet visited is 0 after the first
    step, and the first update of a visited one multiplies its starting value
    by ``sqrt(n) / (beta + sqrt(n))``. **Do not use ``l1`` with a factorization machine**: on
    a small case of pure interactions ``l1=0.01`` already left 83% of the factors
    at 0, and from ``l1=0.05`` all of them, so that nothing was learned; with the
    factors at 0 their gradient is 0 too.

    **With a factorization machine use ``l1=0`` and regularize with the ``l2``
    of this optimizer** (on the same case it still learned with ``l2`` from
    0.001 to 10). The ``l2`` of the model is another penalty, on every weight,
    and keeps the model from taking the sparse path.

    Args:
        alpha: numerator of the learning rate, strictly positive.
        beta: added to ``sqrt(n)``, non negative.
        l1: L1 coefficient, non negative.
        l2: L2 coefficient, non negative.

    Raises:
        ValueError: on a parameter out of range.

    References:
        McMahan, H. B. and others (2013). Ad click prediction: a view from the
        trenches. KDD. Algorithm 1 and equation (2).

    Examples:
        >>> import numpy as np
        >>> from dense_armor.core.online.optim import PerCoordinateFTRL
        >>> opt = PerCoordinateFTRL(alpha=1.0, beta=1.0)
        >>> w = opt.step(np.zeros(2), np.array([1.0, 0.0]))
        >>> bool(np.allclose(w, [-0.5, 0.0]))
        True
    """

    def __init__(
        self, alpha: float = 0.1, beta: float = 1.0, l1: float = 0.0, l2: float = 0.0
    ) -> None:
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        for name, value in (("beta", beta), ("l1", l1), ("l2", l2)):
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self._z: np.ndarray = np.zeros(0, dtype=get_default_dtype())
        self._n: np.ndarray = np.zeros(0, dtype=get_default_dtype())

    def __eq__(self, other: object) -> Any:
        if type(other) is not type(self):
            return NotImplemented
        a = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        b = {k: v for k, v in other.__dict__.items() if not k.startswith("_")}
        return a == b

    def __repr__(self) -> str:
        return (
            f"PerCoordinateFTRL(alpha={self.alpha}, beta={self.beta}, "
            f"l1={self.l1}, l2={self.l2})"
        )

    def weights(self, z: np.ndarray, n: np.ndarray) -> np.ndarray:
        """The weights that ``z`` and ``n`` give."""
        keep = np.abs(z) > self.l1
        rate = (self.beta + np.sqrt(n)) / self.alpha + self.l2
        top = -(z - np.sign(z) * self.l1)
        return np.where(keep, top / np.where(keep, rate, 1.0), 0.0).astype(z.dtype)

    def step(self, weights: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        """One update of every coordinate with ``gradient``, taken at ``weights``."""
        if self._z.size == 0:
            self._z = np.zeros_like(weights)
            self._n = np.zeros_like(weights)
        n = self._n + gradient * gradient
        sigma = (np.sqrt(n) - np.sqrt(self._n)) / self.alpha
        self._z = self._z + gradient - sigma * weights
        self._n = n
        return self.weights(self._z, self._n)

    def init_state(self, dim: int) -> dict[str, Any]:
        """Return the zero accumulators."""
        return {"z": jnp.zeros(dim), "n": jnp.zeros(dim)}

    def update(
        self,
        state: dict[str, Any],
        weights: jnp.ndarray,
        gradient: jnp.ndarray,
    ) -> tuple[dict[str, Any], jnp.ndarray]:
        """Pure update, safe under jax.jit and jax.lax.scan."""
        n = state["n"] + gradient * gradient
        sigma = (jnp.sqrt(n) - jnp.sqrt(state["n"])) / self.alpha
        z = state["z"] + gradient - sigma * weights
        keep = jnp.abs(z) > self.l1
        rate = (self.beta + jnp.sqrt(n)) / self.alpha + self.l2
        top = -(z - jnp.sign(z) * self.l1)
        new = jnp.where(keep, top / jnp.where(keep, rate, 1.0), 0.0)
        return {"z": z, "n": n}, new
