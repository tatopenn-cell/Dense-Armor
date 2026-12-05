"""The orthogonal initialisation."""

import jax
import numpy as np
import pytest

from dense_armor.core.deep.neural.layers.init import orthogonal

KEY = jax.random.PRNGKey(0)


@pytest.mark.parametrize("shape", [(1, 1), (64, 64), (64, 8), (8, 64)])
def test_the_short_side_is_orthonormal(shape):
    q = np.asarray(orthogonal(KEY, shape, gain=2.0))
    assert q.shape == shape
    product = q.T @ q if shape[0] >= shape[1] else q @ q.T
    np.testing.assert_allclose(product, 4.0 * np.eye(min(shape)), atol=1e-4)


def test_same_key_same_matrix_other_key_other_matrix():
    a = orthogonal(KEY, (16, 16))
    np.testing.assert_array_equal(a, orthogonal(KEY, (16, 16)))
    assert not np.allclose(a, orthogonal(jax.random.PRNGKey(1), (16, 16)))


def test_the_signs_are_not_biased():
    keys = jax.random.split(KEY, 400)
    first = np.array([float(orthogonal(k, (4, 4))[0, 0]) for k in keys])
    # uniform among the orthogonal matrices: the mean of an entry is 0, its variance 1/4
    assert abs(first.mean()) < 0.1
    assert first.var() == pytest.approx(0.25, abs=0.06)


def test_it_needs_two_dimensions():
    with pytest.raises(ValueError, match="two dimensions"):
        orthogonal(KEY, (4,))
