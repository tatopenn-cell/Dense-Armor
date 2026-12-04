"""OnlineKMeans uses every feature of a sample, given as a dict or as an array."""

import numpy as np
import pytest

from dense_armor.core.online.cluster.kmeans import OnlineKMeans


def _fit(make, n=200):
    km = OnlineKMeans(k=2)
    for i in range(n):
        km.learn_one(make(100.0 if i % 2 else -100.0))
    return km


@pytest.mark.parametrize("dim", [1, 3])
def test_the_centres_have_one_number_per_feature(dim):
    km = OnlineKMeans(k=1)
    for _ in range(30):
        km.learn_one({f"f{j}": 1.0 + j for j in range(dim)})
    assert km.centers_.shape == (1, dim)
    assert km.centers_[0].tolist() == pytest.approx([1.0 + j for j in range(dim)])


@pytest.mark.parametrize(
    "make",
    [
        lambda b: {"f0": 0.0, "f1": b},
        lambda b: np.array([0.0, b]),
        lambda b: {"x": [0.0, b]},
    ],
)
def test_two_groups_that_differ_in_the_second_feature_stay_apart(make):
    km = _fit(make)
    assert sorted(c.tolist() for c in km.centers_) == [
        pytest.approx([0.0, -100.0]),
        pytest.approx([0.0, 100.0]),
    ]
    assert km.predict_one(make(100.0)) != km.predict_one(make(-100.0))


def test_the_order_of_the_keys_does_not_matter():
    km = _fit(lambda b: {"a": 0.0, "b": b})
    assert km.predict_one({"b": 100.0, "a": 0.0}) == km.predict_one({"a": 0.0, "b": 100.0})


def test_a_sample_with_other_features_is_counted_as_missing():
    km = _fit(lambda b: {"a": 0.0, "b": b})
    km.learn_one({"a": 0.0})
    km.learn_one({"a": 0.0, "c": 1.0})
    km.learn_one(np.array([1.0, 2.0, 3.0]))
    assert km.n_missing == 3
    assert km.transform_one({"a": 0.0}) == {"cluster": 0, "distances": []}
