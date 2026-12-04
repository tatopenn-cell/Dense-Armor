"""DenStream uses every feature of a sample, given as a dict or as an array."""

import numpy as np
import pytest

from dense_armor.core.online.cluster.denstream import DenStream


def _centres(samples):
    ds = DenStream(eps=0.5, beta=0.4, mu=1.0, decay=0.01)
    for i, x in enumerate(samples):
        ds.learn_one(x, t=float(i))
    clusters, _ = ds.macro_clusters()
    return ds, sorted(c["center"] for c in clusters)


@pytest.mark.parametrize("dim", [1, 3])
def test_the_centre_has_one_number_per_feature(dim):
    _, centres = _centres([{f"f{j}": 1.0 + j for j in range(dim)}] * 30)
    assert centres == [pytest.approx([1.0 + j for j in range(dim)])]


@pytest.mark.parametrize(
    "make",
    [
        lambda b: {"f0": 0.0, "f1": b},
        lambda b: np.array([0.0, b]),
        lambda b: {"x": [0.0, b]},
    ],
)
def test_two_groups_that_differ_in_the_second_feature_stay_apart(make):
    _, centres = _centres([make(100.0 if i % 2 else -100.0) for i in range(100)])
    assert centres == [pytest.approx([0.0, -100.0]), pytest.approx([0.0, 100.0])]


def test_the_order_of_the_keys_does_not_matter():
    _, centres = _centres([{"a": 1.0, "b": 2.0}, {"b": 2.0, "a": 1.0}] * 20)
    assert centres == [pytest.approx([1.0, 2.0])]


def test_a_sample_with_other_features_is_counted_as_missing():
    ds, _ = _centres([{"a": 1.0, "b": 2.0}] * 5)
    ds.learn_one({"a": 1.0}, t=10.0)
    ds.learn_one({"a": 1.0, "c": 2.0}, t=11.0)
    ds.learn_one(np.array([1.0, 2.0, 3.0]), t=12.0)
    assert ds.n_missing == 3
    assert ds.transform_one({"a": 1.0})["cluster"] == -1
