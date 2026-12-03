import numpy as np
import pytest

from dense_armor.core.online.drift.adwin import ADWIN
from dense_armor.core.online.tree.adaptive import HoeffdingAdaptiveTreeClassifier
from dense_armor.core.online.tree.hoeffding import HoeffdingTreeClassifier
from dense_armor.core.online.neighbors.knn import KNNClassifier
from dense_armor.roles._util import as_dict


def _stream(n=300):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 3))
    return X, (X[:, 0] > 0).astype(int)


def test_as_dict_converts_sequences():
    assert as_dict(np.array([1.0, 2.0])) == {"f0": 1.0, "f1": 2.0}
    assert as_dict([1, 2]) == {"f0": 1.0, "f1": 2.0}
    assert as_dict((3.5,)) == {"f0": 3.5}


def test_as_dict_leaves_everything_else_alone():
    d = {"a": 1.0}
    assert as_dict(d) is d
    assert as_dict("ab") == "ab"
    assert as_dict(3.0) == 3.0
    m = np.zeros((2, 2))
    assert as_dict(m) is m
    assert as_dict(["a", 1]) == ["a", 1]
    assert as_dict([]) == []
    assert as_dict([True, False]) == [True, False]


@pytest.mark.parametrize(
    "make",
    [
        lambda: HoeffdingAdaptiveTreeClassifier(drift_detector=ADWIN()),
        HoeffdingTreeClassifier,
        KNNClassifier,
    ],
)
def test_trained_classifier_array_equals_dict(make):
    X, y = _stream()
    a, d = make(), make()
    ra, rd = [], []
    for i in range(len(X)):
        xd = {f"f{j}": X[i, j] for j in range(3)}
        ra.append(a.predict_one(X[i]))
        rd.append(d.predict_one(xd))
        a.learn_one(X[i], y[i])
        d.learn_one(xd, y[i])
    assert ra == rd
    assert sum(p is None for p in ra[100:]) == 0
    assert np.mean([p == t for p, t in zip(ra[100:], y[100:])]) > 0.8
