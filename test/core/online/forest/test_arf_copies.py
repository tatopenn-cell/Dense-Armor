"""Learning k copies of a sample at once builds the same tree as k calls."""

import numpy as np
import pytest

from dense_armor.core.online.forest.arf import AdaptiveRandomForestClassifier, SubspaceHoeffdingTree
from dense_armor.core.online.tree.hoeffding import HoeffdingTreeClassifier


def _stream(n=1500, seed=0):
    r = np.random.default_rng(seed)
    for _ in range(n):
        v = r.normal(size=4)
        yield {f"f{i}": float(v[i]) for i in range(4)}, int(v[0] + v[1] * v[2] > 0)


@pytest.mark.parametrize(
    "make",
    [lambda: HoeffdingTreeClassifier(grace_period=30), lambda: SubspaceHoeffdingTree(max_features=2, seed=1)],
)
def test_the_copies_build_the_same_tree(make):
    one, many = make(), make()
    r = np.random.default_rng(1)
    for x, y in _stream():
        k = int(r.poisson(6.0))
        for _ in range(k):
            one.learn_one(x, y)
        many._learn_copies(x, y, k)
    probe = [x for x, _ in _stream(50, seed=7)]
    assert [one.predict_proba_one(x) for x in probe] == [many.predict_proba_one(x) for x in probe]
    assert one.n_seen_ == many.n_seen_
    assert one.explain_one(probe[0]) == many.explain_one(probe[0])


def test_the_forest_with_the_same_seed_repeats():
    a, b = AdaptiveRandomForestClassifier(n_models=3, seed=5), AdaptiveRandomForestClassifier(n_models=3, seed=5)
    for x, y in _stream(400):
        assert a.predict_one(x) == b.predict_one(x)
        a.learn_one(x, y)
        b.learn_one(x, y)


def test_no_copies_and_a_sample_that_cannot_be_used():
    tree = HoeffdingTreeClassifier()
    tree._learn_copies({"f0": 1.0}, 1, 0)
    assert tree.root_ is None and tree.n_missing == 0
    tree._learn_copies({"f0": None}, 1, 3)
    assert tree.root_ is None and tree.n_missing == 3
