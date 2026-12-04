"""AMF on the restricted Mondrian partition (low and high left to None)."""

import copy
import itertools
import math
import pickle

import numpy as np
import pytest

from dense_armor.checks import check_estimator
from dense_armor.core.online.forest.amf import (
    AggregatedMondrianForestClassifier,
    AggregatedMondrianForestRegressor,
    _AmfRestrictedTree,
    _Mean,
)


def _grown(n, seed=0, d=2, step=0.5):
    r = np.random.default_rng(seed)
    t = _AmfRestrictedTree(d, step, _Mean(), np.random.default_rng(seed + 1))
    for _ in range(n):
        x = r.uniform(-3, 3, d)
        y = float(np.sin(x[0]) + x[1])
        t.add_point(x)
        t.update_weights(x, y)
    return t


def _nodes(node):
    yield node
    if node.left is not None:
        yield from _nodes(node.left)
        yield from _nodes(node.right)


def _prunings(node):
    """Every pruning below ``node`` as (number of nodes, list of its leaves)."""
    yield 1, [node]
    if node.left is not None:
        for (a, la), (b, lb) in itertools.product(list(_prunings(node.left)), list(_prunings(node.right))):
            yield 1 + a + b, la + lb


def _brute_force(tree, x):
    """Average over all prunings with the prior 2^-|T|, a leaf of the full tree not counting."""
    num = den = 0.0
    for _, leaves in _prunings(tree.root):
        inner = _count_inner(tree.root, leaves)
        n_prior = inner + sum(leaf.left is not None for leaf in leaves)
        weight = 0.5**n_prior * math.exp(sum(leaf.lw for leaf in leaves))
        node = tree.root
        while node not in leaves:
            node = node.left if x[node.j] <= node.s else node.right
        num += weight * tree.fc.predict(node.stat)
        den += weight
    return num / den


def _count_inner(root, leaves):
    if root in leaves:
        return 0
    return 1 + _count_inner(root.left, leaves) + _count_inner(root.right, leaves)


@pytest.mark.parametrize("seed", range(8))
def test_the_prediction_is_the_average_over_the_prunings(seed):
    tree = _grown(6, seed)
    x = np.random.default_rng(seed + 50).uniform(-8, 8, 2)
    twin = copy.deepcopy(tree)
    got = tree.predict(x)
    twin.add_point(x)
    assert got == pytest.approx(_brute_force(twin, x), rel=1e-10)


def test_every_node_holds_its_samples_in_its_range_and_births_increase():
    tree = _grown(200, 3)
    for node in _nodes(tree.root):
        if node.left is None:
            assert np.array_equal(node.lo, node.hi)
            continue
        for child in (node.left, node.right):
            assert np.all(child.lo >= node.lo) and np.all(child.hi <= node.hi)
            assert child.tau > node.tau
        assert node.left.tau == node.right.tau
        assert node.left.hi[node.j] <= node.s < node.right.lo[node.j]
    assert tree.n_nodes == sum(1 for _ in _nodes(tree.root)) == 399


def test_prediction_does_not_change_the_tree():
    tree = _grown(50, 4)
    before = [(n.lo.copy(), n.hi.copy(), n.lw, n.lwb) for n in _nodes(tree.root)]
    tree.predict(np.array([100.0, -100.0]))
    after = [(n.lo, n.hi, n.lw, n.lwb) for n in _nodes(tree.root)]
    assert len(before) == len(after)
    for a, b in zip(before, after):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def test_a_repeated_point_does_not_split():
    tree = _AmfRestrictedTree(2, 1.0, _Mean(), np.random.default_rng(0))
    x = np.array([1.0, 2.0])
    for _ in range(5):
        tree.add_point(x)
        tree.update_weights(x, 1.0)
    assert tree.n_nodes == 1


def test_probabilities_sum_to_one_far_from_the_data():
    f = AggregatedMondrianForestClassifier(n_trees=5, seed=0)
    r = np.random.default_rng(0)
    for _ in range(300):
        x = r.uniform(-2, 2, 2)
        f.learn_one({"a": x[0], "b": x[1]}, int(x[0] > 0) + int(x[1] > 1))
    for q in (0.0, 5.0, -40.0, 1e6):
        assert sum(f.predict_proba_one({"a": q, "b": -q}).values()) == pytest.approx(1.0)


def test_values_outside_zero_one_are_not_clipped():
    f = AggregatedMondrianForestRegressor(n_trees=5, seed=0)
    for i in range(600):
        x = float(-4 + 8 * (i % 40) / 39)
        f.learn_one({"x": x}, 1.0 if x > 2 else -1.0)
    assert f.predict_one({"x": 3.5}) > 0.5
    assert f.predict_one({"x": 1.2}) < -0.5


def test_max_nodes_stops_the_splits_and_keeps_the_ranges():
    f = AggregatedMondrianForestRegressor(n_trees=2, seed=0, max_nodes=11)
    for i in range(100):
        f.learn_one({"x": float(i)}, 1.0)
    for tree in f.trees_:
        assert tree.n_nodes <= 11
        assert tree.root.hi[0] == 99.0


def test_low_and_high_go_together():
    with pytest.raises(ValueError):
        AggregatedMondrianForestRegressor(low=0.0)
    with pytest.raises(ValueError):
        AggregatedMondrianForestClassifier(high=1.0)


@pytest.mark.parametrize("cls", [AggregatedMondrianForestClassifier, AggregatedMondrianForestRegressor])
def test_check_estimator_and_pickle(cls):
    check_estimator(cls(n_trees=3, seed=0))
    f = cls(n_trees=3, seed=0)
    for i in range(80):
        f.learn_one({"x": float(i % 7) - 3.0}, i % 2)
    g = pickle.loads(pickle.dumps(f))
    assert g.predict_one({"x": 0.5}) == f.predict_one({"x": 0.5})
