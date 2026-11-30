"""Tests for the sliding-window skyline (Börzsönyi 2001, Tao 2006)."""

import doctest

import numpy as np
import pytest

from dense_armor.core.signals.stats import skyline as skyline_module
from dense_armor.core.signals.stats.skyline import Skyline


def _brute_skyline(points):
    pts = [np.asarray(p, dtype=float) for p in points]
    keep = []
    for i, q in enumerate(pts):
        dominated = False
        for j, p in enumerate(pts):
            if i == j:
                continue
            if np.all(p <= q) and np.any(p < q):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return keep


def test_dominance_definition():
    from dense_armor.core.signals.stats.skyline import _dominates

    assert _dominates(np.array([1.0, 1.0]), np.array([2.0, 2.0]))
    assert _dominates(np.array([1.0, 1.0]), np.array([1.0, 2.0]))
    assert not _dominates(np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    assert not _dominates(np.array([1.0, 2.0]), np.array([2.0, 1.0]))


def test_skyline_matches_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = rng.integers(3, 15)
        pts = rng.normal(size=(n, 2))
        s = Skyline(window=n)
        for p in pts:
            _ = s.update({"x": float(p[0]), "y": float(p[1])})
        got = s.skyline()
        expected = _brute_skyline(pts)
        assert sorted(got) == sorted(expected)


def test_sliding_window_drops_oldest():
    s = Skyline(window=3)
    for p in [
        {"x": 1.0, "y": 5.0},
        {"x": 3.0, "y": 3.0},
        {"x": 5.0, "y": 1.0},
        {"x": 0.5, "y": 0.5},
    ]:
        _ = s.update(p)
    pts = [(1.0, 5.0), (3.0, 3.0), (5.0, 1.0), (0.5, 0.5)][-3:]
    got = s.skyline()
    expected = _brute_skyline(pts)
    assert sorted(got) == sorted(expected)


def test_single_point_is_its_own_skyline():
    s = Skyline(window=5)
    _ = s.update({"x": 1.0, "y": 1.0})
    assert s.skyline() == [0]


def test_nan_skipped():
    s = Skyline(window=3)
    _ = s.update({"x": 1.0, "y": 1.0})
    _ = s.update({"x": float("nan"), "y": 0.0})
    _ = s.update({"x": 0.5, "y": 0.5})
    assert s.n_missing == 1
    assert s.n_seen_ == 2


def test_missing_key_skipped():
    s = Skyline(window=3)
    _ = s.update({"x": 1.0, "y": 1.0})
    _ = s.update({"x": 0.5})
    assert s.n_missing == 1


def test_rejects_zero_window():
    with pytest.raises(ValueError):
        Skyline(window=0)


def test_doctest():
    res = doctest.testmod(skyline_module, verbose=False)
    assert res.failed == 0


class _AsDict:
    def __init__(self, a, b):
        self._d = {"a": a, "b": b}

    def to_dict(self):
        return self._d


def test_skyline_accepts_objects_with_to_dict_and_ignores_other_types():
    from dense_armor.core.signals.stats.skyline import Skyline

    s = Skyline(window=5, dims=["a", "b"])
    s.update(_AsDict(1.0, 2.0))
    assert s.skyline() == [0]
    assert s._as_point(3) is None


def test_skyline_update_many_and_skyline_points():
    from dense_armor.core.signals.stats.skyline import Skyline

    s = Skyline(window=5, dims=["a", "b"])
    rows = [{"a": 1.0, "b": 2.0}, {"a": 2.0, "b": 1.0}, {"a": 3.0, "b": 3.0}]
    assert s.update_many(rows) is s
    assert len(s.skyline_points()) == 2


def _sweep_skyline_2d(points):
    """Skyline by a sorted sweep: another algorithm than the pairwise comparison of the class."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], points[i][1]))
    keep, best_y, k = [], float("inf"), 0
    while k < len(order):
        g = k
        while g < len(order) and tuple(points[order[g]]) == tuple(points[order[k]]):
            g += 1
        if best_y > points[order[k]][1]:
            keep.extend(order[k:g])
        best_y = min(best_y, points[order[k]][1])
        k = g
    return keep


def test_skyline_by_hand_with_equal_points():
    pts = [(1.0, 5.0), (3.0, 3.0), (5.0, 1.0), (3.0, 3.0), (4.0, 4.0), (0.5, 6.0)]
    s = Skyline(window=6)
    for x, y in pts:
        _ = s.update({"x": x, "y": y})
    assert sorted(s.skyline()) == [0, 1, 2, 3, 5]
    assert sorted(_sweep_skyline_2d(pts)) == [0, 1, 2, 3, 5]


def test_skyline_matches_the_sweep_with_ties():
    rng = np.random.default_rng(1)
    s = Skyline(window=8)
    for p in np.round(rng.normal(size=(60, 2)), 1):
        _ = s.update({"x": float(p[0]), "y": float(p[1])})
        window = [tuple(q) for q in s.buffer_]
        assert sorted(s.skyline()) == sorted(_sweep_skyline_2d(window))


def test_equal_points_are_both_on_the_skyline():
    s = Skyline(window=2)
    _ = s.update({"x": 1.0, "y": 1.0})
    _ = s.update({"x": 1.0, "y": 1.0})
    assert s.skyline() == [0, 1]


def test_inf_is_dropped_and_counted():
    s = Skyline(window=3)
    _ = s.update({"x": 1.0, "y": 1.0})
    _ = s.update({"x": float("inf"), "y": 1.0})
    assert s.n_missing == 1
    assert s.n_seen_ == 1


def test_skyline_points_after_the_window_slides():
    s = Skyline(window=2)
    for p in [{"x": 1.0, "y": 5.0}, {"x": 3.0, "y": 3.0}, {"x": 5.0, "y": 1.0}]:
        _ = s.update(p)
    assert s.skyline() == [0, 1]
    got = [list(map(float, q)) for q in s.skyline_points()]
    assert got == [[3.0, 3.0], [5.0, 1.0]]


def test_state_dict_restores_the_window_in_a_fresh_instance():
    a = Skyline(window=3)
    a.update_many([{"x": 1.0, "y": 5.0}, {"x": 3.0, "y": 3.0}, {"x": 5.0, "y": 1.0}])
    b = Skyline(window=3)
    b.load_state_dict(a.state_dict())
    assert b.n_seen_ == 3
    assert b.skyline() == a.skyline() == [0, 1, 2]
    assert b.dims_ == ["x", "y"]
    _ = b.update({"x": 0.5, "y": 0.5})
    assert b.skyline() == [2]


def test_pickle_keeps_the_window():
    import pickle

    a = Skyline(window=3)
    a.update_many([{"x": 1.0, "y": 5.0}, {"x": 5.0, "y": 1.0}])
    assert pickle.loads(pickle.dumps(a)).skyline() == a.skyline() == [0, 1]


def test_clone_has_no_learned_state():
    a = Skyline(window=3)
    a.update_many([{"x": 1.0, "y": 5.0}, {"x": 5.0, "y": 1.0}])
    c = a.clone()
    assert c.dims is None
    assert c.skyline() == []
    assert c.n_seen_ == 0


def test_a_rejected_first_point_does_not_fix_the_dimensions():
    s = Skyline(window=3)
    _ = s.update({"x": float("nan"), "y": 1.0})
    assert s.dims is None and s.dims_ is None
    _ = s.update({"a": 1.0, "b": 2.0})
    assert s.dims_ == ["a", "b"]
    assert s.dims is None


def test_set_params_window_resizes_and_keeps_the_newest():
    s = Skyline(window=3)
    s.update_many([{"x": 1.0, "y": 5.0}, {"x": 3.0, "y": 3.0}, {"x": 5.0, "y": 1.0}])
    s.set_params(window=2)
    assert s.window == 2 and s.buffer_.maxlen == 2
    assert [list(map(float, q)) for q in s.buffer_] == [[3.0, 3.0], [5.0, 1.0]]
    with pytest.raises(ValueError):
        s.set_params(window=0)


def test_set_params_dims_empties_the_window():
    s = Skyline(window=3)
    _ = s.update({"x": 1.0, "y": 5.0})
    s.set_params(dims=["a", "b"])
    assert s.skyline() == [] and s.dims == ["a", "b"] and s.dims_ is None


def test_declared_memory_class_is_one_the_checks_know():
    assert Skyline.memory_class in ("O(1)", "O(window)")
