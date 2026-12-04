"""HalfSpaceTrees with the descent core (the Python version of the compiled code) gives the same results."""

import struct

import numpy as np
import pytest

from dense_armor._dtype import get_default_dtype, set_default_dtype
from dense_armor.core.online.anomaly import hst as hst_module
from dense_armor.core.online.anomaly._hst_core import add_paths, terminal_sum
from dense_armor.core.online.anomaly.hst import HalfSpaceTrees


def _run(fast, dtype, seed, monkeypatch):
    old = get_default_dtype()
    set_default_dtype(dtype)
    monkeypatch.setattr(hst_module, "_FAST", fast)
    try:
        m = HalfSpaceTrees(n_trees=6, depth=7, window=30, seed=seed)
        r = np.random.default_rng(seed)
        out = []
        for i in range(260):
            x = {"a": float(r.normal()), "b": float(r.normal()), "c": float(r.normal(4 if i > 200 else 0))}
            out.append(m.score_one(x))
            m.learn_one(x)
        return struct.pack("%dd" % len(out), *out), m._r.tobytes(), m._l.tobytes()
    finally:
        set_default_dtype(old)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("seed", [0, 1])
def test_the_descent_core_gives_the_same_scores_and_masses(monkeypatch, dtype, seed):
    assert _run(False, dtype, seed, monkeypatch) == _run(True, dtype, seed, monkeypatch)


def test_the_core_functions_match_the_methods():
    m = HalfSpaceTrees(n_trees=4, depth=5, window=20, seed=3)
    r = np.random.default_rng(3)
    for _ in range(80):
        m.learn_one({"a": float(r.normal()), "b": float(r.normal())})
    x = m._to_norm({"a": 0.3, "b": -0.2})
    ref = sum(m._terminal_mass(t, x) for t in range(m.n_trees))
    assert terminal_sum(m._r, m._feature, m._midpoints, x, m.depth, m.size_limit_frac * m.window) == ref
    mass = np.zeros_like(m._r)
    add_paths(mass, m._feature, m._midpoints, x, m.depth)
    expect = np.zeros_like(m._r)
    for t in range(m.n_trees):
        expect[t, m._path_one(t, x)] += 1
    assert np.array_equal(mass, expect)
