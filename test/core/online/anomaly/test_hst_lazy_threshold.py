import pickle

import numpy as np

import dense_armor.core.online.anomaly.hst as hst_module
from dense_armor.core.online.anomaly.hst import HalfSpaceTrees


class EagerHST(HalfSpaceTrees):
    """The threshold as it was computed before: at every learn_one."""

    def _update_threshold(self, s):
        if self._threshold_fixed is not None:
            return
        self._score_hist.append(s)
        if len(self._score_hist) < self.threshold_warmup:
            self.threshold = 1e9
            return
        self.threshold = float(
            np.quantile(list(self._score_hist), self.threshold_quantile)
        )


def _stream(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, 3))
    data[900:930] += 6.0
    return [{"a": float(v[0]), "b": float(v[1]), "c": float(v[2])} for v in data]


def test_lazy_and_eager_threshold_give_the_same_scores_and_outliers():
    data = _stream()
    eager = EagerHST(seed=0)
    lazy = HalfSpaceTrees(seed=0)
    reader = HalfSpaceTrees(seed=0)
    for i, x in enumerate(data[:-1]):
        eager.learn_one(x)
        lazy.learn_one(x)
        reader.learn_one(x)
        nxt = data[i + 1]
        assert reader.threshold == eager.threshold
        if i % 25 == 0 or 880 <= i <= 940:
            assert lazy.score_one(nxt) == eager.score_one(nxt)
            assert lazy.threshold == eager.threshold
            assert lazy.is_outlier(nxt) == eager.is_outlier(nxt)
    assert lazy.threshold == eager.threshold


def test_a_fixed_threshold_does_not_score_while_learning_and_changes_no_result():
    data = _stream()
    free = HalfSpaceTrees(seed=0)
    fixed = HalfSpaceTrees(seed=0, threshold=0.5)
    calls = {"n": 0}
    original = fixed._raw_score

    def counted(x):
        calls["n"] += 1
        return original(x)

    fixed._raw_score = counted
    for x in data[:-1]:
        free.learn_one(x)
        fixed.learn_one(x)
    assert calls["n"] == 0
    for x in data[-30:]:
        assert fixed.score_one(x) == free.score_one(x)
        assert fixed.is_outlier(x) == (fixed.score_one(x) > 0.5)
    assert fixed.threshold == 0.5


def test_the_first_read_after_many_steps_computes_one_quantile_of_the_window(
    monkeypatch,
):
    calls = []
    real = np.quantile

    def counted(a, q, *args, **kwargs):
        calls.append(len(a))
        return real(a, q, *args, **kwargs)

    monkeypatch.setattr(hst_module.np, "quantile", counted)
    m = HalfSpaceTrees(seed=0)
    for x in _stream(5000):
        m.learn_one(x)
    assert calls == []
    first = m.threshold
    assert len(calls) == 1 and calls[0] == m.threshold_window
    assert m.threshold == first
    assert len(calls) == 1
    m.learn_one(_stream(1)[0])
    _ = m.threshold
    assert len(calls) == 2


def test_the_threshold_before_the_warmup_is_the_one_that_flags_nothing():
    m = HalfSpaceTrees(seed=0)
    assert m.threshold == 1e9
    for x in _stream(30):
        m.learn_one(x)
    assert m.threshold == 1e9


def test_a_pickle_of_the_earlier_layout_still_loads():
    m = HalfSpaceTrees(seed=0)
    for x in _stream(700):
        m.learn_one(x)
    expected = m.threshold
    state = m.__getstate__()
    state["threshold"] = state.pop("_threshold_value")
    del state["_threshold_stale"]
    old = HalfSpaceTrees.__new__(HalfSpaceTrees)
    old.__setstate__(state)
    assert old.threshold == expected
    back = pickle.loads(pickle.dumps(m))
    assert back.threshold == expected


def test_state_dict_keeps_the_adaptive_threshold():
    m = HalfSpaceTrees(seed=0)
    for x in _stream(700):
        m.learn_one(x)
    fresh = HalfSpaceTrees(seed=0)
    fresh.load_state_dict(m.state_dict())
    assert fresh.threshold == m.threshold
