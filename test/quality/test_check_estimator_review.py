"""The checks of check_estimator, tried on estimators broken on purpose.

Each check must fail on the defect it is named for; before the review several of them could not fail at all.
"""

import importlib

import numpy as np
import pytest

from dense_armor.checks import check_estimator, robot
from dense_armor.checks import check_estimator as run_checks
from dense_armor.roles import AnomalyDetector, Classifier, Root, Transformer

checks = importlib.import_module("dense_armor.checks.check_estimator")


class _Counter(Transformer):
    """A transformer that learns a running sum in an attribute ending in an underscore."""

    def __init__(self, k: int = 1) -> None:
        self.k = k
        self.sum_ = 0.0

    def learn_one(self, x, y=None, t=None):
        self.sum_ += float(sum(x.values()))
        return self

    def transform_one(self, x, t=None):
        return dict(x)


def test_clone_independent_fails_when_the_clone_shares_an_object():
    class Shares(Root):
        def __init__(self, a: int = 1) -> None:
            self.a = a
            self.buf_: list = []

        def clone(self, *args, **kwargs):
            c = type(self)(a=self.a)
            c.buf_ = self.buf_
            return c

    with pytest.raises(AssertionError, match="shares the object in buf_"):
        checks.check_clone_independent(Shares())
    checks.check_clone_independent(_Counter())


def test_state_dict_roundtrip_fails_when_declared_state_is_lost():
    class Drops(_Counter):
        def state_dict(self):
            return {}

    with pytest.raises(AssertionError, match="lost the learned state in \\['sum_'\\]"):
        checks.check_state_dict_roundtrip(Drops())
    checks.check_state_dict_roundtrip(_Counter())



class _Forgets(_Counter):
    """Its pickle drops the learned sum."""

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("sum_")
        return state


def test_pickle_roundtrip_fails_when_the_pickle_drops_the_state():
    with pytest.raises(AssertionError, match="pickle lost the state in \\['sum_'\\]"):
        checks.check_pickle_roundtrip(_Forgets())
    checks.check_pickle_roundtrip(_Counter())


def test_run_lists_only_the_checks_that_examined_the_estimator():
    report = check_estimator(_Counter())
    skipped = {n for n, _ in report["not_checked"]}
    assert {
        "check_p99_within_budget",
        "check_step_is_pure",
        "check_checkpoint_roundtrip",
    } <= skipped
    assert not skipped & set(report["run"])
    assert "check_clone_independent" in report["run"]
    assert all(reason for _, reason in report["not_checked"])


def test_unknown_skip_name_is_refused():
    class Typo(_Counter):
        def _unit_test_skips(self):
            return {"clone_independen"}

    with pytest.raises(AssertionError, match="names no check"):
        check_estimator(Typo())


def test_memory_growth_sees_a_slow_leak():
    class Leaks(Root):
        memory_class = "O(1)"

        def __init__(self, k: int = 1) -> None:
            self.k = k
            self.buf_: list = []

        def learn_one(self, x, y=None, t=None):
            self.buf_.append(float(x["x"]))

    with pytest.raises(AssertionError, match="memory grew"):
        robot.check_memory_growth_bounded(Leaks())


def test_memory_counts_jax_arrays():
    import jax.numpy as jnp

    class Holder(Root):
        def __init__(self, k: int = 1) -> None:
            self.k = k
            self.a_ = jnp.zeros(10)

    h = Holder()
    before = h._raw_memory_usage
    h.a_ = jnp.zeros(10000)
    assert h._raw_memory_usage - before >= 30000


def test_samples_carry_the_feature_keys_of_the_estimator(monkeypatch):
    monkeypatch.setattr(robot, "_tracing", lambda: False)
    seen = []

    class Keyed(Root):
        budget_s = 1.0

        def __init__(self, k: int = 1) -> None:
            self.k = k
            self.feature_keys = ["r0", "r1"]

        def learn_one(self, x, y=None, t=None):
            seen.append(sorted(x))

    robot.check_p99_within_budget(Keyed())
    assert seen and all(keys == ["r0", "r1"] for keys in seen)



def test_predict_before_learning_fails_on_a_fresh_classifier_that_answers():
    class Eager(Classifier):
        def __init__(self, k: int = 1) -> None:
            self.k = k

        def learn_one(self, x, y, t=None):
            return self

        def predict_proba_one(self, x, t=None):
            return {0: 1.0}

    with pytest.raises(AssertionError, match="before learning"):
        checks.check_predict_before_learning(Eager())


def test_roc_auc_refuses_non_finite_scores_and_a_weak_detector():
    class Nan(AnomalyDetector):
        def __init__(self, k: int = 1) -> None:
            self.k = k

        def learn_one(self, x, t=None):
            return self

        def score_one(self, x, t=None):
            return float("nan")

    class Weak(AnomalyDetector):
        def __init__(self, k: int = 1) -> None:
            self.k = k
            self.rng = np.random.default_rng(0)

        def learn_one(self, x, t=None):
            return self

        def score_one(self, x, t=None):
            return 0.02 * float(sum(x.values())) + float(self.rng.normal())

    with pytest.raises(AssertionError, match="non-finite"):
        checks.check_roc_auc(Nan())
    with pytest.raises(AssertionError, match="ROC-AUC"):
        checks.check_roc_auc(Weak())


def test_default_param_in_the_signature_must_not_be_mutable():
    class Bad(Root):
        def __init__(self, dims=[]) -> None:  # noqa: B006
            self.dims = dims

    with pytest.raises(AssertionError, match="mutable"):
        checks.check_default_params_non_mutable(Bad())


def test_checkpoint_roundtrip_compares_the_restored_state():
    import pickle
    from pathlib import Path

    class Lazy(Root):
        def __init__(self, k: int = 1) -> None:
            self.k = k
            self.n_ = 0

        def learn_one(self, x, y=None):
            self.n_ += 1

        def save(self, p):
            Path(p).write_bytes(pickle.dumps(self.n_) + b"\x01" * 16)

        def restore(self, p):
            if not Path(p).read_bytes().endswith(b"\x01" * 8):
                raise ValueError("corrupted")

    with pytest.raises(AssertionError, match="restore"):
        robot.check_checkpoint_roundtrip(Lazy())


def test_not_checked_outside_check_estimator_changes_nothing():
    robot.not_checked("a reason")
    robot.note("a finding")
    assert robot.check_step_is_pure(object()) is None
    assert run_checks is check_estimator
