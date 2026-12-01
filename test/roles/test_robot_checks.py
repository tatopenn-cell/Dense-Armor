"""Tests for dense_armor/checks/robot.py."""
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from dense_armor.checks import robot


class _Step:
    def __init__(self, pure=True):
        self.pure = pure
        self.calls = 0

    def init_state(self):
        return jnp.array(0.0)

    def step(self, state, v):
        self.calls += 1
        k = 0.0 if self.pure else float(self.calls)
        return state + v + k, v * 2.0 + k


class _Learner:
    budget_s = 1.0
    memory_class = "O(1)"

    def __init__(self):
        self.n = 0
        self._raw_memory_usage = 0

    def learn_one(self, x):
        self.n += 1


class _Grow:
    memory_class = "O(1)"

    def __init__(self):
        self.buf = []

    @property
    def _raw_memory_usage(self):
        return 1000 * len(self.buf)

    def learn_one(self, x):
        self.buf.append(x)


class _Est:
    def __init__(self, var):
        self.var = var


class _Pred:
    def __init__(self, var):
        self.v = var

    def predict_one(self, x, return_estimate=False):
        return _Est(self.v)


class _Ckpt:
    def __init__(self, check=True):
        self.n = 0
        self.check = check

    def learn_one(self, x, y):
        self.n += 1

    def clone(self):
        return _Ckpt(self.check)

    def save(self, p):
        Path(p).write_bytes(pickle.dumps(self.n) + b"\x01" * 16)

    def restore(self, p):
        if self.check and not Path(p).read_bytes().endswith(b"\x01" * 8):
            raise ValueError("corrupted")


def test_step_checks_pass_on_pure_step():
    robot.check_step_is_pure(_Step())
    robot.check_step_is_jittable(_Step())


def test_step_is_pure_detects_impure_step():
    with pytest.raises(AssertionError, match="not pure"):
        robot.check_step_is_pure(_Step(pure=False))


def test_step_checks_skip_without_step():
    robot.check_step_is_pure(object())
    robot.check_step_is_jittable(object())


def test_learn_passes_target_when_accepted():
    got = []

    class _Y:
        def learn_one(self, x, y):
            got.append(y)

    robot._learn(_Y(), {"x": 1.0})
    assert got == [0.0]


def test_p99_within_budget_passes(monkeypatch):
    monkeypatch.setattr(robot, "_tracing", lambda: False)
    est = _Learner()
    robot.check_p99_within_budget(est)
    assert est.n == 64 + 200


def test_p99_within_budget_fails_on_a_slow_learner(monkeypatch):
    """A learner slower than its budget must fail the check.

    The check takes 200 measurements after 64 warm-up samples; a
    learner that sleeps 10 ms per call, with a budget of 1e-3 s and a
    limit of 1.5e-3 s, must be rejected with a margin of 6x. The
    sleep is 10 ms and not 1 ms because time.sleep(1e-3) on Linux can
    return in 1.05 ms, below the 1.5e-3 limit: a test that depends on
    the jitter of the scheduler is flaky, as the CI showed.
    """
    class _Slow:
        budget_s = 1e-3

        def learn_one(self, x):
            time.sleep(1e-2)

    monkeypatch.setattr(robot, "_tracing", lambda: False)
    with pytest.raises(AssertionError, match="exceeds"):
        robot.check_p99_within_budget(_Slow())


def test_p99_within_budget_fails_on_zero_budget():
    est = _Learner()
    est.budget_s = 0.0
    est.learn_one = lambda x: sum(range(10000))
    with pytest.raises(AssertionError, match="is below the 1e-3 s lower bound"):
        robot.check_p99_within_budget(est)


def test_p99_is_not_measured_under_a_tracer(monkeypatch):
    monkeypatch.setattr(robot, "_tracing", lambda: True)
    est = _Learner()
    robot.check_p99_within_budget(est)
    assert est.n == 0


@pytest.mark.parametrize(
    "trace, tool, expected",
    [(object(), None, True), (None, "coverage", True), (None, None, False)],
)
def test_tracing_reads_the_tracer_and_the_monitoring_tool(monkeypatch, trace, tool, expected):
    monitoring = SimpleNamespace(COVERAGE_ID=1, get_tool=lambda i: tool)
    monkeypatch.setattr(robot, "sys", SimpleNamespace(gettrace=lambda: trace, monitoring=monitoring))
    assert robot._tracing() is expected


def test_p99_skips_without_budget_or_learn():
    class _B:
        budget_s = 1.0

    robot.check_p99_within_budget(object())
    robot.check_p99_within_budget(_B())


def test_memory_growth_passes_when_flat():
    robot.check_memory_growth_bounded(_Learner())


def test_memory_growth_fails_when_growing():
    with pytest.raises(AssertionError, match="memory grew"):
        robot.check_memory_growth_bounded(_Grow())


def test_memory_growth_skips():
    class _M:
        memory_class = "O(1)"

    class _N:
        memory_class = "O(1)"

        def learn_one(self, x):
            pass

    robot.check_memory_growth_bounded(object())
    robot.check_memory_growth_bounded(_M())
    robot.check_memory_growth_bounded(_N())


def test_variance_check():
    robot.check_estimate_variance_non_negative(_Pred(0.5))
    with pytest.raises(AssertionError, match="negative"):
        robot.check_estimate_variance_non_negative(_Pred(-1.0))


def test_variance_check_skips():
    class _NoKw:
        def predict_one(self, x):
            return 0.0

    class _Plain:
        def predict_one(self, x, return_estimate=False):
            return 0.0

    robot.check_estimate_variance_non_negative(object())
    robot.check_estimate_variance_non_negative(_NoKw())
    robot.check_estimate_variance_non_negative(_Plain())


def test_health_check():
    class _H:
        health = "nominal"

    class _E:
        health = ""

    robot.check_health_is_reachable(_H())
    robot.check_health_is_reachable(object())
    with pytest.raises(AssertionError, match="empty"):
        robot.check_health_is_reachable(_E())


def test_checkpoint_roundtrip_passes():
    robot.check_checkpoint_roundtrip(_Ckpt())


def test_checkpoint_roundtrip_detects_accepted_corruption():
    with pytest.raises(AssertionError, match="corrupted"):
        robot.check_checkpoint_roundtrip(_Ckpt(check=False))


def test_checkpoint_roundtrip_skips():
    class _Bad(_Ckpt):
        def learn_one(self, x, y, z):
            pass

    robot.check_checkpoint_roundtrip(object())
    robot.check_checkpoint_roundtrip(_Bad())


def test_schema_json_runs_on_estimator():
    from dense_armor.roles import Regressor

    class _R(Regressor):
        def __init__(self, a=1.0):
            self.a = a

        def learn_one(self, x, y):
            return self

        def predict_one(self, x):
            return 0.0

    robot.check_schema_json(_R())


def test_p99_within_budget_survives_a_burst_of_slow_calls(monkeypatch):
    monkeypatch.setattr(robot, "_tracing", lambda: False)
    """Three slow calls in the first round do not fail a fast learner.

    With 200 measurements per round the 99th percentile sits between the
    198th and the 199th value, so three calls of 20 ms in the first round
    put it at 20 ms; the second round is clean and the smallest p99
    counts. A learner that is slow in every round still fails (the test
    above).
    """
    class _Burst:
        budget_s = 1e-3

        def __init__(self):
            self.n = 0

        def learn_one(self, x):
            self.n += 1
            if self.n in (70, 71, 72):
                time.sleep(2e-2)

    robot.check_p99_within_budget(_Burst())
