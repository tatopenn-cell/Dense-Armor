"""Tests for the OrcaGraph robot joint pipeline."""

from pipelines.robot import orca_joint as oj


def test_the_series_has_the_collision_and_the_step():
    v = oj.joint_series(42)
    assert len(v) == oj.N and v[oj.HIT] == 2.5
    assert v[oj.STEP:].mean() > v[: oj.HIT].mean() + 0.8


def test_the_collision_is_a_limit_then_a_spike_and_the_step_a_regime():
    labels, eps, g = oj.run_graph(oj.joint_series(42))
    assert labels[oj.HIT] == "limit"
    assert (oj.HIT, "spike") in eps and (oj.STEP, "regime") in eps
    assert g.dag.nodes["limits"].tool.upper == oj.VELOCITY_LIMIT


def test_the_arbiter_and_bocpd_helpers_see_both_events():
    v = oj.joint_series(1)
    assert any(a in (oj.HIT, oj.HIT + 1) for a in oj.bocpd_alarms(v))
    assert oj.arbiter_labels(v)[oj.HIT] == "spike"
