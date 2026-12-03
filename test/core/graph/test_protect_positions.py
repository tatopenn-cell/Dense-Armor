import numpy as np
import pytest

from dense_armor import Armor
from dense_armor.core.graph.decision import MedianZRule
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca
from dense_armor.core.online.anomaly.filters import HampelScorer


def _batch():
    rng = np.random.default_rng(0)
    ref = np.sin(np.linspace(0, 6, 200))[None, :] + 0.01 * rng.standard_normal((4, 200))
    x = ref.copy()
    x[0, 50] = 999.0
    return ref, x


def _recorder():
    seen = []

    def model(z):
        seen.append(np.array(z, dtype=float))
        return 2.0 * z

    return model, seen


def _orca(**kw):
    return Orca(min_free_ram_percentage=0.05, **kw)


def test_default_position_replaces_the_spike_with_what_the_graph_proposes():
    ref, x = _batch()
    before = x.copy()
    model, seen = _recorder()
    g = _orca()
    y = g.protect_and_forward(model, x, x_reference=ref)
    assert np.array_equal(x, before)
    assert abs(seen[0][0, 50]) < 2.0
    assert np.array_equal(np.delete(seen[0][0], 50), np.delete(x[0], 50))
    assert g.episodes_in_[0][0] == (50, "spike")
    assert abs(float(y[0, 50]) - 2.0 * float(ref[0, 50])) < 0.5


def test_input_position_takes_the_rule_of_its_orca():
    ref, x = _batch()
    model, seen = _recorder()
    g = _orca()
    g.protect_and_forward(model, x, x_reference=ref, input=_orca(rule=MedianZRule(c=0.3)))
    assert seen[0][0, 50] == pytest.approx(999.0)
    assert g.episodes_in_[0][0] == (50, "regime")


def test_input_position_labels_come_from_its_orca():
    ref, x = _batch()
    model, _ = _recorder()
    g = _orca()
    g.protect_and_forward(model, x, x_reference=ref, input=_orca(limits=BandGuard(-5.0, 5.0)))
    assert g.labels_in_[0][50] == "limit"


def test_input_position_takes_an_orca_armed_with_arm():
    ref, x = _batch()
    model, seen = _recorder()
    armed = Armor().arm(HampelScorer(radius=5), name="hampel", orca={"min_free_ram_percentage": 0.05})
    g = _orca()
    y = g.protect_and_forward(model, x, x_reference=ref, input=armed)
    assert y.shape == x.shape
    assert abs(seen[0][0, 50]) < 2.0


def test_input_position_takes_an_algorithm_and_arms_it():
    ref, x = _batch()
    model, seen = _recorder()
    g = _orca()
    y = g.protect_and_forward(model, x, x_reference=ref, input=HampelScorer(radius=5))
    assert y.shape == x.shape
    assert seen[0].shape == x.shape


def test_output_position_reads_the_response_of_the_model():
    ref, x = _batch()

    def model(z):
        out = 2.0 * np.array(z, dtype=float)
        out[1, 80] = 5000.0
        return out

    g = _orca()
    y = g.protect_and_forward(model, ref, x_reference=ref, output=_orca())
    assert abs(float(y[1, 80])) < 10.0
    assert g.episodes_out_[1][0] == (80, "spike")


def test_without_an_output_position_the_response_is_not_read_by_a_second_graph():
    ref, x = _batch()
    model, _ = _recorder()
    g = _orca()
    y = g.protect_and_forward(model, x, x_reference=ref)
    assert y.shape == x.shape
    assert len(g.labels_out_) == 4


def test_positions_keep_the_array_and_the_old_arguments():
    ref, x = _batch()
    before = x.copy()
    model, _ = _recorder()
    g = _orca()
    g.protect_and_forward(model, x, ref, True, True, True, False, input=None, output=None)
    assert np.array_equal(x, before)


def test_a_non_finite_value_is_the_median_of_the_ten_before():
    x = np.sin(np.linspace(0, 6, 100))[None, :].copy()
    x[0, 40] = float("nan")
    model, seen = _recorder()
    g = _orca()
    g.protect_and_forward(model, x)
    assert np.isfinite(seen[0][0, 40])
    assert g.labels_in_[0][40] == "unknown"
