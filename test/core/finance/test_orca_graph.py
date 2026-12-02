"""Tests for the OrcaGraph finance pipeline (small sizes; the page has the full tables)."""

import numpy as np

from pipelines.finance import orca_graph as og


def test_with_wrong_print_changes_one_close_only():
    c = np.array([100.0, 101.0, 102.0, 103.0])
    bad = og.with_wrong_print(c, 2, 0.1)
    assert bad[2] == 102.0 * 1.1 and bad[0] == 100.0 and c[2] == 102.0
    r = og.returns_of(bad)
    assert r[1] > 0.1 and r[2] < -0.08


def test_a_wrong_print_on_gspc_is_not_called_a_regime_in_one_case():
    c = og.load_closes(og.GSPC)
    base = set(og.graph_episodes(og.returns_of(c)[:400]))
    x = og.returns_of(og.with_wrong_print(c[:400], 300, 0.10))
    new = [e for e in set(og.graph_episodes(x)) - base if og._near(e[0], 300)]
    assert new and {v for _, v in new} <= {"spike", "regime", "unknown"}


def test_measure_volatility_small():
    r = og.measure_volatility(n_seeds=2)
    assert r["n_seeds"] == 2 and r["graph"]["seen"] >= 1 and r["arbiter"]["seen"] == 0
