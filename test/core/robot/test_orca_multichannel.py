"""Tests for the multichannel OrcaGraph robot pipeline."""

import numpy as np

from pipelines.robot import orca_multichannel as om


def test_the_series_has_the_glitch_on_the_velocity_and_the_change_of_relation():
    d = om.series(0)
    assert set(d) == {"v", "tau", "i"} and all(len(x) == om.N for x in d.values())
    assert d["v"][om.GLITCH] == 2.5 and abs(d["tau"][om.GLITCH] - 1.0) < 0.5
    before = np.polyfit(d["tau"][:om.CHANGE], d["i"][:om.CHANGE], 1)[0]
    after = np.polyfit(d["tau"][om.CHANGE:], d["i"][om.CHANGE:], 1)[0]
    assert abs(before - 1.5) < 0.1 and abs(after - 1.95) < 0.1


def test_mahalanobis_alone_flags_the_glitch_and_the_change_but_cannot_tell_them_apart():
    fl = om.mahalanobis_flags(om.series(0))
    assert any(abs(f - om.GLITCH) <= 1 for f in fl)
    assert any(om.CHANGE <= f < om.CHANGE + 100 for f in fl)
