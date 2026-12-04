"""A class that reads one feature refuses an array of several numbers instead of choosing one."""

import importlib

import numpy as np
import pytest

CLASSES = {
    "signals.stats.moments": ["RunningMoments", "EWStats"],
    "signals.stats.robust": ["RollingMedian", "RollingQuantile", "RollingMAD", "RollingIQR"],
    "signals.stats.quantiles": ["DDSketch", "TDigest"],
    "signals.stats.sketches": ["CountMinSketch", "HyperLogLog", "BloomFilter", "SpaceSaving"],
    "signals.stats.student_t": ["StudentT"],
    "online.timeseries.garch": ["GARCH11"],
    "online.timeseries.ar": ["OnlineAR"],
    "online.timeseries.cycle": ["CycleResidual"],
    "online.anomaly.filters": ["HampelScorer", "TukeyScorer", "ChauvenetScorer", "SigmaClipScorer", "HampelFilter"],
    "online.anomaly.deviation": ["streamDS"],
}
CASES = [
    getattr(importlib.import_module(f"dense_armor.core.{module}"), name)
    for module, names in CLASSES.items()
    for name in names
]


def _feed(model, x):
    model.learn_one(x)
    for name in ("transform_one", "score_one", "predict_one"):
        method = getattr(model, name, None)
        if method is not None:
            return method(x)
    return None


@pytest.mark.parametrize("cls", CASES)
@pytest.mark.parametrize("x", [np.array([1.0, 50.0]), [1.0, 50.0], (1.0, 50.0), np.ones((2, 2))])
def test_several_numbers_without_a_feature_are_refused(cls, x):
    with pytest.raises(TypeError, match="takes one number"):
        cls().learn_one(x)


@pytest.mark.parametrize("cls", CASES)
def test_one_number_and_a_dict_work(cls):
    for x in (np.array([2.0]), {"a": 2.0}, {"a": 2.0, "b": 9.0}):
        _feed(cls(), x)


@pytest.mark.parametrize("cls", CASES)
def test_a_chosen_feature_reads_that_value_of_the_array(cls):
    by_array, by_dict = cls(feature="f1"), cls(feature="f1")
    got = expected = None
    for v in (1.0, 2.0, 5.0, 3.0, 4.0, 8.0):
        got = _feed(by_array, np.array([100.0, v]))
        expected = _feed(by_dict, {"f0": 100.0, "f1": v})
    if not isinstance(got, dict) or "f0" not in got:
        assert repr(got) == repr(expected)


def test_the_shrinkage_covariance_reads_every_value_of_an_array():
    from dense_armor.core.signals.stats.shrinkage import OnlineShrinkageCovariance

    by_array, by_dict = OnlineShrinkageCovariance(3), OnlineShrinkageCovariance(3)
    for row in np.random.default_rng(0).normal(size=(50, 3)):
        by_array.learn_one(row)
        by_dict.learn_one({f"v{i}": float(v) for i, v in enumerate(row)})
    assert np.any(by_array.sample_covariance())
    assert np.allclose(by_array.sample_covariance(), by_dict.sample_covariance())
    with pytest.raises(TypeError):
        by_array.learn_one(np.array([1.0, 2.0]))
