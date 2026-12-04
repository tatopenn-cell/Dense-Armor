"""The same seed, the same stream and the same calls give the same predictions."""

import numpy as np
import pytest

from dense_armor.core.online.forest import (
    AdaptiveRandomForestClassifier,
    AggregatedMondrianForestClassifier,
    AggregatedMondrianForestRegressor,
)


def _run(model, regression):
    r = np.random.default_rng(0)
    out = []
    for x in r.uniform(-2.0, 2.0, (300, 3)):
        d = {"a": float(x[0]), "b": float(x[1]), "c": float(x[2])}
        out.append(model.predict_one(d))
        model.learn_one(d, float(x.sum()) if regression else int(x[0] > x[1]))
    return out


@pytest.mark.parametrize("box", [{}, {"low": -2.0, "high": 2.0}])
@pytest.mark.parametrize(
    "cls, regression",
    [(AggregatedMondrianForestClassifier, False), (AggregatedMondrianForestRegressor, True)],
)
def test_the_aggregated_forest_repeats_with_the_same_seed(cls, regression, box):
    a = _run(cls(n_trees=5, seed=42, **box), regression)
    b = _run(cls(n_trees=5, seed=42, **box), regression)
    assert a == b


def test_the_adaptive_forest_repeats_with_the_same_seed():
    a = _run(AdaptiveRandomForestClassifier(n_models=5, seed=42), False)
    b = _run(AdaptiveRandomForestClassifier(n_models=5, seed=42), False)
    assert a == b


def test_the_number_of_trees_is_n_trees():
    with pytest.raises(TypeError):
        AggregatedMondrianForestClassifier(n_estimators=10)
