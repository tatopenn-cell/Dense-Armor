"""A clone keeps the threshold that was given, adaptive or fixed."""

import numpy as np
import pytest

from dense_armor.core.online.anomaly.hst import HalfSpaceTrees
from dense_armor.core.online.anomaly.ocsvm import OneClassSGD


def _feed(model, n=300):
    for v in np.random.default_rng(0).normal(size=n):
        model.learn_one({"a": float(v)})
    return model


@pytest.mark.parametrize("cls", [HalfSpaceTrees, OneClassSGD])
@pytest.mark.parametrize("learned", [False, True])
def test_a_clone_of_an_adaptive_detector_stays_adaptive(cls, learned):
    original = cls(seed=0)
    if learned:
        _feed(original)
    assert original.get_params()["threshold"] is None
    twin = _feed(original.clone())
    reference = _feed(cls(seed=0))
    assert twin.threshold == pytest.approx(reference.threshold)
    assert twin.threshold < 1e9


@pytest.mark.parametrize("cls", [HalfSpaceTrees, OneClassSGD])
def test_a_clone_keeps_a_fixed_threshold(cls):
    twin = _feed(cls(threshold=0.5, seed=0).clone())
    assert twin.threshold == 0.5
