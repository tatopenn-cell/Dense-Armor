"""The classes that read arrays themselves get them as they are, not as a dict."""

import importlib

import numpy as np
import pytest

CLASSES = [
    ("signals.vision.landmarks", "Kinematics"),
    ("signals.vision.tracking", "MovingObjectTracker"),
    ("signals.vision.registration", "DifferenceImage"),
    ("signals.vision.robustness", "FrameNormalizer"),
    ("signals.vision.visualize", "FalseColor"),
    ("signals.vision.visualize", "Overlay"),
    ("signals.vision.window", "FrameWindow"),
    ("deep.neural.online.online_vector", "OnlineNetVector"),
]


@pytest.mark.parametrize("module, name", CLASSES)
def test_the_class_asks_for_the_arrays_as_given(module, name):
    cls = getattr(importlib.import_module(f"dense_armor.core.{module}"), name)
    assert cls._arrays_as_given is True


def test_online_net_vector_with_feature_keys_learns_from_arrays():
    import jax

    from dense_armor.core.deep.neural.layers import Dense
    from dense_armor.core.deep.neural.losses import MSE
    from dense_armor.core.deep.neural.online.online_vector import OnlineNetVector
    from dense_armor.core.online.optim import SGD

    def make():
        return OnlineNetVector(
            model=Dense(3, 1, jax.random.PRNGKey(0)),
            loss=MSE(),
            optimizer=SGD(0.01),
            feature_keys=("a", "b", "c"),
        )

    by_array, by_dict = make(), make()
    r = np.random.default_rng(0)
    for x in r.normal(size=(40, 3)):
        by_array.learn_one(x, float(x.sum()))
        by_dict.learn_one(dict(zip("abc", map(float, x))), float(x.sum()))
    q = np.array([1.0, 2.0, 3.0])
    got = float(np.ravel(by_array.predict_one(q))[0])
    assert got != 0.0
    assert got == pytest.approx(float(np.ravel(by_dict.predict_one({"a": 1.0, "b": 2.0, "c": 3.0}))[0]), rel=1e-5)


def test_a_one_dimensional_array_reaches_a_video_class_unchanged():
    from dense_armor.core.signals.vision.visualize import FalseColor

    out = FalseColor().transform_one(np.array([0.1, 0.5, 0.9]))
    assert np.asarray(out["rgb"]).shape == (3, 3)


def test_the_other_classes_still_get_a_dict():
    from dense_armor.core.signals.preprocessing.scale import StandardScaler

    s = StandardScaler()
    s.learn_one(np.array([1.0, 2.0]))
    assert set(s.transform_one(np.array([1.0, 2.0]))) == {"f0", "f1"}
