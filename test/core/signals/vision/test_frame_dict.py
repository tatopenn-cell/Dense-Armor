"""Every class that reads a frame gives the same answer for a ``Frame`` and for ``Frame.to_dict()``."""

from functools import partial

import numpy as np
import pytest

from dense_armor.core.signals.vision._frame import frame_array
from dense_armor.core.signals.vision.dense import DenseFlow
from dense_armor.core.signals.vision.fusion import FrameJointFusion
from dense_armor.core.signals.vision.motion import GlobalMotion, MotionEnergy
from dense_armor.core.signals.vision.quality import FrameQuality
from dense_armor.core.signals.vision.registration import Registration, Stabilizer
from dense_armor.core.signals.vision.robustness import FrameNormalizer
from dense_armor.core.signals.vision.scene import FrameAnomaly, SceneChange
from dense_armor.core.signals.vision.streams import Frame
from dense_armor.core.signals.vision.tracking import MovingObjectTracker
from dense_armor.core.signals.vision.visualize import FalseColor, Overlay
from dense_armor.core.signals.vision.window import FrameWindow

CLASSES = [
    DenseFlow, GlobalMotion, MotionEnergy, FrameQuality, Registration,
    Stabilizer, FrameNormalizer, FrameAnomaly, SceneChange,
    MovingObjectTracker, FalseColor, Overlay, partial(FrameWindow, n=3),
]


def _frames():
    rng = np.random.default_rng(0)
    base = rng.random((32, 32)).astype(np.float32)
    return [Frame(array=np.roll(base, k, axis=1), t=0.1 * k) for k in range(4)]


def _same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    else:
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def _run(obj, inputs):
    out = []
    for x in inputs:
        out.append(obj.transform_one(x))
        obj.learn_one(x)
    return out


@pytest.mark.parametrize("cls", CLASSES)
def test_to_dict_gives_the_same_answer_as_the_frame(cls):
    frames = _frames()
    _same(_run(cls(), frames), _run(cls(), [f.to_dict() for f in frames]))


@pytest.mark.parametrize("key", ["frame", "array"])
def test_fusion_reads_both_keys_and_the_time(key):
    a, b = FrameJointFusion(), FrameJointFusion()
    for f in _frames():
        a.learn_one(f)
        b.learn_one({key: f.array, "t": f.t})
    assert len(a._frames) == len(b._frames) > 0
    assert [t for t, _ in a._frames] == [t for t, _ in b._frames]


def test_frame_array():
    img = np.zeros((2, 2))
    assert frame_array({"array": img}) is img
    assert frame_array({"frame": img}) is img
    assert frame_array(Frame(array=img, t=0.0)) is img
    assert frame_array(img) is img
    with pytest.raises(KeyError):
        frame_array({"other": img})
