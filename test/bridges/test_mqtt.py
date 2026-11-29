"""The MQTT bridge, tested with a fake client: no broker and no network."""

import json
import math

import pytest

from dense_armor.bridges.mqtt import MQTTBridge


class FakeClient:
    def __init__(self):
        self.sent = []
        self.on_message = None
        self.subscribed = []

    def publish(self, topic, payload):
        self.sent.append((topic, json.loads(payload)))

    def subscribe(self, topic):
        self.subscribed.append(topic)

    def connect(self, host, port):
        self.host = (host, port)


class Model:
    def __init__(self, value):
        self.value = value
        self.seen = []

    def score_one(self, x):
        self.seen.append(("score", dict(x)))
        return self.value

    def predict_one(self, x):
        return self.value

    def learn_one(self, x):
        self.seen.append(("learn", dict(x)))


def make(model, **kw):
    c = FakeClient()
    return MQTTBridge(model, "in", "out", client=c, **kw), c


def test_reads_only_by_default():
    b, c = make(Model(0.7))
    assert b.handle(b'{"t": 21.5}') == 0.7
    assert c.sent == [("out", {"value": 0.7})]


def test_scores_before_learning():
    m = Model(1.0)
    b, _ = make(m)
    b.handle(b'{"t": 3}')
    assert [k for k, _ in m.seen] == ["score", "learn"]


def test_bare_number_needs_one_name():
    b, c = make(Model(1.0), names=["t"])
    b.handle(b"20.5")
    assert c.sent
    b2, c2 = make(Model(1.0))
    assert b2.handle(b"20.5") is None and c2.sent == []


@pytest.mark.parametrize("bad", [b"not json", b'{"t": "x"}', b"[1, 2]"])
def test_bad_payload_is_dropped(bad):
    b, c = make(Model(1.0))
    assert b.handle(bad) is None
    assert c.sent == []


def test_none_from_model_publishes_nothing():
    b, c = make(Model(None))
    assert b.handle(b'{"t": 1}') is None
    assert c.sent == []


def test_command_needs_topic_and_limits():
    with pytest.raises(ValueError):
        make(Model(1.0), allow_command=True)
    with pytest.raises(ValueError):
        make(Model(1.0), allow_command=True, command_topic="cmd")
    with pytest.raises(ValueError):
        make(Model(1.0), allow_command=True, command_topic="cmd", limits=(5, 1))
    with pytest.raises(ValueError):
        make(Model(1.0), output="other")


def test_command_is_clipped():
    b, c = make(Model(99.0), output="predict", allow_command=True, command_topic="cmd", limits=(0.0, 30.0))
    b.handle(b'{"t": 1}')
    assert ("cmd", {"value": 30.0}) in c.sent


@pytest.mark.parametrize("v", [None, float("nan"), math.inf, "x"])
def test_command_never_sent_for_bad_value(v):
    b, c = make(Model(v), output="predict", allow_command=True, command_topic="cmd", limits=(0.0, 30.0))
    b.handle(b'{"t": 1}')
    assert all(t != "cmd" for t, _ in c.sent)


def test_command_is_rate_limited():
    now = [0.0]
    b, c = make(
        Model(5.0), output="predict", allow_command=True, command_topic="cmd",
        limits=(0.0, 30.0), min_interval_s=10.0, clock=lambda: now[0],
    )
    b.handle(b'{"t": 1}')
    now[0] = 5.0
    b.handle(b'{"t": 1}')
    now[0] = 10.0
    b.handle(b'{"t": 1}')
    assert [t for t, _ in c.sent].count("cmd") == 2


def test_connect_subscribes_and_message_reaches_model():
    b, c = make(Model(2.0))
    b.connect("broker", 1884)
    assert c.host == ("broker", 1884) and c.subscribed == ["in"]

    class Msg:
        payload = b'{"t": 1}'

    c.on_message(c, None, Msg())
    assert c.sent == [("out", {"value": 2.0})]
