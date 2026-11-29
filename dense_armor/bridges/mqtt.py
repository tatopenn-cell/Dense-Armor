"""MQTT bridge.

Reads a stream of readings from an MQTT topic, gives each one to a
Dense-Armor model, and publishes what the model says on another topic.

By default the bridge only reads and reports: it publishes a score or a
prediction on ``out_topic`` and nothing else. A command to a device is sent
only with ``allow_command=True``, and then ``command_topic`` and ``limits``
are required: the value is clipped to the limits, is never sent when it is
``None``, ``nan`` or infinite, and is sent at most once every
``min_interval_s`` seconds.

Needs the optional dependency: ``pip install dense-armor[mqtt]``.
"""

import json
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

try:
    import paho.mqtt.client as _paho
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "dense_armor.bridges.mqtt needs paho-mqtt: pip install dense-armor[mqtt]"
    ) from exc

__all__ = ["MQTTBridge"]


class MQTTBridge:
    """Connect a Dense-Armor model to an MQTT broker.

    Each message on ``in_topic`` is one sample. The payload is a JSON object
    ``{"name": value, ...}``, or a single number (then ``names`` must have one
    name). The model sees the sample as a dict. The bridge asks the model first
    and learns after, so the answer is never made with the sample it has just
    learned.

    Args:
        model: any object with ``learn_one(x)`` and ``score_one(x)`` (or
            ``predict_one(x)`` when ``output="predict"``).
        in_topic: topic to read.
        out_topic: topic where the score or the prediction is published, as
            JSON ``{"value": v}``.
        names: names of the channels, needed when the payload is a bare number.
        output: ``"score"`` (default) uses ``score_one``; ``"predict"`` uses
            ``predict_one``.
        allow_command: ``False`` (default) never sends a command.
        command_topic: topic of the device, required with ``allow_command``.
        limits: ``(low, high)`` the command is clipped to, required with
            ``allow_command``.
        min_interval_s: minimum seconds between two commands, default 1.0.
        client: an MQTT client with ``publish`` and ``subscribe``. ``None``
            (default) builds a ``paho`` client; ``connect`` then needs ``host``.
        clock: function that returns seconds, default ``time.monotonic``.

    Raises:
        ValueError: if ``allow_command`` is set without ``command_topic`` or
            ``limits``, if ``limits`` has ``low > high``, or if ``output`` is
            not ``"score"`` or ``"predict"``.
    """

    def __init__(
        self,
        model: Any,
        in_topic: str,
        out_topic: str,
        names: Sequence[str] | None = None,
        output: str = "score",
        allow_command: bool = False,
        command_topic: str | None = None,
        limits: tuple[float, float] | None = None,
        min_interval_s: float = 1.0,
        client: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if output not in ("score", "predict"):
            raise ValueError("output must be 'score' or 'predict'")
        if allow_command:
            if command_topic is None or limits is None:
                raise ValueError("allow_command needs command_topic and limits")
            if limits[0] > limits[1]:
                raise ValueError("limits must be (low, high) with low <= high")
        self.model = model
        self.in_topic = in_topic
        self.out_topic = out_topic
        self.names = list(names) if names is not None else None
        self.output = output
        self.allow_command = allow_command
        self.command_topic = command_topic
        self.limits = tuple(limits) if limits is not None else None
        self.min_interval_s = float(min_interval_s)
        self._clock = clock
        self._last_command = None
        self.client = client if client is not None else _paho.Client(_paho.CallbackAPIVersion.VERSION2)
        self.client.on_message = self._on_message

    def connect(self, host="localhost", port=1883):
        """Connect to the broker and subscribe to ``in_topic``."""
        self.client.connect(host, port)
        self.client.subscribe(self.in_topic)

    def run(self):
        """Block and serve messages until the connection is closed."""
        self.client.loop_forever()

    def _on_message(self, client, userdata, msg):
        self.handle(msg.payload)

    def _sample(self, payload):
        data = json.loads(payload)
        if isinstance(data, dict):
            return {str(k): float(v) for k, v in data.items()}
        if self.names is None or len(self.names) != 1:
            raise ValueError("a bare number needs names with one name")
        return {self.names[0]: float(data)}

    def handle(self, payload):
        """Process one payload. Returns the value published, or ``None``.

        A payload that is not valid JSON or has a non-numeric value is
        dropped: it returns ``None`` and publishes nothing.
        """
        try:
            x = self._sample(payload)
        except (ValueError, TypeError):
            return None
        fn = self.model.score_one if self.output == "score" else self.model.predict_one
        value = fn(x)
        self.model.learn_one(x)
        if value is None:
            return None
        self.client.publish(self.out_topic, json.dumps({"value": value}, default=float))
        if self.allow_command:
            self._command(value)
        return value

    def _command(self, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if not math.isfinite(v):
            return
        now = self._clock()
        if self._last_command is not None and now - self._last_command < self.min_interval_s:
            return
        lo, hi = self.limits
        self._last_command = now
        self.client.publish(self.command_topic, json.dumps({"value": min(max(v, lo), hi)}))
