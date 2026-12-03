"""Physical units and robot limits.

Two ways in which physics enters a control loop:

- **units**: a transformer that expects an angle in radians must not
  receive an angle in degrees. When a pipeline is built, this module
  checks that the output units of each step match the input units of
  the next one, and raises a clear error otherwise.
- **limits**: the URDF file of a robot declares the position and
  velocity limits of every joint. :func:`limits_from_urdf` reads them
  into a :class:`JointLimits` object that can be used as a guard for
  :class:`~dense_armor.roles.safety.SafeEstimator`.

The unit vocabulary is small and explicit: ``"rad"``, ``"rad/s"``,
``"N*m"``, ``"m"``, ``"m/s"``, ``"m/s^2"``, ``"K"``, ``"1"`` for
dimensionless. Unknown units are strings, but they never match another
unit except themselves.

References
----------
Fitzpatrick, R. (2008). Maxwell's equations and the principles of
    electromagnetism. Jones & Bartlett — for the SI unit conventions.
"""

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dense_armor._dtype import as_default_array
from dense_armor.roles import Transformer
from dense_armor.roles._util import call_learn_one, sum_budgets, worst_memory_class

DIMENSIONLESS = "1"


@dataclass(frozen=True)
class UnitSpec:
    """Input and output units of an estimator, as ``{name: unit}`` dicts.

    Attributes:
        inputs: unit per input channel.
        outputs: unit per output channel.
    """

    inputs: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)


def unit_spec_of(est: Any) -> UnitSpec | None:
    """Return the ``UnitSpec`` declared by ``est``, or ``None``.

    An estimator declares its units by setting a class attribute
    ``units`` to a :class:`UnitSpec` or to a two-dict tuple. Missing
    declarations are not an error; they simply skip the unit check.
    """
    u = getattr(est, "units", None)
    if u is None:
        return None
    if isinstance(u, UnitSpec):
        return u
    if isinstance(u, tuple) and len(u) == 2:
        return UnitSpec(inputs=dict(u[0]), outputs=dict(u[1]))
    return None


def _mismatch_message(step_name: str, produced: str, expected: str) -> str:
    return (
        f"unit mismatch at step {step_name!r}: previous output unit "
        f"{produced!r} does not match declared input unit {expected!r}"
    )


class UnitCheckedPipeline(Transformer):
    """A pipeline that checks units at build time.

    Every step may declare its units via a class attribute ``units``
    holding a :class:`UnitSpec` (or a ``(inputs, outputs)`` pair of
    dicts). When a step's input unit differs from the previous step's
    output unit for the same channel, construction raises.

    Args:
        steps: the transformers and the final estimator, in order.
        output_units: optional ``{name: unit}`` for the pipeline as a
            whole. When not given, the output units of the last step are
            used.

    Raises:
        ValueError: if two consecutive steps both declare the same
            channel with different units. A channel declared by only one
            of the two steps is not checked: the coupling between that
            step and its two neighbours is not verified, the rest of the
            chain still is.

    Examples:
        >>> from dense_armor.roles.physics import UnitCheckedPipeline, UnitSpec
        >>> class Scale(Transformer):
        ...     def __init__(self, f=1.0): self.f = f
        ...     def transform_one(self, x, t=None):
        ...         return {k: self.f * v for k, v in x.items()}
        >>> class Deg2Rad(Transformer):
        ...     units = UnitSpec(inputs={"q": "deg"}, outputs={"q": "rad"})
        ...     def __init__(self): pass
        ...     def transform_one(self, x, t=None):
        ...         return {k: v * np.pi / 180.0 for k, v in x.items()}
        >>> class NeedsRad(Transformer):
        ...     units = UnitSpec(inputs={"q": "rad"}, outputs={"q": "rad"})
        ...     def __init__(self): pass
        ...     def transform_one(self, x, t=None):
        ...         return x
        >>> p = UnitCheckedPipeline([Deg2Rad(), NeedsRad()])
        >>> p.step_units[0][1] == {"q": "rad"}
        True
    """

    _supervised = False

    def __init__(
        self,
        steps: Sequence[Any],
        output_units: Mapping[str, str] | None = None,
    ) -> None:
        self.steps = list(steps)
        self.output_units = dict(output_units) if output_units else None
        self.step_units: list[
            tuple[Mapping[str, str] | None, Mapping[str, str] | None]
        ] = []
        prev_outputs: Mapping[str, str] | None = None
        for i, step in enumerate(self.steps):
            spec = unit_spec_of(step)
            if spec is None:
                self.step_units.append((None, None))
                prev_outputs = None
                continue
            if prev_outputs is not None:
                for name, expected in spec.inputs.items():
                    if name in prev_outputs and prev_outputs[name] != expected:
                        raise ValueError(
                            _mismatch_message(
                                type(step).__name__,
                                prev_outputs[name],
                                expected,
                            )
                        )
            self.step_units.append((spec.inputs, spec.outputs))
            prev_outputs = spec.outputs

    @property
    def budget_s(self) -> float | None:
        """Latency of ``learn_one``: ``transform_one`` and ``learn_one`` of every transformer, and ``learn_one`` of the last step.

        ``None`` if a step declares no ``budget_s``.
        """
        weights = [2.0] * (len(self.steps) - 1) + [1.0]
        return sum_budgets(zip(weights, self.steps))

    @property
    def memory_class(self) -> str:
        """The largest memory class of the steps."""
        return worst_memory_class(self.steps)

    def learn_one(self, x, y=None, t=None):
        h = x
        for step in self.steps[:-1]:
            out = step.transform_one(h, t=t) if t is not None else step.transform_one(h)
            if hasattr(step, "learn_one"):
                call_learn_one(step.learn_one, h, y, t=t)
            h = out
        last = self.steps[-1]
        if hasattr(last, "learn_one"):
            call_learn_one(last.learn_one, h, y, t=t)
        return self

    def transform_one(self, x, t=None):
        h = x
        for step in self.steps:
            h = step.transform_one(h, t=t) if t is not None else step.transform_one(h)
        return h


@dataclass(frozen=True)
class JointLimits:
    """Position and velocity limits of every joint in a robot.

    Attributes:
        joint_names: names of the joints, in URDF order.
        lower: lower position limits, radians or metres.
        upper: upper position limits, same units as ``lower``.
        velocity: maximum velocity per joint.
        effort: maximum effort per joint.
    """

    joint_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray

    @property
    def n(self) -> int:
        return len(self.joint_names)

    def in_bounds(self, q: Sequence[float] | np.ndarray) -> bool:
        """Return ``True`` if ``q`` is inside ``[lower, upper]`` everywhere."""
        q_arr: np.ndarray = as_default_array(q)
        if q_arr.shape != (self.n,):
            raise ValueError(f"q has shape {q_arr.shape}, expected ({self.n},)")
        return bool(np.all(q_arr >= self.lower) and np.all(q_arr <= self.upper))

    def as_guard(self):
        """Return a guard ``x -> bool`` that flags out-of-bounds positions.

        The returned callable accepts a dict with a key ``"q"`` holding
        a sequence of joint positions, or a dict where each joint is a
        separate key ``q0, q1, ...``. It is suitable for
        :class:`~dense_armor.roles.safety.SafeEstimator`.
        """

        def _guard(x: Mapping[str, Any]) -> bool:
            if "q" in x:
                q = as_default_array(x["q"])
            else:
                q = np.asarray([float(x.get(f"q{i}", 0.0)) for i in range(self.n)])
            return not self.in_bounds(q)

        return _guard


def limits_from_urdf(source: str | Path | Any) -> JointLimits:
    """Read joint limits from a URDF file or a loaded model.

    Args:
        source: a path to a ``.urdf`` file, or an object exposing a
            ``.path`` attribute pointing to one (for example a
            ``RigidBodyModel``).

    Returns:
        A :class:`JointLimits` covering every joint in the URDF that
        has a ``<limit>`` block (fixed joints have none and are
        skipped).

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if no joint with a ``<limit>`` block is found.
    """
    if hasattr(source, "path"):
        path = Path(source.path)
    else:
        path = Path(str(source))
    if not path.is_file():
        raise FileNotFoundError(f"URDF not found: {path}")
    root = ET.parse(path).getroot()
    names: list[str] = []
    lower: list[float] = []
    upper: list[float] = []
    velocity: list[float] = []
    effort: list[float] = []
    for j in root.findall("joint"):
        jtype = j.get("type", "")
        if jtype == "fixed":
            continue
        lim = j.find("limit")
        if lim is None:
            continue
        name = j.get("name", f"joint{len(names)}")
        names.append(name)
        lo = lim.get("lower")
        up = lim.get("upper")
        lower.append(float(lo) if lo is not None else float("-inf"))
        upper.append(float(up) if up is not None else float("inf"))
        velocity.append(float(lim.get("velocity", "inf")))
        effort.append(float(lim.get("effort", "inf")))
    if not names:
        raise ValueError(f"no joint with a <limit> block in {path}")
    return JointLimits(
        joint_names=tuple(names),
        lower=as_default_array(lower),
        upper=as_default_array(upper),
        velocity=as_default_array(velocity),
        effort=as_default_array(effort),
    )


class PhysicalLimitsGuard:
    """Guard that flags samples whose joint positions or velocities are out of bounds.

    The positions are read from ``q`` (or from ``q0``, ``q1``, ...) and must stay inside
    ``[lower, upper]`` of the limits. If the sample also has the velocities, in the channel
    ``velocity`` (or in ``qd0``, ``qd1``, ...), their absolute value must stay at or below the
    velocity limit of every joint. A sample without velocities is checked on the positions only.

    Args:
        limits: the :class:`JointLimits` of the robot.
        margin: safety margin, as a share of the limit. ``0.05`` shrinks the position range
            by 5% of its width on each side, and the velocity limit to 95% of its value.
        velocity: the name of the channel that holds the velocities of the joints, ``"qd"``
            by default (the one that ``JointDerivatives`` writes). ``None`` leaves the
            velocities unchecked. A velocity limit that the URDF does not declare is infinite.
    """

    def __init__(
        self, limits: JointLimits, margin: float = 0.0, velocity: str | None = "qd"
    ) -> None:
        self.limits = limits
        self.margin = margin
        self.velocity = velocity
        span = limits.upper - limits.lower
        self._lo = limits.lower + margin * span
        self._hi = limits.upper - margin * span
        self._vmax = limits.velocity * (1.0 - margin)

    def _velocities(self, x: Mapping[str, Any]) -> np.ndarray | None:
        if self.velocity is None:
            return None
        if self.velocity in x:
            return as_default_array(x[self.velocity])
        names = [f"{self.velocity}{i}" for i in range(self.limits.n)]
        if not any(n in x for n in names):
            return None
        return np.asarray([float(x.get(n, 0.0)) for n in names])

    def __call__(self, x: Mapping[str, Any]) -> bool:
        if "q" in x:
            q = as_default_array(x["q"])
        else:
            q = np.asarray([float(x.get(f"q{i}", 0.0)) for i in range(self.limits.n)])
        if not bool(np.all(q >= self._lo) and np.all(q <= self._hi)):
            return True
        qd = self._velocities(x)
        if qd is None:
            return False
        return not bool(np.all(np.abs(qd) <= self._vmax))
