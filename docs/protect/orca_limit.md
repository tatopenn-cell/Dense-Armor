# Limit: Hard Bounds That Override Every Opinion

![A surface: the share of the 60 samples labelled limit, for a band of half-width 2 to 8 and a level that moves to 0 to 8 and stays. The share is 0 while the level is inside the band and rises to 1 as the level goes beyond its edge.](../assets/orca/limit_3d.png)

A known physical, operational, or safety bound acts as an independent guard inside Orca. Unlike statistical detectors that wait `k` samples to classify an episode, a violated limit takes immediate precedence: the sample is labeled `limit` at once and overrides every other opinion.

## 1. A fixed band (`BandGuard`)

Consider a signal that must stay between -5.0 and 5.0, tested on the same synthetic series with a single bad reading (12.0) at sample 200.

```python
import numpy as np
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca(limits=BandGuard(-5.0, 5.0))
for v in x[:201]:
    g.update(float(v))
print(g.last["label"], g.last["opinions"])
```

```
limit {'anomaly': True, 'drift': True, 'pressure': True, 'limits': True}
```

- `limit` wins immediately over `deviating`, `spike` and `regime`.
- `g.last["opinions"]` reports the flag raised by each active tool: here all four (`anomaly`, `drift`, `pressure` and `limits`) agree.

![The series with the band between -5 and 5: the value at 200 is outside it and its label is limit.](../assets/orca/limit_series.png)

The value at sample 200 falls outside the band and receives the label `limit`. The other points that Orca marks as `deviating` are the ones waiting for a verdict.

The surface at the top of the page shows where the limit decides. For a band of half-width `h` and a level that moves and stays, it is the share of the 60 samples after the move that are labelled `limit`, one seeded series for each cell. With `h = 5` a level of 8 gives 1.0 and a level of 5 gives 0.58, since about half of the noisy samples around 5 are above the edge; with `h = 8` a level of 8 gives 0.47.

## 2. Other guards

`BandGuard` is one example. `limits=` accepts any callable that returns `True` when a limit is violated.

- **`PretradeGuard`**: `True` when a `PreTradeChecker` would refuse the order. It checks a copy of the checker, so the limits of the checker are not used up. See [Orca on finance](../finance/orca_finance.md).
- **`PhysicalLimitsGuard`**: `True` when a joint position is out of its bounds, or when a joint velocity is above its limit. The bounds (`JointLimits`) can be read from a URDF file with `limits_from_urdf`. See section 3 and [Orca on a robot](orca_robot.md).
- **A function of your own**: any callable that reads the sample and returns `True` for a violation, passed as `Orca(limits=...)`.

`Armor().arm(...)` takes one of the three guards of the library, `BandGuard`, `PretradeGuard` or `PhysicalLimitsGuard`, one at a time. A function of your own goes to `Orca(limits=...)`: `arm` refuses it. See [Armor](armor/index.md).

## 3. A robot: positions and velocities

The guard of a robot reads the positions `q` of the joints and, if the sample has them, the velocities `qd`. Two joints, each between -1 and 1 and with a velocity limit of 1.

```python
import numpy as np
from dense_armor.roles.physics import JointLimits, PhysicalLimitsGuard

lim = JointLimits(
    joint_names=("a", "b"),
    lower=np.array([-1.0, -1.0]),
    upper=np.array([1.0, 1.0]),
    velocity=np.array([1.0, 1.0]),
    effort=np.array([1.0, 1.0]),
)
g = PhysicalLimitsGuard(lim)
print(g({"q": [0.0, 0.0], "qd": [0.5, -0.5]}))
print(g({"q": [0.0, 0.0], "qd": [0.5, 1.5]}))
print(g({"q": [2.0, 0.0], "qd": [0.0, 0.0]}))
```

```
False
True
True
```

The first sample is inside every limit. The second has the second joint at a velocity of 1.5, above its limit of 1, and the third has the first joint at a position of 2, outside its bounds. A sample without `qd` is checked on the positions only. The velocity is the absolute value, so -1.5 is a violation too.

- `margin` shrinks both: with `margin=0.1` the velocity limit is 0.9, and a velocity of 0.95 is a violation.
- `velocity="dq"` reads the velocities from another channel, and `velocity=None` leaves them unchecked.
- A velocity limit that the URDF does not declare is infinite, and a `nan` velocity is a violation.

## API reference

::: dense_armor.core.graph.opinion.BandGuard

::: dense_armor.core.graph.opinion.PretradeGuard

::: dense_armor.roles.physics.PhysicalLimitsGuard

---

## Details

The surface is one seeded series for each cell, with 100 samples around 0 before the move: it shows what the limit does there, not a general rate.

**See also**: [Orca](orca/index.md). [Advice](advice.md) — what to do when a limit is breached.
