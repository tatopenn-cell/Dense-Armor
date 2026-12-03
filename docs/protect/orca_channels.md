# Channels: Joint Analysis of Several Channels

![A distance bowl fitted on the first 1000 samples of the torque and the current. The cyan points, before the change of relation, are near the bottom of the bowl. The orange points, after it, are higher.](../assets/orca/channels_3d.png)

When a sample is a dict of several channels, Orca can look at them together and not one at a time. With `features=[...]` it sees a change in the relation between channels even when every channel stays inside its usual range.

## 1. A change of relation (`features=`)

A joint with a velocity `v`, a torque `tau` and a current `cur`. From sample 2000 the current is 1.95 times the torque instead of 1.5: no channel moves by itself, only the relation does.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
v = 0.5 + 0.1 * rng.standard_normal(3000)
tau = 2 * v + 0.05 * rng.standard_normal(3000)
cur = np.where(np.arange(3000) >= 2000, 1.95, 1.5) * tau + 0.05 * rng.standard_normal(3000)
g = Orca(features=["v", "tau", "cur"])
for k in range(3000):
    g.update({"v": float(v[k]), "tau": float(tau[k]), "cur": float(cur[k])})
print(g.episodes)
```

```
[(1900, 'regime')]
```

- With `features` the sample is a dict, and Orca scores the channels together. It sees a change of relation that none of the channels shows alone.
- There is no corrected value: `proposed` is `nan`, because the series that the rule looks at is a distance and not a value of a channel.
- During the warm-up of the detector, its `n_init` samples, the label is `unknown`.

![The ratio of the current to the torque changes at 2000, and Orca gives its verdict at 2005.](../assets/orca/channels_series.png)

The ratio of the current to the torque moves from 1.5 to 1.95 at sample 2000, the dashed line. Orca gives the verdict at sample 2005, 5 samples later. The start of the episode that it reports, 1900, is an estimate: here it is 100 samples before the true change.

## 2. How the channels are read

With `features=` Orca builds two stages. The anomaly opinion scores each whole sample as one distance: by default `OnlineRobustMahalanobis` on the listed channels. Then the drift detector (by default `BayesianOnlineChangepoint`) and the rule of the verdict (`MedianZRule`) look at that score, and not at a channel.

`anomaly=` takes another detector of dicts of the library. `HalfSpaceTrees`, `LODA`, `OnlineIsolationForest` and `OneClassSGD` are accepted and run on this kind of sample; how well each one sees a change of relation was not measured on this page.

## 3. The options of Choose and Limit

The arguments of [Choose](orca_choose.md) and [Limit](orca_limit.md) apply with channels too. A limit reads one channel with the `feature` of its guard:

```python
import numpy as np
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
v = 0.5 + 0.1 * rng.standard_normal(300)
tau = 2 * v + 0.05 * rng.standard_normal(300)
cur = 1.5 * tau + 0.05 * rng.standard_normal(300)
g = Orca(features=["v", "tau", "cur"], limits=BandGuard(upper=1.0, feature="cur"))
for k in range(300):
    g.update({"v": float(v[k]), "tau": float(tau[k]), "cur": float(cur[k])})
print(g.last["label"], g.last["opinions"]["limits"])
```

```
limit True
```

The current is about 1.5 × 2 × 0.5 = 1.5, above the upper limit of 1.0, so the label is `limit`.

## API reference

::: dense_armor.core.graph.orca.Orca

---

## Details

The series is synthetic, and so are its numbers: the gain of the current from 1.5 to 1.95, the noise of 0.05 and the sizes are choices of this page. The detail of the robot with several channels is on [Orca on a robot](orca_robot.md).

**See also**: [Orca](orca/index.md). [Choose](orca_choose.md). [Limit](orca_limit.md). [Armor](armor/index.md).
