# Channels

A sample can be a dict of several channels, and then Orca looks at them together.

## 1. A change of relation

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

With `features` the sample is a dict, and Orca looks at the channels together. It sees a change of relation that none of the channels shows alone. With several channels there is no corrected value, so `proposed` is `nan`.

![The three channels, and the relation between the current and the torque](../assets/orca/channels.png)

The upper plot shows the three channels: none of them changes in a way you could point to. The lower plot is the ratio of the current to the torque: it moves from 1.5 to 1.95 at sample 2000, the dashed line. Orca gives the verdict at sample 2005, 5 samples later. The start of the episode that it reports, 1900, is an estimate, and here it is 100 samples before the true change.

---

**See also**: [Orca](orca.md). [Orca on a robot](orca_robot.md) — several channels on a robot joint.
