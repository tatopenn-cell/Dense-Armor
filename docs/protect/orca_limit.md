# Limit

A limit that you know is one more opinion of Orca, and when it is violated it wins over all the others.

## 1. A band

A value that must stay between -5 and 5, on the same series as before: one wrong value (12.0) at sample 200.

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

`limit` wins over the other labels. `opinions` shows what each tool said: here the four agree.

![The band between -5 and 5, and the value at 200 outside it](../assets/orca/limit.png)

The green band is the limit. The value at 200 is outside it, and its label is `limit`.

## 2. Other limits

`BandGuard` is one guard. `PretradeGuard` asks a pre-trade checker whether an order is allowed, and `PhysicalLimitsGuard` asks the limits of a robot. The order flow is on [Orca on finance](../finance/orca_finance.md), and the command of a robot on [Orca on a robot](orca_robot.md). A limit is also what you hand to [Armor](armor.md) with `arm`.

---

**See also**: [Orca](orca.md). [Advice](advice.md) — what to do when a limit is violated.
