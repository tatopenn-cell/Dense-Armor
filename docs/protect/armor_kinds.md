# Kinds: what `arm` takes

`arm` looks at what you hand it and puts it where it belongs in Orca. There are three outcomes: an opinion, the limit, or a refusal. This page shows each one with the smallest example that proves it.

## 1. An algorithm becomes an opinion

A detector, a drift detector, a classifier or a regressor is read by Orca as one more opinion, under the name that you give. The `HampelScorer` of the example is only a stand-in for any of them.

```python
from dense_armor import Armor
from dense_armor.core.online.anomaly.filters import HampelScorer

orca = Armor().arm(HampelScorer(radius=5), name="hampel")
for v in (1.0, 1.1, 1.2, 1.1, 1.15, 1.2):
    orca.update(v)
print(sorted(orca.last["opinions"]))
```

```
['anomaly', 'drift', 'hampel', 'pressure']
```

`hampel` is next to the opinions that every Orca has. A classifier or a regressor judges a sample against the value that turned out to be true, so it needs `orca.update(x, y=...)`; without `y` it gives no opinion and does not learn.

## 2. A guard becomes the limit

A guard answers one question: is a limit violated? Armed, a violated limit gives the label `limit`, whatever the other opinions say. There is one limit at a time: a second guard is an error.

```python
import numpy as np
from dense_armor import Armor
from dense_armor.core.graph.opinion import BandGuard

x = np.random.default_rng(0).normal(0, 1, 300)
x[200] = 12.0
orca = Armor().arm(BandGuard(-5.0, 5.0))
for v in x[:201]:
    orca.update(float(v))
print(orca.last["label"])
```

```
limit
```

## 3. Anything else is refused

A function, a number or a model from tensor to tensor is not armed: `arm` cannot know what its arguments mean.

```python
from dense_armor import Armor

try:
    Armor().arm(len)
except TypeError as e:
    print(e)
```

```
arm takes a detector or a model of a role, or a guard of a limit; a model from tensor to tensor goes to Orca.protect_and_forward
```

A model from tensor to tensor goes to `orca.protect_and_forward`, as in [Model](orca_model.md).

---

**See also**: [Armor](armor/index.md). [Call](armor_call.md). [Output](armor_output.md).
