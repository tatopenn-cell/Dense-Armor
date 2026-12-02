# Label

Orca gives one label to each sample, and keeps the list of the verdicts. This page reads a stream sample by sample, looks at what comes out of one sample, and reads a whole series with the same call.

## 1. A first label

A series of 300 numbers around 0, one wrong value (12.0) at sample 200, and a new level (+4) from sample 250.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
x[250:] += 4.0
g = Orca()
for v in x:
    g.update(float(v))
print(g.episodes)
```

```
[(200, 'spike'), (252, 'regime')]
```

`g.update(v)` takes one sample. `g.episodes` lists the verdicts: the sample where each episode began, and what it was. The wrong value at 200 is a `spike`; the change of level that begins at 250 is a `regime`, seen at 252.

![The spike at 200 and the new level from 250, with the verdicts of Orca](../assets/orca/label.png)

The orange points are the samples that were `deviating` while Orca waited for the verdict. The red line is the episode of the spike, the blue line the episode of the regime.

## 2. What comes out of one sample

The same series, up to sample 205.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca()
for i, v in enumerate(x[:206]):
    out = g.update(float(v))
    if i in (199, 200, 205):
        print(i, g.last["label"], round(float(out["raw"]), 2), round(float(out["proposed"]), 2))
```

```
199 clean 0.59 nan
200 deviating 12.0 nan
205 spike -0.48 -0.11
```

`out` is the answer for the sample, and `g.last` is the same in text. `raw` is the value you gave, untouched. At 200 the label is `deviating`: Orca waits 5 samples before it decides. At 205 it says `spike`, and `proposed` is -0.11, the value that would fit at sample 200. Orca does not apply it: you do, or you do not.

## 3. A whole series

The same object reads a series that you already have: one `label` call for each value.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca()
labels = [g.label(float(v)) for v in x]
print(labels.count("spike"), labels.count("deviating"), g.episodes)
```

```
1 5 [(200, 'spike')]
```

There is no other mode: a stream and a series are the same loop. The 5 `deviating` labels are the samples of the waiting time, and the one `spike` is the verdict.

---

**See also**: [Orca](orca.md) — the six labels. [Limit](orca_limit.md) — a limit that you give.
