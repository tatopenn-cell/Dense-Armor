# Segments

Orca can read a whole series and tell, by the length of each deviation, a `spike` from a `regime`: a short run is a spike, a long one that settles on a new level is a regime. The question "does this point deviate?" is answered by all the opinions of the graph, not by one detector. Two calls do it: `classify_segments` and `route_and_correct`.

## 1. Label the segments

A level around 120, three samples that fall to 0 and come back, and a jump to 140 that stays.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = 120.0 + rng.normal(0, 0.5, 300)
x[150:153] = 0.0
x[250:] = 140.0
lab, dev, unc = Orca().classify_segments(x)
print([int(i) for i in np.flatnonzero(lab == "spike") if 148 <= i <= 154], [int(i) for i in np.flatnonzero(lab == "regime")][:3])
```

```
[150, 151, 152] [250, 251, 252]
```

Three samples that fall to 0 and come back are a `spike`, and the jump from 120 to 140 that stays is a `regime`. `unc` is the uncertainty of each label, from 0 to 1: how close the length of the run is to the longest spike.

![The three samples at 0 labelled spike, and the jump to 140 labelled regime](../assets/orca/segments.png)

The figure shows more than the print: on this noise of 0.5, Orca also labels 5 isolated samples as `spike` (at 4, 6, 123, 159 and 219). They are proposals, each one a sample that is only a little off its neighbours.

## 2. Correct the spikes

`route_and_correct` gives the series with the spikes replaced and the rest raw.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = 120.0 + rng.normal(0, 0.5, 300)
x[150] = 500.0
y, lab, unc = Orca().route_and_correct(x)
print(float(x[150]), round(float(y[150]), 2), lab[150])
```

```
500.0 120.02 spike
```

The array `x` is not changed: `y` is a copy, with 120.02 in place of the 500.

---

**See also**: [Orca](orca.md).
