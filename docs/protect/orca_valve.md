# Valve

One of the opinions of Orca is the pressure valve: how far a sample is from the centre of the recent ones, in a scale that the valve builds from four estimates at once.

## 1. The pressure of a sample

The valve takes four robust estimates of the local centre (mean and standard deviation, sigma clipping, median and IQR, median and MAD), each with its own scale, and combines them with the weights that give the smallest variance when the weights add to 1. The Lagrange multiplier gives `w_k = (1 / s_k²) / Σ_j (1 / s_j²)`: an estimate with a large scale weighs less. The pressure of a sample is its distance from the combined centre in combined scales.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca()
for i, v in enumerate(x[:201]):
    out = g.update(float(v))
print(round(float(out["pressure_score"]), 1), float(out["pressure_flag"]))
```

```
21.6 1.0
```

At sample 200 the pressure is 21.6, and the flag is 1 because it is above 8.0, the threshold of the valve. The answer of every sample has `pressure_score` and `pressure_flag`, next to the ones of the other opinions.

![The pressure of each sample and the threshold of the valve](../assets/orca/valve.png)

The line is the pressure of each sample, and the dashed line the threshold. Only the value at 200 goes above it.

## 2. Leave it out

`Orca(pressure=False)` leaves the valve out and saves about 7 ms for a sample.

---

**See also**: [Orca](orca.md).
