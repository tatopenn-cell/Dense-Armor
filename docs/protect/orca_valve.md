# Valve: The Pressure Opinion

![A surface: the combined scale of four estimates, when the first two scales move from 0.3 to 3 and the other two are 0.8 and 2.0. The scale falls from 0.70 to 0.20 as the first two shrink.](../assets/orca/valve_3d.png)

One of the opinions of Orca is the pressure valve (`PressureOpinion`): how far a sample is from the centre of the recent ones, in a scale that the valve builds from four estimates at once.

## 1. The pressure of a sample

The valve takes four robust estimates of the local centre (mean and standard deviation, sigma clipping, median and IQR, median and MAD), each with its own scale, and combines them with the weights that give the smallest variance when the weights add to 1. The Lagrange multiplier gives `w_k = (1 / s_k²) / Σ_j (1 / s_j²)`: an estimate with a large scale weighs less. The pressure of a sample is its distance from the combined centre in combined scales.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca()
for v in x[:201]:
    out = g.update(float(v))
print(round(float(out["pressure_score"]), 1), float(out["pressure_flag"]))
```

```
21.6 1.0
```

At sample 200 the pressure is 21.6, and the flag is 1 because it is above 8.0, the threshold of the valve. The answer of every sample has `pressure_score` and `pressure_flag`, next to the ones of the other opinions, and `g.last["opinions"]["pressure"]`.

![The pressure of each sample and the threshold of the valve.](../assets/orca/valve_series.png)

The line is the pressure of each sample, and the dashed line the threshold. Only the value at 200 goes above it.

## 2. A hand case

Four estimates of the same centre with scales `s = (1.0, 1.2, 0.8, 2.0)`. Then `1 / s²` is `(1.0, 0.694, 1.563, 0.25)`, and their sum is 3.507. The weights are `w = (0.285, 0.198, 0.446, 0.071)`: the estimate with the smallest scale, 0.8, weighs the most, and the one with the largest, 2.0, the least. The combined scale is `1 / √3.507 = 0.534`, smaller than every one of the four. This is the ideal case: the weights are the best ones for estimates that are independent and unbiased, and four estimates taken on the same window are not independent, so the real scale is larger.

## 3. What you can choose

The valve is an opinion like the others, and by default it only reports: it does not begin an episode. `start_on=("drift", "pressure")` lets it begin one.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca(start_on=("drift", "pressure"))
for v in x:
    g.update(float(v))
print(g.episodes)
```

```
[(123, 'spike'), (200, 'spike'), (270, 'spike'), (284, 'spike')]
```

Besides the value at 200, the valve begins three more episodes, at 123, 270 and 284, which are points of the noise that are a little off: they are proposals.

The valve has two arguments, `radius`, the samples of the window before the scored one (10 by default), and `feature`. The threshold is not an argument of the valve. To change the window, leave the default valve out with `pressure=False` and give your own as an opinion:

```python
import numpy as np
from dense_armor.core.graph.opinion import PressureOpinion
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca(pressure=False, opinions={"pressure": PressureOpinion(radius=20)})
for v in x[:201]:
    out = g.update(float(v))
print(round(float(out["pressure_score"]), 1), float(out["pressure_flag"]))
```

```
27.6 1.0
```

With a window of 20 the pressure at 200 is 27.6. `Armor().arm(...)` does not take a `PressureOpinion`: it takes the detectors, the classifiers and the guards ([Kinds](armor_kinds.md)), and an opinion node goes to `opinions=`.

`Orca(pressure=False)` leaves the valve out. On 600 samples of noise on this host one sample costs 12.1 ms in the median and 23.7 ms at the 99th percentile with the valve, and 4.4 ms and 8.7 ms without it.

## API reference

::: dense_armor.core.graph.opinion.PressureOpinion

---

## Details

The valve is optimal for independent unbiased estimates (Gauss-Markov); the four estimates of the valve are computed on the same window, so the combined scale is a lower bound. The timing is one run on one host: it changes with the machine.

**See also**: [Orca](orca/index.md). [Choose](orca_choose.md).
