# Segments: Spike or Regime, by the Length of the Deviation

![A surface: the share of the samples of a drop that return, labelled spike, for a drop of 1 to 30 samples and a depth of 5 to 120. It is 1 for the short drops and falls to 0 for the long ones.](../assets/orca/segments_3d.png)

`Orca.update` waits `k` samples after an alarm. For a whole series that you already have, Orca can also read it in one pass and tell a spike from a regime by the length of each run of deviating points: a short run is a spike, and a long one that settles on a new level is a regime. Whether a point deviates is decided by the opinions of the graph, and not by one detector. Two calls do it: `classify_segments` and `route_and_correct`.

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
print([int(i) for i in np.flatnonzero(lab == "spike") if 148 <= i <= 154])
print([int(i) for i in np.flatnonzero(lab == "regime")][:3])
print([int(i) for i in np.flatnonzero(lab == "spike") if not 148 <= i <= 154])
```

```
[150, 151, 152]
[250, 251, 252]
[4, 6, 123, 159, 219]
```

`classify_segments` returns three arrays of the length of `x`:

- `lab`: the label of each sample, `clean`, `spike` or `regime`;
- `dev`: how far the sample is from its reference, `|x − reference| / scale`;
- `unc`: from 0 to 1, how close the sample is to the boundary of the decision, the one of a point that deviates or the one of the length of the run between a spike and a regime.

Three samples that fall to 0 and come back are a `spike`, and the jump from 120 to 140 that stays is a `regime`.

![The three samples at 0 labelled spike, and the jump to 140 labelled regime.](../assets/orca/segments_series.png)

On this noise of 0.5, Orca also labels five isolated samples as `spike`, the ones in the last line of the output: proposals, each a sample that is only a little off its neighbours.

The surface at the top of the page shows the length that decides. For a drop that returns, in one seeded series for each cell, a drop of 8 samples is labelled `spike` in all of its samples, at a depth of 5, 40 and 120, and a drop of 20 is labelled `regime` for half of its samples and `spike` for almost none.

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

## 3. The opinions that decide

Both calls run on an `Orca`, and a point deviates when one of the point opinions of its graph flags it: the anomaly opinion, the pressure valve and the limits. So `anomaly=`, `pressure=False` and `limits=` change which points deviate. The drift opinion does not decide: on a huge impulse a drift detector fires too. The rule that makes a run a spike or a regime is the length of the run, and it is not the `rule` of the graph. A point that violates a limit deviates, and it is labelled `spike` or `regime` by its run like the others: the label `limit` is not in `lab`.

## API reference

::: dense_armor.core.graph.orca.Orca.classify_segments

::: dense_armor.core.graph.orca.Orca.route_and_correct

---

## Details

The surface is one seeded series for each cell, with a level of 120 and noise of 0.5: it shows what the classifier does there, not a general rate.

**See also**: [Orca](orca/index.md). [Label](orca_label.md). [Choose](orca_choose.md). [Limit](orca_limit.md).
