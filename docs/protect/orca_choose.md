# Choose: Algorithms and Thresholds

![A surface: PageHinkley on a level that moves by 2 and stays, for 7 thresholds and 7 values of delta. The share of series with the first alarm within 60 samples after the move and none before is 1 on a ridge between thresholds 20 and 50, and falls to 0 on both sides.](../assets/orca/choose_3d.png)

Orca is not hard-coded to a single detector or fixed threshold. The anomaly opinion, the drift opinion, the rule that separates a spike from a regime, and the opinions allowed to open an episode are all arguments to `Orca(...)` that you control. This page runs each option on the same synthetic series to show how your choices change what Orca sees.

## A first example: the default settings

A series of 300 numbers around 0, one wrong value (12.0) at sample 200, and a new level (+4) from sample 250. `Orca()` with nothing chosen.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

r = np.random.default_rng(0)
x = r.normal(0, 1, 300)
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

What `Orca()` chose for you:

| Argument | Default |
|---|---|
| `anomaly` | `HampelScorer(radius=10)` |
| `drift` | `BayesianOnlineChangepoint(lam=252.0, max_run_length=252, prior_samples=20)` |
| `rule` | `MedianZRule(k=5, c=1.5, pre=60, min_pre=20)` |
| `start_on` | `("drift",)`: an episode begins on the alarm of the drift opinion |
| `pressure` | `True`: the pressure valve is one more opinion |

## 1. The verdict threshold (`rule=`)

`rule=MedianZRule(c=...)` sets how far, in scales, the five samples after the alarm must stay from the baseline for the verdict to be `regime`. The page [Label](orca_label.md) has the rule symbol by symbol.

```python
import numpy as np
from dense_armor.core.graph.decision import MedianZRule
from dense_armor.core.graph.orca import Orca

r = np.random.default_rng(0)
x = r.normal(0, 1, 300)
x[200] = 12.0
x[250:] += 4.0
for c in (0.3, 3.0, 6.0):
    g = Orca(rule=MedianZRule(c=c))
    for v in x:
        g.update(float(v))
    print(c, g.episodes)
```

```
0.3 [(200, 'regime'), (252, 'regime')]
3.0 [(200, 'spike'), (252, 'regime')]
6.0 [(200, 'spike'), (252, 'spike')]
```

A threshold too low calls the wrong value at 200 a `regime`: the noise after it is already above 0.3. A threshold too high calls the level that moved by 4 a `spike`: the level is below 6 scales from the baseline. Between the two, 1.5 and 3.0 give the same answer here. The right value depends on the size of the moves that you care about, and it is yours to choose.

## 2. The drift detector (`drift=`)

`drift=` takes any drift detector of the library. The alarm of the drift opinion is what begins an episode, so the choice changes what Orca sees.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca
from dense_armor.core.online.drift.adwin import ADWIN
from dense_armor.core.online.drift.page_hinkley import PageHinkley

r = np.random.default_rng(0)
x = r.normal(0, 1, 300)
x[200] = 12.0
x[250:] += 4.0
for d in (PageHinkley(), ADWIN()):
    g = Orca(drift=d)
    for v in x:
        g.update(float(v))
    print(type(d).__name__, g.episodes)
```

```
PageHinkley [(267, 'spike')]
ADWIN [(292, 'spike')]
```

With their own default parameters, `PageHinkley` alarms only at 267 and `ADWIN` at 292, so neither sees the spike at 200 or names the new level a `regime`. At 267 the baseline of 60 samples already holds 17 samples of the new level, so its centre is 0.57 and its scale 2.31, and the five samples after it are 1.15 scales away, below 1.5: the verdict is `spike`. That is a property of these two detectors with these parameters on this series, not of Orca: the detector decides when the episode begins, and its parameters are yours to set.

The surface at the top of the page is that choice measured on the detector alone: 40 series of 100 samples around 0 followed by 100 samples around 2, and for each pair of `threshold` and `delta` the share of series where the first alarm comes within 60 samples after the move and none comes before it. With `delta = 0.005` (the default) the share is 1 for a threshold of 30 or 50, 0.95 for 20, 0.4 for 10 and 0 for 5 and for 120: a threshold that is too low alarms before the move, and one that is too high does not alarm in time. The ridge moves with `delta`, so the two parameters are chosen together.

## 3. Which opinions open an episode (`start_on=`)

`start_on` lists the opinions whose alarm begins an episode. By default only the drift opinion does. With `("drift", "anomaly")` the anomaly opinion does too.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

r = np.random.default_rng(0)
x = r.normal(0, 1, 300)
x[200] = 12.0
x[250:] += 4.0
g = Orca(start_on=("drift", "anomaly"))
for v in x:
    g.update(float(v))
print(g.episodes)
```

```
[(4, 'unknown'), (159, 'spike'), (200, 'spike'), (219, 'spike'), (250, 'regime'), (270, 'spike'), (284, 'spike')]
```

Now each point that the anomaly opinion finds odd begins an episode: the spike at 200 and the level at 250 are still found, and so are five more samples (4, 159, 219, 270, 284) that are only a little off. They are proposals. The episode at 4 has the verdict `unknown`: at that step the baseline had fewer than `min_pre=20` samples. A more sensitive anomaly detector opens more episodes.

## 4. The pressure valve and the anomaly detector (`pressure=` and `anomaly=`)

`pressure=False` leaves the valve out, and it saves about 8 ms for a sample, from 12.1 to 4.4 ms in the median ([Valve](orca_valve.md)). `anomaly=` takes any point anomaly detector, for example `HampelScorer(radius=5)`. On this series the episodes are still `[(200, 'spike'), (252, 'regime')]`, because `start_on` has only `("drift",)` by default and the anomaly opinion does not open an episode.

## 5. Add your own algorithms (`Armor().arm` and `opinions=`)

The algorithms that you add are read as opinions, next to these. `Armor().arm(...)` does it with a name, and `Orca(opinions=...)` does the same with the nodes already built. See [Armor](armor/index.md).

## API reference

::: dense_armor.core.graph.orca.Orca
    options:
      members:
        - __init__

---

## Details

Every number is one series with one seed: it shows what the arguments do there, not a general rate. The detectors of section 2 are used with the defaults of their class and they were not tuned on this series.

**See also**: [Orca](orca/index.md). [Label](orca_label.md) — the rule. [Armor](armor/index.md).
