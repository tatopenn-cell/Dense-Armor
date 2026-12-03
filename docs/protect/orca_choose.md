# Choose: the algorithms and the thresholds

Orca is not fixed. The anomaly opinion, the drift opinion, the rule that tells a spike from a regime and the opinions that open an episode are arguments of `Orca(...)`, and you choose them. This page shows each one on the same series, with what changes.

## A first example: the defaults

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

## 1. The threshold of the verdict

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

## 2. The drift algorithm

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
ADWIN []
```

With their own default parameters, `PageHinkley` alarms only at 267 and `ADWIN` never, so neither sees the spike at 200 or names the new level a `regime`. That is a property of these two detectors with these parameters on this series, not of Orca: the detector decides when the episode begins, and its parameters are yours to set.

## 3. Which opinions begin an episode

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

Now each point that the anomaly opinion finds odd begins an episode: the spike at 200 and the level at 250 are still found, and so are five more samples (4, 159, 219, 270, 284) that are only a little off. They are proposals. An anomaly detector that flags more points makes more episodes.

## 4. The pressure valve and the anomaly algorithm

`pressure=False` leaves the valve out, and it saves about 7 ms for a sample ([Valve](orca_valve.md)). `anomaly=` takes any anomaly detector, for example `HampelScorer(radius=5)`; on this series the episodes are the same as the default, `[(200, 'spike'), (252, 'regime')]`, since the drift opinion is the one that begins them.

## 5. Add your own algorithms

The algorithms that you add are read as opinions, next to these. `Armor().arm(...)` does it with a name, and `Orca(opinions=...)` does the same with the nodes already built. See [Armor](armor.md).

## API reference

::: dense_armor.core.graph.orca.Orca
    options:
      members:
        - __init__

---

## Details

Every number is one series with one seed: it shows what the arguments do there, not a general rate. The detectors of section 2 are used with the defaults of their class and they were not tuned on this series.

**See also**: [Orca](orca.md). [Label](orca_label.md) — the rule. [Armor](armor.md).
