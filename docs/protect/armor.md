# Armor

Dense-Armor is made of algorithms: detectors of anomalies and of drift, classifiers, regressors, and guards that say when a limit is violated. `Armor` is how you put one of them to work. You hand it an algorithm, and it gives you back an [Orca](orca.md) that has that algorithm among its opinions, so that on every sample Orca reads what the algorithm says together with what the others say, puts it all into one label and proposes what to do. Your data is never changed: the proposal is a proposal, and the decision stays with you.

## 1. Arm a detector

A detector of the library becomes one more opinion of Orca when you pass it to `arm`. Here it is a `HampelScorer` with a window of 5, named `hampel`, on a series of 300 numbers with one value at 12 where all the others stay near 0.

```python
import numpy as np
from dense_armor import Armor
from dense_armor.core.online.anomaly.filters import HampelScorer

x = np.random.default_rng(0).normal(0, 1, 300)
x[200] = 12.0
orca = Armor().arm(HampelScorer(radius=5), name="hampel")
for v in x[:201]:
    out = orca.update(float(v))
print(orca.last["label"], round(float(out["hampel_score"]), 1), float(out["hampel_flag"]))
```

```
deviating 9.1 1.0
```

At sample 200 the opinion `hampel` gives a score of 9.1 and raises its flag. The label is `deviating` and not yet `spike`, because Orca waits 5 more samples to see whether the new level stays or goes away before it names it. The score and the flag of every armed algorithm come out with each sample, under the name that you chose.

## 2. Arm a limit

A guard is an algorithm that answers one question: is a limit violated? `BandGuard(-5, 5)` says yes outside the band. Since `arm` adds to what the earlier calls armed, the limit goes after the detector.

```python
import numpy as np
from dense_armor import Armor
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.online.anomaly.filters import HampelScorer

x = np.random.default_rng(0).normal(0, 1, 300)
x[200] = 12.0
a = Armor()
a.arm(HampelScorer(radius=5), name="hampel")
orca = a.arm(BandGuard(-5.0, 5.0))
for v in x[:201]:
    orca.update(float(v))
print(orca.last["label"], sorted(orca.last["opinions"]))
```

```
limit ['anomaly', 'drift', 'hampel', 'limits', 'pressure']
```

A violated limit wins over every other opinion and gives the label `limit`, and the list shows all the opinions that Orca read to get there. `BandGuard`, `PretradeGuard` and `PhysicalLimitsGuard` are guards, and `arm` takes one at a time.

## 3. Arm a classifier

A classifier or a regressor judges a sample against the value that turned out to be true, so Orca needs that value too: `update(x, y=...)`. The opinion of a classifier is its surprise, `1 - p(y)`, that is the share of probability that the model had kept for the true label.

```python
import numpy as np
from dense_armor import Armor
from dense_armor.core.online.learn.online_classifiers import OnlineGaussianNB

rng = np.random.default_rng(2)
orca = Armor().arm(OnlineGaussianNB(), name="nb")
for _ in range(60):
    y = int(rng.integers(0, 2))
    orca.update({"a": float(rng.normal(3.0 * y, 0.5))}, y=y)
out = orca.update({"a": 0.0}, y=1)
print(round(float(out["nb_score"]), 2), float(out["nb_flag"]))
```

```
1.0 1.0
```

After 60 samples of two well separated classes, a sample at 0.0 that carries the label 1 gets a surprise of 1.0 and a raised flag: the model had given that label almost no probability. Without `y` the classifier gives no opinion and does not learn.

## 4. A model

A model that goes from tensor to tensor is not armed with `arm`. It goes to `orca.protect_and_forward(model, x)`, which reads its input and its output as shown on the page [Model](orca_model.md). Any other function is refused, because `arm` cannot know what its arguments mean.

## Details

### A wrong print

`python -m pipelines.finance.armor_orca`. A close of the S&P 500 fixture is multiplied by 1.10 at 29 positions, one at a time; in the returns it becomes two large moves of opposite sign on consecutive days. Orca armed with a `HampelScorer` of window 10 labels `spike` a sample within one day of the error in 29 cases out of 29. On the same series without an error it labels 45 samples out of 1,253 as `spike`, about 3.6 %: each one is a proposal that you may refuse.

### Limits

- A classifier or a regressor armed without the true value gives no opinion. Their thresholds, 0.5 for the surprise and 3.0 for the robust z of the error, are choices of the library and have not been measured.
- Orca costs about 4 ms for a sample, 11 ms with the pressure valve: it is not for a tight control loop.
- `arm` returns a new `Orca` each time, with everything armed so far; arm everything before the first `update`.
- The measure above is one series, one size of error and one position grid: it shows what the tools do there, not a general rate.

## API reference

::: dense_armor.armor.Armor
    options:
      members:
        - arm

---

**See also**: [Orca](orca.md) — the orchestrator that `arm` feeds.
