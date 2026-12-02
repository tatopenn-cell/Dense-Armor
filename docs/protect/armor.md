# Armor

`Armor` arms. It does two things: it cleans one series of numbers, and it puts a detector, a classifier or a limit into [Orca](orca.md), so that Orca reads them with the others. Cleaning gives back a corrected copy. Arming changes no data: Orca labels each sample and proposes, and you decide.

## 1. A series with broken values

One sensor channel at 100 Hz: noise around 0.5, one absurd value (9999) at sample 100, one `NaN` at sample 200.

```python
import numpy as np
from dense_armor import Armor

rng = np.random.default_rng(42)
x = 0.5 + 0.1 * rng.standard_normal(300)
x[100], x[200] = 9999.0, float("nan")
clean, K, anomalies = Armor(livello_ia=0.0).analizza(x)
print(len(clean), anomalies, round(float(clean[100]), 3), K[100], K[50])
```

```
300 [100, 200] 0.463 1.0 0.0
```

`clean` has the same length as `x`: the two broken samples are replaced by the local baseline (9999 becomes 0.463). `anomalies` lists the replaced positions, `[100, 200]`. `K` is one flag per sample from the trigger of the engine: 1 where the spike rule fired (sample 100), 0 elsewhere; the `NaN` is cleaned before the trigger, so sample 200 is in `anomalies` with `K = 0`. `livello_ia = 0` means "filter actively"; `livello_ia = 1` means "only mark, do not change the values".

## 2. The same series, with Orca

Orca finds the same value and proposes a correction. Your array stays as it is.

```python
import numpy as np
from dense_armor import Armor
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(42)
x = 0.5 + 0.1 * rng.standard_normal(300)
x[100] = 9999.0
clean, K, anomalies = Armor(livello_ia=0.0).analizza(x)
y, lab, unc = Orca().route_and_correct(x)
print(100 in anomalies, lab[100], round(float(clean[100]), 3), round(float(y[100]), 3), float(x[100]))
```

```
True spike 0.463 0.479 9999.0
```

`Armor` lists sample 100 and puts 0.463 in its place; Orca labels it `spike` and its corrected copy has 0.479 there. The 9999 is still in `x`. The difference is the question that each one answers: `Armor` says that a value is broken, and Orca also tells a `spike` from a `regime`, a level that changes and stays.

## 3. Arm a detector

`arm` takes a detector of the library and returns an `Orca` that has it as one more opinion. Here a `HampelScorer` with a window of 5, named `hampel`.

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

At sample 200 the opinion `hampel` has a score of 9.1 and its flag is 1. The label is `deviating`: Orca waits 5 samples before it says `spike`. The score and the flag of every armed opinion are in the answer, with the name that you gave.

## 4. Arm a limit

A guard says when a limit is violated. `BandGuard(-5, 5)` is violated outside the band. Arm it after the detector: `arm` adds to what the earlier calls armed.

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

A violated limit gives the label `limit`, whatever the other opinions say, and `opinions` shows every opinion that Orca read. `BandGuard`, `PretradeGuard` and `PhysicalLimitsGuard` are guards; one at a time.

## 5. Arm a classifier

A classifier or a regressor judges a sample against the true value, so Orca needs it: `update(x, y=...)`. The opinion is the surprise, `1 - p(y)`: the mass that the model gave to the true label.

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

After 60 samples of two classes, a sample at 0.0 that is labelled 1 has a surprise of 1.0 and its flag is 1: the model gave the true label almost no mass. Without `y` the opinion gives no answer and the model does not learn.

## 6. A model

A model from tensor to tensor is not armed with `arm`: give it to `orca.protect_and_forward(model, x)`, which reads its input and its output, as in step 5 of [Orca](orca.md). Any other function is refused, because its signature is not known.

## Details

### What Armor and Orca do on a wrong print

`python -m pipelines.finance.armor_orca`. A close of the S&P 500 fixture is multiplied by 1.10 at 29 positions, one at a time; in the returns it is two large moves of opposite sign on consecutive days. "Found" is a sample within one day of it that is replaced (`Armor`) or labelled `spike` (Orca, armed with a `HampelScorer` of window 10). "Other samples" are the samples that the tool changes in the rest of the same series, of 1,253.

| | Found | Other samples changed, median | Samples changed on the series without an error |
|---|---|---|---|
| `Armor` alone | 29 / 29 | 123 | 125 |
| `Armor` with Orca | 29 / 29 | 45 | 45 |

Both find the wrong print every time. `Armor` changes 125 samples of the clean series, about 10 %, because its trigger also marks the samples that it takes for static (see the engine below). Orca labels 45 as `spike` on the clean series, about 3.6 %: fewer, but not none, and each one is a proposal that you may refuse.

### How `analizza` decides

`Armor` looks at a window of samples **before** the one being scored, never after. Its baseline is the mean of those previous samples (radius `min(20, max(3, n // 3))`), and a binary trigger decides whether the sample is an impulse. If it is, it is replaced by the baseline; otherwise it passes through. The first two samples are never tested (the trigger needs two previous points). The `NaN` never enters the window: the next finite sample is scored against the window that ends before it. `Armor` is a point-level tool: it removes isolated spikes and non-finite values, and a step change that is genuinely intended is left alone after the first samples, because the step becomes the new baseline. It does not tell a slow drift from a spike; for that read [CUSUM](../drift/cusum/index.md) and [Orca](orca.md). The engine inside is the [Hybrid engine](hybrid_engine.md).

### Limits

- A classifier or a regressor armed without the true value gives no opinion. Their thresholds, 0.5 for the surprise and 3.0 for the robust z of the error, are choices of the library and have not been measured.
- Orca costs about 4 ms for a sample, 11 ms with the pressure valve: it is not for a tight control loop.
- `arm` returns a new `Orca` each time, with everything armed so far; arm all before the first `update`.
- The measure above is one series, one size of error and one position grid; it shows what the tools do there, not a general rate.

## API reference

::: dense_armor.armor

---

**See also**: [Hybrid engine](hybrid_engine.md) — the module `Armor` is built on. [Orca](orca.md) — the orchestrator that `arm` feeds.
