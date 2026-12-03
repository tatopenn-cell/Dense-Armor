# Label: A Verdict for Every Sample

![A surface: the share of series that the rule calls a regime, for a level that moves by 0.5 to 4 standard deviations and a threshold c from 0.5 to 3.](../assets/orca/label_rule_3d.png)

In a data stream, two very different problems look identical at the exact moment they appear:

* **A transient error (spike):** A value jumps far from the baseline and immediately drops back. It is noise and must be ignored.
* **A new level (regime):** A value jumps and stays at the new height. It is a real shift and must be learned.

Because both start with a sudden jump, reacting on the first step is risky. **Orca** solves this by waiting a few samples before issuing a verdict. It inspects what happens right after the initial trigger and assigns one of six labels to every sample: `clean`, `deviating`, `spike`, `regime`, `limit`, or `unknown`.

## How the Waiting Rule Works

1. **Hold judgment on the trigger (deviating):** When an opinion in `start_on` fires, Orca does not guess. It marks the sample as `deviating` and starts watching.
2. **Observe the next k samples:** By default, Orca waits for **5 samples** (`k=5` in `MedianZRule`) to see whether the stream settles back or stays shifted.
3. **Issue the final verdict:**
    * If the stream returns to its previous baseline, the trigger was a **spike** (a bad reading or brief glitch). Orca suggests the baseline median as a replacement value.
    * If the stream stays away from the baseline, the trigger was the start of a **regime** (a new normal).

Those `k` samples of patience are the exact latency cost required to tell noise apart from a true change. Orca records every episode in `orca.episodes` and **never modifies your original data**.

## A first example: a spike and a new level

A series of 300 numbers around 0, one wrong value (12.0) at sample 200, and a new level (+4) from sample 250. One call for each sample, and then the list of the verdicts.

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

Each pair is the sample where an episode began and its verdict. The wrong value is a `spike`. The level that moves from 250 is a `regime`, and it is seen at 252. The figure is this series: the pink line is the first episode, the blue line the second, and the orange points are the samples that waited for the verdict.

![The verdicts of Orca on 300 samples: a spike at 200 begins an episode, a level that moves from 250 begins another, and the orange points are the samples that waited for the verdict.](../assets/orca/label_series.png)

## 1. What comes out of one sample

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

- `out` is the answer for the sample, a `Signal`, and `g.last` is the same in text.
- `raw` is the value that you gave, untouched.
- At 200 the label is `deviating` and `proposed` is `nan`: Orca is waiting.
- At 205 it says `spike`, and `proposed` is -0.11, the median of the baseline, which is the value that would fit at sample 200. Orca does not apply it: you do, or you do not.

## 2. A whole series

The same object reads a series that you already have, with one `label` call for each value.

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

There is no other mode: a stream and a series are the same loop. The 5 `deviating` labels are the waiting time, the trigger at 200 and the four samples after it, and the one `spike` is the verdict, at the fifth sample after the trigger.

## 3. The rule, symbol by symbol

The verdict comes from `MedianZRule(k=5, c=1.5, pre=60, min_pre=20)`. Let `before` be the `pre` samples before the episode, and `after` the `k` samples after the first deviating one.

- `m = median(before)` is the centre of the baseline.
- `s = 1.4826 · MAD(before)` is its scale. `MAD` is the median of `|x − m|`, and the constant 1.4826 makes `s` equal to the standard deviation when the data are Gaussian.
- `z = |x − m| / s` is how many scales a sample is from the centre.
- The verdict is `regime` if `median(z over after) > c`, and `spike` otherwise.

The median of the five, and not their mean, is the point: the reversal of a wrong print is one large sample after the first, and it does not move a median.

The rule answers `None`, and the label stays `unknown`, if the baseline has fewer than `min_pre` samples or no spread (`s = 0`).

## 4. A hand case

A baseline with `m = 0` and `s = 1.4826`. After an alarm the five samples are `3.8, 4.1, 3.9, 4.4, 4.0`. Their `|x − m|` have median 4.0, so the median of `z` is `4.0 / 1.4826 = 2.70`, above 1.5: `regime`. With the five `-0.2, 0.5, -0.1, 0.3, 0.0` the median of `|x − m|` is 0.2, the median of `z` is 0.13, below 1.5: `spike`. Both cases give these verdicts when they are passed to `MedianZRule().verdict`.

The surface at the top of the page is the rule on 200 draws for each cell. With `c = 1.5` a level that moves by 2 standard deviations is called a `regime` in 84 % of the series, one that moves by 3 in all of them, and one that moves by 0.5 in 7 %. A larger `c` asks for a larger move before it says `regime`: at `c = 3` a move of 4 standard deviations is a `regime` in 90 % of the series.

## 5. The parameters

| Parameter | Meaning | Default |
|---|---|---|
| `k` | samples to wait after the first deviating one | 5 |
| `c` | threshold on the median of `z` | 1.5 |
| `pre` | samples before the episode used as baseline | 60 |
| `min_pre` | fewest baseline samples to decide | 20 |

## API reference

::: dense_armor.core.graph.decision.MedianZRule
    options:
      docstring_style: google

---

## Details

The rule and its numbers were chosen on daily returns, and they are not tuned on the series of this page. The surface is a count over 200 seeded draws for each cell, with a Gaussian baseline of 60 values: it shows how the rule behaves there, not a general rate.

**See also**: [Orca](orca/index.md). [Limit](orca_limit.md) — a limit that you give.
