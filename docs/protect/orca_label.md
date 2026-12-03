# Label: one verdict for each sample

A stream has two kinds of trouble that look the same on the day they happen. A wrong value is one sample that goes far and comes back: it must not be followed. A new level is a jump that stays: it must be followed. Both start as a large value, and the answer to each is the opposite. `Orca` waits a few samples, looks at what came after the first large one, and gives each sample a label: `clean`, `deviating`, `spike`, `regime`, `limit` or `unknown`. It keeps the list of the verdicts, and it never changes your data.

## Gamestory

London, deep night. The young detective has a lookout on the roof who shouts every time something moves in the street: "Boss, something there!". Most of the time it is a cat. Sometimes it is a thief who runs past and is gone. And once in a while it is a new tenant who moves in and stays, so that the street is not the same any more.

The detective cannot arrest the cat, and he cannot ignore the tenant. So he invents a rule of patience:

- **1. Do not decide at the first shout.** The sample that sets the alarm off is labelled `deviating`, and nothing else.
- **2. Look at the five that follow.** If they go back to the usual level, it was a `spike`: a cat, a wrong print, a glitch.
- **3. If they stay away, it is a `regime`.** The street has a new normal, and whoever reads it must learn it.

The five samples of patience are what you pay to know which of the two it was.

![Left to right: the verdicts of Orca on 300 samples. A spike at 200 begins an episode, a level that moves from 250 begins another, and the orange points are the samples that waited for the verdict.](../assets/orca/label_series.png)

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

Each pair is the sample where an episode began and its verdict. The wrong value is a `spike`. The level that moves from 250 is a `regime`, and it is seen at 252. The figure above is this series: the pink line is the first episode, the blue line the second.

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

`out` is the answer for the sample, and `g.last` is the same in text. `raw` is the value that you gave, untouched. At 200 the label is `deviating`, and `proposed` is empty: Orca is waiting. At 205 it says `spike`, and `proposed` is -0.11, the value that would fit at sample 200. Orca does not apply it: you do, or you do not.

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

There is no other mode: a stream and a series are the same loop. The 5 `deviating` labels are the samples of the waiting time, and the one `spike` is the verdict.

## 3. The rule, symbol by symbol

The verdict comes from `MedianZRule(k=5, c=1.5, pre=60, min_pre=20)`. Let `before` be the `pre` samples before the episode, and `after` the `k` samples after the first deviating one.

- `m = median(before)` is the centre of the baseline.
- `s = 1.4826 · MAD(before)` is its scale. `MAD` is the median of `|x − m|`, and the constant 1.4826 makes `s` equal to the standard deviation when the data are Gaussian.
- `z = |x − m| / s` is how many scales a sample is from the centre.
- The verdict is `regime` if `median(z over after) > c`, and `spike` otherwise.

The median of the five, and not their mean, is the point: the reversal of a wrong print is one large sample after the first, and it does not move a median.

The rule answers `None`, and the label stays `unknown`, if the baseline has fewer than `min_pre` samples or no spread.

## 4. A hand case

A baseline with `m = 0` and `s = 1.4826`. After an alarm the five samples are `3.8, 4.1, 3.9, 4.4, 4.0`. Their `|x − m|` have median 4.0, so the median of `z` is `4.0 / 1.4826 = 2.70`, above 1.5: `regime`. With the five `-0.2, 0.5, -0.1, 0.3, 0.0` the median of `|x − m|` is 0.2, the median of `z` is 0.13, below 1.5: `spike`. Both cases give these verdicts when they are passed to `MedianZRule().verdict`.

![A surface: the share of series that the rule calls a regime, for a level that moves by 0.5 to 4 standard deviations and a threshold c from 0.5 to 3.](../assets/orca/label_rule_3d.png)

The surface is the rule on 200 draws for each cell. With `c = 1.5` a level that moves by 2 standard deviations is called a `regime` in 84 % of the series, one that moves by 3 in all of them, and one that moves by 0.5 in 7 %. A larger `c` asks for a larger move before it says `regime`: at `c = 3` a move of 4 standard deviations is a `regime` in 90 % of the series.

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

**See also**: [Orca](orca.md). [Limit](orca_limit.md) — a limit that you give.
