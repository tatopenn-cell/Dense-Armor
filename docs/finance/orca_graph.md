# OrcaGraph: one label for each sample

A price series has wrong prints, real shocks and changes of regime, and they look the same on the day they happen: a large move. A wrong print is one bad number that the next day undoes. A change of regime is a new level of volatility that stays. Cleaning the series before looking, for example by cutting every large move, destroys the second case to remove the first.

`OrcaGraph` does not clean. It connects the tools of the library through a graph: a robust outlier scorer, the Bayesian online changepoint detector and, if you want, a limit and an arbiter each give an opinion on the sample, and a decision node reads the raw sample and the opinions together. The raw value comes out as it went in. The answer is a label, and the correction, when there is one, is a field that only you apply.

## 1. Give it samples

```python
import numpy as np
from dense_armor.core.graph.orca_graph import OrcaGraph

g = OrcaGraph()
x = np.random.default_rng(0).normal(0.0, 0.01, 100)
labels = [g.label(v) for v in x]
print(labels[-3:], g.last["label"])
```

```
['clean', 'clean', 'clean'] clean
```

Every call takes one return, a number, a dict or a `Signal`, and gives back the label of that sample as text. `g.update(v)` gives the full answer, a `Signal`. A value that cannot be read, a `nan` or a string, gives `unknown` and never raises.

## 2. A wrong print

```python
from pipelines.finance import orca_graph as og

c = og.load_closes(og.GSPC)
x = og.returns_of(og.with_wrong_print(c, 600, 0.10))
g = OrcaGraph()
for i, v in enumerate(x[:612]):
    out = g.update(float(v))
    if 598 <= i <= 605:
        print(i, round(float(v), 4), g.last["label"], g.last["provisional"], g.last["since"])
```

```
598 -0.0102 clean False 0
599 0.1004 deviating True 0
600 -0.0851 deviating True 0
601 -0.0065 deviating True 0
602 -0.0011 deviating True 0
603 0.0111 deviating True 0
604 -0.0019 spike False 5
605 -0.0029 clean False 0
```

The close of day 600 of the S&P 500 fixture was multiplied by 1.10. In the returns it is a move of +10 % and, the next day, one of -8.5 %. At the first sample the graph cannot know if this is a wrong print or a new level, so it says `deviating` with `provisional` true. Five samples later, at 604, it says `spike`, and `since` is 5: the verdict is about the episode that began five samples before. Then the labels go back to `clean`.

The output of a `spike` also holds `proposed`, the median of the 60 returns before the episode. It is 0.0017 here. The graph does not replace the value: the raw return stays in the field `raw`, and you decide whether to use `proposed`.

## 3. A change of volatility

```python
from pipelines.finance.regime import synthetic_two_regime

x, change = synthetic_two_regime(n=1000, seed=1, change_at=500)
g = OrcaGraph()
for v in x[:520]:
    g.update(float(v))
print(g.episodes[-3:])
```

```
[(484, 'spike'), (497, 'regime'), (503, 'regime')]
```

The stream has 500 returns at volatility 0.01 and then 500 at 0.03. Each pair is the start of an episode and its verdict. The episode that starts at 503, three samples after the change, ends as `regime`, eight samples after the change. The one at 497 is before the change: it is a false `regime` in the calm part, and section 5 counts how often this happens.

## 4. What is in the answer

```python
out = g.update(0.01)
print(out.names)
```

```
['raw', 'label', 'proposed', 'provisional', 'since', 'anomaly_score', 'anomaly_flag', 'drift_score', 'drift_flag']
```

`label` is an index in `LABELS` of `dense_armor.core.graph.decision`, and `label_of(out)` gives the text: `clean`, `limit`, `deviating`, `spike`, `regime` or `unknown`. Every opinion is in the answer with its score and its flag, so the reason of the label is in the label. The opinions are `anomaly` (a `HampelScorer`), `drift` (a `BayesianOnlineChangepoint`) and, if you pass them, `limits` (a guard such as `BandGuard`) and `arbiter` (a `StreamingArbiter`). A limit that is violated gives the label `limit`, whatever the others say.

## 5. How well it does

The tables come from `python -m pipelines.finance.orca_graph`, run from the repository, which takes about twenty-five minutes on a laptop. The tools alone are measured on the same series.

**A wrong print on the S&P 500 fixture**, planted at 29 days, with three sizes. The graph columns are the verdict of the episode that begins within 15 days of the error and that the series without the error does not have. BOCPD is a new alarm in the same days. The arbiter is both days labelled `spike`; the arbiter with BOCPD inside is one of the two days labelled `regime`.

| Error | Graph: spike | Graph: regime | Graph: no episode | BOCPD alone: alarm | Arbiter alone: spike | Arbiter with BOCPD: regime |
|---|---|---|---|---|---|---|
| +2 % | 14 | 1 | 14 | 0 | 5 | 0 |
| +5 % | 20 | 6 | 3 | 19 | 24 | 19 |
| +10 % | 21 | 7 | 1 | 28 | 29 | 28 |

**A change of volatility from 0.01 to 0.03 at sample 500**, 50 streams of 1,000 returns.

| | Seen within 100 samples | Median delay | False changes in the calm part, per stream |
|---|---|---|---|
| Graph, verdict `regime` | 43 / 50 | 7 | 0.48 |
| BOCPD alone | 47 / 50 | 2 | 0.04 |
| Arbiter alone | 0 / 50 | none | 0.00 |

The graph also opens 8.04 episodes per stream in the calm part that it closes as `spike`: the outlier scorer flags about one return in 60 in those 480 returns, and each flag starts an episode.

**Cost.** On 12,000 calm returns one call takes 4.1 ms median and 7.0 ms for the 99th percentile. The run length distribution of the drift detector keeps 253 entries, so the memory does not grow. The raw value out equals the raw value in in every call.

What the numbers say, without rounding in its favour:

- Against BOCPD alone, the graph is much better on wrong prints, 7 `regime` against 28 alarms at +10 %. It is later (7 samples against 2) and it raises more false regimes in calm data (0.48 per stream against 0.04).
- Against the arbiter alone, the graph sees a change of volatility, 43 streams against none. On wrong prints it is not better: 21 `spike` against 29 for the arbiter, and it adds the 8 `spike` episodes per stream in calm data.
- No tool is best on everything. The graph is the one that answers both questions with one object. It does not win on every measure over each tool alone, and the rule of the design, "better than both on at least one measure without worsening the others", does not hold in the strict sense.

## Details

### References

- Adams, R. P. and MacKay, D. J. C. (2007). *Bayesian Online Changepoint Detection.* arXiv:0710.3742. Used by the drift opinion; see the [Regime](regime.md) page.
- Hampel, F. R. (1974). The influence curve and its role in robust estimation. JASA 69(346), 383-393. The outlier scorer. The constant 1.4826 of the decision rule is the one of this scorer.

### Choices stated explicitly

- The decision rule is not from a paper. After an alarm of the drift opinion or of the anomaly opinion, the graph waits `k = 5` samples. With `z = (x - median) / (1.4826 MAD)` computed on the 60 returns before the episode, it says `regime` if the median of `|z|` over the 5 samples after the first is above `c = 1.5`, and `spike` otherwise. The median, not the mean, so that the return that undoes a wrong print does not move it. `k`, `c` and the 60 are choices of this implementation, taken from measures on the drift alarm alone (a change of volatility seen in 37 of 50 streams, a wrong print of 10 % called a regime in 6 of 29 days); the rule is an object, `MedianZRule`, and can be replaced.
- An episode starts at the first sample where the drift opinion or the anomaly opinion is 1 and no episode is open. The anomaly opinion as a second start is the choice that the first measure did not cover, and the tables above show its cost: 8 `spike` episodes per calm stream, and 43 changes seen with 0.48 false regimes per stream, against 37 and 0.00 when the episode starts on the drift alarm alone.
- A `regime` is a new normal, not a state that lasts: after the verdict the labels go back to `clean` until a new episode starts. A decrease of volatility is not seen by any tool measured here.
- The first 20 returns set the prior of the drift detector (`prior_samples = 20`), so the unit of the data does not matter. An episode with fewer than 20 returns before it gives `unknown`.
- All the inputs of one call are one sample. The graph does not align signals that arrive at different times.
- The 29 positions are every 40 days from day 60 of the fixture; the three sizes and the 15-day window are choices of this page.
- The provenance log of the graph is off by default, because it grows with every call; `OrcaGraph(provenance=True)` keeps it.
