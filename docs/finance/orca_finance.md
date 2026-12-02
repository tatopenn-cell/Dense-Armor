# Orca: one label for each sample

A price series has wrong prints, real shocks and changes of regime, and they look the same on the day they happen: a large move. A wrong print is one bad number that the next day undoes. A change of regime is a new level of volatility that stays. Cleaning the series before looking, for example by cutting every large move, destroys the second case to remove the first.

`Orca` does not clean. It connects the tools of the library through a graph: a robust outlier scorer, the Bayesian online changepoint detector and, if you want, a limit each give an opinion on the sample, and a decision node reads the raw sample and the opinions together. The raw value comes out as it went in. The answer is a label, and the correction, when there is one, is a field that only you apply.

## 1. Give it samples

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

g = Orca()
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
from pipelines.finance import orca_finance as og

c = og.load_closes(og.GSPC)
x = og.returns_of(og.with_wrong_print(c, 600, 0.10))
g = Orca()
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
g = Orca()
for v in x[:520]:
    g.update(float(v))
print(g.episodes)
```

```
[(501, 'regime')]
```

The stream has 500 returns at volatility 0.01 and then 500 at 0.03. Each pair is the start of an episode and its verdict. The episode starts at 501, one sample after the change, and ends as `regime` five samples later. Not every stream is caught: section 5 counts how many are.

## 4. What is in the answer

```python
out = g.update(0.01)
print(out.names)
```

```
['raw', 'label', 'proposed', 'provisional', 'since', 'anomaly_score', 'anomaly_flag', 'drift_score', 'drift_flag']
```

`label` is an index in `LABELS` of `dense_armor.core.graph.decision`, and `label_of(out)` gives the text: `clean`, `limit`, `deviating`, `spike`, `regime` or `unknown`. Every opinion is in the answer with its score and its flag, so the reason of the label is in the label. The opinions are `anomaly` (a `HampelScorer`), `drift` (a `BayesianOnlineChangepoint`), `pressure` (the pressure valve) and, if you pass it, `limits` (a guard such as `BandGuard`). A limit that is violated gives the label `limit`, whatever the others say.

## 5. How well it does

The tables come from `python -m pipelines.finance.orca_finance`, run from the repository; the variant with the anomaly opinion as a second start was run on a cloud machine with four cores, in about five minutes. The tools alone are measured on the same series.

**A wrong print on the S&P 500 fixture**, planted at 29 days, with three sizes. The graph columns are the verdict of the episode that begins within 15 days of the error and that the series without the error does not have. BOCPD is a new alarm in the same days.

| Error | Graph: spike | Graph: regime | Graph: no episode | BOCPD alone: alarm |
|---|---|---|---|---|
| +2 % | 0 | 0 | 29 | 0 |
| +5 % | 16 | 3 | 10 | 19 |
| +10 % | 22 | 6 | 1 | 28 |

**A change of volatility from 0.01 to 0.03 at sample 500**, 50 streams of 1,000 returns.

| | Seen within 100 samples | Median delay | False changes in the calm part, per stream |
|---|---|---|---|
| Graph, verdict `regime` | 36 / 50 | 7 | 0.00 |
| BOCPD alone | 47 / 50 | 2 | 0.04 |

The graph opens 0.04 episodes per stream in the calm part, all closed as `spike`. On the series of the fixture without an error it opens 3 episodes, all `regime`, at the days 29, 703 and 870.

**With the anomaly opinion as a second start** (`start_on=("drift", "anomaly")`), the outlier scorer opens an episode at every flag, and the tables change as follows.

| | `start_on=("drift",)` | `start_on=("drift", "anomaly")` |
|---|---|---|
| Wrong print +2 %: no episode | 29 of 29 | 14 of 29 |
| Wrong print +10 %: spike / regime / no episode | 22 / 6 / 1 | 21 / 7 / 1 |
| Change of volatility seen | 36 / 50 | 43 / 50 |
| False `regime` in the calm part, per stream | 0.00 | 0.48 |
| `spike` episodes in the calm part, per stream | 0.04 | 8.04 |
| Episodes on the series without an error | 3 | 28 |

The default is the first column: a label of `spike` or `regime` is rare in calm data and it means something. The second column sees 7 more changes of volatility in 50 and labels the small wrong prints, but it opens about 8 episodes in every calm stream. In the first column the outlier scorer is still in the answer (`anomaly_flag`), so a wrong print of 2 % has no verdict but is not hidden.

**Cost.** On 12,000 calm returns one call takes 4.1 ms median and 7.0 ms for the 99th percentile. The run length distribution of the drift detector keeps 253 entries, so the memory does not grow. The raw value out equals the raw value in in every call.

What the numbers say, without rounding in its favour:

- Against BOCPD alone, the graph is much better on wrong prints, 6 `regime` against 28 alarms at +10 %. It is later (7 samples against 2) and it sees fewer changes of volatility (36 streams against 47).
- No tool is best on everything. The graph is the one that answers both questions with one object. It does not win on every measure over each tool alone, and the rule of the design, "better than both on at least one measure without worsening the others", does not hold in the strict sense.

## 6. An order flow

The orders of a trading desk are a stream too, and the limit is `PreTradeChecker`. Each sample is one order, with the channels `size`, `price`, `ref_price`, `t` and `side` (positive is a buy, negative a sell). `PretradeGuard` is the limit opinion: it is true when the checker would refuse the order, asked on a **copy**, so that the checker keeps its limits. `pretrade_advice` reads the same channels from the stream, so no context is given apart from it.

```python
from dense_armor.core.finance.pretrade import PreTradeChecker
from dense_armor.core.graph.advice import AdviceNode, advice_of, pretrade_advice, reason_of
from dense_armor.core.graph.opinion import PretradeGuard
from dense_armor.core.graph.orca import Orca

chk = PreTradeChecker(max_notional=1e6, max_size=100, price_band=0.05,
                      max_orders=5, window_s=1.0, duplicate_window_s=1.0)
g = Orca(feature="price", limits=PretradeGuard(chk),
              advice=AdviceNode(limit=pretrade_advice(chk)))
o = {"size": 10.0, "price": 100.0, "ref_price": 100.0, "t": 1.0, "side": 1.0}
for d in (o, {**o, "t": 2.0, "price": 130.0}, {**o, "t": 3.0, "size": -1.0},
          {**o, "t": 4.0, "price": float("nan")}):
    out = g.update(d)
    print(g.last["label"], advice_of(out), reason_of(out) or "-")
print(chk.open_notional("default"))
```

```
clean none -
limit reject price_band
limit reject invalid
unknown reject invalid
0.0
```

The second order is 30 % from the reference price: `reject`, with the reason of the checker. The third has a size of -1 and the fourth a price that is not a number: `check` raises `ValueError` on both, and the node turns it into `reject` with the reason `invalid`, so nothing stops the flow. The label of the fourth is `unknown`, because the decision cannot read a price that is `nan`; the advice node answers on `unknown` too for this handler. The open notional of the checker is still 0: the advice proposes and never sends. The caller sends the orders that are not rejected, and then the checker has them, so a repeated order is a `duplicate` and a `t` that goes back is `invalid`.

**Measure.** `python -m pipelines.finance.orca_orders`, with `JAX_ENABLE_X64=True`. A flow of 2,030 orders, one in 50 wrong in turn: a price 30 % off, a size of 500, the previous order again, a burst of six orders in a twentieth of a second, a size of -1, a price that is `nan`, a `t` that goes back. The caller sends every order that is not rejected to the checker and releases its notional at once. Three seeds.

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Wrong orders with the advice `reject` | 40 / 40 | 40 / 40 | 40 / 40 |
| Orders where the advice is what `check` says on a copy | 2030 / 2030 | 2030 / 2030 | 2030 / 2030 |
| Orders after which the checker has the state of one that got only the sent orders | 2030 / 2030 | 2030 / 2030 | 2030 / 2030 |
| Median cost of one order, ms | 8.1 | 7.9 | 7.9 |
| 99th percentile, ms | 14.6 | 18.5 | 21.1 |

What the numbers say, and what they do not:

- The agreement with the checker is the test that the wiring is right, not a rate of detection: the guard and the handler ask the checker, so they agree with it by construction. What the table shows is that every kind of wrong order reaches the advice through the stream, and that the advice uses up nothing.
- On 8 or 12 of the 2,030 orders the advice is `replace`, not about the limits: the decision sees a price that is far from the median of the last 60 and proposes it. The order is not rejected.
- The cost, 8 ms, is twice that of the graph on three channels (section 4 of [Orca on a robot joint](../protect/orca_robot.md)): the guard and the handler each copy the checker.
- The stream is read in the precision of `Signal`. Without `JAX_ENABLE_X64` it is float32, and the checker compares the price of a repeated order exactly, so the graph does not see the `duplicate`. Use float64 for an order flow.

## 7. Arm a detector

A detector of the library goes into the graph with `Armor().arm`, and it gives its opinion on every return next to the others. Here a `HampelScorer` with a window of 10, named `hampel`, on the same wrong print.

```python
from dense_armor import Armor
from dense_armor.core.online.anomaly.filters import HampelScorer
from pipelines.finance import orca_finance as og

c = og.load_closes(og.GSPC)
x = og.returns_of(og.with_wrong_print(c, 600, 0.10))
orca = Armor().arm(HampelScorer(radius=10), name="hampel")
for i, v in enumerate(x[:612]):
    out = orca.update(float(v))
    if 598 <= i <= 605:
        print(i, round(float(v), 4), orca.last["label"], round(float(out["hampel_score"]), 1), float(out["hampel_flag"]))
```

```
598 -0.0102 clean 1.7 0.0
599 0.1004 deviating 14.1 1.0
600 -0.0851 deviating 12.0 1.0
601 -0.0065 deviating 0.9 0.0
602 -0.0011 deviating 0.1 0.0
603 0.0111 deviating 1.6 0.0
604 -0.0019 spike 0.2 0.0
605 -0.0029 clean 0.3 0.0
```

The two moves of the wrong print get a score of 14.1 and 12.0 and raise the flag of `hampel`, and the next returns fall back under 2. The label follows the same path as in step 2: `deviating` while the level may be new, `spike` after 5 samples that came back, and the opinion of the detector is in the answer with the name that you chose. On the whole series of 1,253 returns, with this error planted at 29 positions one at a time, Orca armed this way labels a `spike` within a day of the error in 29 cases out of 29, and on the series without an error it labels 45 returns as `spike`, about 3.6 %: each is a proposal that you may refuse.

## Details

### References

- Adams, R. P. and MacKay, D. J. C. (2007). *Bayesian Online Changepoint Detection.* arXiv:0710.3742. Used by the drift opinion; see the [Regime](regime.md) page.
- Hampel, F. R. (1974). The influence curve and its role in robust estimation. JASA 69(346), 383-393. The outlier scorer. The constant 1.4826 of the decision rule is the one of this scorer.

### Choices stated explicitly

- The order flow of section 6 reads the channels `size`, `price`, `ref_price`, `t` and `side` and the account `"default"` (the argument `account` of `PretradeGuard` and `pretrade_advice` changes it); the sign of `side` is the choice of this module, and a side of 0 is `invalid`. `PreTradeChecker` is not changed.
- The decision rule is not from a paper. After an alarm of the drift opinion, the graph waits `k = 5` samples. With `z = (x - median) / (1.4826 MAD)` computed on the 60 returns before the episode, it says `regime` if the median of `|z|` over the 5 samples after the first is above `c = 1.5`, and `spike` otherwise. The median, not the mean, so that the return that undoes a wrong print does not move it. `k`, `c` and the 60 are choices of this implementation, taken from measures on the drift alarm alone (a change of volatility seen in 37 of 50 streams, a wrong print of 10 % called a regime in 6 of 29 days), which is the default start of an episode; the rule is an object, `MedianZRule`, and can be replaced.
- An episode starts at the first sample where the drift opinion is 1 and no episode is open. The default was chosen on the comparison of section 5, in which the anomaly opinion as a second start costs 8 `spike` episodes and 0.48 false `regime` per calm stream. The option `start_on` of `Orca` and `DecisionNode` takes `("drift", "anomaly")` to restore it.
- A `regime` is a new normal, not a state that lasts: after the verdict the labels go back to `clean` until a new episode starts. A decrease of volatility is not seen by any tool measured here.
- The first 20 returns set the prior of the drift detector (`prior_samples = 20`), so the unit of the data does not matter. An episode with fewer than 20 returns before it gives `unknown`.
- All the inputs of one call are one sample. The graph does not align signals that arrive at different times.
- The 29 positions are every 40 days from day 60 of the fixture; the three sizes and the 15-day window are choices of this page.
- The provenance log of the graph is off by default, because it grows with every call; `Orca(provenance=True)` keeps it.
