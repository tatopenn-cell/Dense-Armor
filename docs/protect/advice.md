# AdviceNode: what to do about a verdict

[Orca](orca/index.md) says what each sample is: `clean`, `limit`, `deviating`, `spike`, `regime` or `unknown`. It does not clean the stream. `AdviceNode` is the next step: for each verdict it proposes what to do, in three more channels of the answer, `advice`, `advice_value` and `advice_reason`. It proposes and never applies. The raw value, the label and the other channels come out as they went in, no node blocks the flow, and a node that cannot answer gives `None`.

| Verdict | Advice | `advice_value` |
|---|---|---|
| `spike` | `replace` | the proposed value |
| `regime` | `adapt`, and the targets of the node are fired once | none |
| `limit` | the answer of a handler: `reject` or `safe_command` | the safe command, if any |

## 1. A spike: replace it, or not

```python
from dense_armor.core.graph.advice import AdviceNode, advice_of
from dense_armor.core.graph.orca import Orca
from pipelines.finance import orca_finance as og

c = og.load_closes(og.GSPC)
x = og.returns_of(og.with_wrong_print(c, 600, 0.10))
g = Orca(advice=AdviceNode())
for i, v in enumerate(x[:606]):
    out = g.update(float(v))
    if i in (599, 604, 605):
        print(i, g.last["label"], advice_of(out), round(float(out["advice_value"]), 4))
```

```
599 deviating none nan
604 spike replace 0.0017
605 clean none nan
```

The close of day 600 of the S&P 500 fixture was multiplied by 1.10. The graph waits five samples, and at 604 it says `spike`, so the advice is `replace` and the value is 0.0017, the median of the 60 returns before. The raw return is still in the field `raw`: you decide.

## 2. A change of regime: tell a model to adapt

A `regime` verdict can make a model adapt. `DriftAdaptiveClassifier` starts a background copy when its detector fires, and it has no other way in. `ExternalDrift` is a detector that the graph fires: give it to the classifier as its `detector`, and to the node as a target.

```python
from dense_armor.core.graph.advice import AdviceNode, ExternalDrift, advice_of
from dense_armor.core.graph.orca import Orca
from pipelines.finance.regime import synthetic_two_regime

xs, _ = synthetic_two_regime(n=700, seed=0, change_at=500, vol_low=0.01, vol_high=0.1)
det = ExternalDrift()
g = Orca(advice=AdviceNode(targets=[det]))
for i, v in enumerate(xs):
    if advice_of(g.update(float(v))) == "adapt":
        print(i, det.n_fired_)
```

```
505 1
```

The volatility goes from 0.01 to 0.1 at sample 500. The verdict `regime` comes at 505, the advice is `adapt`, the detector is fired once, and a classifier that has it reads `drift_detected` at its next sample.

The same, measured. A `DriftAdaptiveClassifier` on one feature and two classes, the means of the classes move at sample 1,000 by 3 or by 6 (the model's boundary then calls everything class 1), and one bad value, `a = 20`, is at sample 500. Three setups, 10 seeds each: no adaptation; its own detector, `CUSUMDriftDetector` with the settings of the classifier's docstring; and `ExternalDrift` fired by the graph.

| Shift | Setup | Accuracy, first 100 samples after the drift | Next 200 | Seeds that adapted | Median samples to adapt | Copy started before the drift |
|---|---|---|---|---|---|---|
| 3 | no adaptation | 0.46 | 0.70 | 0 / 10 | none | 0 / 10 |
| 3 | own detector | 0.53 | 0.84 | 7 / 10 | 79 | 10 / 10 |
| 3 | graph | 0.57 | 0.84 | 5 / 10 | 8 | 0 / 10 |
| 6 | no adaptation | 0.44 | 0.52 | 0 / 10 | none | 0 / 10 |
| 6 | own detector | 0.50 | 0.69 | 7 / 10 | 187 | 10 / 10 |
| 6 | graph | 0.67 | 0.99 | 10 / 10 | 5 | 0 / 10 |

What the table says:

- With the graph the copy starts a few samples after the drift, and never before it. With its own detector the copy starts before the drift in all 10 seeds, in 3 of them on the bad value at 500, and after it in 7, much later.
- With the shift of 3 the graph adapts in 5 seeds out of 10. In the others it called the change a `spike`: the rule of the graph, `c = 1.5`, was chosen on daily returns, and here the baseline has two classes, so the shift is not large enough for it. With the shift of 6 it adapts in all 10. The rule was not tuned on this stream.
- The model learns on its own: 300 samples after the drift all the setups are above 0.95. The gain is in the first 300 samples.

## 3. A limit: reject an order, or command a safe velocity

The handlers of `limit` read a `context`, a dict given to the node apart from the stream. `pretrade_advice` can also read the order from the stream, with no context: see section 6 of [Orca on finance](../finance/orca_finance.md). It can be a callable that returns a dict, called at every sample, or it can be set between samples with `node.context = {...}`.

```python
from dense_armor.core.finance.pretrade import PreTradeChecker
from dense_armor.core.graph.advice import AdviceNode, advice_of, pretrade_advice, reason_of
from dense_armor.core.graph.decision import LABELS
from dense_armor.roles import Signal

chk = PreTradeChecker(max_notional=1e6, max_size=100, price_band=0.05,
                      max_orders=5, window_s=1.0, duplicate_window_s=1.0)
order = {"account": "a", "side": "buy", "size": 10, "price": 120.0, "ref_price": 100.0, "t": 1.0}
node = AdviceNode(limit=pretrade_advice(chk), context={"order": order})
names = ["raw", "label", "proposed", "provisional", "since"]
lim = Signal([0.01, float(LABELS.index("limit")), float("nan"), 0.0, 0.0], names=names, units=[""] * 5)
out = node(lim)
print(advice_of(out), reason_of(out), chk.open_notional("a"))
```

```
reject price_band 0.0
```

The order is 20 % above the reference price, and the checker allows 5 %. The advice is `reject` and the reason is the one of the checker, `price_band`. The checker is not changed: an approved order uses up the limits of the checker (the open notional, the rate, the duplicates), so the node asks a **copy** of it, and the open notional stays 0. An order that cannot be checked, a size that is not positive, a price that is not finite, a `t` that goes back, gives `reject` with the reason `invalid`, and never an error.

For a robot, `cbf_advice()` calls `cbf_safety_filter_live` with the `x`, `u_des`, `dt`, `obstacle` and `safe_dist` of the context, and the advice is `safe_command`:

```python
from dense_armor.core.graph.advice import AdviceNode, advice_of, cbf_advice, reason_of
from dense_armor.core.graph.decision import LABELS
from dense_armor.roles import Signal

names = ["raw", "label", "proposed", "provisional", "since"]
lim = Signal([0.01, float(LABELS.index("limit")), float("nan"), 0.0, 0.0], names=names, units=[""] * 5)
ctx = {"x": 0.9, "u_des": 1.0, "dt": 0.01, "obstacle": 1.0, "safe_dist": 0.2}
out = AdviceNode(limit=cbf_advice(), context=ctx)(lim)
print(advice_of(out), reason_of(out), round(float(out["advice_value"]), 4))
```

```
safe_command cbf -0.1482
```

The joint is 0.1 from the obstacle and the safe distance is 0.2, so the wish to go on at 1.0 becomes a velocity of -0.1482. The command is a proposal: the controller applies it, or not. A context without those keys gives no advice.

## Details

### Choices stated explicitly

- The codes of `advice` and `advice_reason` are the positions in `ADVICE` and `REASONS` of `dense_armor.core.graph.advice`; `advice_of` and `reason_of` give the text.
- `adapt` is given once, at the sample of the verdict. A model that adapts on a drift reads `ExternalDrift` at its next sample.
- `DriftAwareResidualDynamicsLearner` is not a target: its drift trigger is inside it and it can be set only by a private method; its own docstring does not recommend it.
- The measure of section 2 is one synthetic stream, with 10 seeds and two sizes of shift, and the setups were chosen by this page. It shows that the wiring works and what it does on this stream, not a general rate.
- `PreTradeChecker` and `cbf_safety_filter_live` are not changed by this page.
