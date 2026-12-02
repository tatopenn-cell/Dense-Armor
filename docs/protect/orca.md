# Orca

Orca is the orchestrator of the library. Each tool says what it sees in a sample: a robust outlier scorer, a changepoint detector, the pressure valve, a limit that you give. Orca puts the opinions together with a graph, gives one label for the sample, and proposes what to do about it. It reads a stream one sample at a time or a whole series, and it never changes your data: the raw value comes out as it went in.

Every sample gets one of six labels:

| Label | Meaning |
|---|---|
| `clean` | nothing to say |
| `deviating` | far from the others, the verdict comes 5 samples later |
| `spike` | one wrong value, then back to normal |
| `regime` | a new normal level |
| `limit` | outside a limit that you gave |
| `unknown` | a value that cannot be read, such as `nan` |

## 1. A first label

A series of 300 numbers around 0, one wrong value (12.0) at sample 200, and a new level (+4) from sample 250.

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

`g.update(v)` takes one sample. `g.episodes` lists the verdicts: the sample where each episode began, and what it was. The wrong value at 200 is a `spike`; the change of level that begins at 250 is a `regime`, seen at 252.

## 2. What comes out of one sample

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

`out` is the answer for the sample, and `g.last` is the same in text. `raw` is the value you gave, untouched. At 200 the label is `deviating`: Orca waits 5 samples before it decides. At 205 it says `spike` and `proposed` is -0.11, the value that would fit at sample 200. Orca does not apply it: you do, or you do not.

## 3. A whole series

The same object reads a series that you already have: one `label` call for each value.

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

## 4. A limit

A limit that you know, here a value that must stay between -5 and 5, is one more opinion.

```python
import numpy as np
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca(limits=BandGuard(-5.0, 5.0))
for v in x[:201]:
    g.update(float(v))
print(g.last["label"], g.last["opinions"])
```

```
limit {'anomaly': True, 'drift': True, 'pressure': True, 'limits': True}
```

`limit` wins over the other labels. `opinions` shows what each tool said: here the four agree.

## 5. A model

`protect_and_forward` is the call of the earlier Orca, and it still does the same: it cleans the input, runs your model, checks the output, and returns the protected output. Now the graph reads the raw input and the output too. Here a batch of 4 sine waves, with one absurd value at `(0, 50)`, and a model that doubles the input.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
ref = np.sin(np.linspace(0, 6, 200))[None, :] + 0.01 * rng.standard_normal((4, 200))
x = ref.copy()
x[0, 50] = 999.0
g = Orca(min_free_ram_percentage=0.05)
y = g.protect_and_forward(lambda z: 2.0 * z, x, x_reference=ref)
print(y.shape, round(float(y[0, 50]), 4), float(x[0, 50]), g.episodes_in_[0][0])
```

```
(4, 200) 1.9813 999.0 (50, 'spike')
```

The model never sees the 999: its output at `(0, 50)` is 1.9813, next to twice the clean value, and `x` is still 999.0 in your array. `ref` is a clean reference of the same shape; without it Orca estimates a baseline from the series itself. `g.episodes_in_[0]` is what the graph saw in the first row of the raw input: a `spike` at sample 50. `labels_in_`, `proposed_in_` and `episodes_in_` are about the raw input, `labels_out_`, `proposed_out_` and `episodes_out_` about the output.

## 6. Several channels

A joint with a velocity `v`, a torque `tau` and a current `cur`. From sample 2000 the current is 1.95 times the torque instead of 1.5: no channel moves by itself, only the relation does.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
v = 0.5 + 0.1 * rng.standard_normal(3000)
tau = 2 * v + 0.05 * rng.standard_normal(3000)
cur = np.where(np.arange(3000) >= 2000, 1.95, 1.5) * tau + 0.05 * rng.standard_normal(3000)
g = Orca(features=["v", "tau", "cur"])
for k in range(3000):
    g.update({"v": float(v[k]), "tau": float(tau[k]), "cur": float(cur[k])})
print([w for _, w in g.episodes])
```

```
['regime']
```

With `features` the sample is a dict, and Orca looks at the channels together. It sees a change of relation that none of the channels shows alone. With several channels there is no corrected value, so `proposed` is `nan`.

## 7. What to do about a verdict

`AdviceNode` adds a proposal to each verdict: `replace` a spike, `adapt` on a regime. `ExternalDrift` is a drift detector that Orca fires, to give to a model that adapts when it fires.

```python
import numpy as np
from dense_armor.core.graph.advice import AdviceNode, ExternalDrift, advice_of
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
x[250:] += 4.0
det = ExternalDrift()
g = Orca(advice=AdviceNode(targets=[det]))
for i, v in enumerate(x):
    out = g.update(float(v))
    if advice_of(out) != "none":
        print(i, advice_of(out), round(float(out["advice_value"]), 2), det.n_fired_)
```

```
205 replace -0.11 0
257 adapt nan 1
```

At 205 the proposal is `replace`, with the value -0.11. At 257 the regime is confirmed: the proposal is `adapt`, and `det` has been fired once. The advice is a proposal: Orca never applies it.

## 8. An order flow

An order is a sample with `size`, `price`, `ref_price`, `t` and `side` (positive is a buy). `PreTradeChecker` is the limit; `PretradeGuard` asks it on a copy, so the checker keeps its state.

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
```

```
clean none -
limit reject price_band
limit reject invalid
unknown reject invalid
```

The second order is 30 % from the reference price: `reject` with the reason of the checker. The third and the fourth make `PreTradeChecker.check` raise `ValueError`; Orca turns it into `reject` with the reason `invalid`, and the flow goes on. The fourth is `unknown` for the decision, and it is rejected all the same.

## 9. A command for a robot

A joint is asked to move at `u_des = 1.0` toward an obstacle at 1.0. The limit is the distance: from `x = 0.8` on, the proposal is a velocity that keeps the joint away.

```python
from dense_armor.core.graph.advice import AdviceNode, advice_of, cbf_advice
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca

ctx = {"dt": 0.01, "obstacle": 1.0, "safe_dist": 0.2}
g = Orca(feature="x", limits=BandGuard(upper=0.8, feature="x"),
         advice=AdviceNode(limit=cbf_advice(), context=ctx))
for x in (0.5, 0.79, 0.85, 0.95):
    out = g.update({"x": x, "u_des": 1.0})
    print(x, g.last["label"], advice_of(out), round(float(out["advice_value"]), 3))
```

```
0.5 clean none nan
0.79 clean none nan
0.85 limit safe_command -0.058
0.95 limit safe_command -0.361
```

Below 0.8 there is no advice. Above it, `safe_command` is the velocity to command, negative here, more as the joint gets closer. The caller commands it, or not.

## 10. The pressure valve

One of the opinions is the pressure valve. It takes four robust estimates of the local centre (mean and standard deviation, sigma clipping, median and IQR, median and MAD), each with its own scale, and combines them with the weights that give the smallest variance when the weights add to 1. The Lagrange multiplier gives `w_k = (1 / s_k²) / Σ_j (1 / s_j²)`: an estimate with a large scale weighs less. The pressure of a sample is its distance from the combined centre in combined scales.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 300)
x[200] = 12.0
g = Orca()
for i, v in enumerate(x[:201]):
    out = g.update(float(v))
print(round(float(out["pressure_score"]), 1), float(out["pressure_flag"]))
```

```
21.6 1.0
```

At sample 200 the pressure is 21.6, and the flag is 1 because it is above 8.0, the threshold of the valve. The answer of every sample has `pressure_score` and `pressure_flag`, next to the ones of the other opinions. `Orca(pressure=False)` leaves the valve out and saves about 7 ms for a sample.

## 11. The Arbiter, as a function of Orca

The Arbiter decides on the length of a deviation: a short run is a `spike`, a long one that settles on a new level is a `regime`. It is a function of `Orca`: `classify_segments` and `route_and_correct` are the Arbiter's own, and the question "does this point deviate?" is answered by all the opinions of the graph, not by one detector.

```python
import numpy as np
from dense_armor.core.graph.orca import Orca

rng = np.random.default_rng(0)
x = 120.0 + rng.normal(0, 0.5, 300)
x[150:153] = 0.0
x[250:] = 140.0
lab, dev, unc = Orca().classify_segments(x)
print([int(i) for i in np.flatnonzero(lab == "spike") if 148 <= i <= 154], [int(i) for i in np.flatnonzero(lab == "regime")][:3])
```

```
[150, 151, 152] [250, 251, 252]
```

Three samples that fall to 0 and come back are a `spike`, and the jump from 120 to 140 that stays is a `regime`. `unc` is the uncertainty of each label, from 0 to 1: how close the length of the run is to the longest spike. `route_and_correct` gives the series with the spikes replaced and the rest raw:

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

## API reference

::: dense_armor.core.graph.orca

---

## Details

### Measures

The measures of Orca on wrong prints and on changes of volatility are on the page [Orca on finance](../finance/orca_finance.md); on a robot joint, on several channels, on a command and on an adaptive model, on [Orca on a robot](orca_robot.md).

### Choices stated explicitly

- The labels, the six of the table above, are the positions in `LABELS` of `dense_armor.core.graph.decision`.
- The default tools are `HampelScorer(radius=10)` for the anomaly opinion and `BayesianOnlineChangepoint(lam=252, max_run_length=252, prior_samples=20)` for the drift opinion, chosen on daily returns of the finance page. The rule of the verdict (`k = 5`, `c = 1.5`, a baseline of 60 samples) is a choice of this implementation.
- An episode begins on the alarm of the drift opinion; `start_on=("drift", "anomaly")` lets the anomaly opinion begin one too.
- Orca is not for a tight control loop: at 1 kHz a sample has 1 ms, and one sample costs more than that. Use it on the stream beside the loop, or on a slower one, and keep the commands of the loop themselves in the functions that bound them.
- One sample costs 11 ms in the median and 19 ms at the 99th percentile with the pressure valve, and 4 ms and 7 ms without it (`Orca(pressure=False)`), measured on 600 samples of noise on this host.
- A price that is `nan`, or any value that cannot be read, is `unknown`, never an error.
- Without `JAX_ENABLE_X64`, the samples are float32, and `PreTradeChecker` compares the price of a repeated order exactly, so a `duplicate` is not seen: use float64 for an order flow.
