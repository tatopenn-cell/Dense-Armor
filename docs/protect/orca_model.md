# Model: Protecting a Tensor-to-Tensor Model

![Two surfaces: the absolute error of the output of a model that doubles the input, for 4 rows of 200 samples with one corrupted value at (0, 50). Without Orca the error is a tower of 1996 at that point. With Orca it is flat, below 0.07.](../assets/orca/model_3d.png)

Orca can wrap any tensor-to-tensor callable, such as a neural network, a compiled JAX function or a signal transformation, so that the model does not process a corrupted input. Through `protect_and_forward`, Orca reads the input batch, gives the model a copy in which the proposals of the graph are in place of the spikes, runs the model, reads its response, and keeps the verdicts of the graph for both sides.

## 1. A model that doubles the input (`protect_and_forward`)

A batch of 4 noisy sine waves of length 200, with a corrupted reading (999.0) at `(0, 50)`, passed through a model that doubles its input.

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
(4, 200) 1.9358 999.0 (50, 'spike')
```

- **The model does not see 999.0.** Its output at `(0, 50)` is 1.9358, next to twice the clean sine value, 2.0031, and your array `x` is still 999.0.
- **`x_reference`** is a clean baseline of the same shape as `x`. Without it, Orca estimates the baseline from each row of `x`: the output at `(0, 50)` is then 1.6483.
- **Input and output diagnostics.** `g.episodes_in_[0]` is what the graph saw in the first row of the raw input. After the call, `labels_in_`, `proposed_in_` and `episodes_in_` are about the raw input, and `labels_out_`, `proposed_out_` and `episodes_out_` about the output of the model, one list for each row.

![The output of the model on the first row, next to twice the clean reference.](../assets/orca/model_series.png)

The dashed line is the output of the model after Orca. It follows twice the clean reference, and at sample 50 (the pink point) it does not jump to 2 × 999.

## 2. Two positions: `input=` and `output=`

`protect_and_forward` has a position before the model and one after it. Each is an `Orca`, and it takes what `Armor().arm(...)` returns, so the algorithms that you arm there are the ones that read the tensor that goes in and the one that comes out.

```python
import numpy as np
from dense_armor import Armor
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca import Orca
from dense_armor.core.online.anomaly.filters import HampelScorer

rng = np.random.default_rng(0)
ref = np.sin(np.linspace(0, 6, 200))[None, :] + 0.01 * rng.standard_normal((4, 200))
x = ref.copy()
x[0, 50] = 999.0
orca_in = Armor().arm(HampelScorer(radius=5), name="hampel")
orca_out = Armor().arm(BandGuard(-3.0, 3.0))
g = Orca(min_free_ram_percentage=0.05)
y = g.protect_and_forward(lambda z: 2.0 * z, x, x_reference=ref, input=orca_in, output=orca_out)
print(round(float(y[0, 50]), 4), g.episodes_in_[0][0], g.labels_out_[0][50])
```

```
1.9358 (50, 'spike') clean
```

- `input=` and `output=` take an `Orca`, an algorithm (it is armed with `Armor().arm`), or nothing: the position then uses the `Orca` on which you call the method.
- What passes a position is chosen by the `Orca` that holds it, with its algorithms, its `rule` and its `limits`. If it proposes a value for a sample, such as the median of the baseline for a spike, that value is in place of the sample where the episode began; every other sample keeps its raw value.
- On the input side a value that is not finite is the median of the 10 samples before it, and its label is `unknown`.
- With `output=` the response of the model goes through that position. Without it the response is checked as before (`use_output_guard`), and `labels_out_` is read by the `Orca` of the call.

## 3. What the options of the position change

The same call, with the `Orca` of the input position changed. The model is called twice in a call with `x_reference`; the column "The model receives" is about the first call, the one on the input.

| `input=` | First episode of row 0 | Label at `(0, 50)` | The model receives | Output at `(0, 50)` |
|---|---|---|---|---|
| this graph | `(50, 'spike')` | `deviating` | 0.6782 | 1.9358 |
| `Orca(rule=MedianZRule(c=0.3))` | `(50, 'regime')` | `deviating` | 999.0 | 209.79 |
| `Orca(rule=MedianZRule(c=6.0))` | `(50, 'spike')` | `deviating` | 0.6782 | 1.9358 |
| `Orca(limits=BandGuard(-5.0, 5.0))` | `(50, 'spike')` | `limit` | 0.6782 | 1.9358 |

With `c = 0.3` the graph of the position calls the episode a `regime`: it proposes no value, so the model receives the raw 999.0 and returns 1998, and the output of the call is 209.79. With a band of -5 to 5 the sample is labelled `limit` in `labels_in_`, and since the graph still calls the episode a `spike` its proposal is in place of the value. A limit that is violated is labelled, and it does not by itself stop or change the value.

## 4. The memory

`min_free_ram_percentage` is the share of free memory under which the memory guard stops with a `MemoryPressureError`, instead of letting the process run out of memory a few chunks later.

## API reference

::: dense_armor.core.graph.orca.Orca.protect_and_forward

---

## Details

Every number is one seeded batch: it shows what the options do there, not a general rate. The table comes from running the call of section 1 with each option.

**See also**: [Orca](orca/index.md). [Choose](orca_choose.md). [Limit](orca_limit.md). [Armor](armor/index.md): a model is not armed with `arm`, it goes to `protect_and_forward`.
