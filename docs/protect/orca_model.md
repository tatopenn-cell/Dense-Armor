# Model

Orca can stand around a model that goes from tensor to tensor: it reads the input, runs the model, reads the output, and gives back the output of a model that never saw a broken value.

## 1. A model that doubles the input

`protect_and_forward` cleans the input, runs your model, checks the output, and returns the protected output. The graph reads the raw input and the output too. Here a batch of 4 sine waves, with one absurd value at `(0, 50)`, and a model that doubles the input.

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

![The output of the model on the first row, next to twice the clean reference](../assets/orca/model.png)

The blue line is the output of the model after Orca. It follows twice the clean reference, and at sample 50 (the red point) it does not jump to 2 × 999.

## 2. The filter on the output

On the response of the model, `protect_and_forward` calls the filter of the page [Engine](engine.md), which damps what is left of a jump on the output side.

---

**See also**: [Orca](orca.md). [Armor](armor.md) — a model is not armed with `arm`: it goes to `protect_and_forward`.
