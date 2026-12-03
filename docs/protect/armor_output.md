# Output: what comes out

Every sample that goes through the `Orca` returned by `arm` comes out as an answer with the fields of Orca, and with two more for each algorithm that you armed: its score and its flag, under the name that you chose.

## 1. A score and a flag

The same series as in [Call](armor_call.md): one value at 12 where all the others stay near 0, and a `HampelScorer` named `hampel`.

```python
import numpy as np
from dense_armor import Armor
from dense_armor.core.online.anomaly.filters import HampelScorer

x = np.random.default_rng(0).normal(0, 1, 300)
x[200] = 12.0
orca = Armor().arm(HampelScorer(radius=5), name="hampel")
for v in x[:201]:
    out = orca.update(float(v))
print(sorted(out))
```

```
['anomaly_flag', 'anomaly_score', 'drift_flag', 'drift_score', 'hampel_flag', 'hampel_score', 'label', 'pressure_flag', 'pressure_score', 'proposed', 'provisional', 'raw', 'since']
```

`hampel_score` and `hampel_flag` are the opinion of the armed algorithm: how far the sample is, and whether it crosses its threshold. `label` is the decision that Orca takes from all the opinions, `raw` is the value that you gave, untouched, and `proposed` is the value that Orca suggests when it has a verdict. The others are the opinions that every Orca has.

## 2. Who said what

`orca.last["opinions"]` gives, for the last sample, the flag of each opinion.

```python
print(orca.last["label"], orca.last["opinions"])
```

```
deviating {'anomaly': True, 'drift': True, 'pressure': True, 'hampel': True}
```

At 200 four opinions raise their flag, and the label is `deviating`: Orca waits 5 samples before it says `spike` or `regime`.

---

**See also**: [Armor](armor/index.md). [Label](orca_label.md) — the verdicts. [Kinds](armor_kinds.md).
