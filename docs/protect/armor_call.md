# Call: arm an algorithm

`Armor().arm(thing)` takes an algorithm of the library and gives you back an [Orca](orca.md) that has it among its opinions. The algorithm is yours to choose: what it is and how it works is told in its own section, and this page is only about the call.

## Gamestory

London, deep night. The young detective has an Orca on his side that watches the street and gives each passer-by a label. One day a new specialist joins the team: a man who counts coins, a woman who knows the limits of the city. The detective does not ask them to change how they work. He gives each one a badge with a name, and from then on, every time Orca looks at a passer-by, the specialists say what they see, each under its own name, and Orca puts it all in one label.

`arm` is the badge: it does not change the algorithm, it gives it a place and a name in Orca.

## A first example: one algorithm, one name

Here the algorithm is a `HampelScorer` with a window of 5, named `hampel`, on a series of 300 numbers with one value at 12 where all the others stay near 0.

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

At sample 200 the opinion `hampel` gives a score of 9.1 and raises its flag. The label is `deviating` and not yet `spike`, because Orca waits 5 more samples before it names the episode.

## 1. The call

```
arm(thing, name=None, orca=None, **options) -> Orca
```

- `thing` is what you arm.
- `name` is the name under which the algorithm is read. If you leave it out, `arm` gives one.
- `orca` is a dict of the options of the `Orca` that is built, for example `{"pressure": False}`. The keys `limits` and `opinions` are set by `arm` itself, and passing them is an error.
- `options` go to the algorithm that is armed.

## 2. Arm more than one

Each call of `arm` adds to what the earlier calls armed and returns a new `Orca` with everything armed so far.

```python
from dense_armor import Armor
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.online.anomaly.filters import HampelScorer

a = Armor()
a.arm(HampelScorer(radius=5), name="hampel")
orca = a.arm(BandGuard(-5.0, 5.0))
print(sorted(orca.update(0.0)))
```

Arm everything before the first `update`: the `Orca` returned by an earlier call is not the one that has the later ones.

## 3. A wrong call

```python
from dense_armor import Armor
from dense_armor.core.online.anomaly.filters import HampelScorer

try:
    Armor().arm(HampelScorer(radius=5), orca={"limits": 1})
except ValueError as e:
    print(e)
```

```
arm sets ['limits'] itself: do not pass them in orca
```

## API reference

::: dense_armor.armor.Armor
    options:
      members:
        - arm

---

## Details

`arm` returns a new `Orca` each time. The measure on the index of Armor, [Armor](armor.md), is on a series of returns.

**See also**: [Kinds](armor_kinds.md) — what `arm` accepts.
