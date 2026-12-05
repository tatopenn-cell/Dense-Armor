# PerCoordinateFTRL

A model that learns from sparse data, such as the words of a text or the identifiers of an advertisement, sees some features all the time and others once in a while. `PerCoordinateFTRL` gives every feature its own learning rate, so a rare one still learns fast when it finally shows up.

## 1. One step

The optimizer is given the weights and the gradient, and returns the new weights.

```python
import numpy as np
from dense_armor.core.online.optim import PerCoordinateFTRL

opt = PerCoordinateFTRL(alpha=1.0, beta=1.0)
w = opt.step(np.zeros(2), np.array([1.0, 0.0]))
print(w)
```

```
[-0.5  0. ]
```

The first weight moved by `alpha / (beta + 1)`, one half. The second had no gradient and did not move.

## 2. In a factorization machine

A factorization machine learns how pairs of features act together. Here the label is 1 when `a` and `b` have the same sign, which neither tells alone.

```python
import numpy as np
from dense_armor.core.online.facto import FMClassifier
from dense_armor.core.online.optim import PerCoordinateFTRL

fm = FMClassifier(PerCoordinateFTRL(alpha=0.1), k=4, seed=0)
rng = np.random.default_rng(0)
for _ in range(2000):
    a, b = rng.choice([-1.0, 1.0], 2)
    fm.learn_one({"a": a, "b": b}, int(a == b))
for b in (1.0, -1.0):
    print(round(fm.predict_proba_one({"a": 1.0, "b": b})[1], 3))
```

```
0.999
0.001
```

**With a factorization machine keep `l1=0`** and regularize with the `l2` of this optimizer. The `l2` of the model is another penalty, on every weight, and gives up the sparse path.

## 3. The parameters

| parameter | what it does | default |
|---|---|---|
| `alpha` | size of the step | 0.1 |
| `beta` | added to the square root of the past squared gradients; it tames the first steps | 1.0 |
| `l1` | sets to exactly 0 the weights with little evidence | 0.0 |
| `l2` | pulls the weights toward 0 | 0.0 |

## Details

### The update

Algorithm 1 of McMahan and others (2013). For each coordinate two numbers are kept, `z` and `n`, both 0 at the start. For a gradient `g` taken at the weight `w`:

    sigma = (sqrt(n + g^2) - sqrt(n)) / alpha
    z     = z + g - sigma * w
    n     = n + g^2
    w     = 0                                                        if |z| <= l1
    w     = -(z - sign(z) * l1) / ((beta + sqrt(n)) / alpha + l2)    otherwise

With `l1 = l2 = 0` and weights that start at 0, the weights are those of gradient descent with the rate `alpha / (beta + sqrt(sum of g^2))`.

### Against FTRLProximal

[`FTRLProximal`](ftrl.md) has one rate, `alpha / t^beta`, for all the coordinates, and it decays with the number of steps. On the factorization machine above, with `alpha=0.1`, `FTRLProximal` did not learn the pair in 2000 samples, and did with `alpha=0.5`.

### L1 and the factors

The paper treats weights that start at 0; the factors of a factorization machine do not. On a case with 24 one-hot features where only a pair decides the label, `l1=0.01` left 83% of the factors at 0, and from `l1=0.05` all of them: with the factors at 0 their gradient is 0 too, and nothing was learned.

### References

McMahan, H. B. and others (2013). Ad click prediction: a view from the trenches. KDD. Algorithm 1 and equation (2).

## API reference

::: dense_armor.core.online.optim.ftrl_per_coordinate.PerCoordinateFTRL
