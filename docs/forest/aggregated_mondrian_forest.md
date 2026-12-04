# AggregatedMondrianForest: average every depth

## A first example: the risk of a loan from a credit score

A bank rates each applicant with a credit score between 0 and 1. Below 0.4 the risk index of the loan is 0.8, above it 0.3, and every observed index carries a noise of 0.15. The forest sees 500 applicants, one at a time, and is then asked the index for six scores. The first line is the answer of the forest, the weighted average of every depth of its trees; the second is what the deepest leaf alone says.

```python
import numpy as np
from dense_armor.core.online.forest import AggregatedMondrianForestRegressor

rng = np.random.default_rng(0)
f = AggregatedMondrianForestRegressor(n_trees=10, seed=0)
for _ in range(500):
    score = float(rng.random())
    risk = 0.8 if score < 0.4 else 0.3
    f.learn_one({"score": score}, risk + float(rng.normal(0, 0.15)))
scores = (0.1, 0.2, 0.39, 0.41, 0.6, 0.9)
print([round(f.predict_one({"score": s}), 2) for s in scores])
print([round(f.predict_unaggregated_one({"score": s}), 2) for s in scores])
```

```
[0.67, 0.65, 0.52, 0.5, 0.37, 0.36]
[0.74, 0.74, 0.99, 0.2, 0.16, 0.18]
```

The true indices are 0.8 for the first three scores and 0.3 for the last three. The answer of the forest is smooth: it is high for low scores and low for high ones, and it spreads the step over the neighbourhood of 0.4 instead of cutting it. The leaf alone repeats the one score it holds, noise included: it answers 0.99 at 0.39, where the index is 0.8, and 0.16 at 0.6, where it is 0.3.

## How it works

A tree has to decide how deep to go. A deep tree follows the data closely but memorises noise; a shallow one is steady but misses detail. `AggregatedMondrianForestClassifier` and `AggregatedMondrianForestRegressor` follow Mourtada, Gaiffas and Scornet and skip the decision: the answer is the average of the predictions of every pruning of the tree, each pruning weighted by how well it has predicted up to now. A pruning that has been predicting well counts more; a poor one fades.

There are exponentially many prunings, so the average sounds impossible. The paper shows that with a simple prior, a pruning with `n` nodes starting at weight `2^-n`, the whole sum can be kept as two numbers per node and read along a single path from the leaf to the root. The library implements exactly that, so a prediction costs one walk up the tree.

The library already has a Mondrian forest. It smooths each tree with a fixed prior over where a path leaves the tree, so a node weighs the same whatever it has predicted. The aggregated forest replaces that fixed prior with weights learned from the loss of every node.

```python
from dense_armor.core.online.forest import AggregatedMondrianForestRegressor

f = AggregatedMondrianForestRegressor(n_trees=10, seed=0)
for i in range(200):
    x = (i % 20) / 19.0
    f.learn_one({"x": x}, 1.0 if x > 0.5 else -1.0)
print(round(f.predict_one({"x": 0.9}), 2), round(f.predict_one({"x": 0.1}), 2))
```

```
0.94 -0.94
```

The target is -1 on the left half and +1 on the right half; the forest answers 0.94 and -0.94 at `x = 0.9` and `x = 0.1`.

### Where the trees cut

By default each node of a tree keeps the range of the samples that went through it. A sample outside that range may insert a new split there, with a chance that grows with the distance from the range, and the ranges widen with the stream. No interval is assumed for the features: they can be standardised, negative, or grow in scale while the stream runs, and no value is clipped. This is the restricted partition of Section 4 of the paper.

With `low` and `high` given, the trees cut the fixed box `[low, high]` on every feature, whatever the data, and a value outside the box is clipped to it. This is the version of Section 2, the one the bounds below are proved for.

### What the weighting does

The next figure uses a noisy curve. The red line is what the leaf alone predicts, which is the prediction of the deepest tree. The blue line is the weighted average of all prunings.

![A noisy curve, the leaf prediction and the aggregated prediction](../assets/forest/aggregation.png)

The leaf follows every wiggle of the noise. The aggregated line is smooth and follows the curve, at the cost of flattening the peaks: the average also includes shallow prunings, which predict the middle of a broad region. With a larger `step` the weights lean harder on the best pruning, and `predict_unaggregated_one` returns the leaf prediction for comparison.

### What the paper guarantees

The paper bounds how much worse the aggregate can be than any single pruning. The bounds are those of the fixed box, with `low` and `high` given; for the default partition the paper states none. For the quadratic loss and targets in `[-B, B]`, with `step = 1 / (8 B^2)`, the loss of the forest exceeds that of any pruning `T` by at most `4 B^2 (|T| + 1) log n`; for classification with the logarithmic loss and `step = 1`, by at most `|T| log 2 + (|T| + 1)(K - 1)/4 * log(4n)`. Against the smallest pruning, the root alone, the bound is just `log 2 / step`.

![Loss of the forest minus loss of the root alone, on two kinds of targets](../assets/forest/regret.png)

On the left the targets are independent of `x`, so the root is the best answer, and the forest stays within a fraction of a unit of it, far below the bound of 5.5. On the right the targets follow a curve of `x`, the aggregate beats the root by more and more, and after 600 samples the difference is between -180 and -225. The bound only limits the damage; it says nothing about how much better the forest can be.

## The parameters

| Parameter | Meaning | Classifier | Regressor |
|---|---|---|---|
| `n_trees` | number of trees | 10 | 10 |
| `step` | learning rate `eta` of the exponential weights | 1.0 | 0.125 |
| `dirichlet` | symmetric Dirichlet parameter of the forecaster of a node (classifier only) | 0.5 | |
| `low`, `high` | `None`: each node keeps the range of its samples; two numbers: the fixed box that the trees cut | `None` | `None` |
| `classes` | the label set, when known (classifier only); `None` grows it with the stream | `None` | |
| `seed` | seed of the partitions | `None` | `None` |
| `feature_keys` | names of the features; `None` takes the sorted keys of the first sample | `None` | `None` |
| `max_nodes` | largest number of nodes of one tree; `None` lifts the limit | 10000 | 10000 |

## API reference

::: dense_armor.core.online.forest.amf

---

## Details

The references, the choices the paper does not fix, the checks, the cost and the memory of the forests are in the Details of [Streaming forests](index.md#details).
