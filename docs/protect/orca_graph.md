# OrcaGraph: a robot joint

A joint velocity can jump for two reasons that need opposite answers. A collision is one bad sample: the controller should not follow it. A step is a new level: the controller should follow it. On the day it happens, both are a large value.

`OrcaGraph` reads the raw velocity and the opinions of several tools, and gives one label for each sample: `clean`, `limit`, `deviating`, `spike`, `regime` or `unknown`. It does not clean the stream: the raw value comes out as it went in, and the correction is a field that only you apply. The [same graph on a price series](../finance/orca_graph.md) has the longer explanation. This page uses it on the series of the [Arbiter](arbiter.md) page.

## 1. The series and the graph

```python
import numpy as np
from pipelines.robot import orca_joint as oj

v = oj.joint_series(42)
labels, episodes, g = oj.run_graph(v)
print(labels[1499:1507])
```

```
['clean', 'limit', 'deviating', 'deviating', 'deviating', 'deviating', 'spike', 'clean']
```

The velocity is at 100 Hz, noise 0.1 around 0.5, with a one-sample collision at 1500 (the value 2.5) and a step of +1.0 from 2000. The graph has a limits opinion, a band on the velocity, `|v| <= 2.0`. At 1500 the value is outside the band, so the label is `limit`, which has priority. The episode that the drift opinion opened at 1500 goes on in the samples after it, in `deviating`, and five samples later, at 1505, the graph says `spike`.

## 2. The step

```python
print(episodes)
```

```
[(1500, 'spike'), (2000, 'regime')]
```

Each pair is the start of an episode and its verdict. The collision is a `spike`. The step opens an episode at 2000, the first sample of the new level, and it ends as `regime` five samples later. The step is not outside the band: the new level is about 1.5, below the limit, so the limits opinion stays silent and the label comes from the rule alone.

## 3. How well it does

The numbers come from `python -m pipelines.robot.orca_joint`, run from the repository on 20 seeds of the series. The tools alone are measured on the same series. For BOCPD alone, "collision" means an alarm at 1500 or 1501: BOCPD gives an alarm, not a verdict, and it alarms on both events.

| | Collision: verdict `spike` | Step seen as `regime` | Median delay at the step (samples) | `regime` in the calm part | `spike` in the calm part |
|---|---|---|---|---|---|
| Graph | 19 / 20 | 20 / 20 | 5 | 0 | 1 |
| BOCPD alone | alarm in 20 / 20 | alarm in 20 / 20 | 0 | 1 | 0 |
| Arbiter alone | 20 / 20 | 20 / 20 | see below | 0 | 204 |

The last two columns count the episodes in the 1,495 calm samples before the collision, summed over the 20 seeds. The collision sample is labelled `limit` in all 20 seeds.

**Cost.** On the 3,000 samples one call takes 4.3 ms median and 5.5 ms for the 99th percentile, with the limits opinion. The raw value out equals the raw value in in every call.

What the numbers say:

- BOCPD alone sees the two events at once and cannot tell them apart. The graph does, and the wait for the verdict is 5 samples, 50 ms at 100 Hz, in both cases.
- The Arbiter alone tells them apart too, 20 of 20 each. Its delay in the table is the position of the first sample labelled `regime`, not the moment the label is known: the label of a sample is decided up to 40 samples later (`max_delay`), so the wait can be much longer than the graph's; it was not measured on this series. On the calm part it labels 204 samples as `spike` in 20 series, about 10 per series, where the graph has 1 in 20.
- The graph missed the collision once in 20 series: no `spike` verdict for it. It is the only miss, and the step was seen in all 20.

## 4. Several channels: a relation that changes

A joint has more than one channel. The velocity of the joint may be normal while the current of the motor is not. `OrcaGraph(features=[...])` reads several channels at once: the anomaly opinion is `OnlineRobustMahalanobis`, which scores the whole sample as one distance, the drift detector watches that score, and the rule of the decision looks at it.

```python
from pipelines.robot import orca_multichannel as om

d = om.series(0)
eps, g = om.run_graph(d, multi=True)
print(eps)
eps, g = om.run_graph(d, multi=False)
print(eps)
```

```
[(1500, 'spike'), (2000, 'regime')]
[(1500, 'spike')]
```

The channels are the velocity `v`, the torque `tau = 2 v` and the current `i = 1.5 tau`, with noise. At sample 1500 the velocity sensor has a glitch (`v = 2.5`, and the torque and the current do not follow). From sample 2000 the current is `1.95 tau`, as after a fault of the motor: the velocity and the torque do not change, only the relation between the channels does. The graph on the three channels says `spike` for the glitch and `regime` for the change. The graph on the velocity alone, the channel of the sections above, sees the glitch and cannot see the change.

On 20 seeds, with `OnlineRobustMahalanobis` alone and its threshold of 7 for comparison (a flag is not a verdict):

| | Glitch: verdict `spike` | Change of relation: verdict `regime` | Median delay at the change (samples) | `regime` in the calm part | `spike` in the calm part |
|---|---|---|---|---|---|
| Graph, three channels | 19 / 20 | 20 / 20 | 5 | 1 | 8 |
| Graph, velocity only | 19 / 20 | 0 / 20 | none | 0 | 1 |
| Mahalanobis alone | flag in 20 / 20 | flag in 20 / 20 | no verdict | 0 flags | 0 flags |

The last two columns count the episodes, or the flags, between samples 150 and 1495, summed over the 20 seeds. The first 100 samples are `unknown` with three channels: the detector scores 0 until it has seen its `n_init` samples, and that is not an opinion. On the 3,000 samples one call takes 3.9 ms median and 7.8 ms for the 99th percentile.

What the numbers say:

- The change of relation is seen in 20 series of 20 by the graph on three channels and in none by the graph on the velocity: the velocity does not move.
- Mahalanobis alone sees both events and says which sample is odd, not what kind of event it is. The graph adds the verdict: a glitch is `spike`, a change that stays is `regime`.
- The cost is in the calm part: 8 `spike` episodes and 1 `regime` in 20 series, against 1 and 0 for the velocity alone. A distance is a noisier series than a velocity, and the rule, chosen on daily returns, was not tuned on it.

## Details

### References

- Adams, R. P. and MacKay, D. J. C. (2007). *Bayesian Online Changepoint Detection.* arXiv:0710.3742. The drift opinion.
- Hampel, F. R. (1974). The influence curve and its role in robust estimation. JASA 69(346), 383-393. The outlier scorer of the graph; the constant 1.4826 of the rule is its.

### Choices stated explicitly

- `PhysicalLimitsGuard` checks the positions of the joints, not their velocities, so it does not apply to this series. The limits opinion is a `BandGuard` on the velocity, and the limit 2.0 is a choice of this page, not the contract of a robot. With the limit above 2.5 the collision would not be a `limit` and would be a `spike` only.
- The decision rule and its numbers (`k = 5`, `c = 1.5`, a baseline of 60 samples) are the ones of the [finance page](../finance/orca_graph.md), chosen on daily returns. They were not tuned on this series.
- The series has one collision and one step, 20 seeds: the table is a count over a small set, not a rate.
- The three-channel series of section 4 is synthetic, and so are its numbers: the gain of the current from 1.5 to 1.95, the noise of 0.05 and the glitch of 2.5 are choices of this page. With channels the decision has no corrected value, `proposed` is `nan`, because the series that the rule looks at is a distance and not a value of the joint.
- The measure of the Arbiter uses `radius=20` and `ref_mult=3`, the values of its page.
