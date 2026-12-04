# Engine

A causal filter for a signal that drifts slowly: it keeps re-estimating what is normal and pulls the signal gently toward it, so a slow drift is followed and a sudden jump is damped.

A signal that drifts slowly is not a spike. It is a run of samples that are each plausible on their own and that together move the average, and a purely local detector misses it by construction: every sample is within the amplitude of its window, so nothing fires. This filter handles that case by not judging each sample against a fixed baseline. It estimates the baseline again at every step and damps toward it with a smooth curve. It is `AdaptiveSignalStabilizer`, a causal recursive filter written as a `jax.lax.scan`, so it can run inside a JAX pipeline without leaving the JIT.

The examples use a channel at 100 Hz with a spike at sample 1500 and a slow ramp from 0.5 to 0.7 that starts at sample 2000.

## 1. Filter the series

You give the filter an array and it gives back the filtered array of the same length.

```python
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from dense_armor.utility.engine import AdaptiveSignalStabilizer

x = 0.5 + 0.1 * np.random.default_rng(42).standard_normal(3000)
x[1500] = 2.5
x[2000:] += 0.2 * (np.arange(1000) / 1000)
s = AdaptiveSignalStabilizer()
y = s.filter_data_stream(np.asarray(x))
print(y.shape, float(y[1500]))
```

```
(3000,) 0.759195119486936
```

The spike at 1500 comes out as 0.76 instead of 2.5: the filter damps it strongly, but it does not replace it with the baseline. The ramp is followed and only smoothed a little, because the filter does not fight a sustained change, it damps its transient part.

## 2. What adaptive means here

The filter measures the local noise of the signal, a rolling volatility, and turns it into a damping gain with a sigmoid:

$$k(n) = k_{min} + \frac{k_{max} - k_{min}}{1 + e^{-(n - 2)}}, \qquad n = \mathrm{clip}(\text{local noise},\, 0,\, 5).$$

When the local noise is low, the gain stays near $k_{min}$ and the signal passes almost untouched. When it is high, the gain goes toward $k_{max}$, about 8.78 by default, and the filter damps strongly. The samples that go beyond a dynamic threshold, `anomaly_sigma_mult` times the rolling volatility, are damped one by one, and the L2 norm of the series is preserved, so the damping cannot create a local explosion. The sigmoid is why the filter is smooth: there is no single value at which it switches from passing to rejecting.

## 3. Presets

Four sets of parameters, calibrated on data, come with the library: `balanced_v2`, the default and a good choice on most signals; `cifar10_best_v1`, tuned for inputs shaped like an image grid; `pure_1d_time_v1`, which reacts faster and follows quick changes more closely; and `cifar10_hardened_lyapunov`, which damps more aggressively. A preset is a dictionary of the parameters of the filter.

```python
import numpy as np
from dense_armor.utility.engine import AdaptiveSignalStabilizer
from dense_armor.utility.preset import SIGNAL_STABILIZER_PRESETS

x = 0.5 + 0.1 * np.random.default_rng(42).standard_normal(3000)
x[1500] = 2.5
s = AdaptiveSignalStabilizer(**SIGNAL_STABILIZER_PRESETS["pure_1d_time_v1"])
y = s.filter_data_stream(np.asarray(x))
print(round(float(np.var(x - y)), 6))
```

```
0.003074
```

On the same series the presets behave differently. `pure_1d_time_v1` leaves a residual variance of 0.0031, against 0.0061 for `balanced_v2`: it changes the signal about half as much, because it follows it more closely.

## 4. Several signals at once

When you have a batch of signals, or several scenarios side by side, the filter has batch methods that run over the rows together.

```python
import numpy as np
from dense_armor.utility.engine import AdaptiveSignalStabilizer

b = np.random.default_rng(0).standard_normal((4, 500))
s = AdaptiveSignalStabilizer()
y = s.filter_batch_scenarios(np.asarray(b))
print(y.shape)
```

```
(4, 500)
```

`filter_batch_scenarios` uses one calibration for the whole batch. `filter_batch_scenarios_independent` gives each row its own thresholds, which is useful when the rows come from sensors with different amplitudes.

## 5. Where Orca uses it

`Orca.protect_and_forward` calls the filter on the response of a model. The input of the model is read by the graph of [Orca](orca/index.md): the model receives a copy in which a spike has the value that Orca proposes. On top of the filter there is a constant gate: on the input side it takes a weighted mean of the damped value, with weight 0.15, and the clean reference, with weight 0.85; on the output side it checks the response of the model against its own response to the clean reference. Used alone, the filter gives the same soft damping without the difference between input and output: one stream, cleaned.

## 6. Under adversarial input

The filter was attacked with the usual methods against a signal filter, and the code of each attack is in `test/experiments/` (`test_boundA.py` to `test_boundE.py`), which calls `AdaptiveSignalStabilizer` directly. The numbers below are for this filter.

| attack | type | steps | defense |
|---|---|---|---|
| PGD / BIM / MI-FGSM | gradient | 1000 | mitigated, final V `0.013-0.078` |
| affine / elastic | geometric | 50k | contained, `V_inf 0.05-0.14` |
| Fourier broadband | frequency | 50k FFT | 99.78%+ |
| Carlini-Wagner (L2) | optimisation | | 78.96% |
| Carlini-Wagner (L-inf) | optimisation | | 64.39% |
| DeepFool | optimisation | | 78.79% |

Carlini-Wagner in the L-inf norm gets through the most. It builds a perturbation that is smooth over the whole grid in one step, and a check that compares a point with its immediate neighbours cannot tell it from a smooth structure of the data; that needs an external reference.

## API reference

::: dense_armor.utility.engine

---

## Details

**See also**: [Orca](orca/index.md), which calls this filter on the response of a model. It is also the filter that the adversarial test suite exercises directly (`test/experiments/test_boundA.py` to `test_boundE.py`).
