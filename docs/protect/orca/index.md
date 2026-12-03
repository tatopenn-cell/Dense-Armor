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

## How Orca Works: A Configurable Decision Pipeline

In a sequential data stream, a sudden deviation from a stable baseline introduces an operational ambiguity: is the reading a transient outlier that must be discarded, or the onset of a structural shift that the model needs to learn? Because both events look identical at the exact step they occur, **Orca** orchestrates user-defined detectors and decision rules through a four-stage causal pipeline:

1. **Detection (deviating):** When an opinion listed in `start_on` raises its flag, Orca does not commit to a final verdict. By default only the drift opinion does; `start_on` can also name `anomaly`, `pressure`, or an opinion that you added with `Armor().arm(...)` or `opinions=`. Orca labels the sample `deviating` and waits. A violated limit (`limits=`) is separate: it gives the label `limit` at once and wins over the other labels.
2. **Observation Window:** Orca collects the subsequent **k samples** (default `k=5`, configurable via `rule=MedianZRule(...)`) to observe how the stream behaves after the initial trigger.
3. **Robust Evaluation:** The decision rule evaluates the post-trigger window against the baseline statistics (`pre` and `min_pre`). By default, `MedianZRule` computes the median of the normalized deviations (|z|) rather than the mean, ensuring that a secondary isolated spike during the observation window does not skew the verdict.
4. **Episode Classification:**
    * **Transient Anomaly (spike):** If the window statistic stays within the configured threshold `c` (default 1.5), the episode is classified as a spike. Orca proposes the median of the baseline in place of the first sample, without altering the raw input data.
    * **Structural Shift (regime):** If the deviation persists above `c`, Orca confirms a regime change: the label is `regime` and the episode is recorded in `orca.episodes`. An Advice node can turn it into the order to adapt to the new level.

## The map of Orca

Click a page to open it.

<object type="image/svg+xml" data="../../assets/maps/orca.svg" style="width:100%"></object>

## Pages

- **[Label](../orca_label.md)**: a verdict for every sample, the loop on one sample and on a whole series, and `MedianZRule`.
- **[Choose](../orca_choose.md)**: the algorithms and the thresholds are yours: `anomaly=`, `drift=`, `rule=`, `start_on=`.
- **[Limit](../orca_limit.md)**: a limit that you give (`BandGuard`, `PretradeGuard`, `PhysicalLimitsGuard`) wins over every opinion.
- **[Model](../orca_model.md)**: a model from tensor to tensor, with a position before it and one after it, `input=` and `output=`, in `protect_and_forward`.
- **[Channels](../orca_channels.md)**: a sample of several channels, looked at together (`features=`), and a change of relation between them.
- **[Valve](../orca_valve.md)**: the pressure valve (`PressureOpinion`) and its Lagrange weights.
- **[Segments](../orca_segments.md)**: a spike and a regime told apart by the length of the deviation (`classify_segments`), and the series with the spikes replaced (`route_and_correct`).
- **[Advice](../advice.md)**: what to do about a verdict: replace a spike, adapt on a regime, reject an order, command a safe velocity.
- **[Orca on finance](../../finance/orca_finance.md)**: wrong prints, changes of volatility and an order flow.
- **[Orca on a robot](../orca_robot.md)**: a joint velocity with a collision and a step, a safe command, a model that adapts.

## API reference

::: dense_armor.core.graph.orca

---

## Details

### Measures

The measures of Orca on wrong prints and on changes of volatility are on the page [Orca on finance](../../finance/orca_finance.md); on a robot joint, on several channels, on a command and on an adaptive model, on [Orca on a robot](../orca_robot.md).

### Choices stated explicitly

- The labels, the six of the table above, are the positions in `LABELS` of `dense_armor.core.graph.decision`.
- The default tools are `HampelScorer(radius=10)` for the anomaly opinion and `BayesianOnlineChangepoint(lam=252, max_run_length=252, prior_samples=20)` for the drift opinion, chosen on daily returns of the finance page. The rule of the verdict (`k = 5`, `c = 1.5`, a baseline of 60 samples) is a choice of this implementation.
- An episode begins on the alarm of the drift opinion; `start_on=("drift", "anomaly")` lets the anomaly opinion begin one too.
- Orca is not for a tight control loop: at 1 kHz a sample has 1 ms, and one sample costs more than that. Use it on the stream beside the loop, or on a slower one, and keep the commands of the loop themselves in the functions that bound them.
- One sample costs 12.1 ms in the median and 23.7 ms at the 99th percentile with the pressure valve, and 4.4 ms and 8.7 ms without it (`Orca(pressure=False)`), measured on 600 samples of noise on this host.
- A price that is `nan`, or any value that cannot be read, is `unknown`, never an error.
- Without `JAX_ENABLE_X64`, the samples are float32, and `PreTradeChecker` compares the price of a repeated order exactly, so a `duplicate` is not seen: use float64 for an order flow.
