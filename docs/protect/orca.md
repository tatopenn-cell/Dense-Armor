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

## The map of Orca

Click a page to open it.

<object type="image/svg+xml" data="../assets/maps/orca.svg" style="width:100%"></object>

## Pages

- **[Label](orca_label.md)** — one label for each sample, what comes out of it, and a whole series.
- **[Limit](orca_limit.md)** — a limit that you give is one more opinion, and it wins when it is violated.
- **[Model](orca_model.md)** — Orca around a model from tensor to tensor.
- **[Channels](orca_channels.md)** — a sample of several channels, and a change of relation between them.
- **[Valve](orca_valve.md)** — the pressure valve and its Lagrange weights.
- **[Segments](orca_segments.md)** — a spike and a regime told apart by the length of the deviation, and the series with the spikes replaced.
- **[Advice](advice.md)** — what to do about a verdict: replace a spike, adapt on a regime, reject an order, command a safe velocity.
- **[Orca on finance](../finance/orca_finance.md)** — wrong prints, changes of volatility and an order flow.
- **[Orca on a robot](orca_robot.md)** — a joint velocity with a collision and a step, a safe command, a model that adapts.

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
