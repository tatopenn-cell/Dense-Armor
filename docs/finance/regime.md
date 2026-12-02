# Regime: has the market moved to a different volatility regime?

Volatility is not constant. A market alternates calm periods and turbulent periods, and a risk model or an execution schedule tuned for one regime is wrong in the other. This page answers two questions with a streaming detector: **when** did the market change regime, and **how many false alarms** does the detector raise per year of calm data.

The detector is the Bayesian online changepoint of Adams and MacKay (2007, arXiv:0710.3742). It keeps, for every possible length of the current run of stable data, the probability that the run has that length. When the probability mass moves to short runs, a changepoint has just happened. The pipeline turns the daily close of an index into log returns and feeds them to the detector.

## 1. Read a close series and run the detector

```python
from pathlib import Path
from pipelines.finance.regime import run_pipeline

gspc = Path("test/fixtures/finance/GSPC.csv")
r = run_pipeline(gspc)
print(r.n_returns, r.n_alarms, round(r.alarm_rate_per_year, 2))
```

```
1253 1 0.0
```

The file is the S&P 500 daily close of the fixtures, 1,253 log returns. The detector raises 1 alarm over the whole series, at return 870 (4 April 2025, a return of -6.2 %), and none in the first 2.48 years, the calm part, so the rate is 0.0 alarms per year of calm data. `alarm_rate_per_year` counts the alarms before the first half of the series, so a real series and a synthetic one are compared on the same footing.

## 2. A planted change, and the delay in samples

```python
from pipelines.finance.regime import RegimePipeline, synthetic_two_regime

x, change = synthetic_two_regime(n=1000, seed=1, change_at=500)
r = RegimePipeline().run(x, change_at=change)
print(r.first_alarm_after_change, r.delay_samples)
```

```
501 1
```

The synthetic stream has 500 returns at volatility 0.01 and 500 at 0.03. On this stream the first alarm after the change is at sample 501, one sample after the true change at 500. Not every stream is caught: step 3 counts them. The detector does not know the true change: it sees the returns and reports the first sample whose short-run mass crosses the threshold.

## 3. Twenty seeds, median and interquartile range

```python
from pipelines.finance.regime import run_synthetic

out = run_synthetic(n_seeds=20, n=1000, change_at=500)
print(out["n_with_detection"], out["delay_median"], out["delay_iqr"], round(out["rate_median"], 2))
```

```
11 4.0 3.5 0.0
```

Over 20 seeds the detector reports the change in 11 and misses it in 9. When it reports it, the delay is 4 samples median, with an interquartile range of 3.5. The alarm rate on the calm part is 0.0 per year median. A single seed is not a comparison; the twenty seeds are the comparison.

## 4. The detector, in one paragraph

The detector keeps a run length distribution, the probability that the current stable run has each length. With a constant hazard `H(tau) = 1 / lam` (equation 4, page 2 of the paper), the growth and changepoint probabilities of Algorithm 1 (pages 3-4) are

```text
growth:      P(r_t = r + 1, x_1:t) = P(r_t-1 = r, x_1:t-1) * pi_t(r) * (1 - H)
changepoint: P(r_t = 0, x_1:t)     = sum_r P(r_t-1 = r, x_1:t-1) * pi_t(r) * H
```

where `pi_t(r)` is the predictive probability of the new sample given the data since the last changepoint, a Student-t under a Normal-Inverse-Gamma model (section 2.3, pages 3-4). The alarm is the mass on the shortest `mass_window` run lengths, not the exact mass on run length zero: with a constant hazard, the mass on run length zero is about `1 / lam` on every step, before and after a changepoint, because the growth term moves the mass to run length one. The `mass_window` is this implementation's choice.

## Details

### References

- Adams, R. P. and MacKay, D. J. C. (2007). *Bayesian Online Changepoint Detection.* arXiv:0710.3742. Hazard function, equation 4, page 2. Conjugate-exponential predictive, section 2.3, pages 3-4. Algorithm 1, pages 3-4. Run length truncation, section 2.4, page 4.

### Choices stated explicitly

- The hazard is constant, `H(tau) = 1 / lam`, with `lam = 252.0` in the pipeline (about one year of trading days). The paper uses a discrete exponential prior (section 3, page 4) and does not fix a value for the daily data of this page.
- The run length distribution is truncated by mass, as the paper suggests (section 2.4, page 4), and also capped by **length** at `max_run_length = 252`. The last entry stands for "252 or longer": it receives the mass of the longer runs. The cap bounds the memory at `O(max_run_length)` per step.
- The alarm is the cumulative mass on the shortest `mass_window = 10` run lengths, not the exact mass on run length zero. The reason is the one in section 4: with a constant hazard, the mass on run length zero stays at `1 / lam` on every step, and the signal is the mass that moves to short runs one to ten.
- The detection threshold is `0.5` cumulative mass, and the warm-up is 20 returns. The first alarm happens while the run length is one sample long, before the detector has seen a normal run.
- The default prior of the detector (`beta0 = 0.01`, a variance around one) is wide for daily returns, whose variance is about `1e-4`, and the change of volatility is then found late or not at all. With `prior_samples=20` the prior is set from the first 20 returns (median and 1.4826 times the median absolute deviation, then the recursion is run again on them). On the 50 synthetic streams of this page, with the cap at 252, the change from 0.01 to 0.03 is reported in 47 streams and not in 30, the median delay goes from 4.5 to 2.0 samples, and the false alarms before the change go from 0.00 to 0.04 per stream. On `GSPC.csv` the alarms are at samples 29, 31, 703, 870 and 873. The pipeline of this page keeps the default prior, so its numbers above do not change. The option is this implementation's choice, not the paper's, and a decrease of volatility is not reported with either prior.
- The synthetic stream is labelled "synthetic" in the code, in the page and in the figure. The volatility levels (`0.01` and `0.03`) and the change at sample 500 are this implementation's choice, not a paper's.

### Measured cost

`RegimePipeline.run` on the 1,253 returns of `GSPC.csv` takes about 0.4 ms per sample median on this host. The 99th percentile moves between runs on the same host (0.5 ms to 1.9 ms on three runs), because it is one sample on 1,253; the median is the stable number and it is the one stated. The budget of the detector is 14.9 ms, about ten times the p99 of 1.5 ms measured on a 12,000-sample stream, where the long stream is the one the budget is for. The budget of `BayesianOnlineChangepoint` is set to 2 ms, measured on this host.

### Development diary

The first version of the detector raised an alarm on the first sample of every stream, because the paper boundary condition puts all the mass at run length zero for the first sample (section 2.2, page 3). The detector now starts with the previous step marked as an alarm, so the first sample is not an alarm, and the alarm only fires on the step where the mass crosses the threshold after having been below it. The second version used the mass on run length zero, which on every stream is about `1 / lam` and never crosses `0.5`; the alarm is now the mass on the first `mass_window` run lengths. Until December 2026 the cap discarded the mass of the longest run, so a stable stream raised a false alarm each time it reached `max_run_length`: with 252, at returns 252, 505 and 758. Numbers measured before that fix, the five-sample delay among them, came from the cap and not from the data.
