# Conversions with delayed feedback (Criteo)

A click can become a conversion days later. A model that learns online has to give a label before it knows the answer, and then to deal with the conversion that arrives late. This page measures four ways of doing it, and two calibrations, on real advertising data.

## Data

The [Criteo Attribution Modeling for Bidding Dataset](https://huggingface.co/datasets/criteo/criteo-attribution-dataset) (Diemert and others, 2017), published by Criteo under **CC BY-NC-SA 4.0: non commercial use only**. It is not copied in the repository. It has 16,468,027 impressions in 30.9 days; 5,947,563 are clicks, and 13.6% of the clicks have a conversion within 30 days. A conversion arrives after a median of 90 hours: 23% within an hour, 34% within a day, 63% within a week. Several clicks can lead to the same conversion (435,810 distinct conversions for 806,196 impressions with one), and each of those clicks is a positive sample.

## Setup

One sample is a click. The features are `cat1`-`cat9` and the campaign, hashed into 16,384 keys. A uniform sample of 200,000 clicks of all 31 days is replayed in time order, so the delays are the real ones; scores are on all but the first 20,000. Two models: `LogisticRegression` with `FTRLProximal` and `FMClassifier` (4 factors) with `AdaGrad`, their rate chosen on 2,000 clicks of the first 3 days, left out of the sample. The window is one day.

`FMClassifier` is not run with `FTRLProximal` here: its rate is the same for every coordinate and the result depends strongly on it on a small synthetic case ([issue 587](https://github.com/tatopenn-cell/Dense-Armor/issues/587)). We have not measured it on these data.

| strategy | what the model learns |
|---|---|
| oracle | the final label at once: not possible in production, the ideal |
| naive | 1 when a conversion arrives within the window, 0 when the window closes without one; never corrected |
| wait | the same labels, all given when the window closes |
| correction | as naive, and a second sample with label 1 when a late conversion arrives |
| calibrated, causal `a` | correction, then `p = b / (1 - (1 - a) b)`, `a` from the conversions arrived so far |
| calibrated, known `a` | the same with `a` from the whole sample, which no running system could know |

Here `b` is the output of the model and `a` the share of conversions that arrive within the window. With a window of 0 the formula is the calibration of [Ktena and others (2019)](https://arxiv.org/abs/1907.06558); the form with a window is our own derivation, which gives `p` back on a simulated stationary stream.

## Results

| strategy | FM: log-loss | ROC-AUC | mean prediction | logistic: log-loss | ROC-AUC | mean prediction |
|---|---|---|---|---|---|---|
| oracle | 0.2944 | 0.836 | 0.136 | 0.3041 | 0.817 | 0.137 |
| naive | 0.3929 | 0.804 | 0.046 | 0.3877 | 0.777 | 0.049 |
| wait | 0.3912 | 0.808 | 0.046 | 0.3878 | 0.778 | 0.048 |
| correction | 0.3183 | 0.816 | 0.095 | 0.3236 | 0.798 | 0.098 |
| calibrated, causal `a` | 0.3233 | 0.816 | 0.108 | 0.3233 | 0.797 | 0.110 |
| calibrated, known `a` | 0.3395 | 0.816 | 0.114 | 0.3343 | 0.798 | 0.116 |

The running conversion rate, with no features, has a log-loss of 0.3977. The conversion rate of the sample is 0.136.

**What works.** Learning the late conversions instead of leaving their 0 takes the log-loss from about 0.39 to about 0.32. Without it the models predict a third of the true rate.

**What does not.** The calibration does not help here. With the causal `a` it is level with the plain correction on the logistic model and worse on FM; with the known `a` it is clearly worse on both, although the mean prediction gets closer to the true rate. The formula supposes that every late conversion arrives; in 31 days, with a median delay of 90 hours, many have not. We have not tested that this is the cause. On data like these we do not recommend the calibration.

One sample of the clicks and one seed: differences of a few thousandths are not significant.

## Cost

| per click, microseconds, p50 / p99 | predict | learn |
|---|---|---|
| logistic with FTRL | 34 / 80 | 49 / 123 |
| FM with AdaGrad | 89 / 197 | 203 / 394 |

The model takes 262 kB (logistic) and 655 kB (FM). With the correction, up to 13,179 clicks wait for a label at once, and their features have to be kept. The times are those of a shared CPU machine and change from machine to machine. Both models read and update only the features of the click (`is_sparse`).

## Command

```bash
python benchmarks/ctr_delayed_feedback.py criteo_attribution_dataset.tsv.gz
```

The numbers are in `benchmarks/ctr_delayed_feedback.json`, produced by this script on a shared CPU machine with the library at commit `298d5112`.
