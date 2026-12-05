"""Conversion prediction with delayed feedback on the Criteo attribution data.

Data: "Criteo Attribution Modeling for Bidding Dataset" (Diemert and others, 2017), published
by Criteo under CC BY-NC-SA 4.0 (non commercial). It is not copied here:
https://huggingface.co/datasets/criteo/criteo-attribution-dataset
(sha256 of the file 94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98).

One sample is a clicked impression; the label is ``conversion`` (a conversion within 30 days),
which becomes known at ``conversion_timestamp``. Features are ``cat1``-``cat9`` and the
campaign, hashed into ``DIM`` keys. A uniform sample of the clicks of all 31 days is replayed
in time order, so that the delays stay the real ones. Every model predicts at the time of the
click and learns when its strategy gives it a label:

- ``oracle``: the final label at once (not possible in production; the ideal);
- ``naive``: 1 when a conversion arrives within the window, else 0 when the window closes,
  never corrected;
- ``wait``: the same labels, all given when the window closes;
- ``correction``: as ``naive``, then a second sample with label 1 when a late conversion
  arrives. No conversion is thrown away.

With ``correction`` every conversion is learned once and every late one also left a 0, so a
model of the stream gives ``b = p / (1 + p (1 - a))``, with ``a`` the share of conversions
that arrive within the window; the calibrated probability is ``p = b / (1 - (1 - a) b)``.
With a window of 0 this is the calibration of Ktena and others (2019), arXiv:1907.06558,
``p = b / (1 - b)``; the form with a window is our own derivation. It is reported with two
values of ``a``: ``causal``, the share among the conversions arrived so far, and ``known``,
the share over the whole sample, which no running system could know.

Command, from the repository root:

    python benchmarks/ctr_delayed_feedback.py criteo_attribution_dataset.tsv.gz

    python benchmarks/ctr_delayed_feedback.py criteo_attribution_dataset.tsv.gz --smoke
"""

import argparse
import heapq
import json
import sys
import time
import zlib

import numpy as np
import pandas as pd

from dense_armor.core.online.facto.fm import FMClassifier
from dense_armor.core.online.linear.glm import LogisticRegression
from dense_armor.core.online.optim import AdaGrad, FTRLProximal

DIM = 16384
K = 4
WINDOW_S = 86400
COLUMNS = ["campaign"] + [f"cat{i}" for i in range(1, 10)]
KEYS = [f"h{i}" for i in range(DIM)]
STRATEGIES = ("oracle", "naive", "wait", "correction")
GRIDS = {"logistic_ftrl": (0.1, 1.0, 10.0), "fm_adagrad": (0.01, 0.05, 0.2)}


def make(name, rate):
    if name == "logistic_ftrl":
        return LogisticRegression(
            optimizer=FTRLProximal(alpha=rate, beta=0.5, l1=1e-3), feature_keys=KEYS
        )
    return FMClassifier(optimizer=AdaGrad(lr=rate), k=K, feature_keys=KEYS, seed=0)


def read_clicks(path):
    use = ["timestamp", "click", "conversion", "conversion_timestamp"] + COLUMNS
    parts = [
        chunk[chunk.click == 1].drop(columns="click")
        for chunk in pd.read_csv(path, sep="\t", usecols=use, chunksize=1_000_000)
    ]
    return pd.concat(parts, ignore_index=True)


def encode(frame):
    values = frame[COLUMNS].to_numpy()
    xs = []
    for row in values:
        x = {}
        for column, value in zip(COLUMNS, row):
            key = f"h{zlib.crc32(f'{column}={value}'.encode()) % DIM}"
            x[key] = x.get(key, 0.0) + 1.0
        xs.append(x)
    t = frame.timestamp.to_numpy(float)
    y = frame.conversion.to_numpy(int)
    delay = np.where(y == 1, frame.conversion_timestamp.to_numpy(float) - t, np.inf)
    return xs, t, y, delay


def proba(model, x):
    return model.predict_proba_one(x).get(1, 0.5)


def calibrate(b, a):
    return min(max(b / max(1.0 - (1.0 - a) * b, 1e-6), 1e-6), 1.0 - 1e-6)


def events(strategy, i, t, y, delay, window):
    """The (time, index, label, late) events that the click ``i`` will produce."""
    inside = y == 1 and delay <= window
    if strategy == "wait":
        return [(t + window, i, int(inside), False)]
    first = (t + delay, i, 1, False) if inside else (t + window, i, 0, False)
    if strategy == "correction" and y == 1 and not inside:
        return [first, (t + delay, i, 1, True)]
    return [first]


def replay(name, rate, xs, t, y, delay, window):
    models = {s: make(name, rate) for s in STRATEGIES}
    queues = {s: [] for s in STRATEGIES}
    waiting = {s: 0 for s in STRATEGIES}
    n = len(t)
    columns = list(STRATEGIES) + ["calibrated_causal", "calibrated_known"]
    out = {s: np.empty(n) for s in columns}
    known_a = float(np.mean(delay[y == 1] <= window))
    early = late = 0
    predict_s, learn_s = [], []
    a_trace = np.empty(n)
    for i in range(n):
        now = t[i]
        for s in STRATEGIES:
            queue = queues[s]
            while queue and queue[0][0] <= now:
                _, j, label, is_late = heapq.heappop(queue)
                t0 = time.perf_counter()
                models[s].learn_one(xs[j], label)
                if s == "correction":
                    learn_s.append(time.perf_counter() - t0)
                    late += is_late
                    early += label == 1 and not is_late
        for s in STRATEGIES:
            t0 = time.perf_counter()
            out[s][i] = proba(models[s], xs[i])
            if s == "correction":
                predict_s.append(time.perf_counter() - t0)
        a_hat = early / (early + late) if early + late else 1.0
        a_trace[i] = a_hat
        out["calibrated_causal"][i] = calibrate(out["correction"][i], a_hat)
        out["calibrated_known"][i] = calibrate(out["correction"][i], known_a)
        models["oracle"].learn_one(xs[i], int(y[i]))
        for s in STRATEGIES[1:]:
            for event in events(s, i, now, y[i], delay[i], window):
                heapq.heappush(queues[s], event)
            waiting[s] = max(waiting[s], len(queues[s]))
    cost = {
        "predict_ms": percentiles(predict_s),
        "learn_ms": percentiles(learn_s),
        "model_bytes": arrays_bytes(models["correction"]),
        "peak_waiting_events": waiting,
    }
    a_info = {"known": known_a, "causal_last": float(a_trace[-1])}
    return out, cost, a_info


def percentiles(seconds):
    if not seconds:
        return {}
    ms = np.asarray(seconds) * 1e3
    return {"p50": float(np.percentile(ms, 50)), "p99": float(np.percentile(ms, 99))}


def arrays_bytes(model):
    """Bytes of the numpy arrays of the model and of its optimizer."""
    total = 0
    for holder in (model, model.optimizer):
        total += sum(
            v.nbytes for v in vars(holder).values() if isinstance(v, np.ndarray)
        )
    return int(total)


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def roc_auc(y, p):
    ranks = pd.Series(p).rank().to_numpy()
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        return None
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def score(y, p):
    return {
        "log_loss": log_loss(y, p),
        "roc_auc": roc_auc(y, p),
        "mean_prediction": float(np.mean(p)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--clicks", type=int, default=200_000)
    ap.add_argument("--tune-clicks", type=int, default=2_000)
    ap.add_argument("--window", type=float, default=WINDOW_S)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="benchmarks/ctr_delayed_feedback.json")
    a = ap.parse_args(argv)
    n_eval, n_tune = (2000, 500) if a.smoke else (a.clicks, a.tune_clicks)

    frame = read_clicks(a.data)
    rng = np.random.default_rng(a.seed)
    first_days = np.flatnonzero(frame.timestamp.to_numpy() < 3 * 86400)
    tune_rows = np.sort(
        rng.choice(first_days, min(n_tune, len(first_days)), replace=False)
    )
    rest = np.setdiff1d(np.arange(len(frame)), tune_rows)
    rows = np.sort(rng.choice(rest, min(n_eval, len(rest)), replace=False))
    tune = encode(frame.iloc[tune_rows])
    xs, t, y, delay = encode(frame.iloc[rows])
    del frame

    skip = len(y) // 10
    seen = np.arange(len(y))
    running = (np.cumsum(y) - y + 1.0) / (seen + 2.0)
    res = {
        "config": {
            "clicks": len(y),
            "dim": DIM,
            "k": K,
            "window_s": a.window,
            "seed": a.seed,
            "scored_after": skip,
            "smoke": a.smoke,
        },
        "data": {
            "conversion_rate": float(y.mean()),
            "share_within_window": float(np.mean(delay[y == 1] <= a.window)),
            "days": float((t[-1] - t[0]) / 86400),
        },
        "running_rate_with_immediate_labels": score(y[skip:], running[skip:]),
        "models": {},
    }
    for name, grid in GRIDS.items():
        txs, _, ty, _ = tune
        losses = {}
        for rate in grid:
            model = make(name, rate)
            p = np.empty(len(ty))
            for i, (x, label) in enumerate(zip(txs, ty)):
                p[i] = proba(model, x)
                model.learn_one(x, int(label))
            losses[str(rate)] = log_loss(ty, p)
        rate = float(min(losses, key=losses.get))
        print(name, "tuning log-loss", losses, "chosen", rate, flush=True)
        t0 = time.perf_counter()
        out, cost, a_info = replay(name, rate, xs, t, y, delay, a.window)
        entry = {
            "rate": rate,
            "tuning_log_loss": losses,
            "a": a_info,
            "cost": cost,
            "replay_s": time.perf_counter() - t0,
            "strategies": {s: score(y[skip:], p[skip:]) for s, p in out.items()},
        }
        res["models"][name] = entry
        print(json.dumps({name: entry}, indent=1), flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
