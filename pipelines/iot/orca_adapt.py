"""A classifier that adapts when OrcaGraph says ``regime``, against one with its own detector.

The stream is one feature ``a`` and a label. Two classes, with means 0 and 2
and standard deviation 0.4, until sample ``DRIFT``; from there the means are
3 and 5, so the boundary of the old model, near 1, calls everything class 1.
The shift of the means is 3 by default, and 6 in the second table. A one-sample bad value (``a = 20``) is planted at ``SPIKE``.

Three setups of ``DriftAdaptiveClassifier(OnlineGaussianNB)``:

* ``own``: its own detector on the log-loss (``CUSUMDriftDetector``);
* ``graph``: an :class:`~dense_armor.core.graph.advice.ExternalDrift` fired by
  an :class:`~dense_armor.core.graph.advice.AdviceNode` after OrcaGraph, which
  reads the feature;
* ``none``: a detector that never fires.

Run ``python -m pipelines.iot.orca_adapt`` from the repository to print the
numbers.
"""

from __future__ import annotations

import numpy as np

from dense_armor.core.graph.advice import AdviceNode, ExternalDrift
from dense_armor.core.graph.orca_graph import OrcaGraph
from dense_armor.core.online.drift.detector import CUSUMDriftDetector
from dense_armor.core.online.learn.online_classifiers import (
    DriftAdaptiveClassifier, OnlineGaussianNB)

N, DRIFT, SPIKE = 2000, 1000, 500
WINDOWS = ((DRIFT, DRIFT + 100), (DRIFT + 100, DRIFT + 300), (DRIFT + 300, N))


def make_stream(seed: int, shift: float = 3.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, N)
    a = np.where(y == 0, 0.0, 2.0) + rng.normal(0.0, 0.4, N)
    a[DRIFT:] += shift
    a[SPIKE] = 20.0
    return a, y


class _Never(ExternalDrift):
    def fire(self) -> None:
        return None


def run_setup(name: str, seed: int, shift: float = 3.0) -> dict:
    a, y = make_stream(seed, shift)
    graph = None
    if name == "own":
        det = CUSUMDriftDetector(reference="fixed", radius=20, ref_mult=5, two_sided=False)
    elif name == "graph":
        det = ExternalDrift()
        graph = OrcaGraph(advice=AdviceNode(targets=[det]))
    else:
        det = _Never()
    clf = DriftAdaptiveClassifier(OnlineGaussianNB(alpha=0.01), det, smooth_window=20)
    hits, started = [], []
    for i in range(N):
        x = {"a": float(a[i])}
        pred = clf.predict_one(x)
        hits.append(float(pred == int(y[i])))
        if graph is not None:
            graph.update(float(a[i]))
        had = clf._bg is not None
        clf.learn_one(x, int(y[i]))
        if clf._bg is not None and not had:
            started.append(i)
    acc = [float(np.mean(hits[lo:hi])) for lo, hi in WINDOWS]
    return {"acc": acc, "started": started}


def measure(n_seeds: int = 20, shift: float = 3.0) -> dict:
    out: dict = {}
    for name in ("none", "own", "graph"):
        runs = [run_setup(name, s, shift) for s in range(n_seeds)]
        after = [min(i for i in r["started"] if i >= DRIFT) - DRIFT for r in runs
                 if any(i >= DRIFT for i in r["started"])]
        before = sum(any(i < DRIFT for i in r["started"]) for r in runs)
        out[name] = {
            "acc": [float(np.mean([r["acc"][k] for r in runs])) for k in range(len(WINDOWS))],
            "adapted": len(after),
            "median_delay": float(np.median(after)) if after else None,
            "started_before_drift": before,
            "spike_started": sum(any(SPIKE <= i < SPIKE + 20 for i in r["started"]) for r in runs),
        }
    out["n_seeds"] = n_seeds
    out["shift"] = shift
    return out


def main() -> None:
    for shift in (3.0, 6.0):
        res = measure(n_seeds=10, shift=shift)
        print(f"{res['n_seeds']} seeds, the means move by {shift} at {DRIFT}, a bad value at {SPIKE}")
        for name in ("none", "own", "graph"):
            r = res[name]
            print(f"  {name}: accuracy {[round(v, 3) for v in r['acc']]} adapted {r['adapted']} "
                  f"median delay {r['median_delay']} copy started before the drift {r['started_before_drift']} "
                  f"copy started by the bad value {r['spike_started']}",
                  flush=True)


if __name__ == "__main__":
    main()
