"""OrcaGraph on three channels of a robot joint: a glitch of the sensor, a change of a relation.

The channels, at 100 Hz: the velocity ``v`` (noise 0.1 around 0.5), the torque
``tau = 2 v + noise`` and the current ``i = 1.5 tau + noise``, with noise 0.05.
Two events:

* a glitch of the velocity sensor at sample 1500, ``v = 2.5`` while ``tau`` and
  ``i`` do not follow: the right answer is ``spike``;
* from sample 2000 the current is ``1.95 tau`` instead of ``1.5 tau``, as after a
  fault of the motor: ``v`` and ``tau`` do not change, only the relation between
  the channels does, and the right answer is ``regime``.

Three tools are measured: OrcaGraph on the three channels (the detector is
``OnlineRobustMahalanobis``, the drift detector watches its score); OrcaGraph on
the velocity alone, the channel that the page of the Arbiter uses; and
``OnlineRobustMahalanobis`` alone with its threshold of 7.

Run ``python -m pipelines.robot.orca_multichannel`` from the repository to print
the numbers of the page ``protect/orca_multichannel.md``.
"""

from __future__ import annotations

import time

import numpy as np

from dense_armor.core.graph.orca_graph import OrcaGraph
from dense_armor.core.online.anomaly.mahalanobis import OnlineRobustMahalanobis

N, GLITCH, CHANGE = 3000, 1500, 2000
CHANNELS = ["v", "tau", "i"]
K = 5


def series(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    v = 0.5 + 0.1 * rng.standard_normal(N)
    tau = 2.0 * v + 0.05 * rng.standard_normal(N)
    gain = np.where(np.arange(N) >= CHANGE, 1.95, 1.5)
    i = gain * tau + 0.05 * rng.standard_normal(N)
    v = v.copy()
    v[GLITCH] = 2.5
    return {"v": v, "tau": tau, "i": i}


def _rows(d: dict[str, np.ndarray]):
    for k in range(N):
        yield {c: float(d[c][k]) for c in CHANNELS}


def run_graph(d: dict[str, np.ndarray], multi: bool):
    """The closed episodes as ``(position, verdict)``, with the position in the series."""
    g = OrcaGraph(features=CHANNELS) if multi else OrcaGraph(feature="v")
    pos: list[int] = []
    for k, row in enumerate(_rows(d)):
        before = g.decision._n
        g.update(row)
        if g.decision._n > before:
            pos.append(k)
    return [(pos[e], v) for e, v in g.episodes], g


def mahalanobis_flags(d: dict[str, np.ndarray]) -> list[int]:
    det = OnlineRobustMahalanobis()
    out = []
    for k, row in enumerate(_rows(d)):
        if det.score_one(row) > det.threshold:
            out.append(k)
        det.learn_one(row)
    return out


def measure(n_seeds: int = 20) -> dict:
    res = {k: {"glitch": 0, "change": 0, "delays": [], "calm_regime": 0, "calm_spike": 0}
           for k in ("multi", "velocity")}
    maha = {"glitch": 0, "change": 0, "calm": 0}
    for s in range(n_seeds):
        d = series(s)
        for name, multi in (("multi", True), ("velocity", False)):
            eps, _ = run_graph(d, multi)
            r = res[name]
            r["glitch"] += any(v == "spike" and GLITCH - 1 <= e <= GLITCH + 1 for e, v in eps)
            ch = [e for e, v in eps if v == "regime" and CHANGE <= e < CHANGE + 100]
            r["change"] += bool(ch)
            r["delays"] += [ch[0] + K - CHANGE] if ch else []
            r["calm_regime"] += sum(v == "regime" and 150 <= e < GLITCH - 5 for e, v in eps)
            r["calm_spike"] += sum(v == "spike" and 150 <= e < GLITCH - 5 for e, v in eps)
        fl = mahalanobis_flags(d)
        maha["glitch"] += any(GLITCH - 1 <= f <= GLITCH + 1 for f in fl)
        maha["change"] += any(CHANGE <= f < CHANGE + 100 for f in fl)
        maha["calm"] += sum(150 <= f < GLITCH - 5 for f in fl)
    for r in res.values():
        r["median_delay"] = float(np.median(r["delays"])) if r["delays"] else None
    res["mahalanobis_alone"] = maha
    res["n_seeds"] = n_seeds
    return res


def measure_cost(seed: int = 0) -> dict:
    d = series(seed)
    g = OrcaGraph(features=CHANNELS)
    ms = []
    for row in _rows(d):
        t = time.perf_counter()
        g.update(row)
        ms.append((time.perf_counter() - t) * 1e3)
    return {"n": N, "median_ms": float(np.median(ms)), "p99_ms": float(np.percentile(ms, 99))}


def main() -> None:
    eps, g = run_graph(series(0), True)
    print("seed 0, multichannel episodes:", eps)
    eps, g = run_graph(series(0), False)
    print("seed 0, velocity only episodes:", eps)
    res = measure()
    print(f"{res['n_seeds']} seeds")
    for k in ("multi", "velocity"):
        r = res[k]
        print(f"  {k}: glitch spike {r['glitch']}, change regime {r['change']}, median delay "
              f"{r['median_delay']}, calm regime {r['calm_regime']}, calm spike {r['calm_spike']}")
    print("  mahalanobis alone (threshold 7):", res["mahalanobis_alone"])
    print("cost", measure_cost())


if __name__ == "__main__":
    main()
