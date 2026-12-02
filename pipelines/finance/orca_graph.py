"""OrcaGraph on the daily close of an index: spike or change of regime?

The pipeline reads a daily close series, turns it into log returns, and
gives them to :class:`~dense_armor.core.graph.orca_graph.OrcaGraph`, which
connects a robust outlier scorer (Hampel 1974), the Bayesian online
changepoint detector (Adams and MacKay 2007, arXiv:0710.3742) and a
decision rule. The functions here plant two events in the series and
measure what the graph says, and what the tools say alone:

* a wrong print: one close multiplied by ``1 + amp``. In the returns it
  is two large moves of opposite sign on consecutive days, and the right
  answer is ``spike``;
* a change of volatility, from 0.01 to 0.03 at a known sample, and the
  right answer is ``regime``.

Run ``python -m pipelines.finance.orca_graph`` from the repository to
print the tables of the page ``finance/orca_graph.md``.
"""

from __future__ import annotations

import csv
import time
from collections import Counter

import numpy as np

from dense_armor.core.graph.orca_graph import OrcaGraph
from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
from dense_armor.core.online.protect.streaming_arbiter import StreamingArbiter
from dense_armor.roles import Signal
from pipelines.finance.regime import synthetic_two_regime

GSPC = "test/fixtures/finance/GSPC.csv"
WARMUP = 20
K = 5


def load_closes(path) -> np.ndarray:
    """The ``Close`` column of a Yahoo CSV (three header rows)."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    j = rows[0].index("Close")
    return np.array([float(r[j]) for r in rows[3:]])


def returns_of(closes) -> np.ndarray:
    c = np.asarray(closes, dtype=float)
    return np.log(c[1:] / c[:-1])


def with_wrong_print(closes, position: int, amp: float) -> np.ndarray:
    """A copy of the closes with the close at ``position`` multiplied by ``1 + amp``."""
    bad = np.array(closes, dtype=float)
    bad[position] *= 1.0 + amp
    return bad


def new_drift() -> BayesianOnlineChangepoint:
    return BayesianOnlineChangepoint(
        lam=252.0, max_run_length=252, mass_window=10, detection_threshold=0.5, prior_samples=20)


def graph_episodes(x, start_on=("drift",)) -> list[tuple[int, str]]:
    """The ``(start, verdict)`` episodes OrcaGraph closes on the series ``x``."""
    g = OrcaGraph(start_on=start_on)
    for v in x:
        g.update(float(v))
    return list(g.episodes)


def bocpd_alarms(x) -> list[int]:
    det, out = new_drift(), []
    for i, v in enumerate(x):
        det.update(float(v))
        if det.drift_detected and i >= WARMUP:
            out.append(i)
    return out


def arbiter_labels(x, detector=None) -> list[str | None]:
    """Final labels of a ``StreamingArbiter``, alone or with a detector inside."""
    arb = StreamingArbiter(detector=detector)
    lab: list[str | None] = [None] * len(x)
    for v in x:
        for i, name, _ in arb.update(float(v)):
            lab[i] = name
    for i, name, _ in arb.flush():
        lab[i] = name
    return lab


def _near(start: int, p: int) -> bool:
    return p - 1 <= start <= p + 15


def measure_bad_prints(path=GSPC, amps=(0.02, 0.05, 0.10), step=40, margin=60) -> dict:
    """What each tool says about a wrong print planted at several days.

    For every position and amplitude: the graph's verdict on the episode
    that begins within 15 days of the error and is not in the series
    without the error (``regime`` wins over ``unknown``, which wins over
    ``spike``; ``none`` if no episode begins); BOCPD alone, a new alarm in
    the same days; the arbiter alone, both days ``spike``; the arbiter with
    BOCPD inside, both days ``regime``.
    """
    c = load_closes(path)
    base = returns_of(c)
    positions = list(range(margin, len(c) - margin, step))
    base_eps = set(graph_episodes(base))
    base_alarms = set(bocpd_alarms(base))
    out: dict = {"positions": len(positions), "base_episodes": sorted(base_eps), "amps": {}}
    for amp in amps:
        graph, bocpd, arb, naive = Counter(), 0, 0, 0
        for p in positions:
            x = returns_of(with_wrong_print(c, p, amp))
            new = [e for e in set(graph_episodes(x)) - base_eps if _near(e[0], p)]
            verdicts = {v for _, v in new}
            graph["regime" if "regime" in verdicts else "unknown" if "unknown" in verdicts
                  else "spike" if verdicts else "none"] += 1
            bocpd += any(_near(a, p) for a in set(bocpd_alarms(x)) - base_alarms)
            lab = arbiter_labels(x)
            arb += lab[p - 1] == "spike" and lab[p] == "spike"
            lab = arbiter_labels(x, new_drift())
            naive += lab[p - 1] == "regime" or lab[p] == "regime"
        out["amps"][amp] = {"graph": dict(graph), "bocpd_alarm": bocpd,
                            "arbiter_spike": arb, "arbiter_with_bocpd_regime": naive}
    return out


def measure_volatility(n_seeds=50, n=1000, change_at=500, vol_low=0.01, vol_high=0.03) -> dict:
    """What each tool says about a change of volatility at ``change_at``."""
    res: dict = {k: {"seen": 0, "delays": [], "calm": 0} for k in ("graph", "bocpd", "arbiter")}
    calm_spikes = []
    for s in range(n_seeds):
        x = synthetic_two_regime(n=n, seed=s, change_at=change_at,
                                 vol_low=vol_low, vol_high=vol_high)[0]
        eps = graph_episodes(x)
        reg = [e for e, v in eps if v == "regime" and change_at <= e < change_at + 100]
        res["graph"]["seen"] += bool(reg)
        res["graph"]["delays"] += [reg[0] + K - change_at] if reg else []
        res["graph"]["calm"] += sum(v == "regime" and e < change_at for e, v in eps)
        calm_spikes.append(sum(v == "spike" and e < change_at for e, v in eps))
        al = bocpd_alarms(x)
        after = [a for a in al if change_at <= a < change_at + 100]
        res["bocpd"]["seen"] += bool(after)
        res["bocpd"]["delays"] += [after[0] - change_at] if after else []
        res["bocpd"]["calm"] += sum(a < change_at for a in al)
        lab = arbiter_labels(x)
        reg = [i for i in range(change_at, change_at + 100) if lab[i] == "regime"]
        res["arbiter"]["seen"] += bool(reg)
        res["arbiter"]["delays"] += [reg[0] - change_at] if reg else []
        res["arbiter"]["calm"] += sum(v == "regime" for v in lab[WARMUP:change_at])
    for r in res.values():
        r["median_delay"] = float(np.median(r["delays"])) if r["delays"] else None
        r["calm_per_run"] = r["calm"] / n_seeds
    res["graph"]["calm_spikes_per_run"] = float(np.mean(calm_spikes))
    res["n_seeds"] = n_seeds
    return res


def measure_cost(n=12000, seed=0) -> dict:
    """Latency per sample and size of the state of OrcaGraph on a long calm stream."""
    x = np.random.default_rng(seed).normal(0.0, 0.01, n)
    g = OrcaGraph()
    ms = []
    same = True
    for v in x:
        t = time.perf_counter()
        out = g.update(float(v))
        ms.append((time.perf_counter() - t) * 1e3)
        same &= float(out["raw"]) == float(Signal([float(v)], names=["x"], units=[""])["x"])
    drift = g.dag.nodes["drift"].tool
    return {"n": n, "median_ms": float(np.median(ms)), "p99_ms": float(np.percentile(ms, 99)),
            "run_lengths_kept": int(len(drift.run_length_)), "raw_identical": bool(same)}


def main() -> None:
    bp = measure_bad_prints()
    print(f"wrong print on GSPC, {bp['positions']} positions; episodes of the series without error: "
          f"{bp['base_episodes']}")
    for amp, r in bp["amps"].items():
        print(f"  +{amp:.0%}: {r}")
    vol = measure_volatility()
    print(f"volatility 0.01 -> 0.03, {vol['n_seeds']} seeds")
    for k in ("graph", "bocpd", "arbiter"):
        r = vol[k]
        print(f"  {k}: seen {r['seen']}/{vol['n_seeds']} median delay {r['median_delay']} "
              f"false in calm {r['calm_per_run']:.2f}/run")
    print(f"  graph spikes in the calm stretch: {vol['graph']['calm_spikes_per_run']:.2f}/run")
    print("cost", measure_cost())


if __name__ == "__main__":
    main()
