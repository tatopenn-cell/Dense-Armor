"""OrcaGraph on the velocity of a robot joint: collision or new level?

The series is the one of the Arbiter page: a joint velocity at 100 Hz, noise
0.1 around 0.5, a one-sample collision at sample 1500 (the value 2.5) and a
step of +1.0 from sample 2000. The right answers are ``spike`` for the
collision and ``regime`` for the step.

The limits opinion is a :class:`~dense_armor.core.graph.opinion.BandGuard` on
the velocity, ``|v| <= 2.0``. ``PhysicalLimitsGuard`` checks the positions of
the joints, not their velocities, so it does not apply to this series. The
limit 2.0 is a choice of this module, not the contract of a robot.

Run ``python -m pipelines.robot.orca_joint`` from the repository to print
the numbers of the page ``protect/orca_graph.md``.
"""

from __future__ import annotations

import time

import numpy as np

from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca_graph import OrcaGraph
from dense_armor.core.online.drift.bocpd import BayesianOnlineChangepoint
from dense_armor.core.online.protect.streaming_arbiter import StreamingArbiter
from dense_armor.roles import Signal

N, HIT, STEP = 3000, 1500, 2000
VELOCITY_LIMIT = 2.0
K = 5


def joint_series(seed: int = 42) -> np.ndarray:
    """Velocity at 100 Hz with the collision at 1500 and the step at 2000."""
    v = 0.5 + 0.1 * np.random.default_rng(seed).standard_normal(N)
    v[HIT] = 2.5
    v[STEP:] += 1.0
    return v


def new_graph() -> OrcaGraph:
    return OrcaGraph(limits=BandGuard(-VELOCITY_LIMIT, VELOCITY_LIMIT))


def run_graph(v) -> tuple[list[str], list[tuple[int, str]], OrcaGraph]:
    """The label of every sample, and the closed episodes."""
    g = new_graph()
    labels = [str(g.label(float(x))) for x in v]
    return labels, list(g.episodes), g


def bocpd_alarms(v) -> list[int]:
    det = BayesianOnlineChangepoint(lam=252.0, max_run_length=252, prior_samples=20)
    out = []
    for i, x in enumerate(v):
        det.update(float(x))
        if det.drift_detected:
            out.append(i)
    return out


def arbiter_labels(v) -> list[str | None]:
    arb = StreamingArbiter(radius=20, ref_mult=3)
    lab: list[str | None] = [None] * len(v)
    for x in v:
        for i, name, _ in arb.update(float(x)):
            lab[i] = name
    for i, name, _ in arb.flush():
        lab[i] = name
    return lab


def measure(n_seeds: int = 20) -> dict:
    """What the graph, BOCPD and the arbiter say about the collision and the step."""
    res = {k: {"hit": 0, "step": 0, "delays": [], "calm_regime": 0, "calm_spike": 0}
           for k in ("graph", "bocpd", "arbiter")}
    limit_at_hit = 0
    for s in range(n_seeds):
        v = joint_series(s)
        labels, eps, _ = run_graph(v)
        limit_at_hit += labels[HIT] == "limit"
        r = res["graph"]
        r["hit"] += any(e in (HIT, HIT - 1) and verdict == "spike" for e, verdict in eps)
        st = [e for e, verdict in eps if verdict == "regime" and STEP <= e < STEP + 100]
        r["step"] += bool(st)
        r["delays"] += [st[0] + K - STEP] if st else []
        r["calm_regime"] += sum(verdict == "regime" and e < HIT - 5 for e, verdict in eps)
        r["calm_spike"] += sum(verdict == "spike" and e < HIT - 5 for e, verdict in eps)
        al = bocpd_alarms(v)
        r = res["bocpd"]
        r["hit"] += any(a in (HIT, HIT + 1) for a in al)
        a2 = [a for a in al if STEP <= a < STEP + 100]
        r["step"] += bool(a2)
        r["delays"] += [a2[0] - STEP] if a2 else []
        r["calm_regime"] += sum(a < HIT - 5 for a in al)
        lab = arbiter_labels(v)
        r = res["arbiter"]
        r["hit"] += lab[HIT] == "spike"
        a3 = [i for i in range(STEP, STEP + 100) if lab[i] == "regime"]
        r["step"] += bool(a3)
        r["delays"] += [a3[0] - STEP] if a3 else []
        r["calm_regime"] += sum(x == "regime" for x in lab[:HIT - 5])
        r["calm_spike"] += sum(x == "spike" for x in lab[:HIT - 5])
    for r in res.values():
        r["median_delay"] = float(np.median(r["delays"])) if r["delays"] else None
    res["n_seeds"] = n_seeds
    res["limit_at_hit"] = limit_at_hit
    return res


def measure_cost(seed: int = 0) -> dict:
    """Latency per sample on the whole series and whether the raw value is unchanged."""
    v = joint_series(seed)
    g = new_graph()
    ms, same = [], True
    for x in v:
        t = time.perf_counter()
        out = g.update(float(x))
        ms.append((time.perf_counter() - t) * 1e3)
        same &= float(out["raw"]) == float(Signal([float(x)], names=["x"], units=[""])["x"])
    return {"n": len(v), "median_ms": float(np.median(ms)),
            "p99_ms": float(np.percentile(ms, 99)), "raw_identical": bool(same)}


def main() -> None:
    labels, eps, g = run_graph(joint_series(42))
    print("seed 42, episodes:", eps)
    print("label at the collision:", labels[HIT], "| labels 1499-1506:", labels[1499:1507])
    res = measure()
    print(f"{res['n_seeds']} seeds; the collision sample is labelled `limit` in {res['limit_at_hit']}")
    for k in ("graph", "bocpd", "arbiter"):
        r = res[k]
        print(f"  {k}: collision {r['hit']}, step seen {r['step']}, median delay {r['median_delay']}, "
              f"calm regime {r['calm_regime']}, calm spike {r['calm_spike']}")
    print("cost", measure_cost())


if __name__ == "__main__":
    main()
