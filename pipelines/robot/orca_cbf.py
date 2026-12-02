"""OrcaGraph with ``cbf_advice`` in a loop: a joint that is asked to go through an obstacle.

A joint at 100 Hz starts at ``x = 0`` and is asked to move at ``u_des = 1.0`` (noise
0.2) toward an obstacle at 1.0. The sensor of ``x`` has a noise of 0.005. The stream
has the channels ``x`` and ``u_des``; ``dt``, ``obstacle`` and ``safe_dist`` (0.2) are
the fixed context of the node.

The graph is ``OrcaGraph(feature="x", limits=BandGuard(upper=obstacle - safe_dist,
feature="x"), advice=AdviceNode(limit=cbf_advice(), context=...))``. The caller reads
the advice: with ``safe_command`` it commands ``advice_value``, with anything else it
commands ``u_des``. The comparison is the same loop with no filter, which commands
``u_des`` always. The measures, on 20 seeds of 400 samples:

* how many runs go through the obstacle (the true ``x`` reaches 1.0);
* the least distance to the obstacle;
* the steps in the limit with a ``safe_command`` advice, and the steps in which the
  command is above ``u_des``;
* the cost of one call.

Run ``python -m pipelines.robot.orca_cbf`` from the repository to print the numbers of
the section 5 of ``protect/orca_graph.md``.
"""

from __future__ import annotations

import time

import numpy as np

from dense_armor.core.graph.advice import AdviceNode, advice_of, cbf_advice
from dense_armor.core.graph.opinion import BandGuard
from dense_armor.core.graph.orca_graph import OrcaGraph

N, DT, OBSTACLE, SAFE = 400, 0.01, 1.0, 0.2


def make_graph() -> OrcaGraph:
    ctx = {"dt": DT, "obstacle": OBSTACLE, "safe_dist": SAFE}
    return OrcaGraph(feature="x", limits=BandGuard(upper=OBSTACLE - SAFE, feature="x"),
                     advice=AdviceNode(limit=cbf_advice(), context=ctx))


def run(seed: int, filtered: bool) -> dict:
    rng = np.random.default_rng(seed)
    g = make_graph() if filtered else None
    x, closest, limit_steps, advised, above, ms = 0.0, 9.0, 0, 0, 0, []
    for _ in range(N):
        u = 1.0 + 0.2 * rng.standard_normal()
        cmd = u
        if g is not None:
            t0 = time.perf_counter()
            out = g.update({"x": x + 0.005 * rng.standard_normal(), "u_des": u})
            ms.append((time.perf_counter() - t0) * 1e3)
            if g.last["label"] == "limit":
                limit_steps += 1
            if advice_of(out) == "safe_command":
                advised += 1
                cmd = float(out["advice_value"])
                above += cmd > u + 1e-9
        x += cmd * DT
        closest = min(closest, OBSTACLE - x)
    return {"crossed": closest <= 0.0, "closest": closest, "limit_steps": limit_steps,
            "advised": advised, "above": above, "ms": ms}


def measure(n_seeds: int = 20) -> dict:
    out = {}
    for name, filtered in (("no filter", False), ("graph with cbf_advice", True)):
        runs = [run(s, filtered) for s in range(n_seeds)]
        ms = [m for r in runs for m in r["ms"]]
        out[name] = {
            "crossed": sum(r["crossed"] for r in runs),
            "closest_min": float(min(r["closest"] for r in runs)),
            "closest_median": float(np.median([r["closest"] for r in runs])),
            "limit_steps": float(np.mean([r["limit_steps"] for r in runs])),
            "advised": float(np.mean([r["advised"] for r in runs])),
            "above": int(sum(r["above"] for r in runs)),
            "median_ms": float(np.median(ms)) if ms else None,
            "p99_ms": float(np.percentile(ms, 99)) if ms else None,
        }
    out["n_seeds"] = n_seeds
    return out


def main() -> None:
    res = measure()
    print(res["n_seeds"], "seeds")
    for k, v in res.items():
        if k != "n_seeds":
            print(" ", k, v)


if __name__ == "__main__":
    main()
