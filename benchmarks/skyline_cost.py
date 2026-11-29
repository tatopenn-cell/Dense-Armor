"""Cost of Skyline: ``update`` and ``skyline()`` for three window sizes, 2 dimensions.

The numbers of docs/stats/skyline.md (Measured cost) and the ``budget_s`` of the class come from this script.

Run from the repo root:
    python benchmarks/skyline_cost.py
"""

import time

import numpy as np

from dense_armor.core.signals.stats.skyline import Skyline

CALLS = {10: (3000, 2000), 100: (3000, 100), 1000: (3000, 3)}


def percentiles(times):
    t = np.asarray(times) * 1e6
    return float(np.median(t)), float(np.percentile(t, 99))


def main():
    rng = np.random.default_rng(0)
    for w, (n_update, n_sky) in CALLS.items():
        s = Skyline(window=w)
        pts = [
            {"x": float(a), "y": float(b)}
            for a, b in rng.normal(size=(w + n_update, 2))
        ]
        for p in pts[:w]:
            s.update(p)
        t = []
        for p in pts[w : w + n_update]:
            t0 = time.perf_counter()
            s.update(p)
            t.append(time.perf_counter() - t0)
        med, p99 = percentiles(t)
        print(
            f"W={w:5d}  update    median {med:9.1f} us  p99 {p99:9.1f} us  ({n_update} calls)"
        )
        t = []
        for _ in range(n_sky):
            t0 = time.perf_counter()
            s.skyline()
            t.append(time.perf_counter() - t0)
        med, p99 = percentiles(t)
        print(
            f"W={w:5d}  skyline()  median {med / 1e3:9.3f} ms  p99 {p99 / 1e3:9.3f} ms  ({n_sky} calls)"
        )


if __name__ == "__main__":
    main()
