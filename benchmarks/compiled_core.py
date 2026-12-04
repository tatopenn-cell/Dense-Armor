"""Cost per sample of ADWIN and of Half-Space Trees, with and without the compiled core.

Run from the repository root:

    python benchmarks/compiled_core.py

The script says whether the compiled core is in use (see ``setup.py``). Run it
once on the pure-Python install and once on the compiled one to get both columns.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dense_armor.core.online.anomaly import hst  # noqa: E402
from dense_armor.core.online.drift import adwin  # noqa: E402


def _stream(n, seed):
    r = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        out += list(r.normal(r.uniform(-1, 1), 1, int(r.integers(300, 900))))
    return out[:n]


def _adwin_us(n=60000, **kw):
    xs = _stream(n, 0)
    d = adwin.ADWIN(**kw)
    t = time.perf_counter()
    for v in xs:
        d.update(v)
    return (time.perf_counter() - t) / n * 1e6


def _hst_us(n=1500):
    m = hst.HalfSpaceTrees(seed=0)
    r = np.random.default_rng(1)
    pts = [{k: float(r.normal()) for k in "abcd"} for _ in range(n + 300)]
    for x in pts[:300]:
        m.learn_one(x)
    t = time.perf_counter()
    for x in pts[300:]:
        m.score_one(x)
        m.learn_one(x)
    return (time.perf_counter() - t) / n * 1e6


if __name__ == "__main__":
    print("compiled ADWIN core:", adwin._FAST, "| compiled HST core:", hst._FAST)
    print("ADWIN update, no limit  : %.2f us" % _adwin_us())
    print("ADWIN update, window 200: %.2f us" % _adwin_us(max_window=200))
    print("HalfSpaceTrees score + learn: %.1f us" % _hst_us())
