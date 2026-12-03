"""Armor alone, and Armor with Orca, on a wrong print planted in the S&P 500 returns.

A close of the S&P 500 fixture is multiplied by ``1 + AMP`` at 29 positions, one at a time. In
the returns it is two large moves of opposite sign on consecutive days. Two tools read the
returns:

* ``Armor(livello_ia=0.0).analizza``: the earlier cleaning of one series;
* ``Armor().arm(...)`` and the ``route_and_correct`` of the ``Orca`` that it returns.

For each position: whether the wrong print is found (a replaced sample or a ``spike`` within a
day of it), and how many other samples the tool changes in the same series (``extra``), which is
what a clean series would pay. The same count is made on the series without an error.

Run ``python -m pipelines.finance.armor_orca`` from the repository.
"""

from __future__ import annotations

import numpy as np

from archive.armor_1d.armor_1d import Armor1D as Armor
from pipelines.finance.orca_finance import GSPC, load_closes, returns_of, with_wrong_print

AMP = 0.10


def _armor_alone(x):
    clean, _, anomalies = Armor(livello_ia=0.0).analizza(x)
    changed = np.flatnonzero(~np.isclose(clean, x, rtol=0.0, atol=1e-12))
    return set(int(i) for i in changed)


def _armor_with_orca(x):
    y, lab, _ = _orca().route_and_correct(x)
    return set(int(i) for i in np.flatnonzero(lab == "spike"))


def _orca():
    from dense_armor.core.online.anomaly.filters import HampelScorer

    return Armor().arm(HampelScorer(radius=10), name="hampel")


def measure(step=40, margin=60) -> dict:
    c = load_closes(GSPC)
    base = returns_of(c)
    positions = list(range(margin, len(c) - margin, step))
    res = {"positions": len(positions)}
    for name, fn in (("armor", _armor_alone), ("armor_with_orca", _armor_with_orca)):
        found, extra = 0, []
        for p in positions:
            changed = fn(returns_of(with_wrong_print(c, p, AMP)))
            near = {i for i in changed if p - 1 <= i <= p + 1}
            found += bool(near)
            extra.append(len(changed - near))
        res[name] = {"found": found, "extra_median": float(np.median(extra)),
                     "extra_max": int(max(extra)), "on_clean": len(fn(base))}
    return res


def main() -> None:
    r = measure()
    print(f"wrong print of {AMP:.0%} at {r['positions']} positions of the S&P 500 returns")
    for k in ("armor", "armor_with_orca"):
        print(" ", k, r[k], flush=True)


if __name__ == "__main__":
    main()
