"""OrcaGraph on a flow of orders, with ``PreTradeChecker`` as the limit.

The stream is one order per sample, with the channels ``size``, ``price``,
``ref_price``, ``t`` and ``side``: no context apart from the stream. Every ``PLANT``
orders one is wrong, in turn: a price 30 % off the reference (``price_band``),
a size of 500 (``size``), the last order again (``duplicate``), a burst of six
orders in a twentieth of a second (``rate``), a size of -1, a price that is ``nan``
and a ``t`` that goes back (the last three are ``invalid``: ``PreTradeChecker.check``
raises ``ValueError`` on them).

The graph is ``OrcaGraph(feature="price", limits=PretradeGuard(chk),
advice=AdviceNode(limit=pretrade_advice(chk)))``. The caller does what the advice
says: an order that is not rejected is sent to the checker, as a real flow would do, and
its notional is released at once, as a fill would. The measures:

* every wrong order gets the advice ``reject`` (its label is ``limit``, or ``unknown``
  for the price that is ``nan``, which the decision cannot read);
* on every order the advice is what ``check`` says on a copy of the checker:
  no ``reject`` for an approval, ``reject`` with the same reason otherwise (``invalid`` for
  a ``ValueError``);
* the advice does not use up the limits of the checker: its open notional and its
  orders in the window are those of a second checker that gets only the orders the
  caller sent.

Run ``python -m pipelines.finance.orca_orders`` from the repository to print the
numbers of the section "An order flow" of ``finance/orca_graph.md``.
"""

from __future__ import annotations

import copy
import time

import numpy as np

from dense_armor.core.finance.pretrade import PreTradeChecker
from dense_armor.core.graph.advice import AdviceNode, advice_of, pretrade_advice, reason_of
from dense_armor.core.graph.opinion import PretradeGuard
from dense_armor.core.graph.orca_graph import OrcaGraph

N, PLANT = 2000, 50
KINDS = ("price_band", "size", "duplicate", "rate", "invalid_size", "invalid_price", "invalid_t")


def checker() -> PreTradeChecker:
    return PreTradeChecker(max_notional=1e6, max_size=100, price_band=0.05,
                           max_orders=5, window_s=1.0, duplicate_window_s=1.0)


def orders(seed: int = 0) -> list[tuple[dict, str | None]]:
    """``(sample, kind)``: ``kind`` is ``None`` for an order that is not planted."""
    rng = np.random.default_rng(seed)
    ref, t, last, plant = 100.0, 1.0, None, 0
    out: list[tuple[dict, str | None]] = []
    for i in range(N):
        t += 0.5
        ref *= 1.0 + 0.002 * rng.standard_normal()
        o = dict(size=float(rng.integers(1, 51)), price=ref * (1.0 + 0.005 * rng.standard_normal()),
                 ref_price=ref, t=t, side=1.0 if rng.random() < 0.5 else -1.0)
        if i % PLANT != PLANT - 1:
            last = o
            out.append((o, None))
            continue
        kind = KINDS[plant % len(KINDS)]
        plant += 1
        if kind == "price_band":
            out.append((dict(o, price=ref * 1.3), kind))
        elif kind == "size":
            out.append((dict(o, size=500.0), kind))
        elif kind == "duplicate":
            out.append((dict(last, t=t), kind))
        elif kind == "rate":
            for j in range(6):
                out.append((dict(o, t=t + 0.01 * j, size=float(10 + j)), "rate" if j == 5 else None))
            t += 0.05
        elif kind == "invalid_size":
            out.append((dict(o, size=-1.0), kind))
        elif kind == "invalid_price":
            out.append((dict(o, price=float("nan")), kind))
        else:
            out.append((dict(o, t=t - 50.0), kind))
    return out


def _args(o: dict) -> tuple:
    return ("default", "buy" if o["side"] > 0 else "sell", o["size"], o["price"],
            o["ref_price"], o["t"])


def _says(chk: PreTradeChecker, o: dict) -> str:
    """What ``check`` says on a copy: ``ok``, a reason, or ``invalid`` for a ``ValueError``."""
    try:
        d = copy.deepcopy(chk).check(*_args(o))
    except ValueError:
        return "invalid"
    return "ok" if d.approved else d.reason


def run(seed: int = 0) -> dict:
    chk, sent = checker(), checker()
    g = OrcaGraph(feature="price", limits=PretradeGuard(chk),
                  advice=AdviceNode(limit=pretrade_advice(chk)))
    r = {"orders": 0, "wrong": 0, "caught": 0, "agree": 0, "state_same": 0, "none": 0, "replace": 0}
    ms: list[float] = []
    for o, kind in orders(seed):
        want = _says(chk, o)
        t0 = time.perf_counter()
        out = g.update(o)
        ms.append((time.perf_counter() - t0) * 1e3)
        if out is None:
            r["none"] += 1
            continue
        r["orders"] += 1
        adv, why = advice_of(out), reason_of(out)
        if kind is not None:
            r["wrong"] += 1
            r["caught"] += adv == "reject"
        r["replace"] += adv == "replace"
        r["agree"] += (adv != "reject" and want == "ok") or (adv == "reject" and why == want)
        if adv != "reject":
            chk.check(*_args(o))
            sent.check(*_args(o))
            chk.release("default", o["size"] * o["price"])
            sent.release("default", o["size"] * o["price"])
        r["state_same"] += (chk.open_notional("default") == sent.open_notional("default")
                            and chk._rate == sent._rate and chk._dup == sent._dup)
    r["median_ms"] = float(np.median(ms))
    r["p99_ms"] = float(np.percentile(ms, 99))
    return r


def main() -> None:
    for seed in range(3):
        print(seed, run(seed))


if __name__ == "__main__":
    main()
