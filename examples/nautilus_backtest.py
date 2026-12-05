"""A deterministic NautilusTrader backtest through the Dense-Armor risk gate.

The prices are synthetic and the order rule has no claim on returns. The run is
repeated: every repetition must give the same final log hash, and the time of
``on_quote_tick`` is reported as the interval over the repetitions.

    python examples/nautilus_backtest.py
"""

from __future__ import annotations

import platform
import tempfile
import time
from pathlib import Path

import numpy as np
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.enums import AccountType, OmsType, OrderSide
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money, Price, Quantity
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.trading.strategy import Strategy

from dense_armor.bridges.nautilus import RiskGate, to_features
from dense_armor.core.finance import DecisionLog, PreTradeChecker

N_EVENTS = 2000
N_RUNS = 10
INSTRUMENT = TestInstrumentProvider.equity(symbol="KO", venue="SIM")


def synthetic_quotes():
    mid = 100.0 + np.cumsum(np.random.default_rng(0).normal(0.0, 0.2, N_EVENTS))
    return [
        QuoteTick(
            instrument_id=INSTRUMENT.id,
            bid_price=Price.from_str(f"{px - 0.01:.2f}"),
            ask_price=Price.from_str(f"{px + 0.01:.2f}"),
            bid_size=Quantity.from_int(1000),
            ask_size=Quantity.from_int(1000),
            ts_event=(i + 1) * 1_000_000_000,
            ts_init=(i + 1) * 1_000_000_000,
        )
        for i, px in enumerate(mid)
    ]


class Alternating(Strategy):
    def __init__(self, gate):
        super().__init__()
        self.gate = gate
        self.i = 0
        self.ref = None
        self.ns = []

    def on_start(self):
        self.subscribe_quote_ticks(INSTRUMENT.id)

    def on_quote_tick(self, tick):
        start = time.perf_counter_ns()
        _, x = to_features(tick)
        mid = 0.5 * (x["bid"] + x["ask"])
        self.ref = mid if self.ref is None else 0.95 * self.ref + 0.05 * mid
        if self.i % 10 == 0:
            side = OrderSide.BUY if self.i % 20 == 0 else OrderSide.SELL
            order = self.order_factory.market(INSTRUMENT.id, side, Quantity.from_int(5))
            self.gate.submit(self, order, mid, self.ref, tick.ts_event)
        self.ns.append(time.perf_counter_ns() - start)
        self.i += 1

    def on_event(self, event):
        self.gate.on_event(event)

    def on_stop(self):
        self.gate.flush()


def run(quotes, path):
    checker = PreTradeChecker(
        max_notional=10_000.0,
        max_size=100.0,
        price_band=0.005,
        max_orders=100,
        window_s=3600.0,
        duplicate_window_s=1.0,
    )
    log = DecisionLog(path)
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id="EXAMPLE-001", logging=LoggingConfig(bypass_logging=True)
        )
    )
    engine.add_venue(
        venue=Venue("SIM"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=USD,
        starting_balances=[Money(100_000, USD)],
    )
    engine.add_instrument(INSTRUMENT)
    engine.add_data(quotes)
    strategy = Alternating(RiskGate(checker, log, batch=100))
    engine.add_strategy(strategy)
    engine.run()
    engine.dispose()
    assert log.verify()
    return len(log), log.last_hash, np.array(strategy.ns) / 1e3


def main():
    quotes = synthetic_quotes()
    with tempfile.TemporaryDirectory() as d:
        runs = [run(quotes, Path(d) / f"{k}.jsonl") for k in range(N_RUNS)]
    hashes = {h for _, h, _ in runs}
    print(f"{platform.processor()}, Python {platform.python_version()}")
    print(f"{N_RUNS} runs of {N_EVENTS} events, {runs[0][0]} log records each")
    print(f"distinct final hashes: {len(hashes)} ({runs[0][1][:16]})")
    print(f"first call of the process: {runs[0][2][0]:.1f} us")
    for name, q in (("median", 50), ("p99", 99)):
        values = [np.percentile(us[1:], q) for _, _, us in runs]
        print(f"{name} per event: {min(values):.1f} to {max(values):.1f} us")


if __name__ == "__main__":
    main()
