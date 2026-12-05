import subprocess
import sys
import time

import pytest

pytest.importorskip("nautilus_trader")

import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.data import Bar, BarType, QuoteTick, TradeTick
from nautilus_trader.model.enums import (
    AccountType,
    AggressorSide,
    OmsType,
    OrderSide,
    TimeInForce,
)
from nautilus_trader.model.identifiers import TradeId, Venue
from nautilus_trader.model.objects import Money, Price, Quantity
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.trading.strategy import Strategy

from dense_armor.bridges.nautilus import RiskGate, to_features
from dense_armor.core.finance import DecisionLog, PreTradeChecker

KO = TestInstrumentProvider.equity(symbol="KO", venue="SIM")


def quote(i, px, size=1000):
    return QuoteTick(
        instrument_id=KO.id,
        bid_price=Price.from_str(f"{px - 0.01:.2f}"),
        ask_price=Price.from_str(f"{px + 0.01:.2f}"),
        bid_size=Quantity.from_int(size),
        ask_size=Quantity.from_int(size),
        ts_event=(i + 1) * 1_000_000_000,
        ts_init=(i + 1) * 1_000_000_000,
    )


class Scripted(Strategy):
    def __init__(self, gate, plan):
        super().__init__()
        self.gate = gate
        self.plan = plan
        self.i = 0
        self.decisions = {}
        self.open_after = {}
        self.latency_ns = []

    def on_start(self):
        self.subscribe_quote_ticks(KO.id)

    def on_quote_tick(self, tick):
        self.open_after[self.i - 1] = self.gate.checker.open_notional(str(KO.id))
        start = time.perf_counter_ns()
        _, x = to_features(tick)
        action = self.plan.get(self.i)
        mid = 0.5 * (x["bid"] + x["ask"])
        if action == "close":
            self.close_all_positions(KO.id)
        elif action is not None:
            kind, side, qty = action
            if kind == "market":
                order = self.order_factory.market(KO.id, side, Quantity.from_int(qty))
            else:
                order = self.order_factory.limit(
                    KO.id, side, Quantity.from_int(qty), Price.from_str("50.00")
                )
            price = 50.0 if kind == "limit" else mid
            ref = price if kind == "limit" else 100.0
            self.decisions[self.i] = self.gate.submit(
                self, order, price, ref, tick.ts_event
            )
        elif self.i == 8:
            self.cancel_all_orders(KO.id)
        self.latency_ns.append(time.perf_counter_ns() - start)
        self.i += 1

    def on_event(self, event):
        self.gate.on_event(event)

    def on_stop(self):
        self.gate.flush()


def backtest(path, plan, prices, batch=2):
    checker = PreTradeChecker(
        max_notional=2_000.0,
        max_size=100.0,
        price_band=0.03,
        max_orders=100,
        window_s=3600.0,
        duplicate_window_s=0.5,
    )
    log = DecisionLog(path)
    gate = RiskGate(checker, log, batch=batch)
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id="TEST-001", logging=LoggingConfig(bypass_logging=True)
        )
    )
    engine.add_venue(
        venue=Venue("SIM"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=USD,
        starting_balances=[Money(100_000, USD)],
    )
    engine.add_instrument(KO)
    engine.add_data([quote(i, px) for i, px in enumerate(prices)])
    strategy = Scripted(gate, plan)
    engine.add_strategy(strategy)
    engine.run()
    orders = len(engine.cache.orders())
    engine.dispose()
    return strategy, log, orders


def market(side, qty):
    return ("market", side, qty)


def test_orders_out_of_limits_are_not_submitted(tmp_path):
    plan = {
        1: market(OrderSide.BUY, 101),
        2: market(OrderSide.BUY, 30),
        4: market(OrderSide.BUY, 10),
    }
    prices = [100.0, 100.0, 100.0, 100.0, 110.0, 100.0]
    strategy, log, orders = backtest(tmp_path / "a.jsonl", plan, prices)
    reasons = {i: d.reason for i, d in strategy.decisions.items()}
    assert reasons == {1: "size", 2: "notional", 4: "price_band"}
    assert orders == 0
    assert len(log) == 3 and log.verify()


def test_notional_is_released_as_the_position_closes(tmp_path):
    plan = {
        1: market(OrderSide.BUY, 10),
        3: market(OrderSide.SELL, 4),
        5: "close",
    }
    strategy, _, _ = backtest(tmp_path / "a.jsonl", plan, [100.0] * 8)
    assert strategy.open_after[2] == pytest.approx(1000.0)
    assert strategy.open_after[4] == pytest.approx(600.0)
    assert strategy.open_after[6] == pytest.approx(0.0)


def test_notional_of_a_flipped_position(tmp_path):
    plan = {1: market(OrderSide.BUY, 6), 3: market(OrderSide.SELL, 9), 5: "close"}
    strategy, _, _ = backtest(tmp_path / "a.jsonl", plan, [100.0] * 8)
    assert strategy.open_after[4] == pytest.approx(300.0)
    assert strategy.open_after[6] == pytest.approx(0.0)


def test_notional_is_released_on_cancel(tmp_path):
    plan = {1: ("limit", OrderSide.BUY, 10)}
    strategy, _, orders = backtest(tmp_path / "a.jsonl", plan, [100.0] * 12)
    assert orders == 1
    assert strategy.open_after[5] == pytest.approx(500.0)
    assert strategy.open_after[10] == pytest.approx(0.0)


def test_two_backtests_give_the_same_log_hash(tmp_path, capsys):
    plan = {
        i: market(OrderSide.BUY if i % 4 == 1 else OrderSide.SELL, 5)
        for i in range(1, 200, 2)
    }
    prices = [100.0 + (i % 7) * 0.1 for i in range(201)]
    first, log1, _ = backtest(tmp_path / "a.jsonl", plan, prices, batch=7)
    _, log2, _ = backtest(tmp_path / "b.jsonl", plan, prices, batch=7)
    assert len(log1) == 100 and log1.verify() and log2.verify()
    assert log1.last_hash == log2.last_hash
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    us = sorted(n / 1e3 for n in first.latency_ns)
    with capsys.disabled():
        print(
            f"\nlatency per event (us): median {us[len(us) // 2]:.1f}, "
            f"p99 {us[int(len(us) * 0.99)]:.1f}, max {us[-1]:.1f}"
        )


def test_trade_tick_and_bar_features():
    trade = TradeTick(
        instrument_id=KO.id,
        price=Price.from_str("100.00"),
        size=Quantity.from_int(5),
        aggressor_side=AggressorSide.BUYER,
        trade_id=TradeId("1"),
        ts_event=2_000_000_000,
        ts_init=3_000_000_000,
    )
    t, x = to_features(trade)
    assert t == 2.0 and x["price"] == 100.0 and x["size"] == 5.0
    bar = Bar(
        bar_type=BarType.from_str("KO.SIM-1-HOUR-LAST-EXTERNAL"),
        open=Price.from_str("1.00"),
        high=Price.from_str("3.00"),
        low=Price.from_str("0.50"),
        close=Price.from_str("2.00"),
        volume=Quantity.from_int(9),
        ts_event=4_000_000_000,
        ts_init=5_000_000_000,
    )
    t, x = to_features(bar)
    assert t == 4.0 and x["close"] == 2.0 and x["volume"] == 9.0
    with pytest.raises(TypeError):
        to_features(object())


def test_import_dense_armor_does_not_import_nautilus():
    code = "import sys, dense_armor; assert 'nautilus_trader' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_package_names_the_extra():
    code = (
        "import sys; sys.modules['nautilus_trader'] = None\n"
        "try:\n"
        "    import dense_armor.bridges.nautilus\n"
        "except ModuleNotFoundError as e:\n"
        "    assert 'dense-armor[nautilus]' in str(e)\n"
        "else:\n"
        "    raise SystemExit(1)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def one_order(build, prices, size=1000):
    checker = PreTradeChecker(2_000.0, 100.0, 5.0, 100, 3600.0, 0.5)
    gate = RiskGate(checker)
    account = str(KO.id)
    seen = []

    class One(Strategy):
        i = 0

        def on_start(self):
            self.subscribe_quote_ticks(KO.id)

        def on_quote_tick(self, tick):
            if self.i == 1:
                order = build(self.order_factory)
                gate.submit(self, order, float(order.price), 100.0, tick.ts_event)
            self.i += 1

        def on_event(self, event):
            gate.on_event(event)
            name = type(event).__name__
            if name.startswith("Order"):
                seen.append((name, checker.open_notional(account)))

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id="TEST-002", logging=LoggingConfig(bypass_logging=True)
        )
    )
    engine.add_venue(
        venue=Venue("SIM"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=USD,
        starting_balances=[Money(100_000, USD)],
    )
    engine.add_instrument(KO)
    engine.add_data([quote(i, px, size) for i, px in enumerate(prices)])
    engine.add_strategy(One())
    engine.run()
    engine.dispose()
    return seen, checker.open_notional(account)


def limit(price, **kwargs):
    return lambda factory: factory.limit(
        KO.id, OrderSide.BUY, Quantity.from_int(10), Price.from_str(price), **kwargs
    )


def at(ns):
    return pd.Timestamp(ns, unit="ns", tz="UTC")


@pytest.mark.parametrize(
    "event, build",
    [
        ("OrderRejected", limit("150.00", post_only=True)),
        (
            "OrderExpired",
            limit("50.00", time_in_force=TimeInForce.GTD, expire_time=at(4 * 10**9)),
        ),
        (
            "OrderDenied",
            limit("50.00", time_in_force=TimeInForce.GTD, expire_time=at(1)),
        ),
    ],
)
def test_notional_is_released_when_the_order_dies(event, build):
    seen, left = one_order(build, [100.0] * 8)
    assert event in [name for name, _ in seen]
    assert left == 0.0


def test_partial_fill_then_cancel_keeps_only_the_filled_notional():
    build = limit("100.01", time_in_force=TimeInForce.IOC)
    seen, left = one_order(build, [100.0] * 8, size=4)
    assert [n for n, _ in seen][-2:] == ["OrderFilled", "OrderCanceled"]
    assert seen[-2][1] == pytest.approx(10 * 100.01)
    assert left == pytest.approx(4 * 100.01)


def test_two_partial_fills_keep_the_whole_notional():
    prices = [100.0, 100.0, 100.0, 98.0, 100.0, 100.0]
    seen, left = one_order(limit("99.00"), prices, size=4)
    assert [n for n, _ in seen].count("OrderFilled") == 2
    assert left == pytest.approx(990.0)


def test_a_flip_reserves_the_whole_order_until_it_fills(tmp_path):
    plan = {1: market(OrderSide.BUY, 10), 3: market(OrderSide.SELL, 15)}
    strategy, _, orders = backtest(tmp_path / "a.jsonl", plan, [100.0] * 6)
    assert strategy.decisions[3].reason == "notional"
    assert orders == 1
