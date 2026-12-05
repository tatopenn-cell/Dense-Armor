# NautilusTrader bridge

NautilusTrader runs data, execution and backtests as a stream of events. This bridge lets a strategy read those events as Dense-Armor features, stop an order that is out of limits before it is sent, and keep a hash-chained record of every decision. It controls risk and keeps a trace: it does not make a strategy more profitable.

It needs Python 3.12 or newer:

```bash
pip install "dense-armor[nautilus]"
```

## 1. An event as features

`to_features(event)` takes a `QuoteTick`, a `TradeTick` or a `Bar` and returns the time of the event in seconds and a dict of floats.

```python
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from dense_armor.bridges.nautilus import to_features

tick = QuoteTick(
    InstrumentId.from_str("KO.SIM"),
    Price.from_str("99.99"), Price.from_str("100.01"),
    Quantity.from_int(10), Quantity.from_int(20),
    2_000_000_000, 3_000_000_000,
)
print(to_features(tick))
```

```
(2.0, {'bid': 99.99, 'ask': 100.01, 'bid_size': 10.0, 'ask_size': 20.0})
```

The time is `ts_event`, never the wall clock, so a replay of the same data gives the same input.

## 2. A gate in front of the orders

`RiskGate` holds a [`PreTradeChecker`](../finance/index.md) and, if given, a `DecisionLog`. The strategy keeps it as an attribute and changes three things.

```python
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from dense_armor.bridges.nautilus import RiskGate, to_features
from dense_armor.core.finance import PreTradeChecker


class Buyer(Strategy):
    def __init__(self):
        super().__init__()
        self.gate = RiskGate(PreTradeChecker(10_000.0, 100.0, 0.03, 100, 3600.0, 1.0))

    def on_start(self):
        self.subscribe_quote_ticks(InstrumentId.from_str("KO.SIM"))

    def on_quote_tick(self, tick):
        t, x = to_features(tick)
        order = self.order_factory.market(
            tick.instrument_id, OrderSide.BUY, Quantity.from_int(5)
        )
        self.gate.submit(self, order, x["ask"], x["bid"], tick.ts_event)

    def on_event(self, event):
        self.gate.on_event(event)

    def on_stop(self):
        self.gate.flush()


print(type(Buyer().gate).__name__)
```

```
RiskGate
```

- `submit` replaces `submit_order`. It returns the decision, and sends the order only if it is approved.
- `on_event` passes the order events to the gate, which updates the reserved notional.
- `flush` writes the records still in the buffer.

The two prices of `submit` are the price of the order and the reference price of the price band. The strategy chooses both.

## 3. When the notional is released

An approved order reserves `quantity * price`.

| What happens | Reserved notional |
|---|---|
| The order fills | stays, while the position is held |
| A fill reduces the position | released in proportion |
| The order is canceled, expired, denied or rejected | the unfilled part is released |
| A reduce-only order is sent | nothing is reserved and no check is made |

An order that inverts a position and is not reduce-only reserves its whole size until it fills, including the part that closes. This is on the safe side: such an order can be refused for `notional`. To avoid it, close with a reduce-only order and then open.

## 4. A backtest that repeats

[`examples/nautilus_backtest.py`](https://github.com/tatopenn-cell/Dense-Armor/blob/master/examples/nautilus_backtest.py) runs a synthetic backtest of 2000 quotes ten times, with an order every tenth quote and a log written every 100 records.

```bash
python examples/nautilus_backtest.py
```

On an Intel i5-8250U, Windows, Python 3.12.10:

| Measure | Value over 10 runs |
|---|---|
| Distinct final log hashes | 1 |
| First call of the process | 555 µs (one value) |
| Median of `on_quote_tick` | 1.8 to 1.9 µs |
| p99 of `on_quote_tick` | 141 to 159 µs |

Nine quotes in ten send no order, so the median is the cost of reading an event, and the p99 is the cost of an order. The bridge compiles nothing with JAX. A write of the log reads the whole file again, so its cost grows with the length of the log.

## Details

- The checker counts one account per instrument: `max_notional` is a limit for each instrument, not for the whole venue account.
- The contract multiplier is not applied.
- The checker needs times that do not decrease. With several instruments, the events must arrive in `ts_event` order.
- The reserved notional is kept in memory. After a restart the gate does not know the positions already open.
