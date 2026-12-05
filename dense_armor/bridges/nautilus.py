"""NautilusTrader bridge.

Turns NautilusTrader market data events into the feature dicts of
Dense-Armor, puts a :class:`~dense_armor.core.finance.PreTradeChecker`
in front of order submission and writes every decision to a
:class:`~dense_armor.core.finance.DecisionLog`.

Every time used here is the ``ts_event`` of an event, never the wall clock.

Needs the optional dependency: ``pip install dense-armor[nautilus]``
(Python 3.12 or newer).
"""

from __future__ import annotations

from typing import Any

try:
    from nautilus_trader.model.data import Bar, QuoteTick, TradeTick
    from nautilus_trader.model.enums import OrderSide
    from nautilus_trader.model.events import (
        OrderCanceled,
        OrderDenied,
        OrderExpired,
        OrderFilled,
        OrderRejected,
    )
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "dense_armor.bridges.nautilus needs nautilus_trader: "
        "pip install dense-armor[nautilus] (Python 3.12 or newer)"
    ) from exc

from dense_armor.core.finance import Decision, DecisionLog, PreTradeChecker

__all__ = ["to_features", "RiskGate"]

_TERMINAL = (OrderCanceled, OrderDenied, OrderExpired, OrderRejected)


def to_features(event: Any) -> tuple[float, dict[str, float]]:
    """Convert a quote tick, trade tick or bar to ``(t, features)``.

    Args:
        event: a ``QuoteTick``, ``TradeTick`` or ``Bar``.

    Returns:
        ``t``, the ``ts_event`` of the event in seconds, and a dict of
        floats usable with ``learn_one`` and ``predict_one``.

    Raises:
        TypeError: for any other kind of event.
    """
    if isinstance(event, QuoteTick):
        x = {
            "bid": float(event.bid_price),
            "ask": float(event.ask_price),
            "bid_size": float(event.bid_size),
            "ask_size": float(event.ask_size),
        }
    elif isinstance(event, TradeTick):
        x = {
            "price": float(event.price),
            "size": float(event.size),
            "aggressor_side": float(int(event.aggressor_side)),
        }
    elif isinstance(event, Bar):
        x = {
            "open": float(event.open),
            "high": float(event.high),
            "low": float(event.low),
            "close": float(event.close),
            "volume": float(event.volume),
        }
    else:
        raise TypeError(
            f"expected QuoteTick, TradeTick or Bar, got {type(event).__name__}"
        )
    return event.ts_event / 1e9, x


class RiskGate:
    """Pre-trade control and decision log for the orders of one strategy.

    The account given to the checker is the instrument id. An approved
    order reserves ``quantity * price`` of notional. The reservation stays
    while the position it opened is held, is released in proportion when
    a fill reduces the position, and the unfilled part is released when
    the order is canceled, denied, expired or rejected. A reduce-only
    order is submitted without a check, because it cannot add exposure.

    The contract multiplier is not applied. The checker needs times that
    do not decrease, so events of several instruments must arrive in
    ``ts_event`` order.

    The gate holds a Strategy, it does not subclass it: call
    :meth:`submit` instead of ``submit_order``, pass every order event to
    :meth:`on_event` from ``Strategy.on_event``, and call :meth:`flush`
    from ``Strategy.on_stop``.

    Args:
        checker: the pre-trade checker.
        log: the decision log, or ``None`` to keep no log.
        batch: how many records are buffered before ``append_many``.
    """

    def __init__(
        self,
        checker: PreTradeChecker,
        log: DecisionLog | None = None,
        batch: int = 100,
    ) -> None:
        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        self.checker = checker
        self.log = log
        self.batch = batch
        self._buffer: list[tuple[float, dict]] = []
        self._pending: dict[str, list] = {}
        self._held: dict[str, list[float]] = {}

    def submit(
        self,
        strategy: Any,
        order: Any,
        price: float,
        ref_price: float,
        ts_event: int,
    ) -> Decision:
        """Check ``order`` and submit it through ``strategy`` if approved.

        Args:
            strategy: the NautilusTrader strategy that owns the order.
            order: the order, built by ``strategy.order_factory``.
            price: the price used for the check and for the notional.
            ref_price: the reference price of the price band.
            ts_event: nanoseconds, from the event that caused the order.

        Returns:
            The decision. A rejected order is not submitted.
        """
        account = str(order.instrument_id)
        side = "buy" if order.side == OrderSide.BUY else "sell"
        size = float(order.quantity)
        t = ts_event / 1e9
        if order.is_reduce_only:
            decision = Decision(True, "reduce_only")
        else:
            decision = self.checker.check(account, side, size, price, ref_price, t=t)
        self._record(
            t,
            {
                "instrument": account,
                "side": side,
                "size": size,
                "price": float(price),
                "approved": decision.approved,
                "reason": decision.reason,
            },
        )
        if decision.approved:
            if not order.is_reduce_only:
                key = str(order.client_order_id)
                self._pending[key] = [account, float(price), size]
            strategy.submit_order(order)
        return decision

    def on_event(self, event: Any) -> None:
        """Update the reserved notional from an order event."""
        if isinstance(event, OrderFilled):
            self._on_fill(event)
        elif isinstance(event, _TERMINAL):
            entry = self._pending.pop(str(event.client_order_id), None)
            if entry is not None:
                account, price, left = entry
                self._release(account, left * price)

    def flush(self) -> None:
        """Write the buffered records with one ``append_many`` call."""
        if self.log is not None and self._buffer:
            self.log.append_many(self._buffer)
            self._buffer.clear()

    def _on_fill(self, event: Any) -> None:
        account = str(event.instrument_id)
        key = str(event.client_order_id)
        qty = float(event.last_qty)
        sign = 1.0 if event.order_side == OrderSide.BUY else -1.0
        held = self._held.setdefault(account, [0.0, 0.0])
        position, notional = held
        reduced = min(qty, abs(position)) if position * sign < 0 else 0.0
        entry = self._pending.get(key)
        if reduced:
            freed = notional * reduced / abs(position)
            notional -= freed
            self._release(account, freed)
        if entry is not None:
            price = entry[1]
            entry[2] -= qty
            if entry[2] <= 1e-9:
                del self._pending[key]
            if reduced:
                self._release(account, reduced * price)
            notional += (qty - reduced) * price
        position += sign * qty
        if abs(position) <= 1e-9:
            position, notional = 0.0, 0.0
        held[0], held[1] = position, notional

    def _release(self, account: str, notional: float) -> None:
        notional = min(notional, self.checker.open_notional(account))
        if notional > 0.0:
            self.checker.release(account, notional)

    def _record(self, t: float, payload: dict) -> None:
        if self.log is None:
            return
        self._buffer.append((t, payload))
        if len(self._buffer) >= self.batch:
            self.flush()
