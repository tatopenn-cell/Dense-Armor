"""Execution pipeline: decide whether an order leaves, and how big.

Uses ``Orca`` to read the flow of order sizes, and
dense_armor.core.signals.stats.moments to track a rolling distribution of
order sizes.

Cliente: trading desk, broker, market maker.

Note:
    Orca reads every order, because its baseline is the flow of the orders
    (about 4 ms an order, without the pressure valve). The size rule still
    decides the branch: below ``orca_pre_threshold`` times the rolling mean the
    order passes, above ``max_size_multiple`` times it is refused, and in
    between Orca is asked. If its anomaly opinion says that the size is out of
    the flow, the order goes out at the median of the recent sizes, which is
    the proposal of Orca; if not, it goes out as it is. Orca does not change
    anything by itself: the pipeline applies the proposal.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from dense_armor.core.graph.orca import Orca
from dense_armor.core.signals.stats.moments import RunningMoments


@dataclass
class OrderResult:
    """What the execution pipeline did with one order."""

    original_size: float
    sent_size: float
    reduction: float
    approved: bool
    reason: str


class ExecutionPipeline:
    """Decide if an order leaves and how big.

    Args:
        damping_threshold: fraction of size that the proposal of Orca removes above which the
            order is flagged as dampened. Default 0.30 (30%).
        max_size_multiple: if the incoming order is more than this many
            times the rolling mean, the order is refused outright.
            Default 10.0.
        orca_pre_threshold: if the order is below this many times the rolling
            mean, it passes without asking Orca for an opinion. Default
            5.0. Orca reads every order, at about 4 ms an order.
        warmup: number of orders before the rolling mean is trusted.
            Default 20.
        seed: unused, kept for interface stability.
    """

    def __init__(
        self,
        damping_threshold: float = 0.30,
        max_size_multiple: float = 10.0,
        orca_pre_threshold: float = 5.0,
        warmup: int = 20,
        seed: int = 0,
    ):
        self.orca = Orca(pressure=False)
        self._sizes: deque = deque(maxlen=60)
        self.moments = RunningMoments()
        self.damping_threshold = damping_threshold
        self.max_size_multiple = max_size_multiple
        self.orca_pre_threshold = orca_pre_threshold
        self.warmup = warmup
        self.n_orders = 0
        self.n_dampened = 0
        self.n_refused = 0
        self.n_passed_directly = 0
        self.n_through_orca = 0

    def process_order(self, size: float, tipo: float = 0.0) -> OrderResult:
        """Process one order and decide its fate."""
        self.n_orders += 1
        self.orca.update(float(size))
        out_of_flow = bool(self.orca.last["opinions"].get("anomaly"))

        mu = self.moments.mean if self.moments.count >= self.warmup else float(size)

        # troppo grande: rifiuto diretto
        if mu > 0 and size > self.max_size_multiple * mu:
            self.n_refused += 1
            self.moments.learn_one({"x": float(size)})
            return OrderResult(
                original_size=size,
                sent_size=0.0,
                reduction=1.0,
                approved=False,
                reason="size > max_size_multiple * mean",
            )

        # below the threshold: pass without asking Orca for an opinion
        if mu > 0 and size <= self.orca_pre_threshold * mu:
            self.n_passed_directly += 1
            self._sizes.append(float(size))
            self.moments.learn_one({"x": float(size)})
            return OrderResult(
                original_size=size,
                sent_size=size,
                reduction=0.0,
                approved=True,
                reason="passed without Orca (below orca_pre_threshold)",
            )

        # sopra threshold: passa da Orca
        self.n_through_orca += 1
        base = float(np.median(self._sizes)) if self._sizes else float(size)
        size_out = base if (out_of_flow and 0.0 < base < size) else float(size)
        reduction = 1.0 - size_out / max(size, 1e-12)
        self._sizes.append(size_out)

        dampened = reduction > self.damping_threshold
        if dampened:
            self.n_dampened += 1
        self.moments.learn_one({"x": float(size)})

        return OrderResult(
            original_size=size,
            sent_size=size_out,
            reduction=reduction,
            approved=True,
            reason="dampened" if dampened else "passed through Orca",
        )
