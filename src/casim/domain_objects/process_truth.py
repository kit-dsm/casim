"""Realized process times: what the emulated warehouse does and no decision sees.

The state's warehouse W holds, besides layout, orders and resources, the
truth of the processes the simulator executes. A source may fix in W_0 how
long each order line and each setup of a picker actually take, for example
drawn from a generating process model with a replication seed (``drawn``).
Execution takes the time from here; planning uses the resource's time model
(``tour_setup_time``, ``pick_time``), the expectations of the planner's
predictive model in ``PlannerInformation``. The decision snapshot never
contains the truth (``StateAdapter``), so no decision plans with realized
times, and every policy of a replication meets the same times (common random
numbers). Without a truth, execution uses the resource's time model, as
planning does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from ware_ops_algos.domain_models import EmpiricalProcessingTimes, RandomStreams, StreamPurpose

LineKey = tuple[int, int, int]   # order, article, amount


@dataclass
class ProcessTruth:
    """Realized seconds of order lines and setups, fixed before the first decision.

    ``line_s``: per (order, article, amount) the seconds of each such line of
    the order, in position order; lines with the same key take them in turn.
    ``setup_s``: per picker the seconds of its first, second, ... setup.
    A line or setup not given here takes the resource's time model.
    """

    line_s: Mapping[LineKey, tuple[float, ...]] = field(default_factory=dict)
    setup_s: Mapping[int, tuple[float, ...]] = field(default_factory=dict)
    _lines_taken: dict[LineKey, int] = field(default_factory=dict, init=False, repr=False)
    _setups_taken: dict[int, int] = field(default_factory=dict, init=False, repr=False)

    def pick(self, pick) -> float | None:
        """Seconds of the line ``pick`` (order_number, article_id, amount), or None."""
        key = (int(pick.order_number), int(pick.article_id), int(pick.amount))
        times = self.line_s.get(key)
        if not times:
            return None
        taken = self._lines_taken.get(key, 0)
        self._lines_taken[key] = taken + 1
        return float(times[taken % len(times)])

    def setup(self, picker_id: int) -> float | None:
        """Seconds of the picker's next setup, or None."""
        times = self.setup_s.get(picker_id)
        taken = self._setups_taken.get(picker_id, 0)
        if not times or taken >= len(times):
            return None
        self._setups_taken[picker_id] = taken + 1
        return float(times[taken])


def drawn(model: EmpiricalProcessingTimes, streams: RandomStreams, orders: Iterable,
          pickers: Iterable[int], first_setup_s: float) -> ProcessTruth:
    """The realization of the generating ``model``: the time of every order
    line and of every setup of a picker.

    An order's lines are drawn together (``EmpiricalProcessingTimes.line_times``,
    which keeps the order's correlation), from the order's own streams; a
    picker gets a first setup of ``first_setup_s`` and then one drawn setup per
    order, from its own stream. The streams must be of purpose
    ``REALIZATION``: a prediction never yields the truth.
    """
    assert streams.purpose is StreamPurpose.REALIZATION
    orders = list(orders)
    line_s: dict[LineKey, tuple[float, ...]] = {}
    for order in orders:
        times = model.line_times(streams, int(order.order_id),
                                 [position.amount for position in order.order_positions])
        for position, time in zip(order.order_positions, times):
            line = (int(order.order_id), int(position.article_id), int(position.amount))
            line_s[line] = (*line_s.get(line, ()), time)
    setup_s = {picker: (float(first_setup_s),
                        *model.setup_times(streams, int(picker), len(orders)))
               for picker in pickers}
    return ProcessTruth(line_s=line_s, setup_s=setup_s)
