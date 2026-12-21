"""Realized process times: what the emulated warehouse does and no decision sees.

The state's warehouse W holds, besides layout, orders and resources, the
truth of the processes the simulator executes. A source may fix in W_0 how
long each order line and each setup of a picker actually take, for example
drawn from distributions with a replication seed. Execution takes the time
from here; planning uses the resource's time model (``tour_setup_time``,
``pick_time``), which is the planner's belief. The decision snapshot never
contains the truth (``StateAdapter``), so no decision plans with realized
times, and every policy of a replication meets the same times (common random
numbers). Without a truth, execution uses the resource's time model, as
planning does.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from ware_ops_algos.domain_models import ClassPickTime

LineKey = tuple[int, int, int]   # order, article, amount


@dataclass
class ProcessTruth:
    """Realized seconds of order lines and setups, fixed before the first decision.

    ``line_s``: per (order, article, amount) the seconds of each such line of
    the order, in position order; lines with the same key take them in turn.
    ``setup_s``: per picker the seconds of its first, second, ... setup.
    ``order_setup_s`` (optional): per order the seconds of the setup of the tour
    that holds it (a tour of several orders takes that of its smallest order
    number); with ``setup_by="order"`` it replaces every setup after a picker's
    first, so a tour has the same setup whichever picker starts it and whenever,
    and a tour whose order has none is an error. A line or setup not given here
    takes the resource's time model.

    ``first_setup_per_shift``: a picker's first setup after a shift end
    (``end_shift``) takes ``first_setup_s`` instead of its next setup, which stays
    for the setup after it; so with one resource per picker over several shifts
    every shift begins with the first setup. Off (the default), only the first
    setup of the resource is ``first_setup_s``.
    """

    line_s: Mapping[LineKey, tuple[float, ...]] = field(default_factory=dict)
    setup_s: Mapping[int, tuple[float, ...]] = field(default_factory=dict)
    first_setup_s: float | None = None
    first_setup_per_shift: bool = False
    order_setup_s: Mapping[int, float] = field(default_factory=dict)
    setup_by: str = "picker"
    _lines_taken: dict[LineKey, int] = field(default_factory=dict, init=False, repr=False)
    _setups_taken: dict[int, int] = field(default_factory=dict, init=False, repr=False)
    _new_shift: set[int] = field(default_factory=set, init=False, repr=False)

    def pick(self, pick) -> float | None:
        """Seconds of the line ``pick`` (order_number, article_id, amount), or None."""
        key = (int(pick.order_number), int(pick.article_id), int(pick.amount))
        times = self.line_s.get(key)
        if not times:
            return None
        taken = self._lines_taken.get(key, 0)
        self._lines_taken[key] = taken + 1
        return float(times[taken % len(times)])

    def continued_by(self, other: ProcessTruth) -> ProcessTruth:
        """``other`` as the continuation of this realization from now on: the lines
        and setups taken so far and the shift ends count as taken in ``other`` too,
        so whatever starts later takes ``other``'s next times. ``other`` changes."""
        other._lines_taken.update(self._lines_taken)
        other._setups_taken.update(self._setups_taken)
        other._new_shift.update(self._new_shift)
        other.first_setup_per_shift = self.first_setup_per_shift
        return other

    def end_shift(self, picker_id: int) -> None:
        """The picker's shift ended: with ``first_setup_per_shift`` its next setup is
        the first setup."""
        if self.first_setup_per_shift and self.first_setup_s is not None:
            self._new_shift.add(picker_id)

    def next_setup_first(self, picker_id: int) -> bool:
        """Whether the picker's next setup is its first (of the shift, with
        ``first_setup_per_shift``), the one of ``first_setup_s``."""
        return self._setups_taken.get(picker_id, 0) == 0 or picker_id in self._new_shift

    def setup(self, picker_id: int, order_ids: Iterable[int] = ()) -> float | None:
        """Seconds of the picker's next setup, for a tour of ``order_ids``, or None."""
        if picker_id in self._new_shift:
            self._new_shift.discard(picker_id)
            if self._setups_taken.get(picker_id, 0) > 0:
                return float(self.first_setup_s)
        taken = self._setups_taken.get(picker_id, 0)
        order_ids = [int(o) for o in order_ids]
        if self.setup_by == "order" and taken > 0:
            if not order_ids or min(order_ids) not in self.order_setup_s:
                raise ValueError(f"Picker {picker_id}: no order setup for a tour of "
                                 f"orders {order_ids}")
            self._setups_taken[picker_id] = taken + 1
            return float(self.order_setup_s[min(order_ids)])
        times = self.setup_s.get(picker_id)
        if not times or taken >= len(times):
            return None
        self._setups_taken[picker_id] = taken + 1
        return float(times[taken])


@dataclass(frozen=True)
class EmpiricalProcessingTimes:
    """Model of line and setup times, resampled from observed seconds.

    ``quantity_bounds``: upper bounds of the quantity classes; ``line_s``: per
    class the observed line seconds; ``setup_s``: the observed setup seconds;
    ``order_sd``: the spread of the order factor (``drawn``). Planning uses
    its expected values, execution a realization drawn from it. As planner
    information (process ``process_times``) it is the belief a redraw
    (``casim.events.operational_events.TruthRedraw``) and a sampled ranker
    (``casim.decision_engine.sampled_ranking``) draw from.
    """

    representation: ClassVar[str] = "empirical_processing_times"
    quantity_bounds: tuple[float, ...]
    line_s: tuple[tuple[float, ...], ...]
    setup_s: tuple[float, ...]
    order_sd: float = 0.0

    @classmethod
    def from_fit(cls, fit: Mapping) -> EmpiricalProcessingTimes:
        return cls(tuple(fit["quantity_bounds"]), tuple(map(tuple, fit["line_s"])),
                   tuple(fit["setup_s"]), float(fit.get("order_sd", 0.0)))

    def expected_pick_time(self) -> ClassPickTime:
        """The expected line time by class: the class mean (the factor has mean 1)."""
        return ClassPickTime(self.quantity_bounds,
                             tuple(float(np.mean(pool)) for pool in self.line_s))

    @property
    def expected_setup_s(self) -> float:
        return float(np.mean(self.setup_s))


def drawn(model: EmpiricalProcessingTimes, seed: int, key: int, orders: Iterable,
          pickers: Iterable[int], first_setup_s: float,
          setup_by: str = "picker") -> ProcessTruth:
    """The realization of ``model``: the time of every order line and of every
    setup of a picker.

    A line's time is drawn from its quantity class with a stream seeded by
    (seed, key, order) and one draw per position; a picker's setups from a
    stream seeded by (seed, key, picker), after a first setup of
    ``first_setup_s``. The lines of an order are slow or fast together: each is
    multiplied by the order's factor, lognormal with mean 1 and standard
    deviation ``order_sd``, from a stream of its own, so the line draws do not
    change with it. Every policy of a replication therefore meets the same line
    times. With ``setup_by="order"`` every setup after a picker's first is drawn
    per order instead, from a stream seeded by (seed, key, order)
    (``ProcessTruth.order_setup_s``), so every policy also meets the same setup
    for the same tour; with ``"picker"`` (the default) a tour's setup depends on
    which picker starts it and how many setups that picker has had.
    """
    if setup_by not in ("picker", "order"):
        raise ValueError("setup_by: picker or order")
    orders = list(orders)
    bounds, pools = model.quantity_bounds, model.line_s
    sigma = float(np.sqrt(np.log1p(model.order_sd ** 2)))
    line_s: dict[LineKey, tuple[float, ...]] = {}
    for order in orders:
        uniforms = np.random.default_rng([seed, key, 1, int(order.order_id)]).random(
            len(order.order_positions))
        factor = 1.0 if sigma == 0.0 else float(np.exp(
            np.random.default_rng([seed, key, 3, int(order.order_id)]).normal(
                -sigma ** 2 / 2, sigma)))
        for position, u in zip(order.order_positions, uniforms):
            pool = pools[bisect_left(bounds, position.amount)]
            line = (int(order.order_id), int(position.article_id), int(position.amount))
            line_s[line] = (*line_s.get(line, ()), factor * float(pool[int(u * len(pool))]))
    setups = model.setup_s
    setup_s = {}
    for picker in pickers:
        uniforms = np.random.default_rng([seed, key, 2, int(picker)]).random(len(orders))
        setup_s[picker] = (float(first_setup_s),
                           *(float(setups[int(u * len(setups))]) for u in uniforms))
    order_setup_s = {} if setup_by == "picker" else {
        int(order.order_id): float(setups[int(
            np.random.default_rng([seed, key, 4, int(order.order_id)]).random() * len(setups))])
        for order in orders}
    return ProcessTruth(line_s=line_s, setup_s=setup_s, first_setup_s=float(first_setup_s),
                        order_setup_s=order_setup_s, setup_by=setup_by)
