"""One historic picking day of the WMS export, replayed with its recorded decisions.

Lines are assigned to days by timestamp (the order's pick date, R0.4 of
``docs/ijpe/plan.md``), and located on the warehouse graph of
``data/layout.csv`` by (aisle, house, place). Left out, and counted in
``excluded``: lines without a pick node in the layout (aisle 10 and one
location in aisle 7), and orders picked by more than one picker, which a
recorded tour cannot hold. Pickers are numbered per day in the order of their
first line; ``casim.sources.recorded`` builds the state, the recorded plan
and the pauses.

A login is not always one person (the use case partner: the system allows
one order at a time per login, yet the scan windows of some orders of one
login overlap), and the scans do not tell how many people worked. Staffing is
therefore an assumption: ``extra_pickers`` adds pickers to the logins, for a
sensitivity run. An extra picker arrives at the shift start (``presence:
shift``) or at the median arrival of the logins (``presence: arrival``) and
never leaves; it takes breaks and setups like a login's picker.

With ``non_picking=fitted`` the source builds W_0 from the day's fit
(``scripts/ijpe/fit_non_picking.py``, fitted on the other study days):
breaks are timed departures drawn per picker and window; the realized time of
every order line and of every setup of a picker is fixed in the process
truth (``casim.domain_objects.process_truth``), drawn from the fitted
distributions with ``seed``; the resources plan with the means (setup, and
line time by quantity class, ``ClassPickTime``). A line's time is drawn from
a stream seeded by seed, day and order (one draw per position), a picker's
setups from a stream seeded by seed, day and picker, so every policy of a
replication meets the same times. A picker's first setup of the day is the
fixed ``tour_setup_time`` that defines its arrival, since no gap before its
first tour is observed.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from casim.domain_objects.process_truth import EmpiricalProcessingTimes, drawn
from casim.domain_objects.sim_domain import SimWarehouseDomain
from casim.events.base_events import Event
from casim.events.operational_events import PickerArrival
from casim.sources.grid_layout import GridLayout
from casim.sources.recorded import RecordedReplay, RecordedRow, TimeModel


STUDY_DAYS = ("2026-04-11", "2026-04-13", "2026-04-14", "2026-04-15",
              "2026-04-16", "2026-04-17")
# The scheduled breaks around 08:00 and 12:00: a picker's longest spell
# without a record of at least 10 minutes starting in each window is its break
# (scripts/ijpe/fit_non_picking.py).
BREAK_WINDOWS = ((7.0 * 3600, 9.5 * 3600), (10.5 * 3600, 13.5 * 3600))
BREAK_MIN_S = 600.0
DEPARTURE_HOURS = (10, 12, 14, 16)
STAGING_MINUTES = 30
NON_PICKING = ("recorded", "fitted", "fixed")
# The canonical tables of the WMS export (scripts/ijpe/canonical.py writes them).
CANONICAL = Path(__file__).resolve().parent / "data" / "canonical"
TEXT = {"order_id": str, "picker": str, "customer": str, "day": str, "list": str}


def day_lines(day: str, tables: Path = CANONICAL) -> tuple[pd.DataFrame, dict[str, int]]:
    """The recorded lines of the cohort picked on ``day``, and what the cohort
    leaves out that day (``excluded.csv``).

    Columns: ``order``, ``article``, ``quantity``, ``node`` (pick node), ``picker``
    (login), ``start``, ``end`` (timestamps), ``row`` (sheet row), ``customer``.
    """
    orders = pd.read_csv(tables / "orders.csv", dtype=TEXT)
    orders = orders[orders["day"] == str(day)]
    lines = pd.read_csv(tables / "lines.csv", dtype=TEXT)
    lines = lines.merge(orders[["order_id", "customer"]], on="order_id", how="inner")
    frame = pd.DataFrame({
        "order": lines["order_id"].to_numpy(), "article": lines["article"].astype("int64").to_numpy(),
        "quantity": lines["quantity"].astype("int64").to_numpy(),
        "node": list(zip(lines["x"].astype(float), lines["y"].astype(float))),
        "picker": lines["picker"].to_numpy(), "start": pd.to_datetime(lines["start"]).to_numpy(),
        "end": pd.to_datetime(lines["end"]).to_numpy(), "row": lines["row"].astype("int64").to_numpy(),
        "customer": lines["customer"].to_numpy()}, index=lines["row"].astype("int64").to_numpy())
    excluded = pd.read_csv(tables / "excluded.csv", dtype={"day": str})
    excluded = excluded[excluded["day"] == str(day)]
    return frame, {item: int(count) for item, count in zip(excluded["item"], excluded["count"])}


def store_slot(store, count: int, shares=None) -> int:
    """A neutral, reproducible slot index of a store (SHA-256 of its number): the
    synthetic dispatch plan of docs/ijpe/departure_fallback.md, shared by the day
    and the week (scenarios/ijpe_week). Without ``shares`` the slots are equally
    likely (the hash modulo ``count``); with ``shares`` (one per slot, summing to
    1) the hash read as a number in [0, 1) falls into the slot of that share, so
    every profile orders the stores the same way and only cuts them elsewhere."""
    value = int.from_bytes(sha256(str(store).encode("utf-8")).digest()[:8], "big")
    if shares is None:
        return value % count
    return min(int(np.searchsorted(np.cumsum(shares), value / 2.0 ** 64, side="right")),
               count - 1)


def fixed_departure_hour(customer: str) -> int:
    """Synthetic daily store slot, independent of recorded picking times."""
    return DEPARTURE_HOURS[store_slot(customer, len(DEPARTURE_HOURS))]


def _day_key(day: str) -> int:
    return int(pd.Timestamp(day).strftime("%Y%m%d"))


def apply_fitted_times(domain: SimWarehouseDomain, fit: dict, seed: int, key: int, orders,
                       pickers, first_setup_s: float) -> None:
    """Truth: the realized line and setup times drawn from the fit. Belief: the
    resources plan with the means (setup, and line time by quantity class)."""
    model = EmpiricalProcessingTimes.from_fit(fit)
    domain.truth = drawn(model, seed, key, orders, pickers, first_setup_s)
    planning = model.expected_pick_time()
    for picker in domain.resources.resources:
        picker.tour_setup_time = model.expected_setup_s
        picker.pick_time_model = planning
        picker.time_per_pick = None   # no second, class-free line time


def draw_breaks(fit: dict, roster: dict[int, tuple[float, float]], seed: int, day: int
                ) -> list[tuple[int, float, float]]:
    """(picker, request time, duration): per picker present in a break window, its
    break with the fitted share, start and duration drawn together."""
    rng = np.random.default_rng([seed, day, 0])
    drawn = []
    for picker, (arrival, departure) in sorted(roster.items()):
        for brk in fit["breaks"]:
            low, high = brk["window"]
            present = min(departure, high) > max(arrival, low)
            if brk["samples"] and present and rng.random() < brk["share"]:
                start, duration = brk["samples"][rng.integers(len(brk["samples"]))]
                if arrival <= start <= departure:
                    drawn.append((picker, float(start), float(duration)))
    return drawn


def process_truth(fit: dict, seed: int, day: int, orders, pickers, first_setup_s: float):
    """The process truth of the fitted day: ``casim.domain_objects.process_truth.drawn``
    with the day as stream key."""
    return drawn(EmpiricalProcessingTimes.from_fit(fit), seed, day, orders, pickers,
                 first_setup_s)


class ScenarioSource:
    def __init__(self, data_dir: Path, *, day: str, shift_start_s: float,
                 pause_threshold_s: float | None, speed: float, time_per_pick: float,
                 tour_setup_time: float, per_unit_s: float | None = None,
                 setup_in_gap: bool = False,
                 presence: str = "shift", due_plan: str | None = None,
                 stops_in_tours: bool = False, non_picking: str = "recorded",
                 breaks=None, seed: int = 0, extra_pickers: int = 0, fit: str | None = None,
                 workers: str | None = None):
        """``non_picking`` (time a picker is present and not picking):

        - ``recorded``: the recorded pauses (and with ``stops_in_tours`` the
          stops) over the threshold, as timed departures (the trace-driven
          diagnostic);
        - ``fitted``: breaks, tour setup and line time from the day's fit
          (``data/non_picking/<day>.json``, or ``fit`` relative to the data
          directory, for example ``non_picking/week.json``), drawn with ``seed``;
          ``breaks`` as a list of ``[start_s, end_s]`` replaces the fitted
          breaks by the same breaks for every picker (a shared roster);
          ``breaks: recorded`` gives each login the break spells the fit found
          on the day (``break_spells``, which only ``week.json`` holds). In an
          anchored run (``pause_threshold_s`` null) every tour is held to its
          recorded start and there are no breaks; only the times are fitted
          (the historical replay of docs/ijpe/workforce_availability_audit.md);
        - ``fixed``: the ``breaks`` list for every picker, with the
          deterministic setup and pick times.

        ``extra_pickers``: pickers added to the logins (present from the
        shift start or the median arrival, never leaving); needs presence
        ``shift`` or ``arrival``.

        ``workers``: a file relative to the data directory holding, per day,
        order -> worker (a login number of the day). Such an order is executed
        by that login's picker instead of its own login's, in the worker's
        recorded tour order (the physical-stream reconstruction of
        ``scripts/ijpe/physical_streams.py``). The recorded login of every
        order stays in ``login_by_order``. A worker numbered past the zone
        logins is a login of the day with records outside the zone only (part
        of the partner's count); it becomes a picker of its own, present from
        its first such order.
        """
        if non_picking not in NON_PICKING:
            raise ValueError(f"unknown IJPE non-picking time: {non_picking}")
        if non_picking == "fixed" and breaks is None:
            raise ValueError("non_picking fixed needs a break list")
        if non_picking == "recorded" and breaks is not None:
            raise ValueError("a break list goes with non_picking fixed or fitted")
        if extra_pickers < 0:
            raise ValueError("extra_pickers must not be negative")
        if extra_pickers and presence not in ("shift", "arrival"):
            raise ValueError("extra pickers need presence shift or arrival (they never leave)")
        if due_plan not in (None, "fixed_dispatch"):
            raise ValueError(f"unknown IJPE due plan: {due_plan}")
        self.due_plan = due_plan
        self.day = str(day)
        data_dir = Path(data_dir)
        tables = data_dir / "canonical"
        layout, _ = GridLayout().build(tables / "layout.csv")
        lines, self.excluded = day_lines(self.day, tables)
        midnight = pd.Timestamp(day)
        lines = lines.sort_values(["start", "row"])
        if (lines.groupby("order")["customer"].nunique() != 1).any():
            raise ValueError("an order belongs to several stores")
        self.customer_by_order = lines.groupby("order")["customer"].first().to_dict()
        picker_ids = {picker: index for index, picker in enumerate(lines["picker"].unique())}
        self.login_by_order = {int(line.order): picker_ids[line.picker] for line in lines.itertuples()}
        worker_by_order = dict(self.login_by_order)
        if workers:
            given = json.loads((data_dir / workers).read_text()).get(self.day, {})
            # A worker numbered from len(picker_ids) on is a login of the day
            # without zone lines (records outside the zone only); such workers
            # get the next picker numbers, in the order of their numbers.
            outside = sorted({int(w) for w in given.values() if int(w) >= len(picker_ids)})
            renumber = {w: len(picker_ids) + k for k, w in enumerate(outside)}
            for order, worker in given.items():
                if int(order) not in worker_by_order or int(worker) < 0:
                    raise ValueError(f"workers: order {order} or worker {worker} is not of {self.day}")
                worker_by_order[int(order)] = renumber.get(int(worker), int(worker))
        self.worker_by_order = worker_by_order
        rows = [RecordedRow(picker=worker_by_order[int(line.order)], order=int(line.order),
                            article=int(line.article), quantity=int(line.quantity),
                            node=line.node, start_s=(line.start - midnight).total_seconds(),
                            end_s=(line.end - midnight).total_seconds())
                for line in lines.itertuples()]
        # For the fit (scripts/ijpe/fit_non_picking.py): the export rows replayed
        # and the picker numbers.
        self.picker_ids, self.rows_kept = picker_ids, tuple(lines["row"])
        self.replay = RecordedReplay(
            rows, layout, TimeModel(float(speed), float(time_per_pick), float(tour_setup_time),
                                    None if per_unit_s is None else float(per_unit_s)),
            shift_start_s=float(shift_start_s),
            pause_threshold_s=None if pause_threshold_s is None else float(pause_threshold_s),
            setup_in_gap=setup_in_gap, presence=presence,
            stops_in_tours=stops_in_tours)
        self._domain: SimWarehouseDomain | None = None
        self._fit: dict | None = None
        self.seed = int(seed)
        roster = self.replay.roster()
        arrival = (float(shift_start_s) if presence == "shift"
                   else float(np.median([first for first, _ in roster.values()])))
        last = max(end for _, end in roster.values())
        n = len(self.replay.pickers)
        self.extra_pickers = {n + k: (arrival, last) for k in range(int(extra_pickers))}
        self.pickers = [*self.replay.pickers, *self.extra_pickers]
        fixed_breaks = None if breaks is None or breaks == "recorded" else [
            (picker, float(start), float(end) - float(start))
            for start, end in breaks for picker in self.pickers]
        if breaks == "recorded" and non_picking != "fitted":
            raise ValueError("breaks recorded go with non_picking fitted")
        if non_picking == "fixed":
            self.replay.absences = fixed_breaks
        elif non_picking == "fitted":
            if pause_threshold_s is None and breaks is not None:
                raise ValueError("an anchored run has no breaks (each tour waits for its start)")
            path = data_dir / (fit if fit else f"non_picking/{self.day}.json")
            if not path.exists():
                raise ValueError(f"{path} is missing: python -m scripts.ijpe.fit_non_picking")
            self._fit = json.loads(path.read_text())
            if pause_threshold_s is None:
                self.replay.absences = None
            elif breaks == "recorded":
                self.replay.absences = [(int(p), float(a), float(d))
                                        for p, a, d in self._fit["break_spells"][self.day]]
            else:
                self.replay.absences = (fixed_breaks if fixed_breaks is not None else draw_breaks(
                    self._fit, {**roster, **self.extra_pickers}, self.seed, _day_key(self.day)))

    def initial_state(self) -> SimWarehouseDomain:
        self._domain = self.replay.domain()
        template = self._domain.resources.resources[0]
        for picker in self.extra_pickers:
            extra = copy.deepcopy(template)
            extra.id = picker
            self._domain.resources.resources.append(extra)
        if self._fit is not None:
            apply_fitted_times(self._domain, self._fit, self.seed, _day_key(self.day),
                               self._domain.orders.orders, self.pickers,
                               self.replay.time_model.tour_setup_time)
        if self.due_plan == "fixed_dispatch":
            for order in self._domain.orders.orders:
                hour = fixed_departure_hour(self.customer_by_order[str(order.order_id)])
                order.due_date = hour * 3600 - STAGING_MINUTES * 60
        return self._domain

    def events(self) -> Iterator[Event]:
        events = [*self.replay.events(self._domain),
                  *(PickerArrival(time=arrival, picker_id=picker)
                    for picker, (arrival, _) in self.extra_pickers.items())]
        return iter(sorted(events, key=lambda event: event.time))
