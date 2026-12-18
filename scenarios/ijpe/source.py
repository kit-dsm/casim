"""The IJPE case: the recorded order stream with the world around it.

``casim.sources.order_stream`` reads the orders and lines of the canonical
tables (``data/canonical``, ``scripts/ijpe/data.py``); this source adds what the
case says happens to them and no decision controls, each from one parameter of
``source`` in ``scenario.yaml``:

- ``days``: the study days simulated, one date or a list. The epoch is
  midnight of the first; the orders of the other days are left out, so one day
  runs alone from an empty warehouse;
- ``disruptions``: named disruptions, applied first in the order of their
  names; variants add them. ``type`` is one of
  - ``order_move``: the selected orders arrive at ``at`` and no longer at their
    release;
  - ``order_injection``: ``copies`` copies of ``templates/<template>.csv``
    arrive at ``at`` with ids from ``first_id`` (optionally ``attributes`` such
    as the store);
  - ``due_change``: at ``at`` a ``TruckDisruption`` makes the selected orders
    due for ``departure``; with ``only_earlier`` (default) an order already due
    earlier keeps its deadline;

  ``departure`` (optional for a move or an injection) is a truck's departure;
  the orders are due ``due_dates.staging_minutes`` before it. ``due`` gives
  the deadline itself instead (a reading, not a truck), with ``departure``
  unset (null);
- ``due_dates``: an order without a due date gets its store's slot of the
  synthetic dispatch plan (``store_slot``)
  minus the staging time, on its day; ``profile`` names the share of stores per
  slot in ``profiles`` (``null``: equally likely slots), or is ``bucket``: due
  at the end of the hour of the order's recorded completion (the submitted rule,
  feasible by construction, a reference only);
- ``roster``: per day of ``days``, ``pickers`` pickers arrive at the shift
  start, take the ``breaks`` (the same list for everyone) and leave at the
  shift end; each departure waits for the running tour. Every picker-day begins
  with the first setup ``times.first_setup_s``. With ``arrivals:
  first_activity`` (a sensitivity) the pickers of a day are its zone logins
  (the logins of ``lines.csv``), and each arrives at its first recorded
  confirmation of the day (``records.csv``) less the first setup, rounded down
  to the quarter hour, not before the shift start; it takes only the breaks
  that begin after its arrival. This is first activity, not observed presence;
- ``times``: the realized time of every line and setup drawn from the fit
  (``scripts/ijpe/fit.py``) with ``seed``, from a stream keyed by seed, epoch
  and order (lines) or picker (setups), so every policy of a replication meets
  the same times; the pickers plan with the means (setup, and line time by
  quantity class, ``ClassPickTime``). ``fit`` is a file, or a folder of fits
  per day (``non_picking``: each day's fit on the other five days), which needs
  one day. ``line_scale`` (default 1) multiplies the realized line times only.
  ``setup_by: order`` draws every setup after a picker's first per order (the
  order of the tour), so a tour has the same setup under every policy;
  ``picker`` (the default) draws them in each picker's sequence. ``process:
  expected`` (a reference; default ``drawn``) draws no times: execution uses the
  pickers' planning model (the mean setup, also for the first setup of a shift,
  and the mean line time of its quantity class), so every forecast is exact and
  ``seed``, ``first_setup_s``, ``setup_by`` and ``line_scale`` have no effect.
  ``belief`` (default none) names a fit, as ``fit`` does, that the planner
  holds as its belief of the process times (planner information
  ``process_times``), from which ``redraw`` draws; the pickers still plan
  with the means of ``fit``.
  ``redraw`` (default none), ``{at, seed}``: from ``at`` on, every pick and
  setup that starts later takes its time from another draw of the belief, with
  ``seed`` on a stream of its own (``REDRAW_KEY``); a setup under way ends after
  a draw of the belief's setups longer than it has lasted (the first of a shift
  keeps its fixed time), a pick under way keeps its realized end
  (``casim.events.operational_events.TruthRedraw``). It needs
  ``belief``. A run continued from a checkpoint (``start_from``) redraws at the
  checkpoint, or at ``at`` if later: rollouts that share the run up to then and
  differ in the future the planner cannot tell apart.

Orders are selected by ``{list: <name>}`` (``lists.csv``) or ``{ids: [...]}``,
optionally only those released on a ``day``. Every order a disruption moves,
adds or changes is marked affected. Lists and templates lie with the tables,
fits under the data folder.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from ware_ops_algos.domain_models import (
    Article, Location, Order, OrderPosition, RecordedLine, RecordedPickingPlan, RecordedTour,
)

from casim.domain_objects.process_truth import EmpiricalProcessingTimes, drawn
from casim.domain_objects.sim_domain import SimWarehouseDomain
from casim.events.base_events import Event
from casim.events.operational_events import (
    OrderArrival, OrderStreamClosed, PickerArrival, PickerDeparture, TruckDisruption,
    TruthRedraw,
)
from casim.sources.order_stream import OrderStreamSource

DAY_S = 86400.0
DISRUPTIONS = ("order_move", "order_injection", "due_change")


def clock(text) -> float:
    """Seconds after midnight of ``HH:MM``."""
    hours, minutes = str(text).split(":")
    return int(hours) * 3600.0 + int(minutes) * 60.0


def store_hash(store) -> int:
    """A neutral, reproducible number of a store: the first 8 bytes of the SHA-256
    of its number. It orders stores independently of their size."""
    return int.from_bytes(sha256(str(store).encode("utf-8")).digest()[:8], "big")


def store_slot(store, count: int, shares=None) -> int:
    """A neutral, reproducible slot index of a store (``store_hash``): the
    synthetic dispatch plan. Without ``shares``
    the slots are equally likely (the hash modulo ``count``); with ``shares`` (one
    per slot, summing to 1) the hash read as a number in [0, 1) falls into the slot
    of that share, so every profile orders the stores the same way and only cuts
    them elsewhere."""
    value = store_hash(store)
    if shares is None:
        return value % count
    return min(int(np.searchsorted(np.cumsum(shares), value / 2.0 ** 64, side="right")),
               count - 1)


def apply_fitted_times(domain: SimWarehouseDomain, fit: dict, seed: int, key: int, orders,
                       pickers, first_setup_s: float, setup_by: str = "picker",
                       process: str = "drawn") -> None:
    """Truth: the realized line and setup times drawn from the fit (``process:
    drawn``), or none (``expected``: execution uses the belief). Belief: the
    resources plan with the means (setup, and line time by quantity class)."""
    if process not in ("drawn", "expected"):
        raise ValueError("times.process: drawn or expected")
    model = EmpiricalProcessingTimes.from_fit(fit)
    domain.truth = (drawn(model, seed, key, orders, pickers, first_setup_s, setup_by)
                    if process == "drawn" else None)
    planning = model.expected_pick_time()
    for picker in domain.resources.resources:
        picker.tour_setup_time = model.expected_setup_s
        picker.pick_time_model = planning
        picker.time_per_pick = None   # no second, class-free line time


# The redraws' stream key: far from every run's key (its first day, YYYYMMDD), so a
# redraw never repeats the truth of any seed.
REDRAW_KEY = 10 ** 9


class ScenarioSource:
    def __init__(self, data_dir: Path, *, days, tables: str, pickers: Mapping,
                 roster: Mapping, due_dates: Mapping, times: Mapping,
                 disruptions: Mapping | None = None):
        self.days = [str(days)] if isinstance(days, str) else [str(day) for day in days]
        self.root = Path(data_dir)
        self.stream = OrderStreamSource(data_dir, epoch=self.days[0], pickers=pickers,
                                        tables=tables, days=self.days)
        self.data_dir, self.epoch = self.stream.data_dir, self.stream.epoch
        self.roster, self.due_dates, self.times = dict(roster), dict(due_dates), dict(times)
        self.disruptions = dict(disruptions or {})
        for name, rule in self.disruptions.items():
            if rule.get("type") not in DISRUPTIONS:
                raise ValueError(f"disruption {name}: type must be one of {DISRUPTIONS}")
        self.order_attributes = dict(self.stream.order_attributes)
        self.affected_order_ids: frozenset[int] = frozenset()
        self._events: list[Event] = []

    def at(self, when) -> float:
        return (pd.Timestamp(when) - self.epoch).total_seconds()

    def due(self, rule) -> float | None:
        """A rule's deadline: ``due``, or its truck's departure minus the staging time."""
        if rule.get("due") is not None:
            if rule.get("departure") is not None:
                raise ValueError("a disruption gives due or departure, not both")
            return self.at(rule["due"])
        if rule.get("departure") is None:
            return None
        return self.at(rule["departure"]) - float(self.due_dates["staging_minutes"]) * 60

    def fit(self, name: str | None = None) -> dict:
        path = self.root / (self.times["fit"] if name is None else name)
        if path.is_dir():
            if len(self.days) != 1:
                raise ValueError(f"times.fit {path.name}/ holds a fit per day: run one day")
            path = path / f"{self.days[0]}.json"
        if not path.exists():
            raise ValueError(f"{path} is missing: python -m scripts.ijpe.fit")
        return json.loads(path.read_text())

    def _selected(self, selector: Mapping, arrivals: dict[int, OrderArrival]) -> list[int]:
        if "list" in selector:
            lists = pd.read_csv(self.data_dir / "lists.csv")
            ids = set(lists.loc[lists["list"] == selector["list"], "order_id"].astype(int))
        else:
            ids = {int(i) for i in selector["ids"]}
        chosen = [i for i in sorted(ids) if i in arrivals]
        if "day" in selector:
            low = self.at(selector["day"])
            chosen = [i for i in chosen if low <= arrivals[i].time < low + DAY_S]
        return chosen

    def _order_move(self, rule, arrivals) -> set[int]:
        time, chosen = self.at(rule["at"]), self._selected(rule["orders"], arrivals)
        for order_id in chosen:
            order = arrivals[order_id].order
            order.order_date = time
            if self.due(rule) is not None:
                order.due_date = self.due(rule)
            arrivals[order_id] = OrderArrival(time, order)
        return set(chosen)

    def _order_injection(self, rule, arrivals) -> set[int]:
        template = pd.read_csv(self.data_dir / "templates" / f"{rule['template']}.csv")
        time = self.at(rule["at"])
        ids = [int(rule["first_id"]) + k for k in range(int(rule["copies"]))]
        if set(ids) & set(arrivals):
            raise ValueError(f"injected order ids {ids} are taken")
        storage, articles = self.domain.storage, self.domain.articles
        stored = {(loc.article_id, (loc.x, loc.y)) for loc in storage.locations}
        known = {a.article_id for a in articles.articles}
        lines = [(int(r.article), int(r.quantity), (float(r.x), float(r.y)))
                 for r in template.itertuples()]
        for article, _, node in lines:
            if (article, node) not in stored:
                stored.add((article, node))
                storage.locations.append(Location(x=node[0], y=node[1], article_id=article,
                                                  amount=10 ** 9))
            if article not in known:
                known.add(article)
                articles.articles.append(Article(article_id=article))
        storage.build_article_location_mapping()
        tours = list(self.domain.information.processes["recorded_plan"].tours)
        for order_id in ids:
            order = Order(order_id=order_id, order_date=time, due_date=self.due(rule))
            order.order_positions.extend(OrderPosition(order_number=order_id, article_id=a,
                                                       amount=q) for a, q, _ in lines)
            arrivals[order_id] = OrderArrival(time, order)
            self.order_attributes[order_id] = dict(rule.get("attributes", {}))
            tours.append(RecordedTour(tour_id=max((t.tour_id for t in tours), default=-1) + 1,
                                      picker_id=-1, lines=tuple(
                                          RecordedLine(order_id, a, node) for a, _, node in lines)))
        self.domain.information.processes["recorded_plan"] = RecordedPickingPlan(tuple(tours))
        return set(ids)

    def _due_change(self, rule, arrivals) -> set[int]:
        due, only_earlier = self.due(rule), rule.get("only_earlier", True)
        chosen = [i for i in self._selected(rule["orders"], arrivals)
                  if not only_earlier or arrivals[i].order.due_date is None
                  or arrivals[i].order.due_date > due]
        self._events.append(TruckDisruption(self.at(rule["at"]), chosen, due))
        return set(chosen)

    def initial_state(self) -> SimWarehouseDomain:
        self.domain = self.stream.initial_state()
        arrivals = {e.order.order_id: e for e in self.stream.events()
                    if isinstance(e, OrderArrival)}
        self._events = []
        affected: set[int] = set()
        # Orders first: moved and injected orders get their slot like any other.
        for rule in self.disruptions.values():
            if rule["type"] != "due_change":
                affected |= getattr(self, f"_{rule['type']}")(rule, arrivals)

        # Due dates: the store's slot minus staging, on the order's day.
        hours = list(self.due_dates["hours"])
        staging = float(self.due_dates["staging_minutes"]) * 60
        profile = self.due_dates.get("profile", "loose")
        shares = self.due_dates.get("profiles", {}).get(profile)
        bucket = {}
        if profile == "bucket":
            # The submitted rule: due at the end of the hour of the recorded completion
            # (feasible by construction; a reference only, needs recorded times).
            done = pd.read_csv(self.data_dir / "lines.csv", usecols=["order_id", "end"])
            done = pd.to_datetime(done.groupby("order_id")["end"].max())
            bucket = {int(i): self.at(t.floor("h") + pd.Timedelta(hours=1))
                      for i, t in done.items()}
        for order_id, arrival in arrivals.items():
            if order_id in bucket and arrival.order.due_date is None:
                arrival.order.due_date = bucket[order_id]
            elif arrival.order.due_date is None:
                midnight = np.floor(arrival.time / DAY_S) * DAY_S
                store = self.order_attributes.get(order_id, {}).get(self.due_dates["attribute"])
                slot = store_slot(store, len(hours), shares)
                arrival.order.due_date = midnight + hours[slot] * 3600.0 - staging
        for rule in self.disruptions.values():
            if rule["type"] == "due_change":
                affected |= self._due_change(rule, arrivals)

        # Presence: the roster of each simulated day.
        if len(self.roster["days"]) != len(self.roster["pickers"]):
            raise ValueError("roster: one picker count per day of roster.days")
        rostered = dict(zip(map(str, self.roster["days"]), self.roster["pickers"]))
        missing = [day for day in self.days if day not in rostered]
        if missing or max(rostered[day] for day in self.days) > len(self.domain.resources.resources):
            raise ValueError(f"roster: one picker count per day of roster.days, at most "
                             f"source.pickers.count (days without one: {missing})")
        start, end = (clock(t) for t in self.roster["shift"])
        breaks = [(clock(a), clock(b)) for a, b in self.roster.get("breaks", ())]
        if not start < end or any(not start <= a < b <= end for a, b in breaks):
            raise ValueError("roster: the shift must end after it starts, breaks lie inside it")
        fit = self.fit()
        first_setup = float(self.times.get("first_setup_s", np.mean(fit["setup_s"])))
        arrivals_rule = self.roster.get("arrivals", "shift")
        if arrivals_rule not in ("shift", "first_activity"):
            raise ValueError("roster arrivals: shift or first_activity")
        if arrivals_rule == "first_activity":
            lines = pd.read_csv(self.data_dir / "lines.csv", usecols=["order_id", "picker"],
                                dtype={"picker": str})
            days_of = pd.read_csv(self.data_dir / "orders.csv", usecols=["order_id", "day"])
            logins = lines.merge(days_of, on="order_id").groupby("day")["picker"].unique()
            records = pd.read_csv(self.data_dir / "records.csv", dtype={"picker": str},
                                  parse_dates=["end"])
        for day in self.days:
            midnight, count = self.at(day), int(rostered[day])
            starts = [start] * count
            if arrivals_rule == "first_activity":
                mine = records[(records["pick_date"] == day)
                               & records["picker"].isin(set(logins[day]))]
                first = (mine.groupby("picker")["end"].min() - pd.Timestamp(day)
                         ).dt.total_seconds() - first_setup
                if len(first) != count:
                    raise ValueError(f"roster arrivals first_activity: {day} has "
                                     f"{len(first)} zone logins, not {count} pickers")
                starts = sorted(max(start, np.floor(t / 900) * 900) for t in first)
            for picker in range(count):
                self._events.append(PickerArrival(midnight + starts[picker], picker))
                self._events.append(PickerDeparture(midnight + end, picker))
                self._events += [PickerDeparture(midnight + a, picker, duration=b - a)
                                 for a, b in breaks if a >= starts[picker]]

        # Times: drawn from the fit; the pickers plan with the means.
        process = str(self.times.get("process", "drawn"))
        scale = float(self.times.get("line_scale", 1.0))
        if process == "expected" and scale != 1.0:
            raise ValueError("times.line_scale scales drawn times; process: expected has none")
        apply_fitted_times(self.domain, fit, int(self.times["seed"]),
                           int(self.epoch.strftime("%Y%m%d")),
                           [a.order for a in arrivals.values()],
                           [p.id for p in self.domain.resources.resources],
                           first_setup, str(self.times.get("setup_by", "picker")), process)
        belief = self.times.get("belief")
        if belief is not None:
            # The planner's belief of the process times, which a redraw draws
            # from (times.redraw); the truth stays drawn from times.fit.
            self.domain.information.processes["process_times"] = (
                EmpiricalProcessingTimes.from_fit(self.fit(str(belief))))
        self._redraw_inputs = None
        if belief is not None and process == "drawn":
            self._redraw_inputs = (
                self.domain.information.processes["process_times"],
                int(self.epoch.strftime("%Y%m%d")),
                [a.order for a in arrivals.values()],
                [p.id for p in self.domain.resources.resources],
                first_setup, str(self.times.get("setup_by", "picker")))
        redraw = self.times.get("redraw")
        if redraw is not None and redraw.get("at") is not None and redraw.get("seed") is not None:
            self._events.append(self.truth_redraw(self.at(redraw["at"]), int(redraw["seed"])))
        if self.domain.truth is not None:
            # Every shift begins with the first setup (a picker is one resource all week).
            self.domain.truth.first_setup_per_shift = True
        if scale != 1.0:
            truth = self.domain.truth
            truth.line_s = {key: tuple(scale * s for s in seconds)
                            for key, seconds in truth.line_s.items()}

        self.affected_order_ids = frozenset(affected)
        self._events += arrivals.values()
        self._events.append(OrderStreamClosed(max(a.time for a in arrivals.values())))
        self._events.sort(key=lambda event: event.time)
        return self.domain

    def events(self) -> Iterator[Event]:
        return iter(self._events)

    def truth_redraw(self, time: float, seed: int) -> TruthRedraw:
        """From ``time`` on, process times drawn from the belief with ``seed``."""
        if self._redraw_inputs is None:
            raise ValueError("times.redraw needs times.belief and process: drawn")
        model, key, orders, pickers, first_setup, setup_by = self._redraw_inputs
        return TruthRedraw(time, drawn(model, seed, REDRAW_KEY + key, orders, pickers,
                                       first_setup, setup_by),
                           setups=model.setup_s, seed=seed)

    def resumed(self, spec, time: float) -> list[Event]:
        """A run continued from a checkpoint at ``time``: ``times.redraw.seed`` of
        the continuing run redraws the future at ``time`` (or ``times.redraw.at``,
        if later)."""
        redraw = (spec.get("times") or {}).get("redraw")
        if not redraw or redraw.get("seed") is None:
            return []
        at = time if redraw.get("at") is None else max(time, self.at(redraw["at"]))
        return [self.truth_redraw(at, int(redraw["seed"]))]
