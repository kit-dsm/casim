"""The IJPE week: the canonical order stream with the world around it.

``casim.sources.order_stream`` reads the orders and lines; this source adds
what the case says happens to them and no decision controls, each from one
parameter of ``source`` in ``scenario.yaml``:

- ``disruptions``: named disruptions, applied first in the order of their
  names; variants add them. ``type`` is one of
  - ``order_move``: the selected orders arrive at ``at`` (optionally due at
    ``due``), and no longer at their release;
  - ``order_injection``: ``copies`` copies of ``templates/<template>.csv``
    arrive at ``at`` with ids from ``first_id`` (optionally ``due`` and
    ``attributes`` such as the store);
  - ``due_change``: at ``at`` a ``TruckDisruption`` makes the selected orders
    due at ``due``; with ``only_earlier`` (default) an order already due earlier
    keeps its deadline;
- ``due_dates``: an order without a due date gets its store's slot of the
  synthetic dispatch plan (docs/ijpe/departure_fallback.md, ``store_slot``)
  minus the staging time, on its day; ``profile`` names the share of stores per
  slot in ``profiles`` (``null``: equally likely slots), or is ``bucket``: due
  at the end of the hour of the order's recorded completion (the submitted rule,
  feasible by construction, a reference only);
- ``roster``: per day, ``pickers`` pickers arrive at the shift start, take the
  breaks and leave at the shift end (each departure waits for the running tour).
  With ``presence: recorded`` the day's logins of ``lines.csv`` are the pickers
  instead, each present from the setup start of its first recorded line
  (``times.first_setup_s`` before it) to the end of its last
  (docs/ijpe/workforce_availability_audit.md). ``breaks: fitted`` draws each
  picker's breaks from the fit's break windows with ``times.seed``
  (``draw_breaks`` of the day source) instead of one list for everyone;
  ``breaks: recorded`` (with recorded presence) gives each login the breaks the
  fit found on its day (``break_spells`` of ``times.fit``). ``presence: groups``
  is the operational roster: per day, ``groups[day]`` lists ``[start, count]``,
  and every picker stays to the shift end; ``breaks: drawn`` gives each picker
  present in a break window one absence with the share, start and duration of the
  zone's recorded break spells of its day type (``break_draws`` of ``times.fit``,
  the spells the fit excludes from the pools). A list of breaks
  applies to the pickers present at its start. ``second_streams: true`` (with
  recorded presence) adds a picker for each further order of a login that
  confirms lines while another of its orders is open, from its setup start to
  the end of the overlap: the record shows these streams 40 m and 9 s apart, too
  fast for one person (``second_streams``; a trace diagnostic). With
  ``picker_ids: per_day`` every picker-day is its own resource, so each picker's
  first setup of the day is ``times.first_setup_s`` (with ``per_week``, the
  default, a resource's setups run over the week and only its first tour of the
  week gets it);
- ``times``: the realized line and setup times drawn from the fit with ``seed``,
  and the pickers plan with the means; ``line_scale`` (default 1) multiplies the
  realized line times only, for the sensitivity of P4.5.

Orders are selected by ``{list: <name>}`` (``lists.csv``) or ``{ids: [...]}``,
optionally only those released on a ``day``. Every order a disruption moves,
adds or changes is marked affected. Files lie with the canonical tables.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from ware_ops_algos.domain_models import (
    Article, Location, Order, OrderPosition, RecordedLine, RecordedPickingPlan, RecordedTour,
)

from casim.domain_objects.sim_domain import SimWarehouseDomain
from casim.events.base_events import Event
from casim.events.operational_events import (
    OrderArrival, OrderStreamClosed, PickerArrival, PickerDeparture, TruckDisruption,
)
from casim.sources.order_stream import OrderStreamSource

# The store slot and the fitted times are shared with the day source. It is loaded by
# path, as casim loads a scenario's source.py, so the repo root need not be importable
# (the casim console script does not put it on sys.path).
_spec = spec_from_file_location(
    "casim_scenario_source_ijpe_shared", Path(__file__).resolve().parents[1] / "ijpe" / "source.py")
_day = module_from_spec(_spec)
_spec.loader.exec_module(_day)
apply_fitted_times, store_slot = _day.apply_fitted_times, _day.store_slot
draw_breaks = _day.draw_breaks

DAY_S = 86400.0
DISRUPTIONS = ("order_move", "order_injection", "due_change")


def second_streams(lines: pd.DataFrame) -> list[tuple[float, float]]:
    """Per login of a day (``order_id``, ``s``, ``e``: line start and end in
    seconds), the intervals in which ``j`` + 1 or more of its orders are open
    (first line start to last line end), for ``j`` = 1, 2, ..., kept where at least
    two orders confirm a line inside: one interval per further person."""
    found = []
    for _, login in lines.groupby("picker"):
        windows = login.groupby("order_id").agg(low=("s", "min"), high=("e", "max"))
        ends = [np.asarray(e) for _, e in login.groupby("order_id")["e"]]
        cuts = np.unique(np.concatenate([windows["low"], windows["high"]]))
        open_ = np.array([((windows["low"] <= a) & (windows["high"] > a)).sum()
                          for a in cuts[:-1]])
        for level in range(2, int(open_.max(initial=0)) + 1):
            k = 0
            while k < len(open_):
                if open_[k] < level:
                    k += 1
                    continue
                first = k
                while k < len(open_) and open_[k] >= level:
                    k += 1
                low, high = cuts[first], cuts[k]
                if sum(bool(((e >= low) & (e < high)).any()) for e in ends) >= 2:
                    found.append((float(low), float(high)))
    return found


def clock(text) -> float:
    """Seconds after midnight of ``HH:MM``."""
    hours, minutes = str(text).split(":")
    return int(hours) * 3600.0 + int(minutes) * 60.0


class ScenarioSource:
    def __init__(self, data_dir: Path, *, epoch: str, tables: str, pickers: Mapping,
                 roster: Mapping, due_dates: Mapping, times: Mapping,
                 disruptions: Mapping | None = None):
        self.stream = OrderStreamSource(data_dir, epoch=epoch, pickers=pickers, tables=tables)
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
            if "due" in rule:
                order.due_date = self.at(rule["due"])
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
            order = Order(order_id=order_id, order_date=time,
                          due_date=self.at(rule["due"]) if "due" in rule else None)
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
        due, only_earlier = self.at(rule["due"]), rule.get("only_earlier", True)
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

        # Presence: the roster.
        days, counts = list(self.roster["days"]), self.roster["pickers"]
        counts = [int(counts)] * len(days) if isinstance(counts, int) else [int(c) for c in counts]
        if len(counts) != len(days) or max(counts) > len(self.domain.resources.resources):
            raise ValueError("roster pickers: one number or one per day, "
                             "at most source.pickers.count")
        start, end = (clock(t) for t in self.roster["shift"])
        rule = self.roster.get("breaks", ())
        breaks = ([] if rule in ("fitted", "recorded", "drawn")
                  else [(clock(a), clock(b)) for a, b in rule])
        if not start < end or any(not start <= a < b <= end for a, b in breaks):
            raise ValueError("roster: the shift must end after it starts, breaks lie inside it")
        presence = self.roster.get("presence", "shift")
        if presence not in ("shift", "recorded", "groups"):
            raise ValueError("roster presence: shift, recorded or groups")
        if rule == "recorded" and presence != "recorded":
            raise ValueError("roster breaks recorded: the logins' breaks need presence recorded")
        streams = bool(self.roster.get("second_streams", False))
        # per_day: each picker-day is its own resource, so that its first setup of the day
        # is times.first_setup_s (the setup stream of a resource runs over the week).
        per_day = self.roster.get("picker_ids", "per_week") == "per_day"
        fit = json.loads((self.data_dir / self.times["fit"]).read_text())
        first_setup = float(self.times.get("first_setup_s", np.mean(fit["setup_s"])))
        if presence == "recorded" or streams:
            # The logins' spans, numbered per day by first line (as the day source and
            # the fit's break spells).
            record = pd.read_csv(self.data_dir / "lines.csv",
                                 usecols=["order_id", "picker", "start", "end", "row"],
                                 dtype={"picker": str, "order_id": str})
            for column in ("start", "end"):
                record[column] = pd.to_datetime(record[column], format="%Y-%m-%d %H:%M:%S.%f")
            record["day"] = record["start"].dt.strftime("%Y-%m-%d")
            record = record.sort_values(["start", "row"])
        offset = 0
        for day, count in zip(days, counts):
            midnight = self.at(day)
            if presence == "recorded" or streams:
                mine = record[record["day"] == day]
            hours = {picker: (start, end) for picker in range(count)}
            if presence == "groups":
                starts = [clock(t) for t, n in self.roster["groups"][day] for _ in range(int(n))]
                if len(starts) != count or any(not start <= t < end for t in starts):
                    raise ValueError(f"roster groups {day}: {count} pickers, starts inside the shift")
                hours = {picker: (t, end) for picker, t in enumerate(sorted(starts))}
            if presence == "recorded":
                spans = mine.groupby("picker", sort=False).agg(first=("start", "min"),
                                                                last=("end", "max"))
                hours = {picker: (self.at(first) - midnight - first_setup,
                                  self.at(last) - midnight)
                         for picker, (first, last) in enumerate(spans.itertuples(index=False))}
            extra: list[tuple[int, float, float]] = []
            if streams:
                # Each further person on the first free picker number after the logins.
                seconds = mine.assign(s=(mine["start"] - pd.Timestamp(day)).dt.total_seconds(),
                                      e=(mine["end"] - pd.Timestamp(day)).dt.total_seconds())
                free: dict[int, float] = {}
                for low, high in sorted(second_streams(seconds)):
                    picker = next((p for p, t in sorted(free.items()) if t <= low - first_setup),
                                  len(hours) + len(free))
                    free[picker] = high
                    extra.append((picker, low - first_setup, high))
            used = max([*hours, *(p for p, _, _ in extra)], default=-1) + 1
            if (offset if per_day else 0) + used > len(self.domain.resources.resources):
                raise ValueError("roster: more pickers than source.pickers.count")
            if rule == "fitted":
                absences = draw_breaks(fit, hours, int(self.times["seed"]),
                                       int(pd.Timestamp(day).strftime("%Y%m%d")))
            elif rule == "recorded":
                absences = [(int(p), float(a), float(d)) for p, a, d in fit["break_spells"][day]]
            elif rule == "drawn":
                kind = "saturday" if pd.Timestamp(day).weekday() == 5 else "weekday"
                absences = draw_breaks({"breaks": fit["break_draws"][kind]}, hours,
                                       int(self.times["seed"]),
                                       int(pd.Timestamp(day).strftime("%Y%m%d")))
            else:
                absences = [(p, a, b - a) for p, (arrival, departure) in hours.items()
                            for a, b in breaks if arrival <= a < departure]
            shift_id = offset if per_day else 0
            for picker, arrival, departure in [*((p, a, b) for p, (a, b) in hours.items()), *extra]:
                self._events.append(PickerArrival(midnight + arrival, shift_id + picker))
                self._events.append(PickerDeparture(midnight + departure, shift_id + picker))
            self._events += [PickerDeparture(midnight + a, shift_id + picker, duration=d)
                             for picker, a, d in absences]
            offset += used

        # Times: drawn from the fit; the pickers plan with the means.
        apply_fitted_times(self.domain, fit, int(self.times["seed"]),
                           int(self.epoch.strftime("%Y%m%d")),
                           [a.order for a in arrivals.values()],
                           [p.id for p in self.domain.resources.resources],
                           first_setup)
        # First setup per shift (times.first_setup_per: shift) or only per resource
        # (identity, the default and the setting of the reported Part II/III runs: with
        # picker_ids per_week only a resource's first tour of the week gets it).
        first_per = self.times.get("first_setup_per", "identity")
        if first_per not in ("identity", "shift"):
            raise ValueError("times.first_setup_per: identity or shift")
        self.domain.truth.first_setup_per_shift = first_per == "shift"
        # Sensitivity (P4.5): realized line times scaled, the planners' means kept.
        scale = float(self.times.get("line_scale", 1.0))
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
