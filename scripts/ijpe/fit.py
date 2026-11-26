"""Fit the IJPE non-picking time: breaks, tour setup and line time (calibration).

For each study day, fits on the other five days (leave one day out) what the
recorded days show of three parts, each measured on a picker's time without
any WMS record, and writes the fit to ``scenarios/ijpe/data/non_picking/<day>.json``,
and the fit on all six days to ``week.json`` (confidential, not committed).
``scenarios/ijpe`` realizes the times of a run from it
(``casim.domain_objects.process_truth``).

- breaks, tied to the clock: per break window (``BREAK_WINDOWS``), a picker's longest spell without a record that starts in the
  window and lasts at least ``BREAK_MIN_S`` is its break: a gap between tours,
  a gap inside a tour, or a line that long. Written: per window the share of
  present picker-days that took it and the (start, duration) of each break;
- tour setup: the time without a record between the end of a picker's tour and
  the first line of its next tour, net of a break in it and of the walk from
  the last line to the depot and from the depot to the first line, which the
  simulation walks itself; a tour that starts before the previous one ended
  gives zero. Written: the samples;
- line time: a line's recorded duration plus the time without a record before
  it inside its tour, net of the walk from the previous line of the tour, per
  class of quantity (``QUANTITY_BOUNDS``). A line that holds another record of
  the picker inside it, or overlaps a record outside the replayed lines, is
  bookkeeping (its time is counted twice) and left out; so is a line that is
  a break. A line inside another one, which a picker working on two orders at
  once leaves, is kept. Written: the samples per class.

Only what one person did is a sample. The system lets a login work on one
order at a time (the use case partner), yet the scan windows (first to last
line start) of some orders of one login overlap: two people worked under it,
or the records are wrong, and the scans do not tell how many people. So an
order that overlaps another order of its login gives no line sample, a gap
next to such an order no setup sample, and a picker-day with such an order
neither a break nor a presence in the break windows; breaks are still found
on every picker-day, so that no sample holds one. Time covered by a picker's
records outside the replayed lines (lines without a pick node, orders of
several pickers) is work and is left out of every part.

The check (``Observations.own_lines``): every line's time measured on its
own order's scans alone (its duration plus the time since the order's
previous line ended, net of the walk), for orders with and without overlap.
If the overlapping orders were picked by a person of their own, their lines
look like the others.

A recorded day is replayed with ``casim.sources.recorded`` (``recorded_day``):
one tour per order at its recorded pick locations, the pickers' presence from
their records, the walk at the scenario's speed.

    python -m scripts.ijpe.fit
    python -m scripts.ijpe.fit --without-first-lines   # the first-line sensitivity
    python -m scripts.ijpe.fit --without-long-gaps     # week.json without spells >= 10 min

Prints aggregates only.
"""

from __future__ import annotations

import json
import sys
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from casim.sources.grid_layout import GridLayout
from casim.sources.recorded import RecordedReplay, RecordedRow, TimeModel, _uncovered
from scripts.ijpe import CANONICAL, DATA, STUDY_DAYS

FIT_DIR = DATA / "non_picking"
# The scheduled breaks around 08:00 and 12:00: a picker's longest spell without a
# record of at least 10 minutes starting in each window is its break.
BREAK_WINDOWS = ((7.0 * 3600, 9.5 * 3600), (10.5 * 3600, 13.5 * 3600))
BREAK_MIN_S = 600.0
# The replay of a recorded day: the walk at the scenario's speed (mm/s); a recorded gap
# of at least PAUSE_S between tours is a pause, the setup lies in the gap before a tour;
# the pickers arrive at 05:30 at the earliest, at the setup of their first tour.
SPEED, SHIFT_START_S, PAUSE_S, SETUP_S, LINE_S = 2306.0, 19800.0, 300.0, 215.0, 16.26
TEXT = {"order_id": str, "picker": str, "customer": str, "day": str, "list": str}

Interval = tuple[float, float]               # (start, end) in seconds
QUANTITY_BOUNDS = (6, 12, 24)                # classes: <= 6, 7-12, 13-24, > 24 packages
MIN_ORDER_LINES = 10                         # line samples of an order that estimates the order factor


def quantity_class(quantity: float, bounds: Sequence[int] = QUANTITY_BOUNDS) -> int:
    return bisect_left(bounds, quantity)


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


@dataclass
class RecordedDay:
    """A recorded day replayed: the tours and presence of its pickers, numbered in
    the order of their first line (``picker_ids``), and the export rows it keeps."""

    day: str
    replay: RecordedReplay
    picker_ids: dict[str, int]
    rows_kept: tuple[int, ...]


def recorded_day(day: str) -> RecordedDay:
    layout, _ = GridLayout().build(CANONICAL / "layout.csv")
    lines, _ = day_lines(day)
    midnight = pd.Timestamp(day)
    lines = lines.sort_values(["start", "row"])
    picker_ids = {picker: index for index, picker in enumerate(lines["picker"].unique())}
    rows = [RecordedRow(picker=picker_ids[line.picker], order=int(line.order),
                        article=int(line.article), quantity=int(line.quantity),
                        node=line.node, start_s=(line.start - midnight).total_seconds(),
                        end_s=(line.end - midnight).total_seconds())
            for line in lines.itertuples()]
    replay = RecordedReplay(rows, layout, TimeModel(SPEED, LINE_S, SETUP_S, None),
                            shift_start_s=SHIFT_START_S, pause_threshold_s=PAUSE_S,
                            setup_in_gap=True, presence="recorded", stops_in_tours=True)
    return RecordedDay(str(day), replay, picker_ids, tuple(lines["row"]))


def _merged(intervals: Sequence[Interval]) -> list[Interval]:
    merged: list[list[float]] = []
    for low, high in sorted(intervals):
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return [(low, high) for low, high in merged]


def _overlap(a: Interval, b: Interval) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


@dataclass
class Observations:
    """What one recorded day shows of the three parts, and what was left out."""

    windows: tuple[Interval, ...]
    breaks: list[list[tuple[float, float]]]   # per window: (start, duration)
    present: list[int]                        # per window: pickers present
    setups: list[float] = field(default_factory=list)
    lines: list[tuple[int, float]] = field(default_factory=list)   # (quantity, seconds)
    line_orders: list[int] = field(default_factory=list)            # the order of each line sample
    lines_bookkeeping: int = 0                # left out: hold another record, or overlap one outside
    lines_as_breaks: int = 0
    first_lines_left_out: int = 0             # with first_lines=False: an order's first line
    # Every break found, also on picker-days that give no break sample:
    # (picker, start, duration). A WMS order holding one is stretched by it.
    break_spells: list[tuple[int, float, float]] = field(default_factory=list)
    clipped_lines: int = 0                    # net of walking below zero
    clipped_setups: int = 0
    covered_s: float = 0.0                    # gap time covered by records outside the lines
    orders: int = 0
    orders_overlapping: int = 0               # overlap another order of the picker: no sample
    setups_left_out: int = 0                  # next to an overlapping order
    picker_days: int = 0
    picker_days_left_out: int = 0             # with an overlapping order: no break sample
    # The check: (quantity, seconds, overlapping) per line, on its order's scans alone.
    own_lines: list[tuple[int, float, bool]] = field(default_factory=list)

    def non_picking_s(self) -> dict[str, float]:
        """Seconds of each part on this day (lines: net of walking, all lines kept)."""
        return {"breaks": sum(d for window in self.breaks for _, d in window),
                "setup": sum(self.setups), "line": sum(s for _, s in self.lines)}


def observe(replay: RecordedReplay, foreign: Mapping[int, Sequence[Interval]],
            break_windows: Sequence[Interval], break_min_s: float,
            first_lines: bool = True) -> Observations:
    """Breaks, setups and line times of one recorded day.

    ``foreign`` holds, per picker, the intervals of its records outside the
    replayed lines; they count as work. With ``first_lines`` False, an order's
    first line gives no line sample: its recorded start repeats the previous
    confirmation, so its duration holds time before the order.
    """
    network = replay.layout.layout_network
    matrix = network.distance_matrix
    index = {node: i for i, node in enumerate(matrix.index)}
    distance = matrix.to_numpy()
    speed = replay.time_model.speed

    def walk(a, b) -> float:
        return float(distance[index[a], index[b]]) / speed

    roster = replay.roster()
    windows = tuple(tuple(w) for w in break_windows)
    obs = Observations(windows=windows, breaks=[[] for _ in windows], present=[0 for _ in windows])
    by_picker: dict[int, list[list]] = defaultdict(list)
    for picker, lines in replay.tours:
        by_picker[picker].append(sorted(lines, key=lambda r: r.start_s))
    for picker, tours in by_picker.items():
        overlapping = overlapping_orders(tours)
        one_person = not any(overlapping)
        obs.orders += len(tours)
        obs.orders_overlapping += sum(overlapping)
        obs.picker_days += 1
        obs.picker_days_left_out += not one_person
        if one_person:
            for w, window in enumerate(windows):
                obs.present[w] += _overlap(roster[picker], window) > 0
        for lines, overlaps in zip(tours, overlapping):
            reach = lines[0].end_s
            for k, row in enumerate(lines):
                gap = 0.0 if k == 0 else max(0.0, row.start_s - reach) - walk(lines[k - 1].node, row.node)
                obs.own_lines.append((row.quantity, max(0.0, row.end_s - row.start_s + gap), overlaps))
                reach = max(reach, row.end_s)
        own = [(r.start_s, r.end_s) for lines in tours for r in lines]
        other = [tuple(map(float, i)) for i in foreign.get(picker, ())]
        busy_own, busy = _merged(own), _merged(own + other)
        records = sorted([(s, e, id(r)) for lines in tours for r in lines
                          for s, e in [(r.start_s, r.end_s)]]
                         + [(s, e, -1 - k) for k, (s, e) in enumerate(other)])
        starts = [s for s, _, _ in records]
        longest = max((e - s for s, e, _ in records), default=0.0)

        def bookkeeping(row) -> bool:
            # The line holds another record of the picker inside it, or
            # overlaps a record outside the lines: its time is not its own.
            low = bisect_left(starts, row.start_s - longest)
            high = bisect_left(starts, row.end_s)
            span = (row.start_s, row.end_s)
            return any(key != id(row) and _overlap((s, e), span) > 0
                       and (key < 0 or (row.start_s <= s and e <= row.end_s))
                       for s, e, key in records[low:high])

        # Items whose time is a sample: ("setup", pieces, walk) or
        # ("line", pieces, walk, row). Pieces are spells without a record.
        items: list[list] = []
        previous_end, previous_last = None, None
        for t, lines in enumerate(tours):
            first = lines[0]
            if previous_end is not None:
                gap = (previous_end, first.start_s)
                pieces = _uncovered(*gap, busy) if gap[1] > gap[0] else []
                if gap[1] > gap[0]:
                    obs.covered_s += (sum(h - l for l, h in _uncovered(*gap, busy_own))
                                      - sum(h - l for l, h in pieces))
                items.append(["setup", pieces, walk(previous_last.node, network.end_node)
                              + walk(network.start_node, first.node),
                              overlapping[t] or overlapping[t - 1]])
            reach = first.end_s
            for k, row in enumerate(lines):
                if k == 0:
                    pieces, step = [], 0.0
                else:
                    pieces = _uncovered(reach, row.start_s, busy) if row.start_s > reach else []
                    step = walk(lines[k - 1].node, row.node)
                    reach = max(reach, row.end_s)
                items.append(["line", pieces, step, row, bookkeeping(row), overlapping[t], k == 0])
            end = max(r.end_s for r in lines)
            previous_end = end if previous_end is None else max(previous_end, end)
            previous_last = lines[-1]
        # Break candidates: (duration, start, item, piece index or None for a line).
        candidates = []
        for n, item in enumerate(items):
            for p, (low, high) in enumerate(item[1]):
                if high - low >= break_min_s:
                    candidates.append((high - low, low, n, p))
            if item[0] == "line" and not item[4]:
                row = item[3]
                if row.end_s - row.start_s >= break_min_s:
                    candidates.append((row.end_s - row.start_s, row.start_s, n, None))
        taken: set[tuple[int, int | None]] = set()
        for w, window in enumerate(windows):
            if _overlap(roster[picker], window) <= 0:
                continue
            inside = [c for c in candidates if window[0] <= c[1] < window[1]
                      and (c[2], c[3]) not in taken
                      and (c[2], None) not in taken]
            if inside:
                duration, start, n, p = max(inside)
                taken.add((n, p))
                obs.break_spells.append((picker, start, duration))
                if one_person:
                    obs.breaks[w].append((start, duration))
        for n, item in enumerate(items):
            free = sum(high - low for p, (low, high) in enumerate(item[1]) if (n, p) not in taken)
            if item[0] == "setup":
                if item[3]:
                    obs.setups_left_out += 1
                    continue
                value = free - item[2]
                obs.clipped_setups += value < 0
                obs.setups.append(max(0.0, value))
                continue
            _, _, step, row, bookkeeping, overlaps, first = item
            if overlaps:
                continue
            if (n, None) in taken:
                obs.lines_as_breaks += 1
            elif bookkeeping:
                obs.lines_bookkeeping += 1
            elif first and not first_lines:
                obs.first_lines_left_out += 1
            else:
                value = row.end_s - row.start_s + free - step
                obs.clipped_lines += value < 0
                obs.lines.append((row.quantity, max(0.0, value)))
                obs.line_orders.append(row.order)
    return obs


def overlapping_orders(tours: Sequence[Sequence]) -> list[bool]:
    """Per tour (one order, lines by start) of one picker: does its scan window
    (first to last line start) overlap another one's? Touching windows do not."""
    windows = [(lines[0].start_s, lines[-1].start_s) for lines in tours]
    return [any(i != j and a[0] < b[1] and b[0] < a[1] for j, b in enumerate(windows))
            for i, a in enumerate(windows)]


def foreign_records(source: RecordedDay) -> dict[int, list[Interval]]:
    """Per picker of the day, the intervals of its records outside the replayed lines.

    Records of the day (by pick date or by start) of the same pickers that
    the source left out: lines without a pick node and orders of several pickers
    (``records.csv`` of the canonical tables).
    """
    midnight = pd.Timestamp(source.day)
    frame = pd.read_csv(CANONICAL / "records.csv", dtype={"picker": str})
    frame["pick_date"] = pd.to_datetime(frame["pick_date"])
    frame["start"], frame["end"] = pd.to_datetime(frame["start"]), pd.to_datetime(frame["end"])
    kept = set(source.rows_kept)
    frame = frame[((frame["pick_date"] == midnight) | (frame["start"].dt.normalize() == midnight))
                  & ~frame["row"].isin(kept) & frame["picker"].isin(source.picker_ids)]
    foreign: dict[int, list[Interval]] = {}
    for record in frame.itertuples():
        foreign.setdefault(source.picker_ids[record.picker], []).append(
            ((record.start - midnight).total_seconds(), (record.end - midnight).total_seconds()))
    return foreign


def order_effect(days: Sequence[Observations], bounds: Sequence[int] = QUANTITY_BOUNDS
                 ) -> tuple[float, dict[tuple[int, int], float]]:
    """The spread of an order's speed and each sampled order's own factor.

    The lines of one order are slow or fast together. Each line sample divided
    by its quantity class's mean is a ratio r; an order's mean ratio R varies
    between orders by the variance of the order factor plus the within-order
    variance over its number of lines (method of moments, orders with at least
    ``MIN_ORDER_LINES`` samples: with fewer, one long line decides an order's
    mean and the estimate doubles; from 10 lines on it agrees with the excess
    spread of order means over independent draws). Returned: the factor's standard deviation (mean 1) and per
    (day index, order) the factor shrunk toward 1 by its reliability, by which
    the order's line samples are divided so that the pools hold within-order
    variation only.
    """
    by_class: list[list[float]] = [[] for _ in range(len(bounds) + 1)]
    for day in days:
        for quantity, seconds in day.lines:
            by_class[quantity_class(quantity, bounds)].append(seconds)
    means = [float(np.mean(c)) if c else 0.0 for c in by_class]
    ratios: dict[tuple[int, int], list[float]] = defaultdict(list)
    for d, day in enumerate(days):
        for (quantity, seconds), order in zip(day.lines, day.line_orders):
            mean = means[quantity_class(quantity, bounds)]
            if mean > 0:
                ratios[(d, order)].append(seconds / mean)
    groups = {key: np.asarray(r) for key, r in ratios.items() if len(r) >= MIN_ORDER_LINES}
    if len(groups) < 2:
        return 0.0, {}
    within = sum(float(((r - r.mean()) ** 2).sum()) for r in groups.values()) / sum(
        len(r) - 1 for r in groups.values())
    order_means = np.array([r.mean() for r in groups.values()])
    noise = np.array([within / len(r) for r in groups.values()])
    between = max(0.0, float(order_means.var(ddof=1) - noise.mean()))
    factors = {key: float(1.0 + (r.mean() - 1.0) * between / (between + within / len(r)))
               for key, r in groups.items()}
    return float(np.sqrt(between)), factors


def fit(days: Sequence[Observations], bounds: Sequence[int] = QUANTITY_BOUNDS) -> dict:
    """The fit written for one held-out day: pooled over ``days``.

    ``order_sd``: the spread of the order factor that multiplies all line times
    of an order (``order_effect``); the line pools are divided by each sampled
    order's factor.
    """
    order_sd, factors = order_effect(days, bounds)
    breaks = []
    for w, window in enumerate(days[0].windows):
        samples = sorted(s for day in days for s in day.breaks[w])
        present = sum(day.present[w] for day in days)
        breaks.append({"window": list(window), "share": len(samples) / present if present else 0.0,
                       "samples": [list(s) for s in samples]})
    by_class: list[list[float]] = [[] for _ in range(len(bounds) + 1)]
    for d, day in enumerate(days):
        orders = day.line_orders if len(day.line_orders) == len(day.lines) else [None] * len(day.lines)
        for (quantity, seconds), order in zip(day.lines, orders):
            by_class[quantity_class(quantity, bounds)].append(
                seconds / factors.get((d, order), 1.0))
    # Dividing by the factors takes most from the long lines of slow orders, so
    # the deflated pools lose mean line time (3.6 % on the study days) that a
    # factor of mean 1 does not return: each class is scaled back to its mean.
    raw: list[list[float]] = [[] for _ in range(len(bounds) + 1)]
    for day in days:
        for quantity, seconds in day.lines:
            raw[quantity_class(quantity, bounds)].append(seconds)
    by_class = [[s * float(np.mean(r)) / float(np.mean(c)) for s in c] if c and np.mean(c) > 0 else c
                for c, r in zip(by_class, raw)]
    pooled = sorted(s for c in by_class for s in c)
    return {"breaks": breaks,
            "setup_s": sorted(s for day in days for s in day.setups),
            "quantity_bounds": list(bounds),
            "line_s": [sorted(c) if c else pooled for c in by_class],
            "order_sd": order_sd}


def without_first_lines() -> None:
    """The leave-one-day-out fits without first-line samples, for the held-out test of
    ``sweep/holdout.yaml``; the fits of ``main`` stay as they are."""
    directory = DATA / "non_picking_without_first_lines"
    directory.mkdir(parents=True, exist_ok=True)
    observed = {}
    for day in STUDY_DAYS:
        source = recorded_day(day)
        observed[day] = observe(source.replay, foreign_records(source), BREAK_WINDOWS,
                                BREAK_MIN_S, first_lines=False)
        print(f"{day}: first-line samples left out {observed[day].first_lines_left_out}, "
              f"line samples {len(observed[day].lines)}")
    for day in STUDY_DAYS:
        result = fit([observed[other] for other in STUDY_DAYS if other != day])
        (directory / f"{day}.json").write_text(json.dumps(result))
        print(f"fit for {day}: order factor sd {result['order_sd']:.3f}, line means "
              f"{[round(float(np.mean(c)), 1) for c in result['line_s']]}")


def without_long_gaps() -> None:
    """``week.json`` without the setup and line samples of at least ``BREAK_MIN_S``: the
    silent spells that are not taken as breaks (docs/ijpe/revision_findings.md, Section 4).
    A lower-workload bound for a sensitivity, not a candidate model: the removed time is
    not placed elsewhere."""
    week = json.loads((FIT_DIR / "week.json").read_text())
    short = {"setup_s": [s for s in week["setup_s"] if s < BREAK_MIN_S],
             "line_s": [[s for s in c if s < BREAK_MIN_S] for c in week["line_s"]]}
    for key, before, after in (("setup", [week["setup_s"]], [short["setup_s"]]),
                               ("line", week["line_s"], short["line_s"])):
        n0, n1 = sum(map(len, before)), sum(map(len, after))
        t0, t1 = sum(map(sum, before)), sum(map(sum, after))
        print(f"{key} samples kept {n1} of {n0}, time kept {t1 / t0:.1%}")
    (FIT_DIR / "week_without_long_gaps.json").write_text(json.dumps({**week, **short}))


def main() -> None:
    if "--without-first-lines" in sys.argv:
        without_first_lines()
        return
    if "--without-long-gaps" in sys.argv:
        without_long_gaps()
        return
    observed = {}
    for day in STUDY_DAYS:
        source = recorded_day(day)
        observed[day] = observe(source.replay, foreign_records(source), BREAK_WINDOWS, BREAK_MIN_S)
        o = observed[day]
        hours = {k: round(v / 3600, 1) for k, v in o.non_picking_s().items()}
        print(f"{day}: orders overlapping {o.orders_overlapping} of {o.orders}, picker-days left out "
              f"{o.picker_days_left_out} of {o.picker_days}, setups left out {o.setups_left_out}; "
              f"breaks {[len(b) for b in o.breaks]} of {o.present} present, hours {hours}, "
              f"bookkeeping lines {o.lines_bookkeeping}, lines as breaks {o.lines_as_breaks}, "
              f"covered by outside records {o.covered_s / 3600:.1f} h")
    own = pd.DataFrame([row for o in observed.values() for row in o.own_lines],
                       columns=["quantity", "seconds", "overlapping"])
    own["class"] = own["quantity"].map(quantity_class)
    check = own.groupby(["class", "overlapping"])["seconds"].agg(["size", "median", "mean"]).unstack()
    print("Check, line time on its own order's scans (s), by quantity class and overlap:")
    print(check.round(1).to_string())
    FIT_DIR.mkdir(parents=True, exist_ok=True)
    # The experiments are not a validation: one fit on all six days.
    week = fit([observed[day] for day in STUDY_DAYS])
    (FIT_DIR / "week.json").write_text(json.dumps(week))
    print(f"fit for the week: setup mean {np.mean(week['setup_s']):.0f} s, line means "
          f"{[round(float(np.mean(c)), 1) for c in week['line_s']]}")
    for day in STUDY_DAYS:
        result = fit([observed[other] for other in STUDY_DAYS if other != day])
        (FIT_DIR / f"{day}.json").write_text(json.dumps(result))
        means = [round(float(np.mean(c)), 1) for c in result["line_s"]]
        print(f"fit for {day}: order factor sd {result['order_sd']:.3f}, setup mean {np.mean(result['setup_s']):.0f} s, line means {means}, "
              f"break shares {[round(b['share'], 2) for b in result['breaks']]}")


if __name__ == "__main__":
    main()
