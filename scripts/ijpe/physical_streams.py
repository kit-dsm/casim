"""Physical picking streams under one WMS login, and their assignment to the
existing workforce (docs/ijpe/workforce_availability_audit.md, Section 14).

A login is an observed identifier, not a person. This module keeps the two
apart: every order keeps its recorded ``login``; a ``worker`` is the person who
executes it in a reconstruction. Nothing here looks at a simulation result.

1. Streams (``streams``): per login-day, the orders are partitioned into the
   fewest streams such that no two orders of one stream conflict, by a
   deterministic greedy colouring in the order of the first timestamp (stream 0
   holds the login's first order and is the login owner's). An order is never
   split and its lines keep their recorded order. Three conflict rules:

   - ``confirmed``: a consecutive pair of line confirmations (line ends) of the
     login, from two different orders, is closer in time than the walk between
     their pick nodes at the modelled speed (physically impossible for one
     person under any reading of the timestamps);
   - ``confirmations``: only line ends are physical; an order occupies its
     first to last confirmation, and the next order of a stream needs the
     direct walk between them;
   - ``strict``: line start and end are physical; an order occupies its first
     line start to its last line end, and the next order of a stream needs the
     walk back to the depot and out again. This is how the simulation executes
     a tour, so the replay (R1) uses it.

2. Assignment (``assign``): the orders of streams 1, 2, ... are given, one by
   one in order of their first line start, to a worker already present that
   day. A worker is a login-day of the partner's export (the person behind the
   login's stream 0). A worker may take an order only if the order, with the
   walk from and back to the depot, lies inside the worker's recorded presence
   (first record minus the first setup to last record), touches none of the
   worker's own records (cohort lines, records outside them) or of the orders
   it already took, and none of its break spells. Zone workers (logins with
   lines in aisles 1 to 8) come first; ``cross_area`` also admits the logins
   that recorded only outside the zone. Among the admissible workers the one
   that took the previous order of the same stream is kept, otherwise the one
   with the shortest idle gap around the order, then the lowest number. No
   worker is added.

3. Double counting (``corrected_foreign``): an order a worker took is work in
   that worker's time; the fit (``scripts/ijpe/fit_non_picking.observe``) is
   told so through its ``foreign`` intervals, which it already treats as work.
   ``covered`` adds the order's interval (with the walks); ``gap`` adds the
   whole idle gap that holds it (upper bound).

    python -m scripts.ijpe.physical_streams reconstruct
    python -m scripts.ijpe.physical_streams fit
    python -m scripts.ijpe.physical_streams run --seeds 0-9 --workers 8
    python -m scripts.ijpe.physical_streams summary

Data-derived files (the assignment, the corrected fits) go to
``scenarios/ijpe/data/non_picking/streams/`` and outputs to
``scenarios/ijpe/outputs/physical_streams/``; both are confidential and not
committed. Printed: aggregates only.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from casim.run import compose_scenario, run
from scenarios.ijpe.source import BREAK_MIN_S, BREAK_WINDOWS, CANONICAL, STUDY_DAYS
from scripts.ijpe import DATA, OUTPUTS, SCENARIO

STREAMS = DATA / "non_picking" / "streams"
OUT = OUTPUTS / "physical_streams"
FIRST_SETUP_S = 215.0
END_S = 14.5 * 3600
RULES = ("confirmed", "confirmations", "strict")

Walk = Callable[[tuple, tuple], float]


# --- 1. streams ---------------------------------------------------------------

@dataclass(frozen=True)
class Line:
    order: int
    node: tuple
    start: float
    end: float
    row: int = 0


@dataclass
class Order:
    order: int
    login: int
    lines: list[Line]

    @property
    def low(self) -> float:
        return self.lines[0].start

    @property
    def high(self) -> float:
        return max(line.end for line in self.lines)

    @property
    def first_end(self) -> float:
        return min(line.end for line in self.lines)


def active(order: Order, idle_s: float = BREAK_MIN_S) -> list[tuple[float, float]]:
    """The order's occupancy without its idle pieces: its lines and the gaps between
    them, less every line or gap of at least ``idle_s`` (a held-open line or a pause,
    which the fit counts as a break when it lies in a break window)."""
    pieces = []
    for k, line in enumerate(order.lines):
        if line.end - line.start < idle_s:
            pieces.append((line.start, line.end))
        if k + 1 < len(order.lines):
            nxt = order.lines[k + 1].start
            if 0 < nxt - line.end < idle_s:
                pieces.append((line.end, nxt))
    merged: list[list[float]] = []
    for a, b in sorted(pieces):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def orders_of(lines: Sequence[Line], login: int) -> list[Order]:
    """The login's orders, lines in recorded order (start, end, row), orders by first line."""
    by: dict[int, list[Line]] = defaultdict(list)
    for line in lines:
        by[line.order].append(line)
    orders = [Order(o, login, sorted(ls, key=lambda r: (r.start, r.end, r.row)))
              for o, ls in by.items()]
    return sorted(orders, key=lambda o: (o.low, o.order))


def infeasible_transitions(lines: Sequence[Line], walk: Walk) -> list[tuple[Line, Line]]:
    """Consecutive confirmations (line ends, by time) closer than the walk between them."""
    seq = sorted(lines, key=lambda r: (r.end, r.row))
    return [(a, b) for a, b in zip(seq, seq[1:]) if b.end - a.end < walk(a.node, b.node) - 1e-9]


def conflicts(orders: Sequence[Order], rule: str, walk: Walk, depot: tuple[tuple, tuple]
              ) -> set[tuple[int, int]]:
    """Pairs of orders (by order id, sorted) that one person cannot execute both of."""
    pairs: set[tuple[int, int]] = set()
    if rule == "confirmed":
        for a, b in infeasible_transitions([r for o in orders for r in o.lines], walk):
            if a.order != b.order:
                pairs.add((min(a.order, b.order), max(a.order, b.order)))
        return pairs
    end_node, start_node = depot
    for i, p in enumerate(orders):
        for q in orders[i + 1:]:
            if rule == "strict":
                first, second = (p, q) if (p.low, p.order) <= (q.low, q.order) else (q, p)
                need = walk(first.lines[-1].node, end_node) + walk(start_node, second.lines[0].node)
                clash = second.low < first.high + need - 1e-9
            else:
                first, second = (p, q) if (p.first_end, p.order) <= (q.first_end, q.order) else (q, p)
                last = max(first.lines, key=lambda r: (r.end, r.row))
                head = min(second.lines, key=lambda r: (r.end, r.row))
                clash = head.end < last.end + walk(last.node, head.node) - 1e-9
            if clash:
                pairs.add((min(p.order, q.order), max(p.order, q.order)))
    return pairs


def streams(orders: Sequence[Order], pairs: set[tuple[int, int]]) -> dict[int, int]:
    """Order -> stream: greedy colouring by first line start (stream 0 has the first order)."""
    stream: dict[int, int] = {}
    members: list[list[int]] = []
    for o in sorted(orders, key=lambda o: (o.low, o.order)):
        for k, mine in enumerate(members):
            if not any((min(o.order, m), max(o.order, m)) in pairs for m in mine):
                break
        else:
            k = len(members)
            members.append([])
        members[k].append(o.order)
        stream[o.order] = k
    return stream


# --- 2. assignment ---------------------------------------------------------------

@dataclass
class Worker:
    """The person behind a login-day's stream 0."""
    login: int
    zone: bool
    presence: tuple[float, float]
    busy: list[tuple[float, float]]                 # own records, with walks where known
    breaks: list[tuple[float, float]] = field(default_factory=list)
    taken: list[tuple[float, float]] = field(default_factory=list)


def _free(worker: Worker, low: float, high: float, segments=None) -> bool:
    if low < worker.presence[0] - 1e-9 or high > worker.presence[1] + 1e-9:
        return False
    blocked = [*worker.busy, *worker.breaks, *worker.taken]
    return not any(a < y and x < b for x, y in (segments or [(low, high)]) for a, b in blocked)


def idle_gap(worker: Worker, low: float, high: float) -> tuple[float, float]:
    """The idle gap of the worker that holds [low, high] (bounded by presence)."""
    before = [b for a, b in [*worker.busy, *worker.breaks, *worker.taken] if b <= low]
    after = [a for a, b in [*worker.busy, *worker.breaks, *worker.taken] if a >= high]
    return (max([worker.presence[0], *before]), min([worker.presence[1], *after]))


def reason(worker: Worker, low: float, high: float) -> str:
    if low < worker.presence[0] - 1e-9 or high > worker.presence[1] + 1e-9:
        return "outside presence"
    if any(a < high and low < b for a, b in worker.busy):
        return "own records"
    if any(a < high and low < b for a, b in worker.breaks):
        return "break"
    return "took another order"


def assign(jobs: Sequence[tuple], workers: Mapping[int, Worker],
           cross_area: bool = False) -> tuple[dict[int, int], dict[int, dict[str, int]]]:
    """``jobs``: (order, login, stream, low, high[, segments]) with the walks
    included; ``segments`` (default ``[(low, high)]``) is what the worker must be
    free for. Returns
    order -> worker login, and for each order left over the count of workers per
    blocking reason. The order's own login is never its helper."""
    done: dict[int, int] = {}
    last_of_stream: dict[tuple[int, int], int] = {}
    left: dict[int, dict[str, int]] = {}
    for job in sorted(jobs, key=lambda j: (j[3], j[0])):
        order, login, stream, low, high = job[:5]
        segments = job[5] if len(job) > 5 else [(low, high)]
        pool = [w for w in workers.values() if w.login != login and (w.zone or cross_area)]
        ok = [w for w in pool if _free(w, low, high, segments)]
        if not ok:
            blocked: dict[str, int] = defaultdict(int)
            for w in pool:
                blocked[reason(w, low, high)] += 1
            left[order] = dict(blocked)
            continue
        previous = last_of_stream.get((login, stream))
        keep = [w for w in ok if w.login == previous]

        def fit(w: Worker) -> tuple:
            a, b = idle_gap(w, low, high)
            return (not w.zone, b - a, w.login)

        chosen = keep[0] if keep else min(ok, key=fit)
        chosen.taken.extend(segments)
        done[order] = chosen.login
        last_of_stream[(login, stream)] = chosen.login
    return done, left


def peak(intervals: Sequence[tuple[float, float]]) -> int:
    events = sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals])
    level = top = 0
    for _, step in events:
        level += step
        top = max(top, level)
    return top


_RECORDED: dict[str, pd.DataFrame] = {}


def _recorded(day: str) -> pd.DataFrame:
    """The day's cohort lines (``historical_replay.recorded``), read once per process."""
    from scripts.ijpe.historical_replay import recorded
    if day not in _RECORDED:
        _RECORDED[day] = recorded(day)[0]
    return _RECORDED[day]


# --- data -------------------------------------------------------------------------

def _day_data(day: str):
    """Lines (cohort, with login numbers of the source), records of the day, the
    walk function and the depot, the recorded break spells."""
    from scripts.ijpe.fit_non_picking import calibrated_source
    from scripts.ijpe.historical_replay import recorded
    source = calibrated_source(day)
    network = source.replay.layout.layout_network
    matrix = network.distance_matrix
    index = {node: i for i, node in enumerate(matrix.index)}
    distance = matrix.to_numpy()
    speed = source.replay.time_model.speed

    def walk(a, b) -> float:
        return float(distance[index[a], index[b]]) / speed

    lines, number = recorded(day)
    midnight = pd.Timestamp(day)
    records = pd.read_csv(CANONICAL / "records.csv", dtype={"picker": str})
    records["pick_date"] = pd.to_datetime(records["pick_date"])
    records["start"] = pd.to_datetime(records["start"], format="mixed")
    records["end"] = pd.to_datetime(records["end"], format="mixed")
    records = records[(records["pick_date"] == midnight) | (records["start"].dt.normalize() == midnight)]
    records = records.assign(s=(records["start"] - midnight).dt.total_seconds(),
                             e=(records["end"] - midnight).dt.total_seconds())
    spells = json.loads((DATA / "non_picking" / "week.json").read_text())["break_spells"][day]
    return source, lines, number, records, walk, (network.end_node, network.start_node), spells


def reconstruct_day(day: str, cross_area: bool = False, lenient: bool = False) -> dict:
    source, lines, number, records, walk, depot, spells = _day_data(day)
    end_node, start_node = depot
    kept = set(lines["row"])
    out = {"day": day, "logins": {}, "orders": {}, "jobs": [], "workers": {}}
    per_login: dict[int, list[Order]] = {}
    for login, own in lines.groupby("picker_id"):
        ls = [Line(int(r.order_id), r.node, float(r.s), float(r.e), int(r.row)) for r in own.itertuples()]
        orders = orders_of(ls, int(login))
        per_login[int(login)] = orders
        all_lines = [r for o in orders for r in o.lines]
        bad = infeasible_transitions(all_lines, walk)
        cross = [p for p in bad if p[0].order != p[1].order]
        seq = sorted(all_lines, key=lambda r: (r.end, r.row))
        n_cross = sum(a.order != b.order for a, b in zip(seq, seq[1:]))
        info = {"orders": len(orders), "lines": len(all_lines), "infeasible_within": len(bad) - len(cross),
                "infeasible_cross": len(cross), "transitions_cross": n_cross,
                "transitions_within": max(0, len(all_lines) - 1) - n_cross,
                "transitions": max(0, len(all_lines) - 1)}
        for rule in RULES:
            pairs = conflicts(orders, rule, walk, depot)
            assigned = streams(orders, pairs)
            info[f"streams_{rule}"] = 1 + max(assigned.values())
            info[f"extra_orders_{rule}"] = sum(k > 0 for k in assigned.values())
            info[f"extra_hours_{rule}"] = sum(o.high - o.low for o in orders if assigned[o.order] > 0) / 3600
            if rule == "strict":
                strict = assigned
            if rule == "confirmed":
                confirmed = assigned
        # Remaining impossible transitions inside the streams of the strict partition.
        remaining = 0
        for k in set(strict.values()):
            mine = [r for o in orders if strict[o.order] == k for r in o.lines]
            remaining += len(infeasible_transitions(mine, walk))
        info["remaining_infeasible_strict"] = remaining
        out["logins"][int(login)] = info
        for o in orders:
            out["orders"][o.order] = {"login": int(login), "stream_strict": strict[o.order],
                                      "stream_confirmed": confirmed[o.order],
                                      "low": o.low, "high": o.high, "first_end": o.first_end,
                                      "active": active(o)}
    # Workers: one per cohort login-day (zone) and per login-day with records only outside.
    workers: dict[int, Worker] = {}
    outside_logins = sorted(set(records["picker"]) - set(number))
    numbering = {**number, **{p: len(number) + k for k, p in enumerate(outside_logins)}}
    for picker, login in numbering.items():
        mine = records[(records["picker"] == picker) & ~records["row"].isin(kept)]
        busy = [(float(a), float(b)) for a, b in zip(mine["s"], mine["e"])]
        zone = picker in number
        if zone:
            orders = [o for o in per_login[login] if out["orders"][o.order]["stream_strict"] == 0]
            for o in orders:
                pieces = active(o) if lenient else [(o.low, o.high)]
                if pieces:
                    pieces[0] = (pieces[0][0] - walk(start_node, o.lines[0].node), pieces[0][1])
                    pieces[-1] = (pieces[-1][0], pieces[-1][1] + walk(o.lines[-1].node, end_node))
                busy += pieces
            low = min(o.low for o in per_login[login]) - FIRST_SETUP_S
            high = max(o.high for o in per_login[login])
            if len(mine):
                low, high = min(low, float(mine["s"].min())), max(high, float(mine["e"].max()))
        else:
            low, high = float(mine["s"].min()) - FIRST_SETUP_S, float(mine["e"].max())
        brk = [(float(a), float(a) + float(d)) for p, a, d in spells if int(p) == login] if zone else []
        workers[login] = Worker(login, zone, (low, high), sorted(busy), brk)
    jobs = []
    for login, orders in per_login.items():
        for o in orders:
            k = out["orders"][o.order]["stream_strict"]
            if k > 0:
                low = o.low - walk(start_node, o.lines[0].node)
                high = o.high + walk(o.lines[-1].node, end_node)
                pieces = active(o) if lenient else [(o.low, o.high)]
                pieces = pieces or [(o.low, o.high)]
                pieces[0] = (min(pieces[0][0], o.low) - walk(start_node, o.lines[0].node), pieces[0][1])
                pieces[-1] = (pieces[-1][0], max(pieces[-1][1], o.high) + walk(o.lines[-1].node, end_node))
                jobs.append((o.order, login, k, low, high, pieces))
    done, left = assign(jobs, workers, cross_area)
    out["jobs"] = [list(j[:5]) for j in jobs]
    out["assignment"] = {int(o): int(w) for o, w in done.items()}
    out["left"] = {int(o): r for o, r in left.items()}
    out["workers"] = {w.login: {"zone": w.zone, "presence": list(w.presence), "busy": w.busy,
                                "breaks": w.breaks, "taken": w.taken} for w in workers.values()}
    # Execution intervals per worker: own stream-0 orders and taken orders (unassigned stay with the login).
    execution = [(o["low"], o["high"]) for oid, o in out["orders"].items()
                 if o["stream_strict"] == 0 or oid not in done]
    execution += [tuple(w.taken[k]) for w in workers.values() for k in range(len(w.taken))]
    out["peak_one_per_login"] = int(max(peak([(o["low"], o["high"]) for o in out["orders"].values()
                                               if o["login"] == lg]) for lg in per_login))
    out["peak_workers_executing"] = peak(execution)
    out["zone_workers"] = sum(w.zone for w in workers.values())
    out["outside_workers"] = sum(not w.zone for w in workers.values())
    out["helpers"] = sorted({int(w) for w in done.values()})
    return out


def corrected_foreign(day: str, plan: dict, source, how: str) -> dict[int, list[tuple[float, float]]]:
    """The fit's foreign intervals of the day with the taken orders added as work."""
    from scripts.ijpe.fit_non_picking import foreign_records
    foreign = {k: list(v) for k, v in foreign_records(source).items()}
    for w, info in plan["workers"].items():
        w = int(w)
        if not info["zone"]:
            continue
        for low, high in info["taken"]:
            if how == "covered":
                foreign.setdefault(w, []).append((low, high))
            else:
                worker = Worker(w, True, tuple(info["presence"]), [tuple(b) for b in info["busy"]],
                                [tuple(b) for b in info["breaks"]])
                foreign.setdefault(w, []).append(idle_gap(worker, low, high))
    return foreign


def headcount(plan: dict, step: float = 60.0) -> dict:
    """Open orders against the workers present, per minute from 05:30 to 14:30.

    ``open_strict``: orders between first line start and last line end;
    ``open_confirmations``: between first and last confirmation. ``present``:
    workers inside their recorded presence (all login-days of the export);
    ``available``: present and not in a break spell. The excess of open orders
    over workers is work that the existing workforce cannot have executed in
    person under that reading of the timestamps, whatever the assignment."""
    grid = np.arange(5.5 * 3600, END_S, step)
    orders = list(plan["orders"].values())
    open_s = np.array([sum(o["low"] <= t < o["high"] for o in orders) for t in grid])
    open_c = np.array([sum(o["first_end"] <= t < o["high"] for o in orders) for t in grid])
    open_a = np.array([sum(any(a <= t < b for a, b in o["active"]) for o in orders) for t in grid])
    workers = list(plan["workers"].values())
    present = np.array([sum(w["presence"][0] <= t < w["presence"][1] for w in workers) for t in grid])
    on_break = np.array([sum(any(a <= t < b for a, b in w["breaks"]) for w in workers) for t in grid])
    available = present - on_break
    out = {}
    for name, series in (("strict", open_s), ("confirmations", open_c), ("active", open_a)):
        for cap_name, cap in (("present", present), ("available", available)):
            excess = np.maximum(0, series - cap)
            out[f"{name}_vs_{cap_name}_minutes"] = int((excess > 0).sum() * step / 60)
            out[f"{name}_vs_{cap_name}_excess_h"] = float(excess.sum() * step / 3600)
            out[f"{name}_vs_{cap_name}_max"] = int(excess.max())
        out[f"peak_open_{name}"] = int(series.max())
    out["peak_present"] = int(present.max())
    # Intervals (minutes) where active orders exceed available workers.
    bad = np.maximum(0, open_a - available) > 0
    idx = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
    out["conflict_intervals"] = [[float(grid[a]), float(grid[b - 1] + step),
                                  int((open_a - available)[a:b].max())] for a, b in zip(idx[::2], idx[1::2])]
    return out


# --- CLI -------------------------------------------------------------------------

def plan_path(variant: str) -> Path:
    return STREAMS / f"assignment_{variant}.json"


def reconstruct() -> None:
    STREAMS.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, cross, lenient in (("zone", False, False), ("cross", True, False),
                                    ("lenient", True, True)):
        plans = {day: reconstruct_day(day, cross, lenient) for day in STUDY_DAYS}
        plan_path(variant).write_text(json.dumps(plans))
        # The source's override: per day, order -> worker (login number).
        (STREAMS / f"workers_{variant}.json").write_text(json.dumps(
            {day: {str(o): w for o, w in p["assignment"].items()} for day, p in plans.items()}))
        for day, p in plans.items():
            L = pd.DataFrame(p["logins"]).T
            row = {"variant": variant, "day": day, "login_days": len(L),
                   "partner_count": None, "workers_present": p["zone_workers"] + p["outside_workers"]}
            for rule in RULES:
                row[f"multi_{rule}"] = int((L[f"streams_{rule}"] > 1).sum())
                row[f"extra_streams_{rule}"] = int((L[f"streams_{rule}"] - 1).sum())
                row[f"extra_orders_{rule}"] = int(L[f"extra_orders_{rule}"].sum())
                row[f"extra_h_{rule}"] = float(L[f"extra_hours_{rule}"].sum())
            row.update(infeasible_cross=int(L.infeasible_cross.sum()),
                       infeasible_within=int(L.infeasible_within.sum()),
                       transitions_cross=int(L.transitions_cross.sum()),
                       transitions_within=int(L.transitions_within.sum()),
                       transitions=int(L.transitions.sum()),
                       remaining_infeasible=int(L.remaining_infeasible_strict.sum()),
                       jobs=len(p["jobs"]), assigned=len(p["assignment"]), left=len(p["left"]),
                       helpers=len(p["helpers"]),
                       helpers_outside=sum(not p["workers"][h]["zone"] for h in p["helpers"]),
                       peak_one_per_login=p["peak_one_per_login"],
                       peak_executing=p["peak_workers_executing"],
                       max_streams_login=int(L.streams_strict.max()))
            h = headcount(p)
            row.update({k: v for k, v in h.items() if k != "conflict_intervals"})
            p["headcount"] = h
            rows.append(row)
        plan_path(variant).write_text(json.dumps(plans))
    # Diagnostic bound, not a workforce model: every stream outside stream 0 is a
    # person of its own (numbered from 1000, beyond every login of the day).
    plans = json.loads(plan_path("zone").read_text())
    for day, p in plans.items():
        keys = sorted({(o["login"], o["stream_strict"]) for o in p["orders"].values() if o["stream_strict"] > 0})
        own = {key: 1000 + k for k, key in enumerate(keys)}
        p["assignment"] = {int(oid): own[(o["login"], o["stream_strict"])]
                           for oid, o in p["orders"].items() if o["stream_strict"] > 0}
        p["left"] = {}
    plan_path("streams").write_text(json.dumps(plans))
    (STREAMS / "workers_streams.json").write_text(json.dumps(
        {day: {str(o): w for o, w in p["assignment"].items()} for day, p in plans.items()}))
    from scripts.ijpe.workforce_audit import PARTNER
    frame = pd.DataFrame(rows)
    frame["partner_count"] = [PARTNER[STUDY_DAYS.index(d)] for d in frame["day"]]
    STREAMS.joinpath("reconstruction.csv").write_text(frame.to_csv(index=False))
    pd.set_option("display.width", 250)
    print(frame.T.to_string())
    for variant in ("zone", "cross", "lenient"):
        plans = json.loads(plan_path(variant).read_text())
        blocked: dict[str, int] = defaultdict(int)
        for p in plans.values():
            for r in p["left"].values():
                for k, v in r.items():
                    blocked[k] += v
        print(variant, "blocking reasons over workers of orders left:", dict(blocked))
        movable = sum(any(k == "took another order" for k in r) for p in plans.values() for r in p["left"].values())
        print(variant, "orders left that a different matching might place (a worker blocked only by a taken order):",
              movable)
        for day, p in plans.items():
            print(variant, day, "conflicts (start h, end h, max excess):",
                  [(round(a / 3600, 2), round(b / 3600, 2), m) for a, b, m in p["headcount"]["conflict_intervals"]])


def fits() -> None:
    """Leave-one-day-out fits: r0 (uncorrected, must equal the day fits), r2 (taken
    orders covered), r2gap (their whole idle gap); all carry the day's break spells."""
    from scripts.ijpe.fit_non_picking import (
        BREAK_MIN_S as MIN_S, calibrated_source, fit, foreign_records, observe)
    week = json.loads((DATA / "non_picking" / "week.json").read_text())
    plans = {v: json.loads(plan_path(v).read_text()) for v in ("zone", "lenient")}
    observed: dict[str, dict] = defaultdict(dict)
    report = []
    for day in STUDY_DAYS:
        source = calibrated_source(day)
        observed["r0"][day] = observe(source.replay, foreign_records(source), BREAK_WINDOWS, MIN_S)
        for variant, plan, how in (("r2", "zone", "covered"), ("r2x", "lenient", "gap")):
            observed[variant][day] = observe(
                source.replay, corrected_foreign(day, plans[plan][day], source, how), BREAK_WINDOWS, MIN_S)
        for variant in ("r0", "r2", "r2x"):
            o = observed[variant][day]
            report.append({"variant": variant, "day": day, "setup_n": len(o.setups),
                           "setup_h": sum(o.setups) / 3600, "line_n": len(o.lines),
                           "line_h": sum(s for _, s in o.lines) / 3600,
                           "spells": len(o.break_spells)})
    for variant in ("r0", "r2", "r2x"):
        (STREAMS / variant).mkdir(parents=True, exist_ok=True)
        for day in STUDY_DAYS:
            result = fit([observed[variant][d] for d in STUDY_DAYS if d != day])
            if variant == "r0":
                reference = json.loads((DATA / "non_picking" / f"{day}.json").read_text())
                assert result == reference, f"r0 fit of {day} differs from the reference fit"
            result["break_spells"] = {day: week["break_spells"][day]}
            (STREAMS / variant / f"{day}.json").write_text(json.dumps(result))
    frame = pd.DataFrame(report)
    STREAMS.joinpath("fit_accounting.csv").write_text(frame.to_csv(index=False))
    print(frame.groupby("variant")[["setup_n", "setup_h", "line_n", "line_h", "spells"]].sum().round(2))


BASE = ["decisions=recorded", "source.non_picking=fitted", "source.setup_in_gap=true",
        "source.presence=arrival", "cosy_repo=recorded", "source.pause_threshold_s=300.0",
        "source.breaks=recorded"]
WEEK_FIT = "source.fit=non_picking/week.json"
ZONE = "source.workers=non_picking/streams/workers_zone.json"
LENIENT = "source.workers=non_picking/streams/workers_lenient.json"
# mode -> (overrides, assignment variant or None)
MODES = {
    # in-sample fit (the replay of Section 13)
    "R0": ([*BASE, WEEK_FIT], None),
    "R1": ([*BASE, WEEK_FIT, ZONE], "zone"),
    "R1x": ([*BASE, WEEK_FIT, LENIENT], "lenient"),
    # leave one day out
    "R0L": ([*BASE, "source.fit=non_picking/streams/r0/{day}.json"], None),
    "R1L": ([*BASE, "source.fit=non_picking/streams/r0/{day}.json", ZONE], "zone"),
    "R2L": ([*BASE, "source.fit=non_picking/streams/r2/{day}.json", ZONE], "zone"),
    "R1Lx": ([*BASE, "source.fit=non_picking/streams/r0/{day}.json", LENIENT], "lenient"),
    "R2Lx": ([*BASE, "source.fit=non_picking/streams/r2x/{day}.json", LENIENT], "lenient"),
    # diagnostic bound: a person per stream (exceeds the partner's counts)
    "Rstreams": ([*BASE, WEEK_FIT, "source.workers=non_picking/streams/workers_streams.json"], "streams"),
}


def run_case(task: tuple[str, int, str]) -> None:
    mode, seed, day = task
    out = (OUT / mode / f"s{seed}" / day).resolve()
    if (out / "facts" / "tours.csv").exists():
        return
    overrides = [o.format(day=day) for o in MODES[mode][0]]
    run(compose_scenario(SCENARIO, [*overrides, f"source.seed={seed}", f"source.day={day}"], out))


def check(path: Path, day: str, workers: Mapping[int, int]) -> dict:
    """Assert: every order ran, on its worker (the assigned helper or its login), each
    worker's tours in recorded order, each tour's lines in recorded order, and no
    worker on two tours at once."""
    lines = _recorded(day)
    tours = pd.read_csv(path / "facts" / "tours.csv", dtype={"order_ids": str})
    picks = pd.read_csv(path / "facts" / "picks.csv")
    tours["order_id"] = tours["order_ids"].astype(int)
    login = lines.groupby("order_id")["picker_id"].first()
    assert set(tours["order_id"]) == set(login.index), "an order is missing or extra"
    worker = login.copy()
    n = int(login.max()) + 1
    renumber = {w: n + k for k, w in enumerate(sorted({int(w) for w in workers.values() if int(w) >= n}))}
    for o, w in workers.items():
        worker[int(o)] = renumber.get(int(w), int(w))
    assert (tours.set_index("order_id")["picker_id"] == worker.reindex(tours["order_id"]).to_numpy()).all(), \
        "an order ran on another worker"
    first = lines.groupby("order_id")["s"].min()
    for picker, mine in tours.groupby("picker_id"):
        mine = mine.sort_values("start")
        order = mine["order_id"].tolist()
        assert order == sorted(order, key=lambda o: (first[o], o)), f"worker {picker}: tours out of order"
        assert (mine["start"].to_numpy()[1:] >= mine["end"].to_numpy()[:-1] - 1e-6).all(), \
            f"worker {picker}: two tours at once"
    for order, mine in picks.groupby("order_id"):
        done = mine.sort_values(["pick_start", "pick_end"])["article_id"].tolist()
        want = lines.loc[lines["order_id"] == order].sort_values(["s", "e", "row"])["article"].tolist()
        assert done == want, f"order {order}: lines out of recorded order"
    return {"tours": len(tours), "lines": len(picks)}


def measures(mode: str, seed: int, day: str, all_plans: Mapping[str, Mapping[str, dict]]) -> list[dict]:
    from scripts.ijpe.historical_replay import recorded
    path = OUT / mode / f"s{seed}" / day
    variant = MODES[mode][1]
    plans = all_plans[variant or "zone"]
    workers = plans[day]["assignment"] if variant else {}
    check(path, day, workers)
    lines = _recorded(day)
    rec = lines.groupby("order_id").agg(low=("s", "min"), high=("e", "max"), login=("picker_id", "first"))
    tours = pd.read_csv(path / "facts" / "tours.csv", dtype={"order_ids": str})
    orders = pd.read_csv(path / "facts" / "orders.csv").set_index("order_id")
    tours["order_id"] = tours["order_ids"].astype(int)
    done = orders["completion"].fillna(np.inf)
    # Login-days with a confirmed impossible transition between two of their orders.
    overlap_logins = {int(lg) for lg, info in plans[day]["logins"].items() if info["streams_confirmed"] > 1}
    span = (orders["last_pick_end"] - orders["first_pick_start"]) / 60
    wms_span = (rec["high"] - rec["low"]) / 60
    used = {int(w) for w in workers.values()}
    roster = {int(w): tuple(i["presence"]) for w, i in plans[day]["workers"].items()
              if i["zone"] or int(w) in used}
    present_h = sum(max(0.0, min(b, END_S) - a) for a, b in roster.values()) / 3600
    busy_h = float((np.minimum(tours["end"], END_S) - tours["start"]).clip(lower=0).sum()) / 3600
    rows = []
    for group, mask in (("all", rec.index == rec.index),
                        ("overlap", rec["login"].isin(overlap_logins)),
                        ("one_stream", ~rec["login"].isin(overlap_logins))):
        ids = rec.index[mask]
        d, w = done.reindex(ids), rec["high"].reindex(ids)
        one = [o for o in ids if plans[day]["orders"][str(o)]["stream_strict"] == 0
               and plans[day]["logins"][str(rec.loc[o, "login"])]["streams_strict"] == 1]
        row = {"mode": mode, "seed": seed, "day": day, "group": group, "orders": len(ids),
               "workers": len(roster),
               "by10": int((d <= 36000).sum()), "wms10": int((w <= 36000).sum()),
               "by12": int((d <= 43200).sum()), "wms12": int((w <= 43200).sum()),
               "by1430": int((d <= END_S).sum()), "unfinished_1430": int((d > END_S).sum()),
               "duration_bias_min": float((span.reindex(one) - wms_span.reindex(one)).mean()) if one else np.nan,
               "duration_mae_min": float((span.reindex(one) - wms_span.reindex(one)).abs().mean()) if one else np.nan}
        if group == "all":
            row.update(present_h=present_h, busy_h=busy_h, utilization=busy_h / present_h,
                       taken_h=(sum(b - a for i in plans[day]["workers"].values() for a, b in i["taken"]) / 3600
                                if variant else 0.0),
                       tour_h=float((tours["end"] - tours["start"]).sum()) / 3600,
                       setup_h=float(tours["setup"].sum()) / 3600,
                       last_end_h=float(tours["end"].max()) / 3600)
        rows.append(row)
    return rows


def profile(mode: str, seeds_: Sequence[int]) -> pd.DataFrame:
    """Cumulative completions per 30 minutes, mean over seeds, with the WMS."""
    from scripts.ijpe.historical_replay import recorded
    grid = np.arange(6.0, 14.51, 0.5) * 3600
    rows = []
    for day in STUDY_DAYS:
        lines = _recorded(day)
        wms = lines.groupby("order_id")["e"].max().to_numpy()
        model = []
        for seed in seeds_:
            o = pd.read_csv(OUT / mode / f"s{seed}" / day / "facts" / "orders.csv")
            done = o["completion"].fillna(np.inf).to_numpy()
            model.append([(done <= t).sum() for t in grid])
        for t, m, n in zip(grid, np.mean(model, axis=0), [(wms <= t).sum() for t in grid]):
            rows.append({"mode": mode, "day": day, "time_h": t / 3600, "model": m, "wms": n})
    return pd.DataFrame(rows)


def summary(seeds_: Sequence[int]) -> None:
    plans = {v: json.loads(plan_path(v).read_text()) for v in ("zone", "lenient", "streams")}
    rows = [r for mode in MODES for seed in seeds_ for day in STUDY_DAYS
            if (OUT / mode / f"s{seed}" / day / "facts" / "tours.csv").exists()
            for r in measures(mode, seed, day, plans)]
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "runs.csv", index=False)
    pd.set_option("display.width", 250)
    week = frame.groupby(["mode", "group", "seed"]).sum(numeric_only=True).groupby(["mode", "group"]).mean()
    print(week[["orders", "by10", "wms10", "by12", "wms12", "by1430", "unfinished_1430"]].round(1).to_string())
    per_seed = frame[frame.group == "all"].groupby(["mode", "seed"])["unfinished_1430"].sum().unstack(0)
    print(per_seed.describe().round(1).to_string())
    by_day = frame[frame.group == "all"].groupby(["mode", "day"]).mean(numeric_only=True)
    print(by_day[["by10", "wms10", "by12", "wms12", "unfinished_1430", "duration_bias_min",
                  "duration_mae_min", "present_h", "busy_h", "utilization", "taken_h", "tour_h"]
                 ].round(2).to_string())
    by_day.to_csv(OUT / "by_day.csv")
    prof = pd.concat([profile(m, seeds_) for m in MODES if (OUT / m).exists()])
    prof.to_csv(OUT / "profile.csv", index=False)


def seeds(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("reconstruct", "fit", "run", "summary"))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "reconstruct":
        reconstruct()
    elif args.action == "fit":
        fits()
    elif args.action == "run":
        todo = [(m, k, d) for m in args.modes.split(",") for k in seeds(args.seeds) for d in STUDY_DAYS]
        with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(run_case, todo):
                pass
        summary(seeds(args.seeds))
    else:
        summary(seeds(args.seeds))


if __name__ == "__main__":
    main()
