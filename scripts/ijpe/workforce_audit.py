"""Workforce availability of the IJPE week (docs/ijpe/workforce_availability_audit.md).

Three parts, aggregates only:

- ``record``: the reconstruction of the roster's pickers per day (the logins'
  first-line-start to last-line-end spans of the cohort over 9 h), the time
  accounting of those spans (line time, records outside the cohort, the break
  the fit takes per window, other long and short gaps, concurrent line time)
  and the 15-minute presence profile of the logins against the roster;
- ``run``: the undisturbed week (and with ``--scenario s2`` nominal Scenario 2,
  with ``--scenario part3`` the 09:30 request for 11:00, 11:15 and the 14:00
  reference) under the workforce configurations of ``CONFIGS``, EDD pull, with
  paired process-time seeds;
- ``summary``: per configuration the hourly completions, carry-over and labour
  against the WMS.

    python -m scripts.ijpe.workforce_audit record
    python -m scripts.ijpe.workforce_audit run --configs A,B,C,D,E --seeds 0-9
    python -m scripts.ijpe.workforce_audit summary

Outputs go to ``scenarios/ijpe_week/outputs/workforce/`` (ignored by git).
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from casim.run import compose_scenario, run
from scenarios.ijpe.source import BREAK_MIN_S, BREAK_WINDOWS, CANONICAL, STUDY_DAYS

WEEK = Path("scenarios/ijpe_week")
OUT = WEEK / "outputs" / "workforce"
FIT = CANONICAL.parent / "non_picking" / "week.json"
ROSTER = (12, 13, 14, 16, 13, 4)
SHIFT = (5.5 * 3600, 14.5 * 3600)
STAMP = "%Y-%m-%d %H:%M:%S.%f"
FIXED = "source.roster.breaks=[['08:30','09:00'],['11:30','12:00']]"
RECORDED = "+source.roster.presence=recorded"
FITTED = "source.roster.breaks=fitted"
CONFIGS = {
    "A": [],                          # current: span-hours / 9 h, 05:30 to 14:30, no breaks
    "B": [FIXED],                     # previous: the same with 08:30 and 11:30 for everyone
    "C": [RECORDED],                  # recorded login presence, no breaks (diagnostic)
    "D": [RECORDED, FITTED],          # recorded login presence, fitted staggered breaks
    "E": [FITTED],                    # current roster, fitted staggered breaks (diagnostic)
    "F": [RECORDED, "source.roster.breaks=recorded"],   # recorded presence and breaks
    # F plus a person for each further order stream a login confirms concurrently
    # (trace diagnostic; the concurrency test of the audit).
    "G": [RECORDED, "source.roster.breaks=recorded", "+source.roster.second_streams=true",
          "source.pickers.count=60"],
    # The zone's logins, each present only within its recorded activity (a diagnostic
    # of timing, not a shift): with the same fixed breaks as L, and with the break slots
    # the record shows (08:50 for 25 min, 12:15 for 40 min).
    "Q": [RECORDED, FIXED],
    "S": [RECORDED, "source.roster.breaks=[['08:50','09:15'],['12:15','12:55']]"],
    # The operational roster: the zone's pickers of the partner's shift by planned
    # start, all to 14:30, one drawn absence per break window (roster.groups).
    "O": ["+source.roster.presence=groups", "source.roster.breaks=drawn",
          "source.roster.pickers=[21,17,16,19,15,7]"],
    # The same presence with fixed breaks at the weekday slots for everyone (a
    # diagnostic of the break representation; double-counts the slot breaks in the pools).
    "OF": ["+source.roster.presence=groups",
           "source.roster.breaks=[['08:50','09:15'],['12:15','12:55']]",
           "source.roster.pickers=[21,17,16,19,15,7]"],
    # O with the first setup per picker-day (each picker-day its own resource).
    "O1": ["+source.roster.presence=groups", "source.roster.breaks=drawn",
           "source.roster.pickers=[21,17,16,19,15,7]", "+source.roster.picker_ids=per_day",
           "source.pickers.count=100"],
    # O1 with Friday's seven pickers all starting at 05:45 (only Friday changes).
    "OFri": ["+source.roster.presence=groups", "source.roster.breaks=drawn",
             "source.roster.pickers=[21,17,16,19,15,7]", "+source.roster.picker_ids=per_day",
             "source.pickers.count=100", None],
    # O1 plus a person for each concurrent stream of a login (shared-login diagnostic).
    "OG": ["+source.roster.presence=groups", "source.roster.breaks=drawn",
           "source.roster.pickers=[21,17,16,19,15,7]", "+source.roster.picker_ids=per_day",
           "source.pickers.count=200", "+source.roster.second_streams=true"],
    # The partner's pickers per day (one shift to 14:30, docs/ijpe/scenarios.md claim 5)
    # for the whole shift, without and with the previous fixed breaks.
    "P0": ["source.roster.pickers=[25,17,19,20,18,7]"],
    "P": ["source.roster.pickers=[25,17,19,20,18,7]", FIXED],
    # The cohort's logins (the partner's pickers less those outside aisles 1 to 8).
    "L": ["source.roster.pickers=[21,17,16,19,15,7]", FIXED],
}


def _groups_override(day: str, groups: list) -> str:
    """The roster groups of scenario.yaml with ``day`` replaced, as one Hydra override
    (a day is not a valid key in a dotted override)."""
    import yaml
    current = yaml.safe_load((WEEK / "scenario.yaml").read_text())["source"]["roster"]["groups"]
    current[day] = groups
    body = ",".join(f"{d}:[" + ",".join(f"[{t},{n}]" for t, n in g) + "]"
                    for d, g in current.items())
    return "source.roster.groups={" + body + "}"


CONFIGS["OFri"][-1] = _groups_override("2026-04-17", [["05:45", 7]])
THURSDAY = 5 * 86400.0
DEPARTURES = {"1100": "2026-04-16 10:30", "1115": "2026-04-16 10:45",
              "1400": "2026-04-16 13:30"}
DAY_OFFSET = {day: (pd.Timestamp(day) - pd.Timestamp(STUDY_DAYS[0])).total_seconds()
              for day in STUDY_DAYS}


def _merged(intervals):
    out: list[list[float]] = []
    for low, high in sorted(intervals):
        if out and low <= out[-1][1]:
            out[-1][1] = max(out[-1][1], high)
        else:
            out.append([low, high])
    return out


def _seconds(column: pd.Series, day: str) -> np.ndarray:
    return (column - pd.Timestamp(day)).dt.total_seconds().to_numpy()


def read_record() -> tuple[pd.DataFrame, pd.DataFrame]:
    lines = pd.read_csv(CANONICAL / "lines.csv", dtype={"picker": str, "order_id": str})
    orders = pd.read_csv(CANONICAL / "orders.csv", dtype={"order_id": str})
    lines = lines.merge(orders[["order_id", "day"]], on="order_id")
    records = pd.read_csv(CANONICAL / "records.csv", dtype={"picker": str})
    for frame in (lines, records):
        for column in ("start", "end"):
            frame[column] = pd.to_datetime(frame[column], format="mixed")
    records["day"] = records["pick_date"].astype(str).str[:10]
    return lines, records


def picker_days(lines: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Per login and day: span, line time and the gaps between its records."""
    kept = set(lines["row"])
    rows = []
    for (day, picker), own in lines.groupby(["day", "picker"]):
        start, end = _seconds(own["start"], day), _seconds(own["end"], day)
        other = records[(records["day"] == day) & (records["picker"] == picker)
                        & ~records["row"].isin(kept)]
        first, last = start.min(), end.max()
        foreign = [(a, b) for a, b in zip(_seconds(other["start"], day),
                                          _seconds(other["end"], day)) if b > first and a < last]
        union_own = sum(b - a for a, b in _merged(zip(start, end)))
        busy = _merged(list(zip(start, end)) + foreign)
        union_all = sum(min(b, last) - max(a, first) for a, b in busy)
        gaps = [(busy[k][1], busy[k + 1][0]) for k in range(len(busy) - 1)]
        windows = own.groupby("order_id").agg(low=("start", "min"), high=("end", "max"),
                                              last_start=("start", "max"))
        low, high = _seconds(windows["low"], day), _seconds(windows["high"], day)
        last_start = _seconds(windows["last_start"], day)
        overlapping = any(low[i] < last_start[j] and low[j] < last_start[i]
                          for i in range(len(low)) for j in range(len(low)) if i != j)
        inside = [any(a <= p and q <= b for a, b in zip(low, high)) for p, q in gaps]
        # The fit's break (fit_non_picking.observe): per window the longest spell of at
        # least BREAK_MIN_S starting in it, a gap or a line that long (k < 0).
        long_lines = [(a, b) for a, b in zip(start, end) if b - a >= BREAK_MIN_S]
        taken, taken_lines = set(), set()
        for w_low, w_high in BREAK_WINDOWS:
            if min(last, w_high) <= max(first, w_low):
                continue
            candidates = [(q - p, k) for k, (p, q) in enumerate(gaps)
                          if w_low <= p < w_high and q - p >= BREAK_MIN_S and k not in taken]
            candidates += [(b - a, -1 - k) for k, (a, b) in enumerate(long_lines)
                           if w_low <= a < w_high and -1 - k not in taken_lines]
            if candidates:
                k = max(candidates)[1]
                (taken if k >= 0 else taken_lines).add(k)

        def total(keep) -> float:
            return sum(q - p for k, (p, q) in enumerate(gaps) if keep(k, q - p))

        rows.append({
            "day": day, "picker": picker, "overlapping": overlapping, "first": first,
            "last": last, "span": last - first, "line_sum": float((end - start).sum()),
            "line_union": union_own, "outside_cohort": union_all - union_own,
            "break_gap": total(lambda k, d: k in taken),
            "break_line": sum(b - a for k, (a, b) in enumerate(long_lines)
                              if -1 - k in taken_lines),
            "long_lines": sum(b - a for a, b in long_lines),
            "breaks": len(taken) + len(taken_lines),
            "long_between": total(lambda k, d: k not in taken and d >= BREAK_MIN_S
                                  and not inside[k]),
            "long_inside": total(lambda k, d: k not in taken and d >= BREAK_MIN_S and inside[k]),
            "short_between": total(lambda k, d: d < BREAK_MIN_S and not inside[k]),
            "short_inside": total(lambda k, d: d < BREAK_MIN_S and inside[k])})
    return pd.DataFrame(rows)


def record() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines, records = read_record()
    days = picker_days(lines, records)
    hours = days.drop(columns=["picker", "overlapping", "first", "last", "breaks"]
                      ).groupby("day").sum() / 3600
    hours.insert(0, "logins", days.groupby("day").size())
    hours.insert(1, "overlapping_logins", days.groupby("day")["overlapping"].sum())
    hours["concurrent"] = hours["line_sum"] - hours["line_union"]
    hours["roster_exact"] = hours["span"] / 9
    hours["roster"] = ROSTER
    hours["roster_gross"] = hours["roster"] * 9
    hours["breaks_found"] = days.groupby("day")["breaks"].sum()
    hours.loc["all"] = hours.sum()
    hours.to_csv(OUT / "record_accounting.csv")
    print(hours.round(2).T.to_string())
    by_overlap = days.groupby("overlapping")[["span", "line_union", "outside_cohort",
                                              "break_gap", "break_line",
                                              "long_between", "short_between", "short_inside",
                                              "long_inside", "line_sum"]].sum() / 3600
    print(by_overlap.round(1).to_string())

    fit = json.loads(FIT.read_text())
    for window in fit["breaks"]:
        samples = np.asarray(window["samples"])
        print(f"fitted break {np.divide(window['window'], 3600)} h: share {window['share']:.2f}, "
              f"{len(samples)} samples, start median {np.median(samples[:, 0]) / 3600:.2f} h, "
              f"duration mean {samples[:, 1].mean() / 60:.1f} min, median "
              f"{np.median(samples[:, 1]) / 60:.1f}, 90 % {np.quantile(samples[:, 1], .9) / 60:.1f}")
    setup = np.asarray(fit["setup_s"])
    print(f"setup pool: {len(setup)} samples, mean {setup.mean():.0f} s, median "
          f"{np.median(setup):.0f}, 90 % {np.quantile(setup, .9):.0f}, 99 % "
          f"{np.quantile(setup, .99):.0f}, zero {np.mean(setup == 0):.2f}; over 10 min "
          f"{np.sum(setup > 600)} samples holding {setup[setup > 600].sum() / setup.sum():.2f} "
          f"of setup time, over 30 min {np.sum(setup > 1800)}")

    bins = np.arange(SHIFT[0], SHIFT[1], 900)
    profile = []
    for day, own in lines.groupby("day"):
        start, end = _seconds(own["start"], day), _seconds(own["end"], day)
        mine = days[days["day"] == day]
        for low in bins:
            high = low + 900
            scanning = own[(start < high) & (end > low)]
            busy = sum(sum(b - a for a, b in _merged(zip(
                np.clip(_seconds(g["start"], day), low, high),
                np.clip(_seconds(g["end"], day), low, high))))
                for _, g in scanning.groupby("picker"))
            profile.append({"day": day, "clock_h": low / 3600,
                            "logins_scanning": scanning["picker"].nunique(),
                            "logins_in_span": int(((mine["first"] < high)
                                                   & (mine["last"] > low)).sum()),
                            "line_time_fte": busy / 900,
                            "roster": ROSTER[STUDY_DAYS.index(day)]})
    profile = pd.DataFrame(profile)
    profile.to_csv(OUT / "record_profile15.csv", index=False)
    profile["hour"] = np.floor(profile["clock_h"])
    print(profile.pivot_table(index="hour", columns="day", values="logins_in_span",
                              aggfunc="mean").round(1).to_string())

    reference = []
    for day, own in lines.groupby("day"):
        done = _seconds(own.groupby("order_id")["end"].max(), day)
        reference += [{"day": day, "hour": h, "orders": int((done <= h * 3600).sum()),
                       "lines": int((_seconds(own["end"], day) <= h * 3600).sum())}
                      for h in range(7, 15)]
    pd.DataFrame(reference).to_csv(OUT / "wms_hourly.csv", index=False)


def run_case(task: tuple[str, str, int]) -> None:
    config, scenario, seed = task
    out = (OUT / f"{config}__{scenario}__s{seed}").resolve()
    if (out / "facts" / "tours.csv").exists():
        return
    overrides = [*CONFIGS[config], f"source.times.seed={seed}"]
    if scenario == "s2":
        overrides.append("variants=scenario2")
    elif scenario.startswith("d"):
        overrides += ["variants=scenario2",
                      f"source.disruptions.scenario2.due='{DEPARTURES[scenario[1:]]}'",
                      "+source.disruptions.scenario2.only_earlier=false"]
    run(compose_scenario(WEEK, overrides, out))


def measures(path: Path) -> list[dict]:
    """Per day: completions by hour, carry-over, labour of the tours."""
    tours = pd.read_csv(path / "facts" / "tours.csv")
    orders = pd.read_csv(path / "facts" / "orders.csv")
    picks = pd.read_csv(path / "facts" / "picks.csv", usecols=["order_id", "pick_end"])
    picks = picks.merge(orders[["order_id", "release_time"]], on="order_id")
    rows = []
    edges = [DAY_OFFSET[d] for d in STUDY_DAYS] + [1e12]
    tours["day"] = pd.cut(tours["start"], edges, labels=STUDY_DAYS, right=False)
    for day in STUDY_DAYS:
        offset = DAY_OFFSET[day]
        mine = orders[(orders["release_time"] >= offset) & (orders["release_time"] < offset
                                                             + 86400)]
        work = tours[tours["day"] == day]
        done = mine["completion"].fillna(np.inf)
        row = {"day": day, "orders": len(mine),
               "carried": int((done > offset + 86400 - 9.5 * 3600).sum()),
               "busy_h": float((work["end"] - work["start"]).sum()) / 3600,
               "setup_h": float(work["setup"].sum()) / 3600,
               "after_1430_h": float((work["end"] - offset - SHIFT[1]).clip(lower=0).sum())
               / 3600,
               "last_end_h": float(work["end"].max() - offset) / 3600}
        row |= {f"by{h}": int((done <= offset + h * 3600).sum()) for h in range(7, 15)}
        mine_picks = picks[(picks["release_time"] >= offset)
                           & (picks["release_time"] < offset + 86400)]
        row |= {f"lines{h}": int((mine_picks["pick_end"] <= offset + h * 3600).sum())
                for h in (8, 10, 12, 14)}
        rows.append(row)
    return rows


def summary() -> None:
    reference = pd.read_csv(OUT / "wms_hourly.csv").pivot(index="day", columns="hour",
                                                          values="orders")
    rows = []
    for path in sorted(OUT.glob("*__base__s*")):
        config, _, seed = path.name.split("__")
        rows += [{"config": config, "seed": int(seed[1:]), **r} for r in measures(path)]
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "baseline_days.csv", index=False)
    hours = [f"by{h}" for h in range(7, 15)]
    week = frame.groupby(["config", "seed"])[[*hours, "lines8", "lines10", "lines12", "lines14",
                                              "carried", "busy_h", "setup_h",
                                              "after_1430_h"]].sum()
    lines_ref = pd.read_csv(OUT / "wms_hourly.csv").groupby("hour")["lines"].sum()
    print("WMS lines by 8, 10, 12, 14:", [int(lines_ref[h]) for h in (8, 10, 12, 14)])
    print("Six days, mean over seeds (WMS orders by hour:",
          reference.sum().to_dict(), ")")
    print(week.groupby("config").mean().round(1).to_string())
    by12 = frame.groupby(["config", "day"])[["by10", "by12", "carried", "last_end_h"]].mean()
    by12["wms10"] = [reference.loc[d, 10] for _, d in by12.index]
    by12["wms12"] = [reference.loc[d, 12] for _, d in by12.index]
    print(by12.round(1).to_string())

    rows = []
    for path in sorted(OUT.glob("*__s2__s*")) + sorted(OUT.glob("*__d1*__s*")):
        if not (path / "facts" / "tours.csv").exists():
            continue
        config, scenario, seed = path.name.split("__")
        orders = pd.read_csv(path / "facts" / "orders.csv")
        affected = orders[orders["affected"]]
        done = affected["completion"].fillna(np.inf)
        thursday = orders[~orders["affected"] & orders["due_date"].between(
            THURSDAY, THURSDAY + 12 * 3600)]
        rows.append({"config": config, "scenario": scenario, "seed": int(seed[1:]),
                     "affected": len(affected),
                     "late": int((done > affected["due_date"]).sum()),
                     "tardiness_min": float((done - affected["due_date"]).clip(lower=0)
                                            .replace(np.inf, np.nan).mean() / 60),
                     "ready_h": float(done.max() - THURSDAY) / 3600,
                     "on_time": bool(done.max() <= affected["due_date"].max()),
                     "thursday_carried_in": int((orders["release_time"].lt(THURSDAY)
                                                 & orders["completion"].fillna(np.inf)
                                                 .gt(THURSDAY)).sum()),
                     "unaffected_late_by_12": int((thursday["completion"].fillna(np.inf)
                                                   > thursday["due_date"]).sum())})
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / "scenario_runs.csv", index=False)
        print(frame.groupby(["config", "scenario"]).agg(
            n=("seed", "size"), on_time=("on_time", "sum"), late=("late", "mean"),
            tardiness_min=("tardiness_min", "mean"), ready_h=("ready_h", "mean"),
            carried_in=("thursday_carried_in", "mean"),
            unaffected_late_by_12=("unaffected_late_by_12", "mean")).round(2).to_string())


def availability(configs=("A", "B", "F", "G", "P", "L")) -> pd.DataFrame:
    """Scheduled presence of each configuration (seed 0, before a departure waits
    for a running tour): gross and break hours, net hours, and the mean number of
    pickers present 05:30 to 10:00 and on Thursday 09:30 to 10:30."""
    from omegaconf import OmegaConf
    from casim.events.operational_events import PickerArrival, PickerDeparture
    from casim.sources.base import source_class
    grid = np.arange(0.0, 7 * 86400, 60.0)
    rows, hourly = [], []
    for config in configs:
        settings = OmegaConf.to_container(compose_scenario(
            WEEK, [*CONFIGS[config], "source.times.seed=0"]).source, resolve=True)
        settings.pop("name")
        source = source_class("local", WEEK)(WEEK / "data", **settings)
        source.initial_state()
        present = np.zeros(len(grid))
        gross = breaks = 0.0
        events = sorted((e for e in source.events()
                         if isinstance(e, (PickerArrival, PickerDeparture))),
                        key=lambda e: e.time)
        since: dict[int, float] = {}
        for event in events:
            k = int(event.time // 60)
            if isinstance(event, PickerArrival):
                since[event.picker_id] = event.time
            elif event.duration is None:
                start = since.pop(event.picker_id)
                gross += event.time - start
                present[int(start // 60):k] += 1
            else:
                breaks += event.duration
                present[k:k + int(event.duration // 60)] -= 1
        mornings = np.zeros(len(grid), bool)
        for day in STUDY_DAYS:
            low = DAY_OFFSET[day] + SHIFT[0]
            mornings |= (grid >= low) & (grid < low + 4.5 * 3600)
        request = (grid >= THURSDAY + 9.5 * 3600) & (grid < THURSDAY + 10.5 * 3600)
        clock = (grid % 86400) / 3600
        hourly.append(pd.Series([present[(clock >= h) & (clock < h + 1)].sum() / 60 / 6
                                 for h in range(5, 15)], index=range(5, 15), name=config))
        rows.append({"config": config, "gross_h": gross / 3600, "breaks_h": breaks / 3600,
                     "net_h": (gross - breaks) / 3600,
                     "pickers_0530_1000": present[mornings].mean(),
                     "thu_0930_1030": present[request].mean()})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "availability.csv", index=False)
    print(frame.round(1).to_string(index=False))
    # Mean pickers present per day and clock hour, against the zone logins within
    # their recorded activity (record_profile15.csv of ``record``).
    profile = pd.concat(hourly, axis=1)
    record = pd.read_csv(OUT / "record_profile15.csv")
    record["hour"] = np.floor(record["clock_h"]).astype(int)
    profile["record_in_span"] = record.groupby("hour")["logins_in_span"].mean().reindex(
        profile.index) * record.groupby("hour").size().reindex(profile.index) / 4 / 6
    profile.to_csv(OUT / "availability_hourly.csv")
    print(profile.round(1).to_string())
    return frame


PARTNER = (25, 17, 19, 20, 18, 7)   # pickers per day, one shift to 14:30 (scenarios.md, claim 5)
# The record's break slots by day type (start of the fit's break spells, docs Section 3).
SLOTS = {"weekday": ((8.25 * 3600, 9.25 * 3600), (11.75 * 3600, 12.75 * 3600)),
         "saturday": ((8.75 * 3600, 9.75 * 3600), (10.5 * 3600, 11.5 * 3600))}
PARTNER_GAP_S = 5400.0              # the partner removed pickers with gaps over 1.5 h
CATEGORIES = ("line_pool", "setup_pool", "first_setup", "break_slot", "break_other",
              "break_over_90", "outside_zone_work", "unrecorded_before", "unrecorded_after",
              "other_logins_recorded", "other_logins_unrecorded")


def day_type(day: str) -> str:
    return "saturday" if pd.Timestamp(day).weekday() == 5 else "weekday"


def inactivity() -> None:
    """The partner's roster (pickers x 05:30 to 14:30) split second by second into
    mutually exclusive categories: what the line and setup pools hold, the fixed
    first setup, the fit's break spells (in the day type's break slots, elsewhere,
    longer than the partner's 1.5 h), work on records outside the zone, unrecorded
    shift time before the first and after the last line in the zone, and the shift
    time of logins without work in the zone."""
    lines, records = read_record()
    spells = json.loads(FIT.read_text())["break_spells"]
    rows = []
    for day, partner in zip(STUDY_DAYS, PARTNER):
        own_day = lines[lines["day"] == day].sort_values(["start", "row"])
        number = {p: k for k, p in enumerate(own_day["picker"].unique())}
        rec_day = records[records["day"] == day]
        assert rec_day["picker"].nunique() == partner
        total = dict.fromkeys(CATEGORIES, 0.0)
        for picker, rec in rec_day.groupby("picker"):
            shift = np.zeros(int(SHIFT[1] - SHIFT[0]), dtype=np.int8)

            def mark(low, high, label):
                a = int(max(low, SHIFT[0]) - SHIFT[0])
                b = int(min(high, SHIFT[1]) - SHIFT[0])
                if b > a:
                    shift[a:b] = np.where(shift[a:b] == 0, CATEGORIES.index(label) + 1,
                                          shift[a:b])

            r_start, r_end = _seconds(rec["start"], day), _seconds(rec["end"], day)
            if picker not in number:
                low, high = r_start.min(), r_end.max()
                mark(low, high, "other_logins_recorded")
                mark(SHIFT[0], SHIFT[1], "other_logins_unrecorded")
            else:
                own = own_day[own_day["picker"] == picker]
                o_start, o_end = _seconds(own["start"], day), _seconds(own["end"], day)
                first, last = o_start.min(), o_end.max()
                for p, a, d in spells[day]:
                    if int(p) != number[picker]:
                        continue
                    if d > PARTNER_GAP_S:
                        label = "break_over_90"
                    elif any(lo <= a < hi for lo, hi in SLOTS[day_type(day)]):
                        label = "break_slot"
                    else:
                        label = "break_other"
                    mark(a, a + d, label)
                windows = own.groupby("order_id").agg(low=("start", "min"), high=("end", "max"))
                for low, high in zip(_seconds(windows["low"], day), _seconds(windows["high"], day)):
                    mark(low, high, "line_pool")
                for a, b in zip(r_start, r_end):
                    mark(a, b, "outside_zone_work")
                mark(first, last, "setup_pool")
                mark(first - 215.0, first, "first_setup")
                mark(SHIFT[0], first, "unrecorded_before")
                mark(last, SHIFT[1], "unrecorded_after")
            counts = np.bincount(shift, minlength=len(CATEGORIES) + 1)
            assert counts[0] == 0
            for k, label in enumerate(CATEGORIES):
                total[label] += counts[k + 1] / 3600
        rows.append({"day": day, "partner_pickers": partner, "roster_h": partner * 9.0,
                     "zone_logins": len(number), **total})
    frame = pd.DataFrame(rows).set_index("day")
    frame.loc["week"] = frame.sum()
    assert np.allclose(frame[list(CATEGORIES)].sum(axis=1), frame["roster_h"])
    frame.to_csv(OUT / "inactivity.csv")
    print(frame.round(1).T.to_string())

    # 15-minute profile on the partner's basis: logins with a record in the slot,
    # logins within their activity span, and the partner's pickers.
    bins = np.arange(SHIFT[0], SHIFT[1], 900)
    profile = []
    for day, partner in zip(STUDY_DAYS, PARTNER):
        mine = records[records["day"] == day]
        start, end = _seconds(mine["start"], day), _seconds(mine["end"], day)
        spans = mine.groupby("picker").agg(first=("start", "min"), last=("end", "max"))
        low_s, high_s = _seconds(spans["first"], day), _seconds(spans["last"], day)
        for low in bins:
            high = low + 900
            profile.append({"day": day, "clock_h": low / 3600,
                            "scanning": mine.loc[(start < high) & (end > low), "picker"].nunique(),
                            "within_span": int(((low_s < high) & (high_s > low)).sum()),
                            "partner": partner})
    profile = pd.DataFrame(profile)
    profile.to_csv(OUT / "partner_profile15.csv", index=False)
    week = profile.groupby("clock_h")[["scanning", "within_span", "partner"]].sum()
    print(week[(week.index >= 5.5) & (week.index < 8)].to_string())
    print(week[week.index >= 12].to_string())


def reconcile(seeds_=range(10)) -> pd.DataFrame:
    """Simulated tour time of configuration A (roster-independent per order, mean over
    seeds) against the recorded time, order by order. Per order: the model's time from
    first to last pick against the record's span net of the break spells inside it
    (one-person orders) or its own line union (orders overlapping another of their
    login); the model's setup and depot walks against the recorded gap before the
    order net of break spells and records outside the zone. Groups: the first tour of
    a login-day, tours started before the login's previous order ended, the others."""
    lines, records = read_record()
    spells = json.loads(FIT.read_text())["break_spells"]
    kept = set(lines["row"])
    rows = []
    for (day, picker), own in lines.groupby(["day", "picker"]):
        number = {p: k for k, p in enumerate(
            lines[lines["day"] == day].sort_values(["start", "row"])["picker"].unique())}
        mine = [(a, a + d) for p, a, d in spells[day] if int(p) == number[picker]]
        other = records[(records["day"] == day) & (records["picker"] == picker)
                        & ~records["row"].isin(kept)]
        foreign = list(zip(_seconds(other["start"], day), _seconds(other["end"], day)))
        start, end = _seconds(own["start"], day), _seconds(own["end"], day)
        frame = pd.DataFrame({"order_id": own["order_id"].to_numpy(), "s": start, "e": end})
        windows = frame.groupby("order_id").agg(low=("s", "min"), high=("e", "max"),
                                                last_start=("s", "max")).sort_values("low")
        ids = list(windows.index)

        def inside(a, b, intervals):
            return sum(max(0.0, min(b, y) - max(a, x)) for x, y in intervals)

        reach = None
        for order in ids:
            low, high = windows.loc[order, ["low", "high"]]
            others = windows.drop(index=order)
            overlap = bool(((others["low"] < windows.loc[order, "last_start"])
                            & (windows.loc[order, "low"] < others["last_start"])).any())
            union = sum(b - a for a, b in _merged(zip(frame.loc[frame["order_id"] == order, "s"],
                                                      frame.loc[frame["order_id"] == order, "e"])))
            gap = None if reach is None else max(0.0, low - reach)
            rows.append({"order_id": order, "day": day, "overlap": overlap,
                         "record_in_order": union if overlap else (high - low) - inside(
                             low, high, mine),
                         "group": ("first" if reach is None else "started_before_previous_end"
                                   if gap == 0 else "ordinary"),
                         "record_gap": 0.0 if not gap else max(0.0, gap - inside(reach, low, mine)
                                                               - inside(reach, low, foreign))})
            reach = high if reach is None else max(reach, high)
    record = pd.DataFrame(rows).set_index("order_id")
    model = []
    for seed in seeds_:
        path = OUT / f"A__base__s{seed}" / "facts"
        tours = pd.read_csv(path / "tours.csv", dtype={"order_ids": str}).set_index("order_ids")
        orders = pd.read_csv(path / "orders.csv", dtype={"order_id": str}).set_index("order_id")
        tours["in_span"] = orders["last_pick_end"] - orders["first_pick_start"]
        tours["walks"] = (tours["end"] - tours["setup_end"]) - tours["in_span"]
        model.append(tours[["setup", "walks", "in_span"]])
    model = pd.concat(model).groupby(level=0).mean()
    both = record.join(model, how="inner")
    assert len(both) == len(record)
    hours = lambda x: float(x.sum()) / 3600
    table = []
    for name, group in both.groupby("group"):
        table.append({"group": name, "tours": len(group), "model_setup_h": hours(group["setup"]),
                      "model_walks_h": hours(group["walks"]),
                      "record_gap_h": hours(group["record_gap"]),
                      "difference_h": hours(group["setup"] + group["walks"] - group["record_gap"])})
    table.append({"group": "execution (first to last pick)", "tours": len(both),
                  "model_setup_h": np.nan, "model_walks_h": hours(both["in_span"]),
                  "record_gap_h": hours(both["record_in_order"]),
                  "difference_h": hours(both["in_span"] - both["record_in_order"])})
    frame = pd.DataFrame(table)
    frame.to_csv(OUT / "reconcile.csv", index=False)
    print(frame.round(1).to_string(index=False))
    seq = both[both["group"] == "started_before_previous_end"]
    print("started before the previous order ended, by day (tours, model setup + walks h):",
          {d: (len(g), round(hours(g["setup"] + g["walks"]), 1)) for d, g in seq.groupby("day")})
    print(f"model tour time {hours(both['setup'] + both['walks'] + both['in_span']):.1f} h; "
          f"record in-order {hours(both['record_in_order']):.1f} h, gaps "
          f"{hours(both['record_gap']):.1f} h")
    return frame


def presence_events(config: str, seed: int):
    """Arrivals, shift ends and absence requests of a configuration's source."""
    from omegaconf import OmegaConf
    from casim.events.operational_events import PickerArrival, PickerDeparture
    from casim.sources.base import source_class
    settings = OmegaConf.to_container(compose_scenario(
        WEEK, [*CONFIGS[config], f"source.times.seed={seed}"]).source, resolve=True)
    settings.pop("name")
    source = source_class("local", WEEK)(WEEK / "data", **settings)
    source.initial_state()
    events = [e for e in source.events() if isinstance(e, (PickerArrival, PickerDeparture))]
    arrivals = [(e.picker_id, e.time) for e in events if isinstance(e, PickerArrival)]
    ends = [(e.picker_id, e.time) for e in events
            if isinstance(e, PickerDeparture) and e.duration is None]
    absences = [(e.picker_id, e.time, e.duration) for e in events
                if isinstance(e, PickerDeparture) and e.duration]
    return arrivals, ends, absences


def _effective_spans(tours, arrivals, ends, absences):
    """Presence spans and absence intervals as the engine applies them: a departure
    (absence or shift end) takes effect when the running tour ends."""
    by_picker = {p: g for p, g in tours.groupby("picker_id")}

    def effective(picker, t):
        g = by_picker.get(picker)
        if g is None:
            return t
        running = g[(g["start"] < t) & (g["end"] > t)]
        return float(running["end"].iloc[0]) if len(running) else t

    spans = {}
    for picker, t in sorted(arrivals, key=lambda x: x[1]):
        spans.setdefault(picker, []).append([t, None])
    for picker, t in sorted(ends, key=lambda x: x[1]):
        for span in spans[picker]:
            if span[1] is None and span[0] <= t:
                span[1] = effective(picker, t)
                break
    away = [(p, effective(p, t), effective(p, t) + d) for p, t, d in absences]
    return spans, away


def late(config: str = "O", seeds_=range(10), low_h: float = 12.0) -> pd.DataFrame:
    """Per day and 15 minutes from ``low_h`` to 14:30: orders of the day completed
    (WMS and model), pickers present, absent, busy and idle, open (not started) and
    running tours, and the remaining tour time (tour time of open orders, the rest
    of running tours)."""
    lines, _ = read_record()
    wms = lines.groupby(["day", "order_id"])["end"].max().reset_index()
    rows = []
    for seed in seeds_:
        path = OUT / f"{config}__base__s{seed}" / "facts"
        tours = pd.read_csv(path / "tours.csv", dtype={"order_ids": str})
        orders = pd.read_csv(path / "orders.csv", dtype={"order_id": str})
        demand = pd.read_csv(OUT / f"A__base__s{seed}" / "facts" / "tours.csv",
                             dtype={"order_ids": str}).set_index("order_ids")
        demand = demand["end"] - demand["start"]
        spans, away = _effective_spans(tours, *presence_events(config, seed))
        indexed = tours.set_index("order_ids")
        for day in STUDY_DAYS:
            offset = DAY_OFFSET[day]
            mine = orders[(orders["release_time"] >= offset)
                          & (orders["release_time"] < offset + 86400)]
            done_wms = _seconds(wms.loc[wms["day"] == day, "end"], day)
            for t_h in np.arange(low_h, 14.5001, 0.25):
                t = offset + t_h * 3600
                present = {p for p, sp in spans.items()
                           if any(a <= t < (b if b is not None else 1e12) for a, b in sp)}
                absent = {p for p, a, b in away if a <= t < b} & present
                busy = set(tours.loc[(tours["start"] <= t) & (tours["end"] > t), "picker_id"])
                open_ = orders.loc[(orders["release_time"] <= t)
                                   & (orders["completion"].fillna(np.inf) > t), "order_id"]
                start = indexed["start"].reindex(open_)
                running = (start <= t).to_numpy()
                rest = np.where(running, indexed["end"].reindex(open_).to_numpy() - t,
                                demand.reindex(open_).to_numpy())
                rows.append({
                    "seed": seed, "day": day, "clock_h": t_h,
                    "wms_done": int((done_wms <= t_h * 3600).sum()),
                    "model_done": int((mine["completion"] <= t).sum()),
                    "present": len(present), "absent": len(absent),
                    "busy": len((busy & present) - absent), "idle": len(present - absent - busy),
                    "open_tours": int((~running).sum()), "running_tours": int(running.sum()),
                    "remaining_h": float(np.nansum(rest)) / 3600})
    frame = pd.DataFrame(rows)
    mean = frame.groupby(["day", "clock_h"]).mean(numeric_only=True).drop(columns="seed")
    mean.to_csv(OUT / f"late_{config}.csv")
    print(mean.round(1).to_string())
    return mean


def day_balance(config: str = "O", seeds_=range(10)) -> pd.DataFrame:
    """Per day: the tour time (roster-free, from A) of the day's own orders and of
    orders carried in, the hours pickers were available (present, not absent, as the
    engine applies departures), the hours worked, and the idle hours while tours of
    released orders were open."""
    rows = []
    for seed in seeds_:
        path = OUT / f"{config}__base__s{seed}" / "facts"
        tours = pd.read_csv(path / "tours.csv", dtype={"order_ids": str})
        orders = pd.read_csv(path / "orders.csv", dtype={"order_id": str}).set_index("order_id")
        demand = pd.read_csv(OUT / f"A__base__s{seed}" / "facts" / "tours.csv",
                             dtype={"order_ids": str}).set_index("order_ids")
        demand = demand["end"] - demand["start"]
        spans, away = _effective_spans(tours, *presence_events(config, seed))
        release = orders["release_time"]
        grid = np.arange(0.0, 7 * 86400, 60.0)
        avail = np.zeros(len(grid))
        for picker, sp in spans.items():
            for a, b in sp:
                avail[int(a // 60):int((b if b is not None else a) // 60)] += 1
        for p, a, b in away:
            avail[int(a // 60):int(b // 60)] -= 1
        busy = np.zeros(len(grid))
        for a, b in zip(tours["start"], tours["end"]):
            busy[int(a // 60):int(b // 60)] += 1
        backlog = np.zeros(len(grid))
        indexed_start = tours.set_index("order_ids")["start"].reindex(orders.index)
        for r, st in zip(release.to_numpy(), indexed_start.fillna(np.inf).to_numpy()):
            backlog[int(r // 60):int(min(st, grid[-1]) // 60)] += 1
        for day in STUDY_DAYS:
            offset = DAY_OFFSET[day]
            window = (grid >= offset) & (grid < offset + 86400)
            own = release[(release >= offset) & (release < offset + 86400)].index
            carried = release[(release < offset)
                              & (orders["completion"].fillna(np.inf) > offset)].index
            idle = np.clip(avail - busy, 0, None)
            rows.append({"seed": seed, "day": day,
                         "own_demand_h": float(demand.reindex(own).sum()) / 3600,
                         "carried_in_h": float(demand.reindex(carried).sum()) / 3600,
                         "available_h": float(avail[window].sum()) / 60,
                         "worked_h": float(busy[window].sum()) / 60,
                         "idle_with_open_tours_h": float(idle[window & (backlog > 0)].sum()) / 60,
                         "not_done": int((orders.loc[own, "completion"].fillna(np.inf)
                                          > offset + SHIFT[1]).sum())})
    frame = pd.DataFrame(rows).groupby("day").mean(numeric_only=True).drop(columns="seed")
    frame["balance_h"] = frame["available_h"] - frame["own_demand_h"] - frame["carried_in_h"]
    frame.loc["week"] = frame.sum()
    frame.to_csv(OUT / f"day_balance_{config}.csv")
    print(frame.round(1).to_string())
    return frame


# Model setup and depot walks of the tours that started, in the record, before the
# login's previous order ended (``reconcile``), by day: the overlap overhead.
OVERLAP_OVERHEAD_H = {"2026-04-11": 0.3, "2026-04-13": 6.0, "2026-04-14": 5.1,
                      "2026-04-15": 9.0, "2026-04-16": 5.6, "2026-04-17": 0.1}


def daily(configs=("O", "O1", "OFri", "OG"), seeds_=range(10)) -> pd.DataFrame:
    """Per configuration and day: orders done by 10:00, 12:00 and 14:30 (WMS for
    reference), unfinished at 14:30, gross, break and net presence (scheduled), the
    tour time required (own and carried in, roster-free from A), the overlap
    overhead, the hours of added stream pickers, and the orders carried into the
    next study day."""
    reference = pd.read_csv(OUT / "wms_hourly.csv").pivot(index="day", columns="hour",
                                                          values="orders")
    rows = []
    for config in configs:
        for seed in seeds_:
            path = OUT / f"{config}__base__s{seed}" / "facts"
            orders = pd.read_csv(path / "orders.csv", dtype={"order_id": str})
            demand = pd.read_csv(OUT / f"A__base__s{seed}" / "facts" / "tours.csv",
                                 dtype={"order_ids": str}).set_index("order_ids")
            demand = demand["end"] - demand["start"]
            arrivals, ends, absences = presence_events(config, seed)
            for k, day in enumerate(STUDY_DAYS):
                offset = DAY_OFFSET[day]
                in_day = lambda t: offset <= t < offset + 86400
                mine = orders[(orders["release_time"] >= offset)
                              & (orders["release_time"] < offset + 86400)]
                done = mine["completion"].fillna(np.inf)
                carried = orders[(orders["release_time"] < offset)
                                 & (orders["completion"].fillna(np.inf) > offset)]
                gross = (sum(t for _, t in ends if in_day(t))
                         - sum(t for _, t in arrivals if in_day(t))) / 3600
                off = sum(d for _, t, d in absences if in_day(t)) / 3600
                nxt = DAY_OFFSET[STUDY_DAYS[k + 1]] if k + 1 < len(STUDY_DAYS) else offset + 86400
                rows.append({
                    "config": config, "seed": seed, "day": day,
                    "by10": int((done <= offset + 10 * 3600).sum()),
                    "by12": int((done <= offset + 12 * 3600).sum()),
                    "by1430": int((done <= offset + SHIFT[1]).sum()),
                    "unfinished_1430": int((done > offset + SHIFT[1]).sum()),
                    "gross_h": gross, "absence_h": off, "net_h": gross - off,
                    "required_h": float(demand.reindex(mine["order_id"]).sum()
                                        + demand.reindex(carried["order_id"]).sum()) / 3600,
                    "overlap_overhead_h": OVERLAP_OVERHEAD_H[day],
                    "carried_to_next": int((done > nxt).sum())})
    frame = pd.DataFrame(rows).groupby(["config", "day"]).mean(numeric_only=True).drop(
        columns="seed")
    frame["wms10"] = [reference.loc[d, 10] for _, d in frame.index]
    frame["wms12"] = [reference.loc[d, 12] for _, d in frame.index]
    frame.to_csv(OUT / "daily.csv")
    print(frame.round(1).to_string())
    return frame


def _run_path(config: str, scenario: str, seed: int) -> Path:
    """A run of this audit; configuration A's S2 and Part III runs are those of
    scripts/ijpe/part2.py and scripts/ijpe/departure_feasibility.py (the same setup)."""
    if config == "A" and scenario == "s2":
        return WEEK / "outputs" / "part2" / f"main__EDD__S2V1__s{seed}"
    if config == "A" and scenario.startswith("d"):
        return WEEK / "outputs" / "departure" / f"V1__{scenario[1:]}__s{seed}"
    return OUT / f"{config}__{scenario}__s{seed}"


def impact(configs=("A", "F", "G"), seeds_=range(10), part3_seeds=range(40)) -> pd.DataFrame:
    """Per configuration: Thursday lateness of the undisturbed week, what nominal S2
    adds (paired by seed), and Part III readiness of the complete request."""
    def orders(config, scenario, seed):
        path = _run_path(config, scenario, seed) / "facts" / "orders.csv"
        return pd.read_csv(path, dtype={"order_id": str}) if path.exists() else None

    rows = []
    for config in configs:
        base_late, extra_late, aff_late, aff_base_late, ready, carried = [], [], [], [], [], []
        for seed in seeds_:
            base, s2 = orders(config, "base", seed), orders(config, "s2", seed)
            if base is None or s2 is None:
                continue
            affected = set(s2.loc[s2["affected"], "order_id"])
            due_by_12 = s2["due_date"].between(THURSDAY, THURSDAY + 12 * 3600)

            def late(frame, mask):
                return int((frame.loc[mask, "completion"].fillna(np.inf)
                            > frame.loc[mask, "due_date"]).sum())

            unaffected = ~s2["order_id"].isin(affected) & due_by_12
            b = base.set_index("order_id").loc[s2["order_id"]].reset_index()
            base_late.append(late(b, unaffected.to_numpy()))
            extra_late.append(late(s2, unaffected) - base_late[-1])
            aff = s2["order_id"].isin(affected)
            aff_late.append(late(s2, aff))
            # The same orders in the undisturbed week, against the request's deadline.
            done = b.loc[aff.to_numpy(), "completion"].fillna(np.inf)
            aff_base_late.append(int((done > s2.loc[aff, "due_date"].to_numpy()).sum()))
            ready.append(float(s2.loc[aff, "completion"].fillna(np.inf).max() - THURSDAY) / 3600)
            carried.append(int((base["release_time"].lt(THURSDAY)
                                & base["completion"].fillna(np.inf).gt(THURSDAY)).sum()))
        row = {"config": config, "seeds": len(base_late),
               "base_late_thu_by12": np.mean(base_late), "s2_extra_late_unaffected": np.mean(
                   extra_late), "s2_affected_late_of5": np.mean(aff_late),
               "affected_late_without_reaction": np.mean(aff_base_late),
               "s2_ready_h": np.mean(ready), "carried_into_thursday": np.mean(carried)}
        for departure in DEPARTURES:
            on_time = []
            for seed in part3_seeds:
                frame = orders(config, f"d{departure}", seed)
                if frame is None:
                    continue
                aff = frame[frame["affected"]]
                on_time.append(bool(aff["completion"].fillna(np.inf).max()
                                    <= aff["due_date"].max()))
            row[f"ready_{departure}"] = f"{sum(on_time)}/{len(on_time)}"
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "impact.csv", index=False)
    print(frame.round(2).to_string(index=False))
    return frame


def seeds(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("record", "run", "summary", "impact",
                                               "availability", "inactivity", "reconcile",
                                               "late", "balance", "daily"))
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--scenario", default="base")
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "record":
        record()
    elif args.action == "summary":
        summary()
    elif args.action == "impact":
        impact()
    elif args.action == "availability":
        availability()
    elif args.action == "inactivity":
        inactivity()
    elif args.action == "reconcile":
        reconcile()
    elif args.action == "late":
        late(args.configs if args.configs in CONFIGS else "O")
    elif args.action == "daily":
        daily()
    elif args.action == "balance":
        day_balance(args.configs if args.configs in CONFIGS else "O")
    else:
        scenarios = (["d1100", "d1115", "d1400"] if args.scenario == "part3"
                     else [args.scenario])
        todo = [(c, s, k) for c in args.configs.split(",") for s in scenarios
                for k in seeds(args.seeds)]
        with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(run_case, todo):
                pass


if __name__ == "__main__":
    main()
