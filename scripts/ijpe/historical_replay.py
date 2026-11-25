"""Historical replay of the IJPE days (docs/ijpe/workforce_availability_audit.md, Section 13).

Every recorded order is a tour of its recorded login (``decisions=recorded``,
``RecordedPlan``), the tours of a login in their recorded order, and each tour
walks its lines in recorded order (``cosy_repo=recorded``, ``GivenSequence``).
No EDD, FIFO or other policy decides anything. Line and setup times are drawn
from ``non_picking/week.json`` (the fit O uses), unchanged. Modes:

- ``anchored``: every tour waits for its recorded setup start (``pause_threshold_s``
  null), no breaks: execution-time validation;
- ``constrained``: a login's first tour waits for its recorded start; every later
  tour starts when the login's one picker is free (recorded overlaps run one after
  the other); the login's recorded break spells are timed departures; the picker
  never leaves (``presence=arrival``), so lateness shows as orders after 14:30:
  system-level validation;
- ``constrained_ushape``: ``constrained`` with U-shape routes (route diagnostic).

    python -m scripts.ijpe.historical_replay run --seeds 0-9 --workers 8
    python -m scripts.ijpe.historical_replay summary

``check`` asserts, for every run, that each order was a tour of its recorded login,
that each login's tours started in recorded order and that each tour picked its
lines in recorded order. Outputs (aggregates only) go to
``scenarios/ijpe/outputs/historical_replay/``.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from casim.run import compose_scenario, run
from scenarios.ijpe.source import CANONICAL, STUDY_DAYS, day_lines
from scripts.ijpe import OUTPUTS, SCENARIO

OUT = OUTPUTS / "historical_replay"
COMMON = ["decisions=recorded", "source.non_picking=fitted", "source.fit=non_picking/week.json",
          "source.setup_in_gap=true", "source.presence=arrival"]
MODES = {
    "anchored": [*COMMON, "cosy_repo=recorded", "source.pause_threshold_s=null"],
    "constrained": [*COMMON, "cosy_repo=recorded", "source.pause_threshold_s=300.0",
                    "source.breaks=recorded"],
    "constrained_ushape": [*COMMON, "cosy_repo=recorded_ushape", "source.pause_threshold_s=300.0",
                           "source.breaks=recorded"],
}
END_S = 14.5 * 3600


def run_case(task: tuple[str, int, str]) -> None:
    mode, seed, day = task
    out = OUT / mode / f"s{seed}" / day.resolve()
    if (out / "facts" / "tours.csv").exists():
        return
    run(compose_scenario(SCENARIO, [*MODES[mode], f"source.seed={seed}", f"source.day={day}"],
                         out))


def recorded(day: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """The day's cohort lines with seconds of the day, and the login numbering of
    the source (first appearance in recorded order)."""
    lines, _ = day_lines(day)
    lines = lines.sort_values(["start", "row"])
    number = {p: k for k, p in enumerate(lines["picker"].unique())}
    midnight = pd.Timestamp(day)
    lines = lines.assign(picker_id=lines["picker"].map(number),
                         s=(lines["start"] - midnight).dt.total_seconds(),
                         e=(lines["end"] - midnight).dt.total_seconds(),
                         order_id=lines["order"].astype(int))
    return lines, number


def check(path: Path, day: str, sequence: bool = True) -> dict:
    """Assert the run kept the recorded decisions (with ``sequence`` also the
    recorded line order of each tour); returns counts for the report."""
    lines, _ = recorded(day)
    tours = pd.read_csv(path / "facts" / "tours.csv", dtype={"order_ids": str})
    picks = pd.read_csv(path / "facts" / "picks.csv")
    tours["order_id"] = tours["order_ids"].astype(int)
    login = lines.groupby("order_id")["picker_id"].first()
    assert (tours.set_index("order_id")["picker_id"] == login.reindex(
        tours["order_id"]).to_numpy()).all(), "an order ran on another picker"
    first = lines.groupby("order_id")["s"].min()
    for picker, mine in tours.groupby("picker_id"):
        order = mine.sort_values("start")["order_id"].tolist()
        assert order == sorted(order, key=lambda o: (first[o], o)), \
            f"picker {picker}: tours not in recorded order"
    for order, mine in picks.groupby("order_id") if sequence else ():
        done = list(zip(mine.sort_values(["pick_start", "pick_end"])["article_id"]))
        want = list(zip(lines.loc[lines["order_id"] == order].sort_values(
            ["s", "e", "row"])["article"]))
        assert done == want, f"order {order}: lines not in recorded order"
    windows = lines.groupby(["picker_id", "order_id"]).agg(low=("s", "min"), high=("e", "max"))
    overlapping = 0
    for _, mine in windows.groupby(level=0):
        mine = mine.sort_values("low")
        overlapping += int((mine["low"].to_numpy()[1:]
                            < np.maximum.accumulate(mine["high"].to_numpy())[:-1]).sum())
    return {"tours": len(tours), "lines": len(picks), "overlapping_tours": overlapping}


def measures(mode: str, seed: int, day: str) -> dict:
    path = OUT / mode / f"s{seed}" / day
    lines, _ = recorded(day)
    tours = pd.read_csv(path / "facts" / "tours.csv", dtype={"order_ids": str})
    orders = pd.read_csv(path / "facts" / "orders.csv")
    tours["order_id"] = tours["order_ids"].astype(int)
    rec = lines.groupby("order_id").agg(low=("s", "min"), high=("e", "max"),
                                        picker=("picker_id", "first"))
    done = orders.set_index("order_id")["completion"].fillna(np.inf)
    wms_done = rec["high"]
    tours = tours.join(rec, on="order_id")
    tours["start_delay"] = tours["start"] - (tours["low"] - 215.0)
    last = tours.groupby("picker_id").agg(model=("end", "max"), record=("high", "max"))
    row = {"mode": mode, "seed": seed, "day": day, **check(path, day, mode != "constrained_ushape"),
           "tour_h": float((tours["end"] - tours["start"]).sum()) / 3600,
           "picker_delay_mean_min": float((last["model"] - last["record"]).mean()) / 60,
           "picker_delay_max_min": float((last["model"] - last["record"]).max()) / 60,
           "unfinished_1430": int((done > END_S).sum()),
           "last_end_h": float(tours["end"].max()) / 3600}
    for h in (10, 12):
        row[f"by{h}"] = int((done <= h * 3600).sum())
        row[f"wms{h}"] = int((wms_done <= h * 3600).sum())
    row["by1430"] = int((done <= END_S).sum())
    row["orders"] = len(done)
    # Order-level execution (first to last pick) against the record's span.
    span = orders.set_index("order_id")
    model_span = (span["last_pick_end"] - span["first_pick_start"])
    row["order_span_model_h"] = float(model_span.sum()) / 3600
    row["order_span_record_h"] = float((rec["high"] - rec["low"]).sum()) / 3600
    row["start_delay_mean_min"] = float(tours["start_delay"].mean()) / 60
    return row


def summary(seeds_) -> None:
    rows = [measures(mode, seed, day) for mode in MODES for seed in seeds_ for day in STUDY_DAYS
            if (OUT / mode / f"s{seed}" / day / "facts" / "tours.csv").exists()]
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "runs.csv", index=False)
    by_day = frame.groupby(["mode", "day"]).mean(numeric_only=True).drop(columns="seed")
    by_day.to_csv(OUT / "by_day.csv")
    print(by_day.round(1).to_string())
    week = frame.groupby(["mode", "seed"]).sum(numeric_only=True).groupby("mode").mean()
    print(week[["by10", "wms10", "by12", "wms12", "by1430", "orders", "unfinished_1430",
                "tour_h", "order_span_model_h", "order_span_record_h"]].round(1).to_string())


def seeds(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "summary"))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "run":
        todo = [(m, k, d) for m in args.modes.split(",") for k in seeds(args.seeds)
                for d in STUDY_DAYS]
        with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(run_case, todo):
                pass
    summary(seeds(args.seeds))


if __name__ == "__main__":
    main()
