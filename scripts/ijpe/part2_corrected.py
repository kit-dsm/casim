"""Part II under the corrected workforce and first-setup assumptions (paired with the original).

The reported Part II runs (``scripts/ijpe/part2.py``) use the default roster of
``scenarios/ijpe_week/scenario.yaml``: 12/13/14/16/13/4 pickers (the record's picker-hours
per day / 9 h), all 05:30-14:30, no breaks, and the first setup once per picker identity
over the week. This script reruns the central cells with, unchanged otherwise (scenarios,
volumes, demand, policies, seeds, process-time draws, ``part2.py``'s measures):

- ``L`` (primary): the 95 login-days observed working in aisles 1-8, 21/17/16/19/15/7, the
  partner's shift 05:30-14:30 and two 30-minute breaks (clock times 08:30 and 11:30 are an
  assumption; the partner confirmed their number and length only);
- ``P`` (availability scenario): the partner's 25/17/19/20/18/7 login-days, same shift and
  breaks, which counts the 11 aisle-10 login-days as available in aisles 1-8;

both with ``times.first_setup_per: shift`` (215 s once per picker-day; breaks do not reset
it). Policies: EDD pull, re-plan unstarted (SUB), no reaction (NOR). Seeds 0-9.

    uv run python -m scripts.ijpe.part2_corrected run --workers 6
    uv run python -m scripts.ijpe.part2_corrected analyze

Outputs (ignored): ``scenarios/ijpe_week/outputs/part2_corrected/<roster>/``; the original
``outputs/part2`` is only read.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("scenarios/ijpe_week/outputs/part2_corrected")
BREAKS = "source.roster.breaks=[['08:30','09:00'],['11:30','12:00']]"
SETUP = "+source.times.first_setup_per=shift"
ROSTERS = {
    "L": ["source.roster.pickers=[21,17,16,19,15,7]", BREAKS, SETUP],
    "P": ["source.roster.pickers=[25,17,19,20,18,7]", BREAKS, SETUP],
}
POLICIES = ["EDD", "SUB", "NOR"]
SEEDS = range(10)
ALL_CELLS = [("base", "")] + [(s, v) for s in ("S1", "S2", "S3", "S4", "S24") for v in ("V1", "V5")]
CELLS = {"L": ALL_CELLS,
         "P": [("base", ""), ("S2", "V1"), ("S2", "V5"), ("S4", "V5"), ("S24", "V5")]}


def _part2(roster: str):
    from scripts.ijpe import part2
    part2.OUT = ROOT / roster
    if not getattr(part2, "_corrected", False):
        base = part2.overrides
        part2.overrides = lambda *a: [*base(*a), *ROSTERS[part2._roster]]
        part2._corrected = True
    part2._roster = roster
    part2.CORE = POLICIES
    return part2


def run_task(task):
    roster, policy, scenario, volume, seed = task
    part2 = _part2(roster)
    row = part2.run_case((policy, scenario, volume, "main", seed))
    return {"roster": roster, **row}


def tasks() -> list[tuple]:
    return [(r, p, s, v, k) for r in ROSTERS for s, v in CELLS[r] for p in POLICIES for k in SEEDS]


def day_stats(out: Path) -> dict:
    """Per run: orders completed by 14:30 of their own release day, unfinished then, carried
    to a later day, on-time share and tardiness of all orders, setups at 215 s."""
    orders = pd.read_csv(out / "facts" / "orders.csv")
    tours = pd.read_csv(out / "facts" / "tours.csv")
    day = np.floor(orders["release_time"] / 86400)
    done = orders["completion"].fillna(np.inf)
    end_of_shift = day * 86400 + 14.5 * 3600
    tours["day"] = np.floor(tours["start"] / 86400)
    first = tours.sort_values("start").groupby(["day", "picker_id"]).head(1)
    return {"orders": len(orders), "done_by_1430": int((done <= end_of_shift).sum()),
            "unfinished_1430": int((done > end_of_shift).sum()),
            "carried": int((np.floor(done / 86400) > day).sum()),
            "on_time_all": float((done <= orders["due_date"]).mean()),
            "tard_h_all": float(((done.where(np.isfinite(done), orders["completion"].max())
                                  - orders["due_date"]).clip(lower=0)).sum() / 3600),
            "picker_days": len(first), "first_setups_215": int((first["setup"] == 215).sum()),
            "setups_215": int((tours["setup"] == 215).sum())}


def analyze() -> None:
    from scripts.ijpe import part2 as original
    pd.set_option("display.width", 250)
    for roster in ROSTERS:
        part2 = _part2(roster)
        runs = [{"policy": p, "scenario": s, "volume": v, "sens": "main", "seed": k}
                for s, v in CELLS[roster] for p in POLICIES for k in SEEDS]
        pd.DataFrame(runs).to_csv(part2.OUT / "runs.csv", index=False)
        frame = pd.DataFrame(runs)
        disrupted = frame[frame.scenario != "base"]
        paired = pd.concat([disrupted.reset_index(drop=True),
                            pd.DataFrame([part2.paired(r) for r in disrupted.itertuples(index=False)])], axis=1)
        paired.to_csv(part2.OUT / "paired.csv", index=False)
        stats = pd.DataFrame([{**r, **day_stats(part2.OUT / part2.name(r["policy"], r["scenario"], r["volume"], "main", r["seed"]))}
                              for r in runs])
        stats.to_csv(part2.OUT / "day_stats.csv", index=False)
    print("written:", [str(ROOT / r) for r in ROSTERS])


def report() -> None:
    """Original (reported) vs L vs P on the same cells, policies and seeds."""
    from scripts.ijpe import part2 as original_module
    pd.set_option("display.width", 260)
    original_out = Path("scenarios/ijpe_week/outputs/part2")
    orig = pd.read_csv(original_out / "paired.csv").fillna({"volume": ""})
    orig = orig[(orig.sens == "main") & orig.policy.isin(POLICIES)].assign(roster="orig")
    frames = [orig]
    for roster in ROSTERS:
        frames.append(pd.read_csv(ROOT / roster / "paired.csv").fillna({"volume": ""}).assign(roster=roster))
    paired = pd.concat(frames, ignore_index=True)
    keys = ["aff_on_time", "aff_late", "aff_tard_min", "d_unaff_late_in", "dJ_in"]
    cells = [f"{s}{v}" for s, v in ALL_CELLS if s != "base"]
    paired["cell"] = paired["scenario"] + paired["volume"]
    table = paired.groupby(["cell", "policy", "roster"])[keys].mean().unstack("roster")
    print("== disruption effects (means over seeds 0-9; paired with the undisturbed run of the same policy)")
    print(table.round(2).to_string())
    table.to_csv(ROOT / "compare_paired.csv")
    # Base and per-run day statistics.
    rows = []
    for s, v in ALL_CELLS:
        for p in POLICIES:
            for k in SEEDS:
                name = original_module.name(p, s, v, "main", k)
                rows.append({"roster": "orig", "cell": s + v, "policy": p, "seed": k,
                             **day_stats(original_out / name)})
    days = pd.concat([pd.DataFrame(rows), *[pd.read_csv(ROOT / r / "day_stats.csv").fillna({"volume": ""})
                                         .assign(roster=r, cell=lambda d: d.scenario + d.volume) for r in ROSTERS]],
                     ignore_index=True)
    days.to_csv(ROOT / "compare_day_stats.csv", index=False)
    print("== whole week per run (means): unfinished at 14:30 of their day, carried, on-time share, tardiness h")
    print(days.groupby(["cell", "policy", "roster"])[["unfinished_1430", "carried", "on_time_all", "tard_h_all"]]
          .mean().unstack("roster").round(2).to_string())
    print("== first setups: picker-days vs first setups at 215 s vs all setups at 215 s (corrected rosters)")
    print(days[days.roster != "orig"].groupby("roster")[["picker_days", "first_setups_215", "setups_215"]].sum().to_string())
    # Policy differences, paired by seed.
    print("== policy differences paired by seed: mean, and seeds with the sign of the original's mean")
    out = []
    for metric in ("aff_on_time", "dJ_in"):
        w = paired.pivot_table(index=["cell", "seed"], columns=["roster", "policy"], values=metric)
        for a, b in (("SUB", "EDD"), ("NOR", "EDD"), ("NOR", "SUB")):
            for roster in ("orig", *ROSTERS):
                if (roster, a) not in w or (roster, b) not in w:
                    continue
                d = (w[(roster, a)] - w[(roster, b)]).dropna()
                for cell, g in d.groupby(level=0):
                    out.append({"metric": metric, "diff": f"{a}-{b}", "cell": cell, "roster": roster,
                                "mean": g.mean(), "positive": int((g > 1e-9).sum()),
                                "negative": int((g < -1e-9).sum()), "n": len(g)})
    diffs = pd.DataFrame(out)
    diffs.to_csv(ROOT / "compare_policy_diffs.csv", index=False)
    print(diffs.pivot_table(index=["metric", "diff", "cell"], columns="roster",
                            values=["mean", "positive", "negative"]).round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "analyze", "report"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "run":
        with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for k, _ in enumerate(pool.imap_unordered(run_task, tasks())):
                if (k + 1) % 30 == 0:
                    print("runs done", k + 1, flush=True)
    if args.action in ("run", "analyze"):
        analyze()
    report()


if __name__ == "__main__":
    main()
