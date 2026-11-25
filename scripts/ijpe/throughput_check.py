"""System-level throughput check, each historical day simulated on its own.

Per study day, only that day's recorded orders and lines (quantities unchanged) are
simulated in ``scenarios/ijpe_week`` from an empty warehouse at 05:30, so no work is
carried between days. Policy: EDD pull (a stated simulation policy, not the retailer's
historical scheduling). Execution times: the existing specifications, unrefitted:

- A: ``non_picking/week.json`` (current model);
- B: the same pools without setup and line samples >= 600 s (diagnostic sensitivity: it
  removes long samples without placing that time anywhere else; not a model).

First setup: 215 s at the start of every picker-day (``times.first_setup_per: shift``).
Seeds 0-9, paired across specifications and rosters.

Rosters (breaks ``FIXED``: two 30-minute breaks, as the partner stated; their clock times
08:30 and 11:30 are an assumption, the partner gave none):

- ``P`` (primary): the partner's login-days per day (25, 17, 19, 20, 18, 7), all present
  05:30-14:30. Includes the 11 login-days that worked only in aisle 10 as zone capacity.
- ``L``: the 95 login-days with work in aisles 1-8 (21, 17, 16, 19, 15, 7), 05:30-14:30.
- ``LG``: L with the arrival groups of ``scenario.yaml`` (each login's first WMS line less
  215 s, rounded down to the quarter hour: first activity, not verified arrival).

In every roster the zone logins' 1,386 records outside the modelled orders (616 aisle-10
lines, orders of several logins, lines without a pick node) are not modelled: their time is
available for aisles 1-8 in the simulation.

Reference: the WMS completion of each order, its last ``ENDE_ZEIT`` (unchanged).

    uv run python -m scripts.ijpe.throughput_check

Figures ``docs/ijpe/figures/throughput_check.{png,pdf}`` (P) and
``throughput_check_rosters.{png,pdf}`` (all rosters); tables in
``scenarios/ijpe_week/outputs/throughput_check/``.
"""

from __future__ import annotations

import json
import shutil
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from scenarios.ijpe.source import STUDY_DAYS

WEEK = Path("scenarios/ijpe_week")
CANONICAL = Path("scenarios/ijpe/data/canonical")
OUT = WEEK / "outputs" / "throughput_check"
FIT_A = Path("scenarios/ijpe/data/non_picking/week.json")
FIT_B = OUT / "week_b600.json"
SEEDS = range(10)
SPECS = ("A", "B")
FIXED = "source.roster.breaks=[['08:30','09:00'],['11:30','12:00']]"
ROSTERS = {"P": [25, 17, 19, 20, 18, 7], "L": [21, 17, 16, 19, 15, 7], "LG": [21, 17, 16, 19, 15, 7]}
GRID_H = np.arange(5.5, 20.01, 0.25)
SHIFT_END_H = 14.5


def make_inputs() -> None:
    """Spec B's fit and each day's own order and line tables."""
    if not FIT_B.exists():
        fit = json.loads(FIT_A.read_text())
        fit["setup_s"] = [s for s in fit["setup_s"] if s < 600.0]
        fit["line_s"] = [[s for s in c if s < 600.0] for c in fit["line_s"]]
        FIT_B.parent.mkdir(parents=True, exist_ok=True)
        FIT_B.write_text(json.dumps(fit))
    orders = pd.read_csv(CANONICAL / "orders.csv", dtype=str)
    lines = pd.read_csv(CANONICAL / "lines.csv", dtype=str)
    for day in STUDY_DAYS:
        folder = OUT / "days" / day
        if (folder / "lines.csv").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        mine = orders[orders["release"].str.startswith(day)]
        mine.to_csv(folder / "orders.csv", index=False)
        lines[lines["order_id"].isin(mine["order_id"])].to_csv(folder / "lines.csv", index=False)
        for name in ("layout.csv", "lists.csv"):
            shutil.copy(CANONICAL / name, folder / name)


def run_dir(roster: str, spec: str, day: str, seed: int) -> Path:
    return OUT / "runs" / roster / spec / day / f"s{seed}"


def run_case(task: tuple[str, str, str, int]) -> None:
    from casim.run import compose_scenario, run
    roster, spec, day, seed = task
    out = run_dir(roster, spec, day, seed).resolve()
    if (out / "facts" / "orders.csv").exists():
        return
    n = ROSTERS[roster][STUDY_DAYS.index(day)]
    overrides = ["decisions=edd", f"source.tables={(OUT / 'days' / day).resolve().as_posix()}",
                 f"source.epoch={day}", f"source.roster.days=[{day}]", f"source.roster.pickers=[{n}]",
                 FIXED, "+source.times.first_setup_per=shift", "source.disruptions={}",
                 f"source.times.seed={seed}"]
    fit = FIT_A if spec == "A" else FIT_B     # absolute: the tables are the day's folder
    overrides.append(f"source.times.fit={fit.resolve().as_posix()}")
    if roster == "LG":
        overrides.append("+source.roster.presence=groups")
    run(compose_scenario(WEEK, overrides, out))


def wms() -> dict[str, pd.Series]:
    """Per day, the WMS completion of each of its orders in hours of the day (last ENDE)."""
    lines = pd.read_csv(CANONICAL / "lines.csv", usecols=["order_id", "end"], parse_dates=["end"])
    orders = pd.read_csv(CANONICAL / "orders.csv", dtype={"release": str})
    out = {}
    for day in STUDY_DAYS:
        ids = orders.loc[orders["release"].str.startswith(day), "order_id"]
        done = lines[lines["order_id"].isin(ids)].groupby("order_id")["end"].max()
        out[day] = (done - pd.Timestamp(day)).dt.total_seconds() / 3600
    return out


def simulated(roster: str, spec: str, day: str, seed: int) -> pd.Series:
    orders = pd.read_csv(run_dir(roster, spec, day, seed) / "facts" / "orders.csv").set_index("order_id")
    return orders["completion"].fillna(np.inf) / 3600


def summary(record: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, rows = [], []
    for day in STUDY_DAYS:
        ref = record[day]
        curves += [{"roster": "WMS", "spec": "WMS", "day": day, "seed": 0, "hour": h,
                    "done": float((ref <= h).mean())} for h in GRID_H]
        for roster in ROSTERS:
            for spec in SPECS:
                for seed in SEEDS:
                    sim = simulated(roster, spec, day, seed).reindex(ref.index)
                    assert sim.notna().all(), (roster, spec, day, seed)
                    curves += [{"roster": roster, "spec": spec, "day": day, "seed": seed,
                                "hour": h, "done": float((sim <= h).mean())} for h in GRID_H]
                    gap = (sim.clip(upper=24) - ref) * 60
                    q = lambda s, p: float(np.quantile(s[np.isfinite(s)], p)) if np.isfinite(s).any() else np.inf
                    rows.append({"roster": roster, "spec": spec, "day": day, "seed": seed,
                                 "orders": len(ref),
                                 **{f"done_{h}": float((sim <= h).mean()) for h in (10, 12, SHIFT_END_H)},
                                 "unfinished_1430": int((sim > SHIFT_END_H).sum()),
                                 "last_h": float(sim[np.isfinite(sim)].max()),
                                 "t50_minus_wms_min": (q(sim, .5) - q(ref, .5)) * 60,
                                 "t90_minus_wms_min": (q(sim, .9) - q(ref, .9)) * 60,
                                 "order_gap_mean_min": float(gap.mean()),
                                 "order_gap_mae_min": float(gap.abs().mean())})
    return pd.DataFrame(curves), pd.DataFrame(rows)


def figure(curves: pd.DataFrame, rosters: list[str], name: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {("P", "A"): "#2563eb", ("P", "B"): "#d97706", ("L", "A"): "#059669",
              ("L", "B"): "#a3e635", ("LG", "A"): "#7c3aed", ("LG", "B"): "#f472b6"}
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7), sharex=True, sharey=True)
    for ax, day in zip(axes.flat, STUDY_DAYS):
        for roster in rosters:
            for spec in SPECS:
                g = curves[(curves.day == day) & (curves.roster == roster) & (curves.spec == spec)]
                band = g.groupby("hour")["done"].agg(["mean", "min", "max"])
                c = colors[(roster, spec)]
                ax.fill_between(band.index, band["min"], band["max"], color=c, alpha=0.18, lw=0)
                ax.plot(band.index, band["mean"], color=c, lw=1.5, label=f"{roster}, {spec}")
        w = curves[(curves.day == day) & (curves.roster == "WMS")]
        ax.plot(w.hour, w.done, color="black", lw=1.8, ls="--", label="WMS (last ENDE)")
        ax.axvline(SHIFT_END_H, color="grey", lw=0.9, ls=":")
        ax.set_title(pd.Timestamp(day).strftime("%a %d %b"))
        ax.grid(alpha=0.3)
        ax.set_xlim(5.5, 17)
    for ax in axes[1]:
        ax.set_xlabel("hour of day (dotted: 14:30 shift end)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of the day's orders completed")
    axes[0, 0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle(title, fontsize=10.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(Path("docs/ijpe/figures") / f"{name}.{ext}", dpi=150)
    plt.close(fig)


def paper() -> None:
    """The manuscript's system-level figure and table from the existing runs (spec A only):
    L primary, P as staffing sensitivity; band and brackets: min-max over the ten seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves, runs = pd.read_csv(OUT / "curves.csv"), pd.read_csv(OUT / "runs.csv")
    runs = runs[runs["spec"] == "A"]
    record = wms()
    rows = []
    for day in STUDY_DAYS:
        row = {"day": pd.Timestamp(day).strftime("%a %d %b"), "orders": len(record[day]),
               "wms_10": float((record[day] <= 10).mean()), "wms_12": float((record[day] <= 12).mean())}
        for roster in ("L", "P"):
            g = runs[(runs["roster"] == roster) & (runs["day"] == day)]
            assert len(g) == len(SEEDS)
            for col, key in (("done_10", "10"), ("done_12", "12"), ("t50_minus_wms_min", "t50"),
                             ("unfinished_1430", "open")):
                row[f"{roster}_{key}"] = g[col].mean()
                row[f"{roster}_{key}_min"], row[f"{roster}_{key}_max"] = g[col].min(), g[col].max()
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "paper_table.csv", index=False)
    print(table.round(3).to_string(index=False))

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True, sharey=True)
    for ax, day in zip(axes.flat, STUDY_DAYS):
        for roster, color, lw, alpha, label in (
                ("P", "#9a9a9a", 1.0, 0.0, "CASIM, P (sensitivity), mean of 10 seeds"),
                ("L", "#2a78d6", 1.5, 0.25, "CASIM, L (primary), mean and range of 10 seeds")):
            g = curves[(curves.day == day) & (curves.roster == roster) & (curves.spec == "A")]
            band = g.groupby("hour")["done"].agg(["mean", "min", "max"])
            if alpha:
                ax.fill_between(band.index, band["min"], band["max"], color=color, alpha=alpha, lw=0)
            ax.plot(band.index, band["mean"], color=color, lw=lw, label=label)
        w = curves[(curves.day == day) & (curves.roster == "WMS")]
        ax.plot(w.hour, w.done, color="black", lw=1.4, ls="--", label="WMS, last confirmation of each order")
        ax.axvline(SHIFT_END_H, color="grey", lw=0.6, ls=":")
        ax.set_title(f"{pd.Timestamp(day).strftime('%a %d %b')} ({len(record[day])} orders)", fontsize=7.5)
        ax.grid(color="#d9d8d4", lw=0.5)
        ax.set_xlim(5.5, 15.5)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([6, 8, 10, 12, 14])
    for ax in axes[1]:
        ax.set_xlabel("Hour of day (dotted: 14:30)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of the day's\norders completed")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=3, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(Path("docs/ijpe/figures") / f"system_level.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def utilisation() -> None:
    """Busy share of the 05:30-14:30 shift per day, from confirmations and the existing runs.

    WMS, for the zone logins of the day (the L population), all their records with a
    confirmation in the shift: busy is the sum of intervals between consecutive
    confirmations of a login shorter than ``GAP_S`` (the calibration's break threshold);
    span is first to last confirmation. CASIM: the sum of tour durations (setup, travel,
    picks, return) per picker. Both over pickers x 9 h; CASIM also over pickers x 8 h (the
    submitted definition: available time net of the two 30-minute breaks)."""
    from scripts.ijpe import CACHE
    from scripts.ijpe.wms_export import lines as export_lines
    GAP_S, START, END = 600.0, 5.5 * 3600, SHIFT_END_H * 3600
    export = export_lines(CACHE)[["picker", "end"]].copy()
    export["picker"] = export["picker"].astype(str)
    lines = pd.read_csv(CANONICAL / "lines.csv", usecols=["order_id", "picker"], dtype=str)
    orders = pd.read_csv(CANONICAL / "orders.csv", dtype={"release": str, "order_id": str})
    rows = []
    for day in STUDY_DAYS:
        ids = set(orders.loc[orders["release"].str.startswith(day), "order_id"])
        logins = set(lines.loc[lines["order_id"].isin(ids), "picker"])
        t = (export["end"] - pd.Timestamp(day)).dt.total_seconds()
        mine = export[export["picker"].isin(logins) & (t >= START) & (t <= END)].assign(t=t)
        busy = span = 0.0
        for _, g in mine.groupby("picker"):
            s = np.sort(g["t"].to_numpy())
            gaps = np.diff(s)
            busy += gaps[gaps < GAP_S].sum()
            span += s[-1] - s[0]
        n = len(logins)
        row = {"day": day, "logins": n, "wms_busy_9h": busy / (n * 9 * 3600),
               "wms_span_9h": span / (n * 9 * 3600)}
        for roster in ("L", "P"):
            k = ROSTERS[roster][STUDY_DAYS.index(day)]
            shares = []
            for seed in SEEDS:
                tours = pd.read_csv(run_dir(roster, "A", day, seed) / "facts" / "tours.csv")
                shares.append((tours["end"] - tours["start"]).sum() / (k * 3600))
            shares = np.array(shares)
            row.update({f"{roster}_pickers": k, f"{roster}_busy_9h": shares.mean() / 9,
                        f"{roster}_busy_9h_min": shares.min() / 9,
                        f"{roster}_busy_9h_max": shares.max() / 9,
                        f"{roster}_util_8h": shares.mean() / 8})
        rows.append(row)
    table = pd.DataFrame(rows)
    total = {"day": "week", "logins": table["logins"].sum()}
    w = table["logins"] / table["logins"].sum()
    for c in ("wms_busy_9h", "wms_span_9h"):
        total[c] = (table[c] * w).sum()
    for roster in ("L", "P"):
        k = table[f"{roster}_pickers"]
        total[f"{roster}_pickers"] = k.sum()
        for c in ("busy_9h", "util_8h"):
            total[f"{roster}_{c}"] = (table[f"{roster}_{c}"] * k).sum() / k.sum()
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    table.to_csv(OUT / "utilisation.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


def main() -> None:
    if "--paper" in sys.argv:
        paper()
        return
    if "--utilisation" in sys.argv:
        utilisation()
        return
    make_inputs()
    todo = [(r, s, d, k) for r in ROSTERS for s in SPECS for d in STUDY_DAYS for k in SEEDS]
    with get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        for k, _ in enumerate(pool.imap_unordered(run_case, todo)):
            if (k + 1) % 60 == 0:
                print("runs done", k + 1, flush=True)
    record = wms()
    curves, runs = summary(record)
    curves.to_csv(OUT / "curves.csv", index=False)
    runs.to_csv(OUT / "runs.csv", index=False)
    pd.set_option("display.width", 250)
    wms_row = pd.DataFrame([{"day": d, **{f"done_{h}": float((record[d] <= h).mean()) for h in (10, 12, SHIFT_END_H)},
                             "orders": len(record[d]), "last_h": float(record[d].max())} for d in STUDY_DAYS])
    print("== WMS")
    print(wms_row.round(3).to_string(index=False))
    stats = runs.groupby(["roster", "spec", "day"]).agg(
        done_10=("done_10", "mean"), done_12=("done_12", "mean"), done_1430=("done_14.5", "mean"),
        unfinished=("unfinished_1430", "mean"), unfinished_max=("unfinished_1430", "max"),
        last_h=("last_h", "mean"), t50_min=("t50_minus_wms_min", "mean"), t90_min=("t90_minus_wms_min", "mean"),
        gap_mean_min=("order_gap_mean_min", "mean"), gap_mae_min=("order_gap_mae_min", "mean"))
    stats.to_csv(OUT / "summary.csv")
    print("== simulation (means over seeds 0-9; t50/t90: time to 50 %/90 % of orders minus WMS, min)")
    print(stats.round(2).to_string())
    figure(curves, ["P"], "throughput_check",
           "Each day simulated on its own, partner roster P (25/17/19/20/18/7, 05:30-14:30, two 30-min breaks), "
           "EDD pull, seeds 0-9 (band: min-max)")
    figure(curves, ["P", "L", "LG"], "throughput_check_rosters",
           "Roster sensitivity: P partner login-days, L zone login-days, LG zone login-days with first-activity "
           "arrivals; two 30-min breaks; EDD pull; seeds 0-9")


if __name__ == "__main__":
    main()
