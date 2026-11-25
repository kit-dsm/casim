"""System-level throughput check, each historical day simulated on its own (validation
section, Section 2: Tables 2 and 3, Figure Y).

Per study day, only that day's recorded orders and lines (quantities unchanged) are
simulated in ``scenarios/ijpe_week`` from an empty warehouse at 05:30, so no work is
carried between days. Policy: EDD pull (a stated simulation policy, not the retailer's
historical scheduling). Execution times: ``non_picking/week.json``; every picker-day begins
with the first setup of 215 s; two 30-minute breaks at 08:30 and 11:30 (assumed times).
Both are the scenario's defaults. Seeds 0-9, paired across rosters:

- ``L`` (primary): the 95 login-days with work in aisles 1-8 (21, 17, 16, 19, 15, 7);
- ``P`` (sensitivity): the partner's login-days (25, 17, 19, 20, 18, 7), including the 11
  login-days that worked only in aisle 10.

Reference: the WMS completion of each order, its last ``ENDE_ZEIT``.

    python -m scripts.ijpe.throughput_check              # runs and summary
    python -m scripts.ijpe.throughput_check --paper      # Table 2 and Figure Y
    python -m scripts.ijpe.throughput_check --utilisation  # Table 3

Tables go to ``scenarios/ijpe_week/outputs/throughput_check/`` (ignored), the figure to
``docs/ijpe/figures/system_level.{png,pdf}``.
"""

from __future__ import annotations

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
FIT = Path("scenarios/ijpe/data/non_picking/week.json")
SEEDS = range(10)
ROSTERS = {"L": [21, 17, 16, 19, 15, 7], "P": [25, 17, 19, 20, 18, 7]}
GRID_H = np.arange(5.5, 20.01, 0.25)
SHIFT_END_H = 14.5


def make_inputs() -> None:
    """Each day's own order and line tables."""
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


def run_dir(roster: str, day: str, seed: int) -> Path:
    return OUT / "runs" / roster / day / f"s{seed}"


def run_case(task: tuple[str, str, int]) -> None:
    from casim.run import compose_scenario, run
    roster, day, seed = task
    out = run_dir(roster, day, seed).resolve()
    if (out / "facts" / "orders.csv").exists():
        return
    n = ROSTERS[roster][STUDY_DAYS.index(day)]
    run(compose_scenario(WEEK, [
        "decisions=edd", f"source.tables={(OUT / 'days' / day).resolve().as_posix()}",
        f"source.epoch={day}", f"source.roster.days=[{day}]", f"source.roster.pickers=[{n}]",
        "source.disruptions={}", f"source.times.seed={seed}",
        f"source.times.fit={FIT.resolve().as_posix()}"], out))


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


def quantile(s: pd.Series, p: float) -> float:
    return float(np.quantile(s[np.isfinite(s)], p)) if np.isfinite(s).any() else np.inf


def summary(record: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves, rows = [], []
    for day in STUDY_DAYS:
        ref = record[day]
        curves += [{"roster": "WMS", "day": day, "seed": 0, "hour": h,
                    "done": float((ref <= h).mean())} for h in GRID_H]
        for roster in ROSTERS:
            for seed in SEEDS:
                orders = pd.read_csv(run_dir(roster, day, seed) / "facts" / "orders.csv")
                sim = (orders.set_index("order_id")["completion"].fillna(np.inf) / 3600
                       ).reindex(ref.index)
                assert sim.notna().all(), (roster, day, seed)
                curves += [{"roster": roster, "day": day, "seed": seed, "hour": h,
                            "done": float((sim <= h).mean())} for h in GRID_H]
                rows.append({"roster": roster, "day": day, "seed": seed, "orders": len(ref),
                             **{f"done_{h}": float((sim <= h).mean()) for h in (10, 12, SHIFT_END_H)},
                             "unfinished_1430": int((sim > SHIFT_END_H).sum()),
                             "t50_minus_wms_min": (quantile(sim, .5) - quantile(ref, .5)) * 60})
    return pd.DataFrame(curves), pd.DataFrame(rows)


def paper() -> None:
    """Table 2 and Figure Y: L primary, P as staffing sensitivity; band and brackets:
    min-max over the ten seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves, runs = pd.read_csv(OUT / "curves.csv"), pd.read_csv(OUT / "runs.csv")
    record = wms()
    rows = []
    for day in STUDY_DAYS:
        row = {"day": pd.Timestamp(day).strftime("%a %d %b"), "orders": len(record[day]),
               "wms_10": float((record[day] <= 10).mean()), "wms_12": float((record[day] <= 12).mean())}
        for roster in ROSTERS:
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
            g = curves[(curves.day == day) & (curves.roster == roster)]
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
    """Table 3: busy share of the 05:30-14:30 shift per day, from confirmations and the runs.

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
        for roster in ROSTERS:
            k = ROSTERS[roster][STUDY_DAYS.index(day)]
            shares = np.array([
                (lambda tours: (tours["end"] - tours["start"]).sum() / (k * 3600))(
                    pd.read_csv(run_dir(roster, day, seed) / "facts" / "tours.csv"))
                for seed in SEEDS])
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
    for roster in ROSTERS:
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
    todo = [(r, d, k) for r in ROSTERS for d in STUDY_DAYS for k in SEEDS]
    with get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        for k, _ in enumerate(pool.imap_unordered(run_case, todo)):
            if (k + 1) % 60 == 0:
                print("runs done", k + 1, flush=True)
    curves, runs = summary(wms())
    curves.to_csv(OUT / "curves.csv", index=False)
    runs.to_csv(OUT / "runs.csv", index=False)
    print(runs.groupby(["roster", "day"]).mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
