"""Every table and figure of the IJPE revision, from the outputs of ``scenarios/ijpe``'s sweeps.

Runs no simulation. Each part reads the run folders of its sweeps
(``scenarios/ijpe/outputs/<sweep>/<run>/``, written by ``casim run ... +sweep=<sweep>``)
and writes CSV tables with aggregates to ``scenarios/ijpe/outputs/report/`` (ignored)
and figures to ``scenarios/ijpe/outputs/report/figures/``:

- ``validation``: the held-out execution-time
  validation (sweep ``holdout``: Tables 1 and S1, Figures X and S1), the
  system-level throughput check (sweep ``throughput``: Tables 2 and 3, Figure Y)
  and the audit of the synthetic dispatch plan against the WMS
  (``dispatch_plan_audit``);
- ``part2`` (sweeps ``part2`` and ``sensitivity``):
  disruptions under six policies, each disrupted run paired with the undisturbed
  run of the same policy, setting and seed;
- ``push`` (sweep ``replan_rebalance``): push with replanning plus rebalancing against
  its parts and pull; ``push_sensitivity`` (sweep ``push_sensitivity``): push against
  pull with setups without long gaps and with the partner's roster;
- ``departure`` (sweep ``departure``): the time Scenario 2's requested
  group is ready, the readiness per candidate departure under three sensitivities,
  the cost to the other orders and a deterministic capacity check.

    python -m scripts.ijpe.report validation|part2|push|push_sensitivity|departure|all
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy import stats

from casim.run import compose_scenario
from casim.sources.grid_layout import GridLayout
from scenarios.ijpe.source import clock, store_slot
from scripts.ijpe import CACHE, CANONICAL, FIGURES, OUTPUTS, SCENARIO, STUDY_DAYS
from scripts.ijpe.fit import BREAK_MIN_S, day_lines
from scripts.ijpe.wms_export import lines as export_lines

REPORT = OUTPUTS / "report"
DAY = 86400.0
DAY_LABEL = {day: pd.Timestamp(day).strftime("%a %d %b") for day in STUDY_DAYS}
INK, MUTED, GRID, MODEL = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6"


def runs(sweep: str) -> pd.DataFrame:
    """One row per completed run of a sweep: the axes of its name, and its folder."""
    rows = []
    for path in sorted((OUTPUTS / sweep).iterdir()):
        if (path / "service.json").exists():
            rows.append({**dict(part.split("=", 1) for part in path.name.split(",")),
                         "path": path})
    frame = pd.DataFrame(rows)
    if "seed" in frame:
        frame["seed"] = frame["seed"].astype(int)
    return frame


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "savefig.dpi": 200})
    return plt


def _save(plt, figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{stem}.png")
    figure.savefig(FIGURES / f"{stem}.pdf", metadata={"CreationDate": None})   # byte-stable
    plt.close(figure)


def _write(table: pd.DataFrame, name: str, **kwargs) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT / f"{name}.csv", **kwargs)


# The case's settings come from the scenario files, as a run composes them, so that the
# report cannot drift from the runs: rosters, shift, dispatch plan and disruption times.

def sweep(name: str) -> dict:
    """The axes of a sweep file."""
    return OmegaConf.to_container(OmegaConf.load(SCENARIO / "sweep" / f"{name}.yaml"))


def source_config(*cases: dict):
    """``source`` of ``scenario.yaml`` with the overrides of sweep cases set together."""
    overrides = {key.lstrip("+"): value for case in cases for key, value in case.items()}
    cfg = compose_scenario(SCENARIO, [f"{key}={value}" for key, value in overrides.items()
                                      if "." not in key])
    for key, value in overrides.items():
        if "." in key:
            OmegaConf.update(cfg, key, value, force_add=True)
    return cfg.source


SOURCE = source_config()
EPOCH = pd.Timestamp(SOURCE.roster.days[0])
STAGING = SOURCE.due_dates.staging_minutes * 60.0
SHIFT_START_H, SHIFT_END_H = (clock(t) / 3600 for t in SOURCE.roster.shift)
BREAKS_H = sum(clock(b) - clock(a) for a, b in SOURCE.roster.breaks) / 3600


def at(when) -> float:
    """Seconds from the epoch, midnight of the first study day."""
    return (pd.Timestamp(when) - EPOCH).total_seconds()


def request(case: dict) -> float:
    """The request time of a case's last disruption (for S2+S4, that of S2)."""
    return max(at(rule.at) for rule in source_config(case).disruptions.values())


def present(roster, time: float) -> int:
    """The pickers a roster puts on the day of ``time``."""
    day = (EPOCH + pd.Timedelta(seconds=time)).strftime("%Y-%m-%d")
    return int(dict(zip(roster.days, roster.pickers))[day])


# Validation, Section 1: held-out execution time
#
# Metric, the same on both sides: the time from an order's first pick confirmation to its
# last. WMS: last ENDE_ZEIT minus first ENDE_ZEIT of the order's lines (BEGINN_ZEIT repeats
# the previous confirmation and is not a physical start). CASIM: last minus first pick_end
# of the order (facts/picks.csv). Both exclude the tour setup, the walk to the first line
# and the first line's own time; a CASIM tour holds one order and is never interrupted.
#
# Eligible orders (from the export): at least two modelled lines and a positive interval;
# no line with ENDE_ZEIT before BEGINN_ZEIT; no record of the same login, other than the
# order's own modelled lines, confirmed strictly inside the order's interval. Point
# prediction: the median of an order's replications; predictive intervals: their 10-90 %
# and 5-95 % quantiles; every error and coverage is counted per order. ``long_gap`` (a gap
# of at least BREAK_MIN_S between consecutive confirmations) is read from the WMS record
# after the fact: a diagnostic split, never a model input.

FITS = {"heldout": "non_picking", "corrected": "non_picking_without_first_lines",
        "insample": "non_picking_week.json"}
SIZE_EDGES = (2, 11, 31, 61, np.inf)
SIZE_LABELS = ("2-10", "11-30", "31-60", "61+")


def observed(day: str, export: pd.DataFrame, distance) -> pd.DataFrame:
    """Per order of the day's cohort: the WMS interval, its lines, eligibility and the
    recorded walk between consecutive confirmations."""
    lines, _ = day_lines(day)
    login = export[export["picker"].isin(set(lines["picker"]))]
    index = {node: i for i, node in enumerate(distance.index)}
    matrix = distance.to_numpy()
    rows = []
    for order, own in lines.groupby("order"):
        own = own.sort_values(["end", "row"])
        first, last = own["end"].min(), own["end"].max()
        others = login[(login["picker"] == own["picker"].iloc[0])
                       & ~login["row"].isin(own["row"])]
        inside = ((others["end"] > first) & (others["end"] < last)).sum()
        gaps = own["end"].diff().dt.total_seconds().dropna()
        nodes = list(own["node"])
        rows.append({
            "day": day, "order": int(order), "lines": len(own),
            "wms_s": (last - first).total_seconds(),
            "reversed": bool((own["end"] < own["start"]).any()),
            "interleaved": int(inside), "long_gap": bool((gaps >= BREAK_MIN_S).any()),
            "recorded_walk_m": sum(matrix[index[a], index[b]]
                                   for a, b in zip(nodes, nodes[1:])) / 1000})
    frame = pd.DataFrame(rows)
    frame["eligible"] = ((frame["lines"] >= 2) & (frame["wms_s"] > 0) & ~frame["reversed"]
                         & (frame["interleaved"] == 0))
    return frame


def simulated(holdout: pd.DataFrame, fit: str, day: str) -> tuple[pd.DataFrame, pd.Series]:
    """Per order and seed the CASIM interval, and per order its U-shape walk inside it."""
    intervals, walk = [], None
    mine = holdout[(holdout["fit"] == FITS[fit]) & (holdout["days"] == day)]
    for run in mine.sort_values("seed").itertuples():
        picks = pd.read_csv(run.path / "facts" / "picks.csv")
        span = picks.groupby("order_id")["pick_end"].agg(lambda s: s.max() - s.min())
        intervals.append(span.rename(run.seed))
        if walk is None:
            ordered = picks.sort_values(["order_id", "pick_end"])
            inner = ordered[ordered.duplicated("order_id")]
            walk = inner.groupby("order_id")["walk_distance"].sum() / 1000
    return pd.concat(intervals, axis=1), walk


def evaluate(frame: pd.DataFrame, draws: pd.DataFrame) -> dict:
    obs = frame["wms_s"].to_numpy() / 60
    sim = draws.loc[frame["order"]].to_numpy() / 60
    error = np.median(sim, axis=1) - obs
    inside = lambda lo, hi: float(np.mean((obs >= np.quantile(sim, lo, axis=1))
                                          & (obs <= np.quantile(sim, hi, axis=1))))
    pooled = sim.ravel()
    return {"orders": len(obs),
            "obs_mean": obs.mean(), "pred_mean": pooled.mean(),
            "obs_median": np.median(obs), "pred_median": np.median(pooled),
            "obs_p90": np.quantile(obs, 0.9), "pred_p90": np.quantile(pooled, 0.9),
            "bias": error.mean(), "mae": np.abs(error).mean(),
            "rmse": float(np.sqrt((error ** 2).mean())),
            "median_abs_error": float(np.median(np.abs(error))),
            "cover80": inside(0.1, 0.9), "cover90": inside(0.05, 0.95)}


def breakdown(fit: str, day: str, cohort: pd.DataFrame, draws: pd.DataFrame) -> list[dict]:
    rows = [{"fit": fit, "day": day, "group": "all", **evaluate(cohort, draws)}]
    sizes = pd.cut(cohort["lines"], SIZE_EDGES, right=False, labels=SIZE_LABELS)
    for label in SIZE_LABELS:
        if (sizes == label).any():
            rows.append({"fit": fit, "day": day, "group": f"lines {label}",
                         **evaluate(cohort[sizes == label], draws)})
    for flag, part in cohort.groupby("long_gap"):
        rows.append({"fit": fit, "day": day, "group": "gap" if flag else "no_gap",
                     **evaluate(part, draws)})
    return rows


def plot_heldout(cohort: pd.DataFrame, draws: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Figure X: (a) pooled observed against pooled held-out predictive distribution;
    (b) per-order error of the point prediction, all orders and split by a long gap."""
    plt = _plt()
    grid = np.linspace(0.02, 0.98, 97)
    obs = cohort["wms_s"].to_numpy() / 60
    sim = draws.loc[cohort["order"]].to_numpy() / 60
    figure, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                                  gridspec_kw={"width_ratios": [1, 1.2]})
    a.plot(np.quantile(sim.ravel(), grid), grid, color=MODEL, lw=1.6,
           label="CASIM, held out (pooled predictive)")
    a.plot(np.quantile(obs, grid), grid, color=INK, lw=1.4, ls="--", label="WMS")
    a.set_xscale("log")
    a.set_xlim(0.5, 120)
    a.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    a.set_ylim(0, 1)
    a.set_xlabel("First to last pick confirmation, min (log)")
    a.set_ylabel("Share of orders")
    a.grid(color=GRID, lw=0.5)
    a.legend(fontsize=6.8, frameon=False, loc="lower right")
    a.set_title(f"(a) Distribution, {len(obs)} orders", fontsize=8, loc="left")

    error = np.median(sim, axis=1) - obs
    gap = cohort["long_gap"].to_numpy()
    groups = [("all", "All eligible", np.ones(len(obs), bool)),
              ("no_gap", "No gap ≥ 10 min", ~gap), ("gap", "Gap ≥ 10 min", gap)]
    b.boxplot([error[mask] for _, _, mask in groups][::-1], orientation="horizontal",
              whis=(5, 95), showfliers=False, widths=0.5, medianprops={"color": INK},
              boxprops={"color": MUTED}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    b.set_yticks(range(1, 4), [label for _, label, _ in groups][::-1], fontsize=7)
    b.axvline(0, color=MUTED, lw=0.6, ls=":")
    b.set_xlabel("Error per order, min (predicted median − observed)")
    b.grid(axis="x", color=GRID, lw=0.5)
    for y, (key, _, _) in zip(range(3, 0, -1), groups):
        r = rows.loc[key]
        b.text(1.02, y, f"n = {r.orders:.0f}\nMAE {r.mae:.1f}\n90 % PI {r.cover90:.0%}",
               transform=b.get_yaxis_transform(), va="center", fontsize=6.5)
    b.set_title("(b) Error per order; gap read from the WMS afterwards", fontsize=8, loc="left")
    figure.tight_layout()
    _save(plt, figure, "execution_time_heldout")


def plot_heldout_days(cohort: pd.DataFrame, draws: dict[str, pd.DataFrame]) -> None:
    """Figure S1: observed and held-out predicted distribution per day."""
    plt = _plt()
    grid = np.linspace(0.02, 0.98, 97)
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
    for axis, day in zip(axes.ravel(), STUDY_DAYS):
        mine = cohort[cohort["day"] == day]
        obs = mine["wms_s"].to_numpy() / 60
        sim = draws[day].loc[mine["order"]].to_numpy() / 60
        axis.plot(np.quantile(sim.ravel(), grid), grid, color=MODEL, lw=1.4,
                  label="CASIM, held out (pooled predictive)")
        axis.plot(np.quantile(obs, grid), grid, color=INK, lw=1.4, ls="--", label="WMS")
        axis.set_title(f"{DAY_LABEL[day]} (n = {len(obs)})", fontsize=7.5)
        axis.grid(color=GRID, lw=0.5)
        axis.set_xscale("log")
        axis.set_xlim(0.5, 120)
        axis.set_xticks([1, 10, 100], ["1", "10", "100"])
        axis.set_ylim(0, 1)
    for axis in axes[1]:
        axis.set_xlabel("First to last confirmation, min (log)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Share of orders")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=7,
                  bbox_to_anchor=(0.5, -0.04))
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save(plt, figure, "execution_time_days_heldout")


def holdout_report(export: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tables 1 and S1 (all fits, groups and days) and the routes inside the intervals."""
    holdout = runs("holdout")
    distance = GridLayout().build(CANONICAL / "layout.csv")[0].layout_network.distance_matrix
    every = pd.concat([observed(day, export, distance) for day in STUDY_DAYS])
    cohort = every[every["eligible"]]
    results, routes, draws = [], [], {}
    for fit in FITS:
        draws[fit] = {}
        for day in STUDY_DAYS:
            mine = cohort[cohort["day"] == day]
            draws[fit][day], walk = simulated(holdout, fit, day)
            results += breakdown(fit, day, mine, draws[fit][day])
            if fit == "heldout":
                routes.append(pd.DataFrame({"lines": mine["lines"].to_numpy(),
                                            "recorded_m": mine["recorded_walk_m"].to_numpy(),
                                            "ushape_m": walk.loc[mine["order"]].to_numpy()}))
        results += breakdown(fit, "pooled", cohort, pd.concat(draws[fit].values()))
    table = pd.DataFrame(results)
    _write(table, "holdout", index=False)
    every["zero_interval"] = (every["lines"] >= 2) & (every["wms_s"] <= 0)
    eligibility = every.groupby("day").agg(
        orders=("order", "size"), one_line=("lines", lambda s: int((s < 2).sum())),
        zero_interval=("zero_interval", "sum"),
        reversed=("reversed", "sum"), interleaved=("interleaved", lambda s: int((s > 0).sum())),
        eligible=("eligible", "sum"))
    eligibility.loc["all"] = eligibility.sum()
    _write(eligibility, "holdout_eligibility")
    route = pd.concat(routes)
    route["diff_s"] = (route["ushape_m"] - route["recorded_m"]) / 2.306
    print(eligibility.to_string())
    pooled = table[table["day"] == "pooled"].set_index(["fit", "group"])
    print(pooled.round(2).to_string())
    print(table[(table["group"] == "all") & (table["day"] != "pooled")].round(2).to_string())
    print(f"route inside the interval: recorded {route['recorded_m'].mean():.1f} m, U-shape "
          f"{route['ushape_m'].mean():.1f} m, mean {route['diff_s'].mean():.1f} s, median "
          f"{route['diff_s'].median():.1f} s")
    plot_heldout(cohort, pd.concat(draws["heldout"].values()), pooled.loc["heldout"])
    plot_heldout_days(cohort, draws["heldout"])
    return table, route


# Validation, Section 2: system-level throughput
#
# Per study day only that day's orders, from an empty warehouse at 05:30, EDD pull (a
# stated simulation policy, not the retailer's historical scheduling), the fit on all six
# days, staffing L (primary) and P (sensitivity). Reference: the WMS completion of each
# order, its last ENDE_ZEIT.

STAFFING = {name: list(source_config(case).roster.pickers)
            for name, case in sweep("throughput")["staffing"].items()}
GRID_H = np.arange(SHIFT_START_H, 20.01, 0.25)


def wms_completion() -> dict[str, pd.Series]:
    """Per day, the WMS completion of each of its orders in hours of the day (last ENDE)."""
    lines = pd.read_csv(CANONICAL / "lines.csv", usecols=["order_id", "end"], parse_dates=["end"])
    orders = pd.read_csv(CANONICAL / "orders.csv", dtype={"release": str})
    out = {}
    for day in STUDY_DAYS:
        ids = orders.loc[orders["release"].str.startswith(day), "order_id"]
        done = lines[lines["order_id"].isin(ids)].groupby("order_id")["end"].max()
        out[day] = (done - pd.Timestamp(day)).dt.total_seconds() / 3600
    return out


def _quantile(s: pd.Series, p: float) -> float:
    return float(np.quantile(s[np.isfinite(s)], p)) if np.isfinite(s).any() else np.inf


def throughput_report(export: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 2, Figure Y and Table 3."""
    record, throughput = wms_completion(), runs("throughput")
    curves, rows = [], []
    for day in STUDY_DAYS:
        ref = record[day]
        curves += [{"staffing": "WMS", "day": day, "seed": 0, "hour": h,
                    "done": float((ref <= h).mean())} for h in GRID_H]
        for run in throughput[throughput["days"] == day].itertuples():
            orders = pd.read_csv(run.path / "facts" / "orders.csv")
            sim = (orders.set_index("order_id")["completion"].fillna(np.inf) / 3600
                   ).reindex(ref.index)
            assert sim.notna().all(), run.path
            curves += [{"staffing": run.staffing, "day": day, "seed": run.seed, "hour": h,
                        "done": float((sim <= h).mean())} for h in GRID_H]
            rows.append({"staffing": run.staffing, "day": day, "seed": run.seed,
                         "orders": len(ref),
                         **{f"done_{h}": float((sim <= h).mean()) for h in (10, 12, SHIFT_END_H)},
                         "unfinished_1430": int((sim > SHIFT_END_H).sum()),
                         "t50_minus_wms_min": (_quantile(sim, .5) - _quantile(ref, .5)) * 60})
    curves, per_run = pd.DataFrame(curves), pd.DataFrame(rows)

    table = []
    for day in STUDY_DAYS:
        row = {"day": DAY_LABEL[day], "orders": len(record[day]),
               "wms_10": float((record[day] <= 10).mean()),
               "wms_12": float((record[day] <= 12).mean())}
        for staffing in STAFFING:
            g = per_run[(per_run["staffing"] == staffing) & (per_run["day"] == day)]
            for col, key in (("done_10", "10"), ("done_12", "12"), ("t50_minus_wms_min", "t50"),
                             ("unfinished_1430", "open")):
                row[f"{staffing}_{key}"] = g[col].mean()
                row[f"{staffing}_{key}_min"] = g[col].min()
                row[f"{staffing}_{key}_max"] = g[col].max()
        table.append(row)
    table = pd.DataFrame(table)
    _write(table, "throughput", index=False)
    print(table.round(3).to_string(index=False))
    plot_throughput(curves, record)
    return table, utilisation(export, throughput)


def plot_throughput(curves: pd.DataFrame, record: dict[str, pd.Series]) -> None:
    """Figure Y: L primary, P and LG as staffing sensitivities; band: min-max over the seeds."""
    plt = _plt()
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=True, sharey=True)
    for ax, day in zip(axes.flat, STUDY_DAYS):
        for staffing, color, lw, alpha, label in (
                ("P", "#9a9a9a", 1.0, 0.0, "CASIM, P (sensitivity), mean of 10 seeds"),
                ("LG", "#d9822b", 1.0, 0.0, "CASIM, L from first activity (sensitivity), mean"),
                ("L", "#2a78d6", 1.5, 0.25, "CASIM, L (primary), mean and range of 10 seeds")):
            g = curves[(curves.day == day) & (curves.staffing == staffing)]
            if g.empty:
                continue
            band = g.groupby("hour")["done"].agg(["mean", "min", "max"])
            if alpha:
                ax.fill_between(band.index, band["min"], band["max"], color=color,
                                alpha=alpha, lw=0)
            ax.plot(band.index, band["mean"], color=color, lw=lw, label=label)
        w = curves[(curves.day == day) & (curves.staffing == "WMS")]
        ax.plot(w.hour, w.done, color="black", lw=1.4, ls="--",
                label="WMS, last confirmation of each order")
        ax.axvline(SHIFT_END_H, color="grey", lw=0.6, ls=":")
        ax.set_title(f"{DAY_LABEL[day]} ({len(record[day])} orders)", fontsize=7.5)
        ax.grid(color=GRID, lw=0.5)
        ax.set_xlim(SHIFT_START_H, SHIFT_END_H + 1)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([6, 8, 10, 12, 14])
    for ax in axes[1]:
        ax.set_xlabel(f"Hour of day (dotted: {SOURCE.roster.shift[1]})")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of the day's\norders completed")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], loc="lower center", ncol=2, frameon=False,
                  fontsize=6.8, bbox_to_anchor=(0.5, -0.04))
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    _save(plt, figure, "system_level")


def utilisation(export: pd.DataFrame, throughput: pd.DataFrame) -> pd.DataFrame:
    """Table 3: busy share of the shift per day, from confirmations and the runs.

    WMS, for the zone logins of the day (the L population), all their records with a
    confirmation in the shift: busy is the sum of intervals between consecutive
    confirmations of a login shorter than BREAK_MIN_S; span is first to last confirmation.
    CASIM: the sum of tour durations (setup, travel, picks, return) per picker. Both over
    pickers x shift length; CASIM also over pickers x shift net of the breaks (the
    submitted definition of available time)."""
    start, end = SHIFT_START_H * 3600, SHIFT_END_H * 3600
    shift_h, net_h = SHIFT_END_H - SHIFT_START_H, SHIFT_END_H - SHIFT_START_H - BREAKS_H
    lines = pd.read_csv(CANONICAL / "lines.csv", usecols=["order_id", "picker"], dtype=str)
    orders = pd.read_csv(CANONICAL / "orders.csv", dtype={"release": str, "order_id": str})
    rows = []
    for k, day in enumerate(STUDY_DAYS):
        ids = set(orders.loc[orders["release"].str.startswith(day), "order_id"])
        logins = set(lines.loc[lines["order_id"].isin(ids), "picker"])
        t = (export["end"] - pd.Timestamp(day)).dt.total_seconds()
        mine = export[export["picker"].isin(logins) & (t >= start) & (t <= end)].assign(t=t)
        busy = span = 0.0
        for _, g in mine.groupby("picker"):
            s = np.sort(g["t"].to_numpy())
            gaps = np.diff(s)
            busy += gaps[gaps < BREAK_MIN_S].sum()
            span += s[-1] - s[0]
        n = len(logins)
        row = {"day": day, "logins": n, "wms_busy_shift": busy / (n * shift_h * 3600),
               "wms_span_shift": span / (n * shift_h * 3600)}
        for staffing, pickers in STAFFING.items():
            mine = throughput[(throughput["staffing"] == staffing) & (throughput["days"] == day)]
            shares = np.array([
                (lambda tours: (tours["end"] - tours["start"]).sum() / (pickers[k] * 3600))(
                    pd.read_csv(path / "facts" / "tours.csv"))
                for path in mine.sort_values("seed")["path"]])
            row.update({f"{staffing}_pickers": pickers[k],
                        f"{staffing}_busy_shift": shares.mean() / shift_h,
                        f"{staffing}_busy_shift_min": shares.min() / shift_h,
                        f"{staffing}_busy_shift_max": shares.max() / shift_h,
                        f"{staffing}_util_net": shares.mean() / net_h})
        rows.append(row)
    table = pd.DataFrame(rows)
    total = {"day": "week", "logins": table["logins"].sum()}
    w = table["logins"] / table["logins"].sum()
    for c in ("wms_busy_shift", "wms_span_shift"):
        total[c] = (table[c] * w).sum()
    for staffing in STAFFING:
        k = table[f"{staffing}_pickers"]
        total[f"{staffing}_pickers"] = k.sum()
        for c in ("busy_shift", "util_net"):
            total[f"{staffing}_{c}"] = (table[f"{staffing}_{c}"] * k).sum() / k.sum()
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    _write(table, "utilisation", index=False)
    print(table.round(3).to_string(index=False))
    return table


def dispatch_plan_audit() -> pd.DataFrame:
    """The synthetic dispatch plan against the WMS: the
    store's slot minus the staging time, against each order's recorded completion, for the
    profiles loose and central."""
    hours = list(SOURCE.due_dates.hours)
    rows = []
    for profile in ("loose", "central"):
        shares = SOURCE.due_dates.profiles[profile]
        for day in STUDY_DAYS:
            lines, _ = day_lines(day)
            orders = lines.groupby("order").agg(customer=("customer", "first"),
                                                completion=("end", "max"))
            hour = orders["customer"].map(
                lambda store: hours[store_slot(store, len(hours), shares)])
            due = (pd.Timestamp(day) + pd.to_timedelta(hour, unit="h")
                   - pd.Timedelta(seconds=STAGING))
            late_min = (orders["completion"] - due).dt.total_seconds().div(60).clip(lower=0)
            rows.append({"profile": profile, "day": day,
                         "stores": int(orders["customer"].nunique()),
                         "orders": len(orders), "late_orders": int((late_min > 0).sum()),
                         "late_rate": float((late_min > 0).mean()),
                         "mean_tardiness_min": float(late_min.mean()),
                         "max_tardiness_min": float(late_min.max())})
    table = pd.DataFrame(rows)
    week = table.groupby("profile", sort=False)[["orders", "late_orders"]].sum()
    table = pd.concat([table, week.reset_index().assign(
        day="week", late_rate=week["late_orders"].to_numpy() / week["orders"].to_numpy())],
        ignore_index=True)
    _write(table, "dispatch_plan", index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return table


def validation() -> None:
    pd.set_option("display.width", 250)
    export = export_lines(CACHE)[["row", "picker", "start", "end"]].copy()
    export["picker"] = export["picker"].astype(str)
    holdout_report(export)
    throughput_report(export)
    dispatch_plan_audit()


# Part II: disruptions under six policies
#
# Delta J = J(policy, scenario) - J(policy, undisturbed), paired by policy, setting and
# seed. Inside the validity envelope are orders whose deadline lies at or before
# 12:00 of its day; later deadlines are exploratory.
#
# Lateness is bounded by the shift (``orders_of``): the model has no late shift, so what
# happens to an order after the shift end is not modelled. A deadline within the shift
# (09:30, 11:30, 13:30) is met or missed; its lateness in minutes stops at the shift end of
# the due day, a lower bound for an order still open then. A deadline after the shift end
# (15:30, the 16:00 departure) lies in the late shift: such an order is neither on time nor
# late, and if it is still open at the end of its due day it is handed over to the late
# shift.

POLICIES = {"edd": "EDD", "submitted": "SUB", "append_only": "APP", "no_reaction": "NOR",
            "rolling": "ROL", "rebalance": "REB", "submitted_rebalance": "SR"}
NOON = 12 * 3600.0
# The sensitivity settings in the order of every table and figure, grouped by what they
# change: the work (capacity, from the most slack to the least: the busy share of the
# undisturbed week rises down the list) or only when orders are due (deadlines, from the
# loosest to the tightest).
SETTINGS = {"main": "Main",
            "line_minus10": "Line time -10 %", "speed_plus10": "Walk speed +10 %",
            "speed_minus10": "Walk speed -10 %", "line_plus10": "Line time +10 %",
            "staff_minus2": "Two pickers fewer",
            "no_staging": "No staging", "bucket": "Due at end of recorded completion hour"}
SETTING_GROUP = {"main": "", "line_minus10": "Capacity", "speed_plus10": "Capacity",
                 "speed_minus10": "Capacity", "line_plus10": "Capacity",
                 "staff_minus2": "Capacity", "no_staging": "Deadlines", "bucket": "Deadlines"}
NAMES = {"S1": "S1", "S2": "S2", "S3": "S3", "S4": "S4", "S24": "S2+S4",
         "realistic": "realistic volume", "full": "full warehouse volume"}
CELLS = [(s, v) for s in ("S1", "S2", "S3", "S4", "S24") for v in ("realistic", "full")]


def part2_runs() -> pd.DataFrame:
    """The runs of sweeps part2 (setting main) and sensitivity: policy, scenario, volume
    (realistic or full warehouse volume), setting, seed and folder."""
    frame = pd.concat([runs("part2").assign(setting="main"), runs("sensitivity")])
    # Only the settings the sweep still lists (folders of dropped settings stay on disk).
    frame = frame[frame["setting"].isin({"main", *sweep("sensitivity")["setting"]})]
    return cases_of(frame)


def cases_of(frame: pd.DataFrame) -> pd.DataFrame:
    """Runs named by scenario (``S2_full``), decisions and seed as policy, scenario, volume."""
    frame = frame.copy()
    frame["policy"] = frame["decisions"].map(POLICIES)
    full = frame["scenario"].str.endswith("_full")
    frame["volume"] = np.where(frame["scenario"] == "base", "",
                               np.where(full, "full", "realistic"))
    frame["scenario"] = frame["scenario"].str.removesuffix("_full")
    return frame[["policy", "scenario", "volume", "setting", "seed", "path"]].reset_index(drop=True)


def absolute_measures(out: Path) -> dict:
    """A run's shift-bounded measures over the whole week, and its idle time."""
    o = orders_of(out)
    inside = o[o["inside"]]
    return {"J_in": float(inside["tard_min"].sum()), "late_in": int(inside["late"].sum()),
            "J_shift": float(o["tard_min"].sum()), "late_shift": int(o["late"].sum()),
            "open_late": int(o["open_late"].sum()), "handed_over": int(o["handed_over"].sum()),
            **idle_while_waiting(out)}


def decision_stats(out: Path, event: float | None) -> dict:
    """Decisions and solve time of a run; at the event, what the decisions changed."""
    import json
    frame = pd.DataFrame(json.loads((out / "decisions.json").read_text())["decision_log"])
    result = {"decisions": len(frame), "solve_s": float(frame["solve_seconds"].sum()),
              "solve_s_per_decision": float(frame["solve_seconds"].mean())}
    if event is None:
        return result
    at = frame[(frame["time"] >= event) & (frame["time"] < event + 1)
               & frame["trigger"].map(lambda t: bool({"TruckDisruption", "OrderArrival"} & set(t)))]
    for column in ("kept_tours", "changed_tours", "cancelled_tours", "created_tours"):
        result[f"at_event_{column}"] = int(at[column].sum()) if len(at) else 0
    result["at_event_commits"] = int(sum(c.count("CommitTour") for c in at["commands"])) \
        if len(at) else 0
    result["at_event_decisions"] = len(at)
    return result


def shift_bounded(orders: pd.DataFrame) -> pd.DataFrame:
    """The shift-bounded lateness measures of orders with ``due_date`` and ``completion``.

    ``in_shift``: the deadline lies within the shift (up to its end). ``open``: not complete
    on its due day (a tour running at the shift end is finished, as in the warehouse).
    ``late``: a deadline within the shift that the order misses. ``tard_min``: minutes late,
    stopped at the shift end of the due day, so a lower bound for an order still open then;
    0 for a deadline after the shift end. ``open_late``: open with a deadline within the
    shift (also late). ``handed_over``: open with a deadline after the shift end."""
    done = orders["completion"].fillna(np.inf)
    due = orders["due_date"]
    day = np.floor(due / DAY) * DAY
    end = day + SHIFT_END_H * 3600
    orders = orders.assign(
        in_shift=due <= end, open=done >= day + DAY, inside=(due - day) <= NOON)
    orders["late"] = orders["in_shift"] & (done > due)
    orders["tard_min"] = np.where(orders["in_shift"],
                                  (np.minimum(done, end) - due).clip(lower=0) / 60, 0.0)
    orders["open_late"] = orders["open"] & orders["in_shift"]
    orders["handed_over"] = orders["open"] & ~orders["in_shift"]
    return orders


def orders_of(out: Path) -> pd.DataFrame:
    return shift_bounded(pd.read_csv(out / "facts" / "orders.csv").set_index("order_id"))


def idle_while_waiting(out: Path) -> dict:
    """Picker-minutes idle while work waits in another picker's queue.

    Idle: present and not on a tour (the tracker's idle intervals: idle or reserved, so
    breaks and time off shift do not count). Waiting: a committed tour from its first commit
    to its start, in the queue of the picker that executes it (a tour moved between pickers
    counts with its final picker). A pull policy commits a tour when it starts, so under
    EDD pull no work waits in a queue."""
    import json
    idle = json.loads((out / "tracker.json").read_text())["idle_intervals"]
    tours = pd.read_csv(out / "facts" / "tours.csv")
    tours = tours[tours["start"] > tours["commit_time"]]
    begin, stop, owner = (tours[c].to_numpy() for c in ("commit_time", "start", "picker_id"))
    total = waiting = 0.0
    for picker, a, b in idle:
        total += b - a
        mine = (owner != picker) & (begin < b) & (stop > a)
        if not mine.any():
            continue
        spans = sorted(zip(np.maximum(begin[mine], a), np.minimum(stop[mine], b)))
        lo, hi = spans[0]
        for s, e in spans[1:]:
            if s > hi:
                waiting += hi - lo
                lo, hi = s, e
            else:
                hi = max(hi, e)
        waiting += hi - lo
    return {"idle_min": total / 60, "idle_while_waiting_min": waiting / 60}


def paired(row, base: Path, event: float, pickers: int) -> dict:
    """A disrupted run against the undisturbed run of its policy, setting and seed;
    ``event`` is the request time, ``pickers`` the pickers rostered on its day."""
    s, b = orders_of(row.path), orders_of(base)
    affected, unaff = s[s["affected"]], s[~s["affected"]]
    ub = b.loc[unaff.index]
    in_s = s[s["inside"]]
    tard_b = b["tard_min"].reindex(in_s.index).fillna(0.0)   # injected orders: 0
    tours, tours_b = (pd.read_csv(p / "facts" / "tours.csv").query("status == 'done'")
                      for p in (row.path, base))
    start = tours.set_index("order_ids")["start"]
    start_b = tours_b.set_index("order_ids")["start"]
    common = start.index.intersection(start_b.index)
    after = (start_b.loc[common] >= event) | (start.loc[common] >= event)
    moved = (start.loc[common] - start_b.loc[common]).abs() > 60
    window = (event, event + 2 * 3600)
    busy = (tours["end"].clip(*window) - tours["start"].clip(*window)).clip(lower=0).sum()
    late, late_b = unaff["late"], ub["late"]
    inside = unaff["inside"]
    # Every event gives its orders a deadline within the shift.
    assert affected["in_shift"].all()
    return {
        "affected": len(affected),
        "aff_on_time": float((~affected["late"]).mean()),
        "aff_late": int(affected["late"].sum()),
        "aff_open": int(affected["open"].sum()),
        "aff_tard_min": float(affected["tard_min"].sum()),
        "aff_max_late_min": float(affected["tard_min"].max()),
        "d_unaff_late_in": int(late[inside].sum() - late_b[inside].sum()),
        "d_unaff_tard_in": float(unaff["tard_min"][inside].sum() - ub["tard_min"][inside].sum()),
        # Deadlines within the shift after 12:00 (13:30)
        "d_unaff_late_out": int(late[~inside].sum() - late_b[~inside].sum()),
        "d_unaff_tard_out": float(unaff["tard_min"][~inside].sum()
                                  - ub["tard_min"][~inside].sum()),
        "d_unaff_open_late": int(unaff["open_late"].sum() - ub["open_late"].sum()),
        "d_unaff_handed_over": int(unaff["handed_over"].sum() - ub["handed_over"].sum()),
        "dJ_in": float(in_s["tard_min"].sum() - tard_b.sum()),
        "tours_moved_after_event": int((moved & after).sum()),
        "idle_share_2h": 1 - busy / (pickers * 2 * 3600),
        **decision_stats(row.path, event),
    }


def interval(x: pd.Series) -> tuple[float, float, float]:
    """Mean and 95 % t-interval of paired differences."""
    x = x.dropna()
    mean, sem = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    if sem == 0 or np.isnan(sem):
        return mean, mean, mean
    half = stats.t.ppf(0.975, len(x) - 1) * sem
    return mean, mean - half, mean + half


def fmt(t: tuple[float, float, float], digits: int = 0) -> str:
    m, lo, hi = t
    return f"{m:.{digits}f}" if lo == hi else f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def part2() -> None:
    pd.set_option("display.width", 200)
    frame = part2_runs()
    key = ["policy", "scenario", "volume", "setting", "seed"]
    base = frame[frame["scenario"] == "base"].set_index(["policy", "setting", "seed"])["path"]
    disrupted = frame[frame["scenario"] != "base"].reset_index(drop=True)
    events = {name: request(case) for name, case in sweep("part2")["scenario"].items()
              if name != "base"}
    settings = sweep("sensitivity")["setting"]
    rosters = {"main": SOURCE.roster} | {name: source_config(case).roster
                                         for name, case in settings.items()}
    p = pd.concat([disrupted[key], pd.DataFrame([
        paired(row, base[(row.policy, row.setting, row.seed)], events[row.scenario],
               present(rosters[row.setting], events[row.scenario]))
        for row in disrupted.itertuples()])], axis=1)
    _write(p, "part2_paired", index=False)
    absolute = []
    for row in frame.itertuples():
        absolute.append({**{k: getattr(row, k) for k in key}, **absolute_measures(row.path),
                         **(decision_stats(row.path, None) if row.scenario == "base" else {})})
    a = pd.DataFrame(absolute)
    _write(a, "part2_absolute", index=False)
    combined().pipe(_write, "part2_combined", index=False)
    idle = idle_table(a)
    _write(idle, "part2_idle", index=False)
    print(idle.round(1).to_string(index=False))

    main_p, main_a = p[p["setting"] == "main"], a[a["setting"] == "main"]
    cells, effects = [], []
    for scenario, volume in CELLS:
        cell = main_p[(main_p["scenario"] == scenario) & (main_p["volume"] == volume)]
        absl = main_a[(main_a["scenario"] == scenario) & (main_a["volume"] == volume)]
        by = {k: g.set_index("seed").sort_index() for k, g in cell.groupby("policy")}
        ab = {k: g.set_index("seed").sort_index() for k, g in absl.groupby("policy")}
        for policy, g in by.items():
            cells.append({"scenario": NAMES[scenario], "volume": NAMES[volume], "policy": policy,
                          "affected": int(g["affected"].iloc[0]),
                          "on_time_mean": g["aff_on_time"].mean(),
                          "on_time_sd": g["aff_on_time"].std(),
                          "aff_tard_mean": g["aff_tard_min"].mean(),
                          "aff_tard_sd": g["aff_tard_min"].std(),
                          "d_unaff_late_in_mean": g["d_unaff_late_in"].mean(),
                          "d_unaff_late_in_sd": g["d_unaff_late_in"].std(),
                          "d_unaff_tard_in_mean": g["d_unaff_tard_in"].mean(),
                          "dJ_in_mean": g["dJ_in"].mean(), "dJ_in_sd": g["dJ_in"].std(),
                          "J_in_mean": ab[policy]["J_in"].mean(),
                          "J_in_sd": ab[policy]["J_in"].std(),
                          "solve_s_mean": g["solve_s"].mean()})
        # Value of reacting (against no reaction), of replanning (against EDD pull), and
        # of the rolling commitment.
        for label, x, y in (("react_EDD", "EDD", "NOR"), ("react_SUB", "SUB", "NOR"),
                            ("replan", "SUB", "EDD"), ("rolling", "ROL", "EDD"),
                            ("rolling_vs_SUB", "ROL", "SUB"), ("react_ROL", "ROL", "NOR"),
                            # Value of rebalancing idle pickers (against no reaction), and of
                            # reacting at once instead of at the next idle moment.
                            ("rebalance", "REB", "NOR"), ("react_vs_rebalance", "SUB", "REB")):
            effects.append({
                "scenario": NAMES[scenario], "volume": NAMES[volume], "contrast": label,
                "on_time_pp": fmt(interval(100 * (by[x]["aff_on_time"] - by[y]["aff_on_time"]))),
                "aff_tard_min": fmt(interval(by[x]["aff_tard_min"] - by[y]["aff_tard_min"])),
                "unaff_extra_late_in": fmt(interval(by[x]["d_unaff_late_in"]
                                                    - by[y]["d_unaff_late_in"]), 1),
                "J_in_min": fmt(interval(ab[x]["J_in"] - ab[y]["J_in"]))})
    cells, effects = pd.DataFrame(cells), pd.DataFrame(effects)
    _write(cells, "part2_cells", index=False)
    _write(effects, "part2_effects", index=False)
    print(cells.round(2).to_string(index=False))
    print(effects.to_string(index=False))
    sensitivity = sensitivity_table(p, a)
    _write(sensitivity, "part2_sensitivity", index=False)
    print(sensitivity.round(2).to_string(index=False))
    busy = busy_shares(frame, rosters)
    _write(busy, "part2_busy", index=False)
    print(busy.round(3).to_string(index=False))
    part2_figures(main_p, p)


def busy_shares(frame: pd.DataFrame, rosters: dict) -> pd.DataFrame:
    """Busy share of the undisturbed week under EDD pull per sensitivity setting, counted as
    Table 3 counts it (``utilisation``): the sum of tour durations (setup, travel, picks,
    return) over the rostered picker-days times the shift net of the planned breaks, and,
    for reference, times the whole shift. Mean and range over the seeds."""
    shift_h = SHIFT_END_H - SHIFT_START_H
    net_h = shift_h - BREAKS_H
    rows = []
    for setting, label in SETTINGS.items():
        undisturbed = frame[(frame["scenario"] == "base") & (frame["policy"] == "EDD")
                            & (frame["setting"] == setting)].sort_values("seed")
        picker_days = int(sum(rosters[setting].pickers))
        busy_h = np.array([
            (lambda tours: (tours["end"] - tours["start"]).sum() / 3600)(
                pd.read_csv(path / "facts" / "tours.csv").query("status == 'done'"))
            for path in undisturbed["path"]])
        rows.append({"group": SETTING_GROUP[setting] or "Reference", "setting": label,
                     "picker_days": picker_days, "n_seeds": len(busy_h),
                     "busy_net": busy_h.mean() / (picker_days * net_h),
                     "busy_net_min": busy_h.min() / (picker_days * net_h),
                     "busy_net_max": busy_h.max() / (picker_days * net_h),
                     "busy_shift": busy_h.mean() / (picker_days * shift_h)})
    return pd.DataFrame(rows)


def idle_table(a: pd.DataFrame) -> pd.DataFrame:
    """Per policy and case of the main setting, mean and range over the seeds: picker-minutes
    idle while work waits in another picker's queue, all idle minutes, orders late, and the
    orders open at the end of their due day (deadline within the shift: also late; 15:30:
    handed over to the late shift)."""
    main = a[a["setting"] == "main"].copy()
    main["case"] = np.where(main["scenario"] == "base", "undisturbed",
                            main["scenario"].map(NAMES) + ", " + main["volume"])
    order = ["undisturbed", *[f"{NAMES[s]}, {v}" for s, v in CELLS]]
    rows = []
    for (case, policy), g in main.groupby(["case", "policy"]):
        w = g["idle_while_waiting_min"]
        rows.append({"case": case, "policy": policy, "n_seeds": len(g),
                     "idle_while_waiting_min": w.mean(), "idle_while_waiting_min_min": w.min(),
                     "idle_while_waiting_min_max": w.max(), "idle_min": g["idle_min"].mean(),
                     "late_shift": g["late_shift"].mean(), "open_late": g["open_late"].mean(),
                     "handed_over": g["handed_over"].mean()})
    table = pd.DataFrame(rows)
    table["case"] = pd.Categorical(table["case"], order, ordered=True)
    table["policy"] = pd.Categorical(table["policy"], list(POLICIES.values()), ordered=True)
    return table.sort_values(["case", "policy"]).reset_index(drop=True)


def combined() -> pd.DataFrame:
    """S2+S4: the S2 and S4 orders and Wednesday and Thursday inside the envelope,
    for the undisturbed week, S2, S4 and S2+S4 of each policy, volume and seed."""
    frame = part2_runs()
    frame = frame[frame["setting"] == "main"].set_index(["policy", "scenario", "volume", "seed"])
    rows = []
    for policy in ("EDD", "SUB", "APP", "NOR", "REB"):
        for volume in ("realistic", "full"):
            for seed in sorted(frame.index.get_level_values("seed").unique()):
                runs_ = {"base": orders_of(frame.loc[(policy, "base", "", seed), "path"])}
                runs_ |= {s: orders_of(frame.loc[(policy, s, volume, seed), "path"])
                          for s in ("S2", "S4", "S24")}
                sets = {k: runs_[k].index[runs_[k]["affected"]] for k in ("S2", "S4")}
                for scenario, o in runs_.items():
                    day = np.floor(o["due_date"] / DAY)
                    row = {"policy": policy, "volume": volume, "seed": seed, "scenario": scenario}
                    for key, ids in sets.items():
                        x = o["tard_min"].reindex(ids)   # S4 orders: due on Thursday in base
                        row[f"{key}_on_time"] = float((x <= 0).mean())
                        row[f"{key}_tard"] = float(x.sum())
                    for label, d in (("wed", 4), ("thu", 5)):
                        for part, mask in (("in", o["inside"]), ("out", ~o["inside"])):
                            x = o["tard_min"][(day == d) & mask]
                            row[f"{label}_{part}_tard"] = float(x.sum())
                            row[f"{label}_{part}_late"] = int((x > 0).sum())
                    rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_table(p: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """The sensitivity of S2 at both volumes: EDD pull and re-plan, each against its own baseline."""
    rows = []
    for volume in ("realistic", "full"):
        for setting in SETTINGS:
            pick = lambda f, s: f[(f["scenario"] == s) & (f["setting"] == setting)
                                  & f["policy"].isin(["EDD", "SUB"])]
            cell = pick(p, "S2")
            cell = cell[cell["volume"] == volume]
            if cell["policy"].nunique() < 2:
                continue
            by = {k: g.set_index("seed").sort_index() for k, g in cell.groupby("policy")}
            s2 = pick(a, "S2")
            ab = {k: g.set_index("seed").sort_index()
                  for k, g in s2[s2["volume"] == volume].groupby("policy")}
            base = pick(a, "base")
            row = {"volume": NAMES[volume], "group": SETTING_GROUP[setting] or "Reference",
                   "setting": SETTINGS[setting], "n_seeds": len(by["EDD"])}
            for k in ("EDD", "SUB"):
                b = base[base["policy"] == k]
                row |= {f"{k}_on_time": by[k]["aff_on_time"].mean(),
                        f"{k}_on_time_sd": by[k]["aff_on_time"].std(),
                        f"{k}_group_ready": (by[k]["aff_late"] == 0).mean(),
                        f"{k}_aff_tard": by[k]["aff_tard_min"].mean(),
                        f"{k}_unaff_extra_late_in": by[k]["d_unaff_late_in"].mean(),
                        f"{k}_J_in": ab[k]["J_in"].mean(),
                        f"{k}_base_late_in": b["late_in"].mean(),
                        f"{k}_base_tard_in": b["J_in"].mean()}
            row["SUB_minus_EDD_aff_tard"] = fmt(interval(
                by["SUB"]["aff_tard_min"] - by["EDD"]["aff_tard_min"]))
            row["SUB_minus_EDD_J_in"] = fmt(interval(ab["SUB"]["J_in"] - ab["EDD"]["J_in"]))
            row["SUB_minus_EDD_on_time_pp"] = fmt(interval(
                100 * (by["SUB"]["aff_on_time"] - by["EDD"]["aff_on_time"])))
            rows.append(row)
    return pd.DataFrame(rows)


BLUE, ORANGE, PURPLE, GREY, GREEN = "#2a78d6", "#eb6834", "#7b5ea7", "#8a8984", "#1f9e57"


def part2_figures(main_p: pd.DataFrame, p: pd.DataFrame) -> None:
    """Affected orders on time by scenario and policy, one panel per volume, and the
    sensitivity of S2 as the paired difference re-plan minus EDD pull, one panel per volume."""
    plt = _plt()
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "legend.fontsize": 8.5})
    scenarios = ["S1", "S2", "S3", "S4", "S24"]
    policies = (("EDD", BLUE, "o", "EDD pull"), ("ROL", PURPLE, "D", "Rolling, n = 1"),
                ("SUB", ORANGE, "s", "Re-plan unstarted"), ("REB", GREEN, "^", "Rebalance"),
                ("NOR", GREY, "v", "No reaction"))
    figure, axes = plt.subplots(2, 1, figsize=(6.6, 5.6), sharey=True)
    for axis, volume in zip(axes, ("realistic", "full")):
        m = main_p[main_p["volume"] == volume]
        for k, (policy, color, marker, label) in enumerate(policies):
            x = np.arange(len(scenarios)) + (k - (len(policies) - 1) / 2) * 0.15
            ci = [interval(100 * m[(m["scenario"] == sc) & (m["policy"] == policy)][
                "aff_on_time"]) for sc in scenarios]
            axis.vlines(x, np.clip([c[1] for c in ci], 0, 100),
                        np.clip([c[2] for c in ci], 0, 100), color=color, lw=1.5)
            axis.scatter(x, [c[0] for c in ci], color=color, marker=marker, s=34, zorder=3,
                         edgecolor="white", lw=0.6, label=label)
        affected = m.groupby("scenario")["affected"].first()
        axis.set_xticks(range(len(scenarios)),
                        [f"{NAMES[sc]}\n{affected[sc]} order{'s' if affected[sc] > 1 else ''}"
                         for sc in scenarios])
        axis.set_title(NAMES[volume].capitalize(), loc="left")
        axis.set_ylabel("Affected orders on time (%)")
        axis.set_ylim(-5, 105)
        axis.grid(axis="y", color=GRID, lw=0.6)
    axes[0].legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.3), frameon=False,
                   handletextpad=0.3, columnspacing=1.2)
    figure.tight_layout()
    _save(plt, figure, "final_part2")

    # Paired by seed: re-plan unstarted minus EDD pull, S2 affected orders on time.
    q = p[(p["scenario"] == "S2") & p["policy"].isin(["EDD", "SUB"])]
    diff = {}
    for (volume, setting), g in q.groupby(["volume", "setting"]):
        by = {k: h.set_index("seed").sort_index()["aff_on_time"] for k, h in g.groupby("policy")}
        diff[volume, setting] = interval(100 * (by["SUB"] - by["EDD"]))
    volumes = (("realistic", BLUE, "o"), ("full", ORANGE, "s"))
    # Rows in the order of SETTINGS, with a heading above each group of SETTING_GROUP.
    rows, headings, position, current = [], [], 0.0, ""
    for setting in SETTINGS:
        heading = SETTING_GROUP[setting]
        if heading and heading != current:
            position -= 0.4
            headings.append((position, heading))
            position -= 0.9
        current = heading
        rows.append((position, setting))
        position -= 1.0
    y = np.array([pos for pos, _ in rows])
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True, sharex=True)
    for axis, (volume, color, marker) in zip(axes, volumes):
        ci = [diff[volume, s] for _, s in rows]
        axis.axvline(0, color=MUTED, lw=0.8)
        axis.hlines(y, [c[1] for c in ci], [c[2] for c in ci], color=color, lw=1.5)
        axis.scatter([c[0] for c in ci], y, color=color, marker=marker, s=30, zorder=3,
                     edgecolor="white", lw=0.6)
        axis.set_title(NAMES[volume].capitalize(), loc="left")
        axis.set_xlabel("Re-plan minus EDD pull (pp)")
        axis.grid(axis="x", color=GRID, lw=0.6)
        for pos, _ in headings:
            axis.axhline(pos + 0.25, color=GRID, lw=0.6)
    axes[0].set_yticks(y, [SETTINGS[s] for _, s in rows])
    for pos, heading in headings:
        axes[0].text(-0.02, pos, heading, transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontweight="bold", fontsize=9)
    axes[0].set_ylim(y.min() - 0.6, y.max() + 0.6)
    figure.suptitle("S2 affected orders on time: paired difference, 95 % interval",
                    x=0.02, ha="left", fontsize=9.5)
    figure.tight_layout()
    _save(plt, figure, "final_sensitivity")


# Trade-off between the affected and the unaffected orders (sweep part2, or any sweep with
# the cases of part2 and an undisturbed run per policy and seed). Each disrupted run is
# paired with the undisturbed run of its policy and seed; the unaffected orders keep their
# deadlines, and before the first request both runs are identical. Shift-bounded as in Part II
# (``shift_bounded``): an unaffected order is made late if it is late in the disrupted run
# and on time in the undisturbed one, made on time if the reverse; a deadline after the
# shift end (15:30) is neither; for those orders the report gives instead the change in how
# many are handed over to the late shift (open at the end of their due day). Split by
# deadline: up to 12:00 (09:30, 11:30) and after 12:00 within the shift (13:30). For the
# unaffected orders on time in both runs and not yet complete at the first request in the undisturbed run, the mean delay of their
# completion against the undisturbed run, separately for those due on that request's day
# and those due later (for S2+S4 the first request is that of S4, on Wednesday). Every
# count is already paired, so its 95 % interval is the t-interval of the per-seed values
# across seeds.

# Colours in legend order pass the dataviz skill's palette check on adjacent pairs (light);
# on all pairs EDD and APP are close, so every policy also has its own marker.
TRADEOFF_POLICIES = (("EDD", BLUE, "o", "EDD pull"), ("ROL", "#1baf7a", "D", "Rolling, n = 1"),
                     ("SUB", ORANGE, "s", "Re-plan unstarted"),
                     ("APP", "#6250d6", "P", "Append only"),
                     ("REB", "#eda100", "^", "Rebalance"), ("NOR", "#e87ba4", "v", "No reaction"),
                     ("F10", "#7fd3b4", "X", "Rolling, F = 10 min"),
                     ("F30", "#2f9c74", "h", "Rolling, F = 30 min"),
                     ("F60", "#145c43", "p", "Rolling, F = 60 min"))


def unaffected_paired(out: Path, base: Path, event: float) -> dict:
    """The affected orders on time and the unaffected orders made late, made on time and
    delayed, of a disrupted run against the undisturbed run of its policy and seed."""
    s, b = orders_of(out), orders_of(base)
    u = s[~s["affected"]]
    ub = b.loc[u.index]
    assert (u["due_date"] == ub["due_date"]).all()
    early = ub["completion"] < event
    assert (u.loc[early, "completion"] == ub.loc[early, "completion"]).all()
    made_late, made_on_time = u["late"] & ~ub["late"], ub["late"] & ~u["late"]
    stay = u["in_shift"] & ~u["late"] & ~ub["late"] & (ub["completion"] >= event)
    delay = (u["completion"] - ub["completion"]) / 60
    today = np.floor(u["due_date"] / DAY) == np.floor(event / DAY)
    row = {"affected": int(s["affected"].sum()),
           "aff_on_time": float((~s.loc[s["affected"], "late"]).mean()),
           "n_stay_today": int((stay & today).sum()), "n_stay_later": int((stay & ~today).sum()),
           "delay_today_min": float(delay[stay & today].mean()),
           "delay_later_min": float(delay[stay & ~today].mean())}
    for part, mask in (("noon", u["inside"]), ("1330", ~u["inside"])):
        row[f"made_late_{part}"] = int((made_late & mask).sum())
        row[f"made_on_time_{part}"] = int((made_on_time & mask).sum())
    for kind in ("made_late", "made_on_time"):
        row[kind] = row[f"{kind}_noon"] + row[f"{kind}_1330"]
    row["net_late"] = row["made_late"] - row["made_on_time"]
    # Deadline after the shift end (15:30): neither late nor on time, but handed over to the
    # late shift if still open at the end of its due day.
    row["handed_over_net"] = int(u["handed_over"].sum() - ub["handed_over"].sum())
    return row


TRADEOFF_MEASURES = {"aff_on_time_pct": 0, "made_late_noon": 1, "made_late_1330": 1,
                     "made_late": 1, "made_on_time_noon": 1, "made_on_time_1330": 1,
                     "made_on_time": 1, "net_late": 1, "handed_over_net": 1,
                     "delay_today_min": 1, "delay_later_min": 1}


def tradeoff(name: str = "part2") -> None:
    """Tables ``<name>_unaffected_runs`` (one row per disrupted run) and ``<name>_unaffected``
    (per case and policy, mean and 95 % interval across seeds), and the figure of the
    trade-off at full volume: unaffected orders made late against affected orders on time.
    ``name`` may join sweeps with "+" (``part2+rolling_F``). A run whose sweep has no
    undisturbed run of its policy is paired with that of sweep part2 or rolling_F."""
    names = name.split("+")
    raw = pd.concat([runs(n) for n in names], ignore_index=True)

    def named(raw):
        policy = raw["decisions"].map({**POLICIES, **ROLLING}).fillna(raw["decisions"])
        return cases_of(raw.assign(setting="main")).assign(policy=policy.to_numpy())

    frame = named(raw)
    # The first disruption, where a run leaves its undisturbed run (for S2+S4, that of S4).
    events = {case: min(at(rule.at) for rule in source_config(c).disruptions.values())
              for n in names for case, c in sweep(n)["scenario"].items() if case != "base"}
    others = [named(runs(n)) for n in ("part2", "rolling_F")
              if n not in names and (OUTPUTS / n).exists()]
    base = pd.concat([frame, *others]).query("scenario == 'base'")
    base = base.drop_duplicates(["policy", "seed"]).set_index(["policy", "seed"])["path"]
    name = name.replace("+", "_")
    disrupted = frame[frame["scenario"] != "base"].reset_index(drop=True)
    key = ["policy", "scenario", "volume", "seed"]
    r = pd.concat([disrupted[key], pd.DataFrame([
        unaffected_paired(row.path, base[(row.policy, row.seed)],
                          events[row.scenario + ("_full" if row.volume == "full" else "")])
        for row in disrupted.itertuples()])], axis=1)
    r["aff_on_time_pct"] = 100 * r["aff_on_time"]
    _write(r, f"{name}_unaffected_runs", index=False)

    order = {p: k for k, (p, *_) in enumerate(TRADEOFF_POLICIES)}
    rows = []
    for (scenario, volume, pol), g in r.groupby(["scenario", "volume", "policy"]):
        row = {"scenario": NAMES[scenario], "volume": NAMES[volume], "policy": pol,
               "n_seeds": len(g), "affected": int(g["affected"].iloc[0]),
               "n_stay_today": g["n_stay_today"].mean(), "n_stay_later": g["n_stay_later"].mean()}
        for measure, digits in TRADEOFF_MEASURES.items():
            row[measure] = fmt(interval(g[measure]), digits)
        rows.append((CELLS.index((scenario, volume)), order.get(pol, len(order)), row))
    table = pd.DataFrame([row for *_, row in sorted(rows, key=lambda t: t[:2])])
    _write(table, f"{name}_unaffected", index=False)
    print(table.to_string(index=False))

    full = r[r["volume"] == "full"]
    panels = [[(full[full["scenario"] == s], None) for s in ("S1", "S2", "S3", "S4", "S24")
               if (full["scenario"] == s).any()]]
    tradeoff_figure(panels, "final_tradeoff" if name == "part2" else f"final_tradeoff_{name}")


def tradeoff_figure(panels: list[list[tuple[pd.DataFrame, str | None]]], stem: str,
                    share_row_x: bool = False) -> None:
    """Rows of panels, each the runs of one case at full volume (and a title suffix): per
    policy, unaffected orders made late against affected orders on time, mean and 95 %
    interval across seeds. With ``share_row_x`` the panels of a row share the x axis."""
    plt = _plt()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 8.5})
    known = {p for p, *_ in TRADEOFF_POLICIES}
    policies = set().union(*(set(cell["policy"]) for row in panels for cell, _ in row))
    # Policies of another sweep (``rolling_F10``) under their decisions name, in ink.
    styles = TRADEOFF_POLICIES + tuple(
        (pol, INK, marker, pol) for pol, marker in zip(sorted(policies - known), "XhP*p"))
    ncols = max(len(row) for row in panels)
    figure, axes = plt.subplots(len(panels), ncols, sharey=True, squeeze=False,
                                figsize=(2.1 * max(ncols, 2.5) + 0.3, 3.0 * len(panels)))
    for axes_row, row in zip(axes, panels):
        used = axes_row[:len(row)]
        for axis, (cell, suffix) in zip(used, row):
            for pol, color, marker, label in styles:
                g = cell[cell["policy"] == pol]
                if g.empty:
                    continue
                (x, x0, x1), (y, y0, y1) = (interval(g["made_late"]),
                                            interval(g["aff_on_time_pct"]))
                axis.errorbar([x], [y], xerr=[[x - x0], [x1 - x]], yerr=[[y - y0], [y1 - y]],
                              color=color, lw=1.2, capsize=0, zorder=2)
                axis.scatter([x], [y], color=color, marker=marker, s=40, zorder=3,
                             edgecolor="white", lw=0.6, label=label)
            n = int(cell["affected"].iloc[0])
            title = f"{NAMES[cell['scenario'].iloc[0]]}, {n} affected order{'s' if n > 1 else ''}"
            axis.set_title(title + (f"\n{suffix}" if suffix else ""), loc="left")
            axis.set_ylim(-5, 105)
            axis.grid(color=GRID, lw=0.6)
        shared = max(axis.get_xlim()[1] for axis in used)
        for axis in used:
            right = max(1.0, shared if share_row_x else axis.get_xlim()[1])
            axis.set_xlim(-0.05 * right, right)
            axis.xaxis.get_major_locator().set_params(integer=True)
        for axis in axes_row[len(row):]:
            axis.set_visible(False)
        used[0].set_ylabel("Affected orders on time (%)")
    figure.supxlabel("Unaffected orders made late (per run, mean and 95 % interval across "
                     "seeds; full warehouse volume)", fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
                  bbox_to_anchor=(0.5, 1.0 + 0.07 / len(panels)), handletextpad=0.3,
                  columnspacing=1.2)
    figure.tight_layout()
    _save(plt, figure, stem)


# Scenario 4 read two ways: the moved orders due at 09:30 (sweep part2, the default) or at
# the end of Wednesday's shift, 14:30 (sweep part2_shift_end). Both readings pair each run
# with the same undisturbed run of part2, so the difference between them is paired by seed.
DEADLINE_READINGS = {"part2": "due 09:30", "part2_shift_end": "due 14:30 (shift end)"}


def tradeoff_deadline(readings: str = "part2,part2_shift_end") -> None:
    """Table ``tradeoff_deadline``: S4 and S2+S4 per volume and policy, every trade-off
    measure under both readings side by side, and the paired difference 14:30 minus 09:30
    of the affected orders on time and the unaffected orders made late. Figure
    ``final_tradeoff_deadline``: the trade-off at full volume, one row per case, one column
    per reading. Reads the tables of ``tradeoff`` and ``tradeoff:part2_shift_end``; with
    ``tradeoff_deadline:part2+rolling_F,part2_shift_end+rolling_F_shift_end`` those of the
    joined sweeps, and writes ``tradeoff_deadline_<first>`` and its figure."""
    key = ["scenario", "volume", "policy", "seed"]
    names = [n.replace("+", "_") for n in readings.split(",")]
    early, late = (pd.read_csv(REPORT / f"{name}_unaffected_runs.csv")
                   .query("scenario in ['S4', 'S24']").set_index(key).sort_index()
                   for name in names)
    assert early.index.equals(late.index)
    suffix = "" if names == list(DEADLINE_READINGS) else f"_{names[0]}"
    order = [p for p, *_ in TRADEOFF_POLICIES]
    rows = []
    for (scenario, volume, pol), a in early.groupby(level=["scenario", "volume", "policy"]):
        b = late.loc[(scenario, volume, pol)]
        a = a.droplevel(["scenario", "volume", "policy"])
        row = {"scenario": NAMES[scenario], "volume": NAMES[volume], "policy": pol,
               "n_seeds": len(a), "affected": int(a["affected"].iloc[0])}
        for measure, digits in TRADEOFF_MEASURES.items():
            row[f"{measure}_0930"] = fmt(interval(a[measure]), digits)
            row[f"{measure}_1430"] = fmt(interval(b[measure]), digits)
        for measure, digits in (("aff_on_time_pct", 0), ("made_late", 1),
                                ("handed_over_net", 1)):
            row[f"{measure}_1430_minus_0930"] = fmt(interval(b[measure] - a[measure]), digits)
        rows.append((CELLS.index((scenario, volume)), order.index(pol), row))
    table = pd.DataFrame([row for *_, row in sorted(rows, key=lambda t: t[:2])])
    _write(table, f"tradeoff_deadline{suffix}", index=False)
    print(table.to_string(index=False))
    panels = [[(f.loc[(scenario, "full")].reset_index().assign(scenario=scenario), label)
               for f, label in zip((early, late), DEADLINE_READINGS.values())]
              for scenario in ("S4", "S24")]
    tradeoff_figure(panels, f"final_tradeoff_deadline{suffix}", share_row_x=True)


def rolling_f0_check() -> None:
    """Sweep rolling_f0_check: the rolling schedule with a frozen interval of F = 0 commits
    only a tour whose picker is free now, which is EDD pull, so each run's orders and tours
    must equal those of sweep part2 under edd with the same case and seed. Table
    ``rolling_f0_check``: per run, whether they are identical, and if not, how many orders
    complete at another time and the first of them."""
    edd = runs("part2").query("decisions == 'edd'").set_index(["scenario", "seed"])["path"]
    rows = []
    for row in runs("rolling_f0_check").itertuples():
        ref = edd[(row.scenario, row.seed)]
        same = {name: (row.path / "facts" / f"{name}.csv").read_bytes()
                == (ref / "facts" / f"{name}.csv").read_bytes() for name in ("orders", "tours")}
        o = pd.read_csv(row.path / "facts" / "orders.csv").set_index("order_id")
        r = pd.read_csv(ref / "facts" / "orders.csv").set_index("order_id")
        moved = (o["completion"] - r["completion"].reindex(o.index)).abs() > 1e-6
        first = o.loc[moved, "completion"].idxmin() if moved.any() else None
        rows.append({"scenario": row.scenario, "seed": row.seed,
                     "orders_identical": same["orders"], "tours_identical": same["tours"],
                     "orders_moved": int(moved.sum()), "first_moved": first,
                     "first_moved_at_h": None if first is None
                     else o.at[first, "completion"] / 3600})
    table = pd.DataFrame(rows)
    _write(table, "rolling_f0_check", index=False)
    print(table.groupby("scenario")[["orders_identical", "tours_identical", "orders_moved"]]
          .agg({"orders_identical": "mean", "tours_identical": "mean", "orders_moved": "max"})
          .to_string())


# Push (sweeps replan_rebalance and push_sensitivity). replan_rebalance runs push with
# replanning plus rebalancing (SR) on the cases of Part II; each disrupted run is paired with
# the undisturbed run of its policy and seed, as in part2, and SR is compared by case and
# seed with replanning alone (SUB), rebalancing alone (REB) and EDD pull. push_sensitivity
# runs the undisturbed week and Scenario 2 under pull and three push policies in three
# settings: the main one, setup times without the gaps of 10 minutes or more, and the
# partner's login-days as roster. Its measures are those of the whole week, shift-bounded;
# each push policy is compared with EDD pull of the same setting, case and seed. Every table
# gives the runs per cell, so a sweep that has not finished shows as such.
def push() -> None:
    pd.set_option("display.width", 200)
    events = {name: request(case) for name, case in sweep("part2")["scenario"].items()
              if name != "base"}
    frame = cases_of(pd.concat([runs("part2"), runs("replan_rebalance").assign(
        decisions="submitted_rebalance")]).assign(setting="main"))
    frame = frame[frame["policy"].isin({"EDD", "SUB", "REB", "SR"})]
    base = frame[frame["scenario"] == "base"].set_index(["policy", "seed"])["path"]
    p = pd.DataFrame([
        {"policy": r.policy, "scenario": r.scenario, "volume": r.volume, "seed": r.seed,
         **paired(r, base[(r.policy, r.seed)], events[r.scenario],
                  present(SOURCE.roster, events[r.scenario]))}
        for r in frame[frame["scenario"] != "base"].itertuples()])
    _write(p, "push_paired", index=False)
    cells, effects = [], []
    for scenario, volume in CELLS:
        cell = p[(p["scenario"] == scenario) & (p["volume"] == volume)]
        by = {k: g.set_index("seed").sort_index() for k, g in cell.groupby("policy")}
        for policy, g in by.items():
            cells.append({"scenario": NAMES[scenario], "volume": NAMES[volume],
                          "policy": policy, "runs": len(g),
                          "on_time_pct": 100 * g["aff_on_time"].mean(),
                          "aff_late": g["aff_late"].mean(),
                          "d_unaff_late_in": g["d_unaff_late_in"].mean(),
                          "dJ_in_min": g["dJ_in"].mean()})
        for x, y in (("SR", "SUB"), ("SR", "REB"), ("SR", "EDD")):
            if x in by and y in by:
                effects.append({
                    "scenario": NAMES[scenario], "volume": NAMES[volume],
                    "contrast": f"{x} - {y}",
                    "on_time_pp": fmt(interval(100 * (by[x]["aff_on_time"]
                                                      - by[y]["aff_on_time"]))),
                    "unaff_extra_late_in": fmt(interval(by[x]["d_unaff_late_in"]
                                                        - by[y]["d_unaff_late_in"]), 1),
                    "dJ_in_min": fmt(interval(by[x]["dJ_in"] - by[y]["dJ_in"]))})
    cells, effects = pd.DataFrame(cells), pd.DataFrame(effects)
    _write(cells, "push_cells", index=False)
    _write(effects, "push_effects", index=False)
    print(cells.round(2).to_string(index=False))
    print(effects.to_string(index=False))


# The policies of the manuscript's policy comparison (Append only in its appendix); REB is
# not part of it (its runs stay in part2).
KPI_POLICIES = {"NOR": "No reaction", "SUB": "Replan", "SR": "Replan + rebalance",
                "ROL": "Rolling", "EDD": "EDD pull", "APP": "Append only"}


def policy_kpis() -> None:
    """Every scenario KPI per policy, case and seed, from the facts of sweeps part2 and
    replan_rebalance (setting main), and their means with the paired contrasts to EDD pull.

    Per run: orders late and minutes late within the shift (shift-bounded), orders open
    and late, orders handed over; picker-hours idle while a committed tour waits in another
    picker's queue; the tour time over the rostered shift time with breaks
    (``busy_shift``) and without (``busy_net``). Per disrupted run, against the undisturbed
    run of the same policy and seed (``paired``): affected orders, their on-time share and
    minutes late, and the net change of late and handed-over unaffected orders."""
    events = {name: request(case) for name, case in sweep("part2")["scenario"].items()
              if name != "base"}
    frame = cases_of(pd.concat([runs("part2"), runs("replan_rebalance").assign(
        decisions="submitted_rebalance")]).assign(setting="main"))
    frame = frame[frame["policy"].isin(KPI_POLICIES)].reset_index(drop=True)
    base = frame[frame["scenario"] == "base"].set_index(["policy", "seed"])["path"]
    picker_days = int(sum(SOURCE.roster.pickers))
    shift_h = SHIFT_END_H - SHIFT_START_H
    rows = []
    for r in frame.itertuples():
        absolute = absolute_measures(r.path)
        tours = pd.read_csv(r.path / "facts" / "tours.csv").query("status == 'done'")
        busy_h = float((tours["end"] - tours["start"]).sum()) / 3600
        trace = json.loads((r.path / "trace.json").read_text())
        row = {"policy": r.policy, "name": KPI_POLICIES[r.policy], "scenario": r.scenario,
               "volume": r.volume, "seed": r.seed,
               "run_dir": r.path.relative_to(OUTPUTS).as_posix(),
               "trace_digest": trace["trace_digest"],
               "late_shift": absolute["late_shift"], "tard_shift_min": absolute["J_shift"],
               "open_late": absolute["open_late"], "handed_over": absolute["handed_over"],
               "idle_while_waiting_h": absolute["idle_while_waiting_min"] / 60,
               "busy_shift": busy_h / (picker_days * shift_h),
               "busy_net": busy_h / (picker_days * (shift_h - BREAKS_H))}
        if r.scenario != "base":
            q = paired(r, base[(r.policy, r.seed)], events[r.scenario],
                       present(SOURCE.roster, events[r.scenario]))
            row.update({"affected": q["affected"], "aff_on_time": q["aff_on_time"],
                        "aff_late": q["aff_late"], "aff_tard_min": q["aff_tard_min"],
                        "d_unaff_late": q["d_unaff_late_in"] + q["d_unaff_late_out"],
                        "d_unaff_late_in": q["d_unaff_late_in"],
                        "d_unaff_handed_over": q["d_unaff_handed_over"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    _write(table, "policy_kpis_runs", index=False)
    measures = ["late_shift", "tard_shift_min", "open_late", "handed_over",
                "idle_while_waiting_h", "busy_shift", "busy_net", "affected", "aff_on_time",
                "aff_late", "aff_tard_min", "d_unaff_late", "d_unaff_handed_over"]
    means, contrasts = [], []
    for (scenario, volume), cell in table.groupby(["scenario", "volume"], sort=False):
        by = {k: g.set_index("seed").sort_index() for k, g in cell.groupby("policy")}
        for policy, g in by.items():
            means.append({"scenario": NAMES.get(scenario, "undisturbed"), "volume": volume,
                          "policy": KPI_POLICIES[policy], "seeds": len(g),
                          **{m: g[m].mean() for m in measures if m in g}})
            if policy == "EDD":
                continue
            for m in measures:
                if m not in g or m in ("affected", "busy_net"):
                    continue
                t = interval(g[m] - by["EDD"][m])
                contrasts.append({"scenario": NAMES.get(scenario, "undisturbed"),
                                  "volume": volume, "contrast": f"{KPI_POLICIES[policy]} - EDD pull",
                                  "measure": m, "diff": t[0], "ci_low": t[1], "ci_high": t[2]})
    means, contrasts = pd.DataFrame(means), pd.DataFrame(contrasts)
    _write(means, "policy_kpis", index=False)
    _write(contrasts, "policy_kpis_contrasts", index=False)
    print(means.round(2).to_string(index=False))


def push_sensitivity() -> None:
    pd.set_option("display.width", 200)
    a = cases_of(runs("push_sensitivity"))
    a = pd.concat([a, pd.DataFrame([absolute_measures(r.path) for r in a.itertuples()])],
                  axis=1).drop(columns="path")
    _write(a, "push_sensitivity_absolute", index=False)
    measures = ["late_shift", "handed_over", "J_shift", "idle_while_waiting_min"]
    table = a.groupby(["setting", "scenario", "policy"])[measures].agg("mean")
    table.insert(0, "runs", a.groupby(["setting", "scenario", "policy"]).size())
    rows = []
    for (setting, scenario), g in a.groupby(["setting", "scenario"]):
        by = {k: h.set_index("seed").sort_index() for k, h in g.groupby("policy")}
        for policy in sorted(set(by) - {"EDD"}):
            if "EDD" in by:
                rows.append({"setting": setting, "scenario": scenario,
                             "contrast": f"{policy} - EDD",
                             **{m: fmt(interval(by[policy][m] - by["EDD"][m]), 1)
                                for m in ("late_shift", "handed_over")}})
    _write(table.reset_index(), "push_sensitivity", index=False)
    _write(pd.DataFrame(rows), "push_sensitivity_effects", index=False)
    print(table.round(1).to_string())
    print(pd.DataFrame(rows).to_string(index=False))


# Part III: departure feasibility
#
# One run per seed and case: Scenario 2's stores ask for the 11:00 departure. Under EDD
# pull the group goes first whatever its deadline, as long as no other open work is due
# before that deadline, so the run gives the time the whole group is ready (completion
# of its last order) and with it the readiness for every candidate departure d: ready by
# d minus staging. A candidate is read from a run only if its deadline lies before the
# earliest deadline of the unaffected work still open at the request (the run's
# validity limit); a later one is not covered. The unaffected orders' lateness is paired
# with the undisturbed run of the same seed and setting; it is the cost of serving the
# group first, the same for every covered candidate. The capacity check is what a
# planner could compute at the request without simulation: the expected work EDD must
# finish before the group is complete (running tours' expected remainder, unstarted
# orders due no later than the deadline, the affected orders) against the pickers
# present over the time to the deadline less the breaks; expected order durations are
# the mean realized tour duration of the order over the undisturbed runs.

# Exact-forecast reference (sweep exact): the cases and policies of Part II without drawn
# process times (source.times.process: expected), so execution uses the pickers' planning
# model and every forecast is exact. Without drawn times the seed has no effect: the report
# checks that the sweep's two seeds give identical outputs and reads seed 0. The drawn world
# is Part II, setting main, 50 seeds, from the tables of ``part2``. The instance changes for
# EDD pull too (a shift's first setup becomes the mean setup), so its own change is reported.
EXACT_MEASURES = {"aff_on_time": ("Affected orders on time (%)", 100, 0),
                  "late_shift": ("Orders late within the shift", 1, 1),
                  "open_late": ("Open at shift end, due within the shift", 1, 1),
                  "handed_over": ("Open at shift end, handed to the late shift", 1, 1),
                  "idle_while_waiting_min": ("Picker-minutes idle while work waits", 1, 0)}


def exact_runs() -> pd.DataFrame:
    """Seed 0 of sweep exact with its measures; checks that seed 1 is identical."""
    frame = cases_of(runs("exact").assign(setting="main"))
    by_seed = {seed: g.set_index(["policy", "scenario", "volume"])["path"]
               for seed, g in frame.groupby("seed")}
    if set(by_seed) != {0, 1} or set(by_seed[0].index) != set(by_seed[1].index):
        raise ValueError("exact: seeds 0 and 1 of every case and policy")
    for case, path in by_seed[0].items():
        for name in ("facts/orders.csv", "facts/tours.csv"):
            if (path / name).read_bytes() != (by_seed[1][case] / name).read_bytes():
                raise ValueError(f"exact: seeds 0 and 1 differ in {case}, {name}")
    runs0 = frame[frame["seed"] == 0].reset_index(drop=True)
    base = runs0[runs0["scenario"] == "base"].set_index("policy")["path"]
    events = {name: request(case) for name, case in sweep("exact")["scenario"].items()
              if name != "base"}
    rows = []
    for row in runs0.itertuples():
        measures = {"policy": row.policy, "scenario": row.scenario, "volume": row.volume,
                    **absolute_measures(row.path)}
        if row.scenario != "base":
            event = events[row.scenario + ("_full" if row.volume == "full" else "")]
            measures |= paired(row, base[row.policy], event, present(SOURCE.roster, event))
        rows.append(measures)
    return pd.DataFrame(rows)


def exact() -> None:
    pd.set_option("display.width", 250)
    ex = exact_runs()
    _write(ex, "exact_runs", index=False)
    key = ["policy", "scenario", "volume", "seed"]
    a = pd.read_csv(REPORT / "part2_absolute.csv").query("setting == 'main'")
    p = pd.read_csv(REPORT / "part2_paired.csv").query("setting == 'main'")
    drawn = a.merge(p[[*key, "aff_on_time"]], on=key, how="left")
    for t in (drawn, ex):
        t["volume"] = t["volume"].fillna("")
    rows = []
    for scenario, volume in [("base", ""), *CELLS]:
        case = "undisturbed" if scenario == "base" else f"{NAMES[scenario]}, {volume}"
        x = ex[(ex["scenario"] == scenario) & (ex["volume"] == volume)].set_index("policy")
        y = drawn[(drawn["scenario"] == scenario) & (drawn["volume"] == volume)]
        y = {k: g.set_index("seed").sort_index() for k, g in y.groupby("policy")}
        for measure, (label, scale, digits) in EXACT_MEASURES.items():
            if measure == "aff_on_time" and scenario == "base":
                continue
            for policy in POLICIES.values():
                if policy not in x.index or policy not in y:
                    continue        # a policy without exact runs (SR is not in sweep exact)
                xs, ys = scale * x.loc[policy, measure], scale * y[policy][measure]
                x0, y0 = scale * x.loc["EDD", measure], scale * y["EDD"][measure]
                rows.append({"case": case, "measure": label, "policy": policy,
                             "exact": round(xs, digits + 1),
                             "drawn": fmt(interval(ys), digits),
                             "gap_to_EDD_exact": round(xs - x0, digits + 1),
                             "gap_to_EDD_drawn": fmt(interval(ys - y0), digits),
                             "exact_minus_drawn": fmt(interval(xs - ys), digits)})
    table = pd.DataFrame(rows)
    _write(table, "exact_compare", index=False)
    for label, g in table.groupby("measure", sort=False):
        print(f"\n{label}")
        print(g.drop(columns="measure").to_string(index=False))


# The rolling schedule with a frozen interval F (decisions/rolling_F*.yaml; sweeps
# rolling_F, 50 seeds, and rolling_F_exact, the exact-forecast world) against EDD pull,
# paired by case and seed: drawn against part2, exact against sweep exact. Re-plan and
# append only are reference points from the same tables. Commitment depth: at each commit,
# the committed tours of that picker waiting to start (committed, not started), the new one
# included if it waits; commit to start: from a tour's commit to its start.
ROLLING = {"rolling_F10": "F10", "rolling_F30": "F30", "rolling_F60": "F60"}
ROLLING_MEASURES = {k: EXACT_MEASURES[k] for k in
                    ("aff_on_time", "late_shift", "open_late", "idle_while_waiting_min")}
ROLLING_REFERENCES = ("SUB", "APP")


def rolling_runs(name: str) -> pd.DataFrame:
    """Every run of a rolling sweep with its measures, paired (affected orders) with the
    undisturbed run of the same F and seed; and its commitment depth and waits."""
    raw = runs(name)
    if "seed" not in raw:        # one seed is no axis of the run names (rolling_F_exact)
        raw["seed"] = 0
    frame = cases_of(raw.assign(setting="main"))
    frame["policy"] = raw["decisions"].map(ROLLING).to_numpy()
    base = frame[frame["scenario"] == "base"].set_index(["policy", "seed"])["path"]
    events = {c: request(case) for c, case in sweep(name)["scenario"].items() if c != "base"}
    rows = []
    for row in frame.itertuples():
        measures = {"policy": row.policy, "scenario": row.scenario, "volume": row.volume,
                    "seed": row.seed, **absolute_measures(row.path)}
        if row.scenario != "base":
            event = events[row.scenario + ("_full" if row.volume == "full" else "")]
            measures |= paired(row, base[(row.policy, row.seed)], event,
                               present(SOURCE.roster, event))
        t = pd.read_csv(row.path / "facts" / "tours.csv").dropna(subset=["commit_time"])
        started = t.dropna(subset=["start"])
        wait = (started["start"] - started["commit_time"]) / 60
        same_day = np.floor(started["start"] / DAY) == np.floor(started["commit_time"] / DAY)
        depth = [int(((g["commit_time"] <= c) & ~(g["start"] <= c)).sum())
                 for _, g in t.groupby("picker_id") for c in g["commit_time"]]
        measures |= {"depth_mean": float(np.mean(depth)), "depth_max": int(np.max(depth)),
                     "wait_mean_min": float(wait.mean()),
                     "wait_max_same_day_min": float(wait[same_day].max()),
                     "wait_max_min": float(wait.max()), "overnight": int((~same_day).sum()),
                     "never_started": int(len(t) - len(started))}
        rows.append(measures)
    return pd.DataFrame(rows)


def rolling() -> None:
    """Tables ``rolling_runs`` and ``rolling_exact_runs`` (one row per run), ``rolling_compare``
    (per case, measure and policy: the paired difference to EDD pull, drawn as mean and 95 %
    interval across seeds, exact as the single run) and ``rolling_commitments`` (per F:
    commitment depth, commit to start, overnight and never-started tours)."""
    pd.set_option("display.width", 250)
    drawn_f, exact_f = rolling_runs("rolling_F"), rolling_runs("rolling_F_exact")
    _write(drawn_f, "rolling_runs", index=False)
    _write(exact_f, "rolling_exact_runs", index=False)
    key = ["policy", "scenario", "volume", "seed"]
    a = pd.read_csv(REPORT / "part2_absolute.csv").query("setting == 'main'")
    p = pd.read_csv(REPORT / "part2_paired.csv").query("setting == 'main'")
    drawn = pd.concat([a.merge(p[[*key, "aff_on_time"]], on=key, how="left"), drawn_f])
    exact = pd.concat([pd.read_csv(REPORT / "exact_runs.csv"), exact_f])
    for t in (drawn, exact):
        t["volume"] = t["volume"].fillna("")
    rows = []
    for scenario, volume in [("base", ""), *CELLS]:
        case = "undisturbed" if scenario == "base" else f"{NAMES[scenario]}, {volume}"
        x = exact[(exact["scenario"] == scenario) & (exact["volume"] == volume)]
        x = x.set_index("policy")
        y = drawn[(drawn["scenario"] == scenario) & (drawn["volume"] == volume)]
        y = {k: g.set_index("seed").sort_index() for k, g in y.groupby("policy")}
        for measure, (label, scale, digits) in ROLLING_MEASURES.items():
            if measure == "aff_on_time" and scenario == "base":
                continue
            for policy in (*ROLLING.values(), *ROLLING_REFERENCES):
                d = scale * (y[policy][measure] - y["EDD"][measure])
                rows.append({"case": case, "measure": label, "policy": policy,
                             "EDD_drawn": fmt(interval(scale * y["EDD"][measure]), digits),
                             "minus_EDD_drawn": fmt(interval(d), digits),
                             "EDD_exact": round(scale * x.loc["EDD", measure], digits + 1),
                             "minus_EDD_exact": round(scale * (x.loc[policy, measure]
                                                               - x.loc["EDD", measure]),
                                                      digits + 1)})
    table = pd.DataFrame(rows)
    _write(table, "rolling_compare", index=False)
    for label, g in table.groupby("measure", sort=False):
        print(f"\n{label}")
        print(g.drop(columns="measure").to_string(index=False))
    commitments = drawn_f.groupby("policy").agg(
        depth_mean=("depth_mean", "mean"), depth_max=("depth_max", "max"),
        wait_mean_min=("wait_mean_min", "mean"), wait_max_same_day_min=("wait_max_same_day_min", "max"),
        wait_max_min=("wait_max_min", "max"), overnight_per_run=("overnight", "mean"),
        never_started=("never_started", "sum")).round(2)
    _write(commitments.reset_index(), "rolling_commitments", index=False)
    print("\n" + commitments.to_string())


DEPARTURE = sweep("departure")
REQUEST = request(DEPARTURE["case"]["realistic"])
THU = np.floor(REQUEST / DAY) * DAY
ENVELOPE = THU + NOON
CANDIDATES = ("11:00", "11:15", "11:30", "12:00", "12:30")
DEPARTURE_SETTINGS = {"main": "Request 09:30", "0830": "Request 08:30",
                      "1030": "Request 10:30", "nogaps": "Setups without long gaps"}


def departure_case(name: str) -> tuple[str, str]:
    """(volume, setting) of a case of sweep departure; volume "" for an undisturbed run."""
    volume, _, setting = name.partition("_")
    return ("" if volume == "base" else volume), (setting or "main")


def departure_base(name: str) -> str:
    """The undisturbed case with the same overrides as a case, less its disruption."""
    cases = DEPARTURE["case"]
    own = {k: v for k, v in cases[name].items()
           if k != "variants" and not k.lstrip("+").startswith("source.disruptions")}
    return next(base for base, case in cases.items()
                if departure_case(base)[0] == "" and (case or {}) == own)


def departure_runs() -> pd.DataFrame:
    frame = runs("departure")
    frame[["volume", "setting"]] = [departure_case(c) for c in frame["case"]]
    frame["base"] = frame["case"].map(departure_base)
    requests = {case: request(DEPARTURE["case"][case]) for case in set(frame["case"])
                if departure_case(case)[0]}
    frame["request"] = frame["case"].map(requests)
    return frame


def net_seconds(start: float, end: float, breaks) -> float:
    """Seconds between start and end on Thursday less the planned breaks."""
    lost = sum(max(0.0, min(end, THU + clock(b)) - max(start, THU + clock(a)))
               for a, b in breaks)
    return max(0.0, end - start - lost)


def readiness(row, base: Path) -> dict:
    orders = pd.read_csv(row.path / "facts" / "orders.csv").set_index("order_id")
    reference = pd.read_csv(base / "facts" / "orders.csv").set_index("order_id")
    affected, unaffected = orders[orders["affected"]], orders[~orders["affected"]]
    # The request re-dates the group's orders not yet picked; one picked before it keeps
    # its deadline and is ready.
    due = float(affected["due_date"].min())
    assert (affected.loc[affected["due_date"] != due, "completion"] <= row.request).all()
    done = affected["completion"].fillna(np.inf)
    thursday = unaffected["due_date"].between(THU, THU + DAY)
    open_ = unaffected[thursday & (unaffected["tour_start"].isna()
                                   | (unaffected["tour_start"] >= row.request))]
    competing = open_.loc[open_["due_date"] > due, "due_date"]
    # The other Thursday orders, shift-bounded as in Part II (``shift_bounded``): late only
    # for a deadline within the shift, minutes stopped at the shift end; an order due after
    # the shift end and open at the end of Thursday is handed over to the late shift.
    s = shift_bounded(unaffected[thursday])
    r = shift_bounded(reference.loc[s.index])
    return {"affected": len(affected), "ready_s": float(done.max()),
            "picked_before": int((done <= row.request).sum()),
            "done": done.to_numpy(),
            "limit_s": float(competing.min()) if len(competing) else np.inf,
            "competing_open": len(open_[open_["due_date"] <= ENVELOPE]),
            "extra_late_thu": int(s["late"].sum() - r["late"].sum()),
            "extra_late_thu_inside": int(s["late"][s["inside"]].sum()
                                         - r["late"][r["inside"]].sum()),
            "extra_tard_min_shift": float(s["tard_min"].sum() - r["tard_min"].sum()),
            "extra_handed_over_thu": int(s["handed_over"].sum() - r["handed_over"].sum()),
            "base_late_thu": int(r["late"].sum()),
            "base_handed_over_thu": int(r["handed_over"].sum())}


def check_shared_history(frame: pd.DataFrame, paths: dict) -> None:
    """Every disrupted run commits the same tours, at the same times and to the same
    pickers, as its undisturbed run before the request."""
    columns = ["tour_id", "picker_id", "commit_time", "start", "end", "order_ids"]
    for row in frame.itertuples():
        a, b = (pd.read_csv(p / "facts" / "tours.csv") for p in (row.path, paths[row.base_key]))
        a, b = ((t.loc[t["commit_time"] < row.request, columns].sort_values("tour_id")
                 .reset_index(drop=True)) for t in (a, b))
        pd.testing.assert_frame_equal(a, b)


def capacity_check(frame: pd.DataFrame, paths: dict) -> pd.DataFrame:
    """The deterministic workload-versus-capacity check at the request, per run and
    candidate departure."""
    bases = {key: path for key, path in paths.items() if departure_case(key[0])[0] == ""}
    expected = {}
    for base in {b for b, _ in bases}:
        tours = pd.concat(pd.read_csv(p / "facts" / "tours.csv").query("status == 'done'")
                          for (b, _), p in bases.items() if b == base)
        expected[base] = tours.assign(dur=tours["end"] - tours["start"]).groupby(
            tours["order_ids"].astype(str))["dur"].mean()
    configs = {case: source_config(DEPARTURE["case"][case]) for case in set(frame["case"])}
    rows = []
    for row in frame.itertuples():
        cfg = configs[row.case]
        pickers, breaks = present(cfg.roster, row.request), cfg.roster.breaks
        exp = expected[row.base]
        t = pd.read_csv(paths[row.base_key] / "facts" / "tours.csv").query("status == 'done'")
        o = pd.read_csv(row.path / "facts" / "orders.csv")
        running = t[(t["start"] < row.request) & (t["end"] > row.request)]
        remainder = (running["order_ids"].astype(str).map(exp)
                     - (row.request - running["start"])).clip(lower=0).sum()
        open_ = o[(o["tour_start"].isna() | (o["tour_start"] >= row.request))
                  & (o["due_date"] < THU + DAY)]
        open_ = open_.assign(exp=open_["order_id"].astype(str).map(exp))
        group = open_.loc[open_["affected"], "exp"].sum()
        for departure in CANDIDATES:
            h, m = map(int, departure.split(":"))
            deadline = THU + h * 3600 + m * 60 - STAGING
            # EDD does the unstarted work due before the deadline first; work due at the
            # same deadline ties with the group.
            ahead = open_.loc[~open_["affected"] & (open_["due_date"] <= deadline), "exp"].sum()
            work = remainder + ahead + group
            capacity = pickers * net_seconds(row.request, deadline, breaks)
            # The earliest time the work fits, breaks counted.
            grid = row.request + np.arange(0, 6 * 3600, 60.0)
            fits = [g for g in grid if pickers * net_seconds(row.request, g, breaks) >= work]
            rows.append({"case": row.case, "seed": row.seed, "departure": departure,
                         "pickers": pickers, "work_h": work / 3600, "capacity_h": capacity / 3600,
                         "est_ready_h": ((fits[0] if fits else np.nan) - THU) / 3600,
                         "feasible": bool(work <= capacity)})
    return pd.DataFrame(rows)


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    low = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    high = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(low), float(high)


def quantile_ci(x: np.ndarray, q: float) -> tuple[float, float, float]:
    """Sample quantile with a distribution-free 95 % interval from order statistics."""
    x = np.sort(x)
    n = len(x)
    lo, hi = int(stats.binom.ppf(0.025, n, q)), int(stats.binom.ppf(0.975, n, q))
    return float(np.quantile(x, q)), float(x[max(lo - 1, 0)]), float(x[min(hi, n - 1)])


def departure() -> None:
    pd.set_option("display.width", 200)
    frame = departure_runs()
    paths = {(r.case, r.seed): r.path for r in frame.itertuples()}
    frame = frame[frame["volume"] != ""].reset_index(drop=True)
    frame["base_key"] = list(zip(frame["base"], frame["seed"]))
    check_shared_history(frame, paths)
    print("shared history before the request: identical to the undisturbed run")
    frame = pd.concat([frame, pd.DataFrame([readiness(r, paths[r.base_key])
                                            for r in frame.itertuples()])], axis=1)
    check = capacity_check(frame, paths)
    rows, ready_rows = [], []
    for (setting, volume), g in frame.groupby(["setting", "volume"]):
        ready = (g["ready_s"].to_numpy() - THU) / 3600
        # The estimate for the run's own deadline (the 11:00 departure of the variants).
        est = check[check["case"].isin(g["case"]) & (check["departure"] == CANDIDATES[0])][
            "est_ready_h"]
        q10, q50, q90 = (quantile_ci(ready, q) for q in (0.1, 0.5, 0.9))
        ready_rows.append({
            "setting": DEPARTURE_SETTINGS[setting], "volume": NAMES[volume], "n": len(g),
            "affected": int(g["affected"].iloc[0]),
            "picked_before_mean": g["picked_before"].mean(),
            "request": pd.Timestamp(EPOCH + pd.Timedelta(seconds=g["request"].iloc[0])
                                    ).strftime("%H:%M"),
            "ready_min": ready.min(), "ready_p10": q10[0], "ready_p50": q50[0],
            "ready_p50_low": q50[1], "ready_p50_high": q50[2], "ready_p90": q90[0],
            "ready_p90_low": q90[1], "ready_p90_high": q90[2], "ready_max": ready.max(),
            "check_est_ready": est.mean(),
            "limit": ((g["limit_s"].min() - THU) / 3600),
            "competing_open_mean": g["competing_open"].mean(),
            "base_late_thu_mean": g["base_late_thu"].mean(),
            "extra_late_thu_mean": g["extra_late_thu"].mean(),
            "extra_late_thu_max": g["extra_late_thu"].max(),
            "extra_late_thu_inside_mean": g["extra_late_thu_inside"].mean(),
            "share_seeds_extra_late": (g["extra_late_thu"] > 0).mean(),
            "extra_tard_min_shift_mean": g["extra_tard_min_shift"].mean(),
            "base_handed_over_thu_mean": g["base_handed_over_thu"].mean(),
            "extra_handed_over_thu_mean": g["extra_handed_over_thu"].mean(),
            "extra_handed_over_thu_max": g["extra_handed_over_thu"].max()})
        for departure in CANDIDATES:
            h, m = map(int, departure.split(":"))
            deadline = THU + h * 3600 + m * 60 - STAGING
            covered = g[deadline < g["limit_s"]]
            c = check[check["case"].isin(covered["case"]) & (check["departure"] == departure)
                      ].set_index("seed").loc[covered["seed"]]
            on_time = (covered["ready_s"] <= deadline).to_numpy()
            k, n = int(on_time.sum()), len(covered)
            low, high = clopper_pearson(k, n) if n else (np.nan, np.nan)
            orders = [float((d <= deadline).mean()) for d in covered["done"]]
            rows.append({"setting": DEPARTURE_SETTINGS[setting], "volume": NAMES[volume],
                         "departure": departure, "n": n, "on_time": k,
                         "p": k / n if n else np.nan, "p_low": low, "p_high": high,
                         "order_on_time": np.mean(orders) if n else np.nan,
                         "order_on_time_min": min(orders) if n else np.nan,
                         "wait_min_mean": ((covered["ready_s"] - deadline).clip(lower=0)
                                           / 60).mean(),
                         "wait_min_max": ((covered["ready_s"] - deadline).clip(lower=0)
                                          / 60).max(),
                         "check_feasible_share": c["feasible"].mean() if n else np.nan,
                         "agreement": (c["feasible"].to_numpy() == on_time).mean()
                         if n else np.nan})
    table, ready_table = pd.DataFrame(rows), pd.DataFrame(ready_rows)
    _write(table, "departure", index=False)
    _write(ready_table, "departure_ready", index=False)
    _write(check, "departure_capacity_check", index=False)
    print(ready_table.round(2).to_string(index=False))
    print(table.round(3).to_string(index=False))
    departure_figure(frame)


def departure_figure(frame: pd.DataFrame) -> None:
    """Share of runs in which the whole request is ready for a departure, per setting;
    each curve ends at the earliest deadline of competing open work."""
    plt = _plt()
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "legend.fontsize": 8})
    styles = {"main": (BLUE, "-", 2.0), "0830": (GREEN, "--", 1.4),
              "1030": (ORANGE, "--", 1.4), "nogaps": (GREY, ":", 1.6)}
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    x = np.arange(10.0, 13.01, 1 / 60)          # departure, hours of Thursday
    for ax, volume in zip(axes, ("realistic", "full")):
        for setting, (colour, ls, lw) in styles.items():
            g = frame[(frame["volume"] == volume) & (frame["setting"] == setting)]
            if g.empty:
                continue
            ready = (g["ready_s"].to_numpy() - THU) / 3600
            limit = (g["limit_s"].min() - THU) / 3600 + STAGING / 3600
            share = np.array([(ready <= d - STAGING / 3600).mean() for d in x])
            keep = x < limit
            ax.plot(x[keep], 100 * share[keep], color=colour, ls=ls, lw=lw,
                    label=DEPARTURE_SETTINGS[setting], drawstyle="steps-post")
        g = frame[(frame["volume"] == volume) & (frame["setting"] == "main")]
        for departure in CANDIDATES:
            h, m = map(int, departure.split(":"))
            d = h + m / 60
            k = int(((g["ready_s"] - THU) / 3600 <= d - STAGING / 3600).sum())
            low, high = clopper_pearson(k, len(g))
            p = k / len(g)
            ax.errorbar([d], [100 * p], yerr=[[100 * (p - low)], [100 * (high - p)]],
                        color=BLUE, marker="o", ms=4, capsize=2.5, lw=1.2)
        ax.set_title(NAMES[volume].capitalize())
        ax.set_xticks([10, 11, 12, 13], ["10:00", "11:00", "12:00", "13:00"])
        ax.set_xlabel("Requested departure")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("Whole request ready (% of runs)")
    axes[1].legend(loc="upper left", frameon=False)
    figure.tight_layout()
    _save(plt, figure, "final_part3")


if __name__ == "__main__":
    # ``tradeoff:<sweep>`` reads another sweep with the cases of part2 (default: part2).
    parts = {"validation": validation, "part2": part2, "departure": departure, "exact": exact,
             "rolling": rolling, "push": push, "push_sensitivity": push_sensitivity,
             "tradeoff": tradeoff, "tradeoff_deadline": tradeoff_deadline,
             "rolling_f0_check": rolling_f0_check, "policy_kpis": policy_kpis}
    chosen = sys.argv[1:] or ["all"]
    for name in (parts if chosen == ["all"] else chosen):
        name, _, arg = name.partition(":")
        parts[name](*([arg] if arg else []))
