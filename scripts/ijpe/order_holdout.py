"""Out-of-sample test of the IJPE execution-time model on within-order confirmation intervals.

Metric, the same on both sides: the time from an order's first pick confirmation to its last.

- WMS: last ``ENDE_ZEIT`` minus first ``ENDE_ZEIT`` of the order's lines. ``BEGINN_ZEIT``
  is not used: it repeats the previous confirmation and is not a physical start.
- CASIM: last ``pick_end`` minus first ``pick_end`` of the order (``facts/picks.csv``).

Both exclude the tour setup, the walk to the first line and the first line's own time. The
interval holds the walks between lines and the times of lines 2 to n. In CASIM a tour holds
one order and is never interrupted (breaks are taken between tours), so the CASIM interval
is uninterrupted. The WMS interval is elapsed time and may hold an interruption; it is kept
as recorded.

Held out (leave one day out): each day is run with the line pools, setup pool, break draws
and order-factor spread fitted on the other five days (``scripts/ijpe/fit_non_picking.py``).
The run takes from the held-out day only the orders, their lines, quantities and recorded
pick locations, routes each order with U-shape (the warehouse's rule, not the recorded
sequence) and draws every line time from the training pools. No held-out time enters:
recorded stops are replaced by the drawn breaks, and the recorded presence moves only tour
starts, not times inside a tour. Fits:

- ``heldout``: ``data/non_picking/<day>.json``, the fit of the model in use;
- ``corrected``: ``data/non_picking_without_first_lines/<day>.json``, the same fit without
  an order's first-line samples (``fit_non_picking --without-first-lines``), whose recorded
  start repeats the previous confirmation;
- ``insample``: ``data/non_picking/week.json``, fitted on all six days (reference only).

Eligible orders (objective data-quality rules, all from the export):

1. at least two modelled lines and a positive interval;
2. no line with ``ENDE_ZEIT`` before ``BEGINN_ZEIT``;
3. no record of the same login, other than the order's own modelled lines, confirmed
   strictly inside the order's interval: no interleaved order, no line of the same order
   that the model leaves out (lines without a pick node), no record outside the cohort.

Point prediction: the median of an order's replications. Predictive intervals: the 10-90 %
and 5-95 % quantiles of its replications. Replications are not observations: every error
and coverage is counted per order. ``long_gap`` (a gap of at least 600 s between two
consecutive confirmations of the order, the fit's break threshold) is read from the
observed WMS record after the fact: a diagnostic split, never a model input.

    uv run python -m scripts.ijpe.order_holdout [--run]

Aggregates go to ``outputs/order_holdout/`` (ignored), figures to
``docs/ijpe/figures/execution_time_*.{png,pdf}``.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scenarios.ijpe.source import STUDY_DAYS, day_lines
from scripts.ijpe import CACHE, OUTPUTS, SCENARIO
from scripts.ijpe.fit_non_picking import calibrated_source
from scripts.ijpe.wms_export import lines as export_lines

DIRECTORY = OUTPUTS / "order_holdout"
FIGURES = SCENARIO.parents[1] / "docs" / "ijpe" / "figures"
BASE = ["variants=calibrated", "source.presence=arrival", "source.non_picking=fitted"]
FITS = {"heldout": [], "insample": ["source.fit=non_picking/week.json"],
        "corrected": ["source.fit=non_picking_without_first_lines/{day}.json"]}
SEEDS = {"heldout": range(40), "insample": range(40), "corrected": range(40)}
WORKERS = 8
SIZE_EDGES = (2, 11, 31, 61, np.inf)
SIZE_LABELS = ("2-10", "11-30", "31-60", "61+")
GAP_S = 600.0       # the fit's break-detection threshold (BREAK_MIN_S), for disclosure only
DAY_LABEL = dict(zip(STUDY_DAYS, ("Sat 11 Apr", "Mon 13 Apr", "Tue 14 Apr", "Wed 15 Apr",
                                  "Thu 16 Apr", "Fri 17 Apr")))
INK, MUTED, GRID, MODEL = "#0b0b0b", "#52514e", "#d9d8d4", "#2a78d6"


def run_dir(fit: str, seed: int, day: str):
    return DIRECTORY / "runs" / fit / f"seed{seed:02d}" / day


def run_one(fit: str, seed: int, day: str) -> None:
    out = run_dir(fit, seed, day)
    if (out / "facts" / "picks.csv").exists():
        return
    subprocess.run([sys.executable, "-m", "casim", "run", str(SCENARIO), *BASE,
                    *(o.format(day=day) for o in FITS[fit]),
                    f"source.seed={seed}", f"source.day={day}", "--output-dir", str(out)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_all() -> None:
    jobs = [(fit, seed, day) for fit in FITS for seed in SEEDS[fit] for day in STUDY_DAYS]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda job: run_one(*job), jobs))


def observed(day: str, export: pd.DataFrame) -> pd.DataFrame:
    """Per order of the day's cohort: the WMS interval, its lines, eligibility and the
    recorded walk between consecutive confirmations."""
    lines, _ = day_lines(day)
    login = export[export["picker"].isin(set(lines["picker"]))]
    source = calibrated_source(day)
    network = source.replay.layout.layout_network
    matrix = network.distance_matrix
    index = {node: i for i, node in enumerate(matrix.index)}
    distance = matrix.to_numpy()
    rows = []
    for order, own in lines.groupby("order"):
        own = own.sort_values(["end", "row"])
        first, last = own["end"].min(), own["end"].max()
        others = login[(login["picker"] == own["picker"].iloc[0])
                       & ~login["row"].isin(own["row"])]
        inside = ((others["end"] > first) & (others["end"] < last)).sum()
        gaps = own["end"].diff().dt.total_seconds().dropna()
        nodes = list(own["node"])
        walk_mm = sum(distance[index[a], index[b]] for a, b in zip(nodes, nodes[1:]))
        rows.append({
            "day": day, "order": int(order), "lines": len(own),
            "wms_s": (last - first).total_seconds(),
            "reversed": bool((own["end"] < own["start"]).any()),
            "interleaved": int(inside),
            "long_gap": bool((gaps >= GAP_S).any()),
            "recorded_walk_m": walk_mm / 1000})
    frame = pd.DataFrame(rows)
    frame["eligible"] = ((frame["lines"] >= 2) & (frame["wms_s"] > 0) & ~frame["reversed"]
                         & (frame["interleaved"] == 0))
    return frame


def simulated(fit: str, day: str) -> tuple[pd.DataFrame, pd.Series]:
    """Per order and seed the CASIM interval, and per order its U-shape walk inside it."""
    intervals, walk = [], None
    for seed in SEEDS[fit]:
        picks = pd.read_csv(run_dir(fit, seed, day) / "facts" / "picks.csv")
        span = picks.groupby("order_id")["pick_end"].agg(lambda s: s.max() - s.min())
        intervals.append(span.rename(seed))
        if walk is None:
            ordered = picks.sort_values(["order_id", "pick_end"])
            inner = ordered[ordered.duplicated("order_id")]
            walk = inner.groupby("order_id")["walk_distance"].sum() / 1000
    return pd.concat(intervals, axis=1), walk


def evaluate(frame: pd.DataFrame, draws: pd.DataFrame) -> dict:
    obs = frame["wms_s"].to_numpy() / 60
    sim = draws.loc[frame["order"]].to_numpy() / 60
    point = np.median(sim, axis=1)
    error = point - obs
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


def plot_main(cohort: pd.DataFrame, draws: pd.DataFrame, rows: pd.DataFrame, name: str) -> None:
    """(a) pooled observed against pooled held-out predictive distribution; (b) per-order
    error of the point prediction, all orders and split by an observed long gap."""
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
              whis=(5, 95),
              showfliers=False, widths=0.5, medianprops={"color": INK},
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
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURES / f"{name}.{suffix}")
    plt.close(figure)


def plot_days(cohort: pd.DataFrame, draws: dict[str, pd.DataFrame], name: str) -> None:
    """Supplementary: observed and held-out predicted distribution per day."""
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
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURES / f"{name}.{suffix}")
    plt.close(figure)


def main() -> None:
    if "--run" in sys.argv:
        run_all()
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "savefig.dpi": 200})
    export = export_lines(CACHE)[["row", "picker", "start", "end"]].copy()
    export["picker"] = export["picker"].astype(str)
    every = pd.concat([observed(day, export) for day in STUDY_DAYS])
    cohort = every[every["eligible"]]
    results, routes, draws = [], [], {}
    for fit in FITS:
        draws[fit] = {}
        for day in STUDY_DAYS:
            mine = cohort[cohort["day"] == day]
            draws[fit][day], walk = simulated(fit, day)
            results += breakdown(fit, day, mine, draws[fit][day])
            if fit == "heldout":
                routes.append(pd.DataFrame({"lines": mine["lines"].to_numpy(),
                                            "recorded_m": mine["recorded_walk_m"].to_numpy(),
                                            "ushape_m": walk.loc[mine["order"]].to_numpy()}))
        results += breakdown(fit, "pooled", cohort, pd.concat(draws[fit].values()))
    table = pd.DataFrame(results)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    table.to_csv(DIRECTORY / "results.csv", index=False)
    every["zero_interval"] = (every["lines"] >= 2) & (every["wms_s"] <= 0)
    eligibility = every.groupby("day").agg(
        orders=("order", "size"), one_line=("lines", lambda s: int((s < 2).sum())),
        zero_interval=("zero_interval", "sum"),
        reversed=("reversed", "sum"), interleaved=("interleaved", lambda s: int((s > 0).sum())),
        eligible=("eligible", "sum"))
    eligibility.loc["all"] = eligibility.sum()
    eligibility.to_csv(DIRECTORY / "eligibility.csv")
    route = pd.concat(routes)
    route["diff_s"] = (route["ushape_m"] - route["recorded_m"]) / 2.306
    pd.set_option("display.width", 250)
    print(eligibility.to_string())
    pooled = table[table["day"] == "pooled"].set_index(["fit", "group"])
    print(pooled.round(2).to_string())
    print(table[(table["group"] == "all") & (table["day"] != "pooled")].round(2).to_string())
    print(f"route inside the interval: recorded {route['recorded_m'].mean():.1f} m, U-shape "
          f"{route['ushape_m'].mean():.1f} m, mean {route['diff_s'].mean():.1f} s, median "
          f"{route['diff_s'].median():.1f} s")
    for fit in ("heldout", "corrected"):
        plot_main(cohort, pd.concat(draws[fit].values()), pooled.loc[fit],
                  f"execution_time_{fit}")
        plot_days(cohort, draws[fit], f"execution_time_days_{fit}")


if __name__ == "__main__":
    main()
