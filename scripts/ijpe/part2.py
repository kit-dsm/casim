"""Part II of the IJPE revision: disruptions under four policies, paired (P4.2, P4.4, P4.5).

Every run is a plain ``casim run`` of ``scenarios/ijpe_week``. Grid: the
undisturbed week and S1, S2, S3, S4, S2+S4 at the realistic (V1) and severe
(V5) volume; policies ``edd`` (pull, the practical reference), ``submitted``
(re-plan unstarted at the disruption), ``append_only`` and ``no_reaction``;
process-time seeds 0 to 9. Sensitivity (P4.5): the undisturbed week and S2 V5
for ``edd`` and ``submitted`` with walk speed and realized line time at +-10 %,
two pickers fewer per day, and deadlines without the 30 minutes of staging.

Every disrupted run is paired with the undisturbed run of the same policy,
seed and sensitivity: Delta J = J(policy, scenario) - J(policy, baseline).
Inside the validity envelope (P1.7) are orders whose deadline lies at or
before 12:00 of its day; later deadlines and carry-over are exploratory.

Outputs (ignored): ``scenarios/ijpe_week/outputs/part2/<run>/`` and
``runs.csv``, ``paired.csv``, ``summary.csv`` there. Committed figures go to
``docs/ijpe/figures/`` and hold aggregates only.

    python -m scripts.ijpe.part2 run --workers 8
    python -m scripts.ijpe.part2 run --grid sensitivity --workers 8
    python -m scripts.ijpe.part2 analyze
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from casim.run import compose_scenario, run

SCENARIO = Path("scenarios/ijpe_week")
OUT = SCENARIO / "outputs" / "part2"
DAY = 86400.0
NOON = 12 * 3600.0
POLICIES = {"EDD": "edd", "SUB": "submitted", "APP": "append_only", "NOR": "no_reaction",
            "ROL": "rolling"}
CORE = ["EDD", "SUB", "APP", "NOR"]   # the policies of the main grid
D = "source.disruptions"
SCENARIOS = {
    "base": ([], []),
    "S1": (["variants=scenario1"], [f"{D}.scenario1.orders.list=S1_v5_fixed"]),
    "S2": (["variants=scenario2"], [f"{D}.scenario2.orders.list=S2_v5_fixed"]),
    "S3": (["variants=scenario3"], [f"{D}.scenario3.template=S3_v5_fixed"]),
    "S4": (["variants=scenario4"], [f"{D}.scenario4.orders.list=S4_v5_fixed"]),
    "S24": (["variants=scenario2_4"], [f"{D}.scenario2.orders.list=S2_v5_fixed",
                                       f"{D}.scenario4.orders.list=S4_v5_fixed"]),
}
# Request time of each disruption (seconds from 11 April) and its day.
EVENTS = {"S1": 2 * DAY + 7.5 * 3600, "S2": 5 * DAY + 9.5 * 3600,
          "S3": 4 * DAY + 8.5 * 3600, "S4": 4 * DAY + 6.5 * 3600,
          "S24": 5 * DAY + 9.5 * 3600}
ROSTER = [21, 17, 16, 19, 15, 7]   # staffing L, the default of scenarios/ijpe_week
SENSITIVITY = {
    "main": [],
    "speed-10": ["source.pickers.speed=2075.4"],
    "speed+10": ["source.pickers.speed=2536.6"],
    "line-10": ["source.times.line_scale=0.9"],
    "line+10": ["source.times.line_scale=1.1"],
    "staff-2": [f"source.roster.pickers=[{','.join(str(n - 2) for n in ROSTER)}]"],
    "nostage": ["source.due_dates.staging_minutes=0"],
}
SEEDS = range(10)


def name(policy, scenario, volume, sens, seed) -> str:
    return f"{sens}__{policy}__{scenario}{volume}__s{seed}"


def overrides(policy, scenario, volume, sens, seed) -> list[str]:
    base, severe = SCENARIOS[scenario]
    extra = list(SENSITIVITY[sens])
    if sens == "nostage" and scenario == "S2":
        extra.append(f"{D}.scenario2.due='2026-04-16 11:00'")   # departure itself
    return [f"decisions={POLICIES[policy]}", *base, *(severe if volume == "V5" else []),
            *extra, f"source.times.seed={seed}"]


def tasks(grid: str, seeds=SEEDS) -> list[tuple]:
    if grid == "main":
        cells = [("base", "")] + [(s, v) for s in SCENARIOS if s != "base" for v in ("V1", "V5")]
        return [(p, s, v, "main", seed) for s, v in cells for p in CORE for seed in seeds]
    if grid == "rolling":   # Rev2's rolling commitment, n = 1: nominal cells and S2 severe
        cells = [("base", "")] + [(s, "V1") for s in SCENARIOS if s != "base"] + [("S2", "V5")]
        return [("ROL", s, v, "main", seed) for s, v in cells for seed in seeds]
    if grid == "nominal":   # the P4.5 sensitivities on S2 at the nominal volume
        return [(p, "S2", "V1", sens, seed) for sens in SENSITIVITY if sens != "main"
                for p in ("EDD", "SUB") for seed in seeds]
    return [(p, s, v, sens, seed) for sens in SENSITIVITY if sens != "main"
            for s, v in (("base", ""), ("S2", "V5")) for p in ("EDD", "SUB") for seed in seeds]


def run_case(task: tuple) -> dict:
    out = (OUT / name(*task)).resolve()
    if (out / "facts" / "orders.csv").exists() and (out / "wall.json").exists():
        return json.loads((out / "wall.json").read_text())
    started = time.perf_counter()
    run(compose_scenario(SCENARIO, overrides(*task), out))
    row = dict(zip(("policy", "scenario", "volume", "sens", "seed"), task),
               wall_s=time.perf_counter() - started)
    (out / "wall.json").write_text(json.dumps(row))
    return row


def decision_stats(out: Path, event: float | None) -> dict:
    log = json.loads((out / "decisions.json").read_text())["decision_log"]
    frame = pd.DataFrame(log)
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


def orders_of(out: Path) -> pd.DataFrame:
    orders = pd.read_csv(out / "facts" / "orders.csv").set_index("order_id")
    end = orders["completion"].max()
    orders["done"] = orders["completion"].fillna(end)
    orders["tard_min"] = (orders["done"] - orders["due_date"]).clip(lower=0) / 60
    orders["inside"] = (orders["due_date"] % DAY) <= NOON
    return orders


def paired(row: pd.Series) -> dict:
    out = OUT / name(row.policy, row.scenario, row.volume, row.sens, row.seed)
    ref = OUT / name(row.policy, "base", "", row.sens, row.seed)
    s, b = orders_of(out), orders_of(ref)
    affected = s[s["affected"]]
    unaff = s[~s["affected"]]
    ub = b.loc[unaff.index]
    in_s = s[s["inside"]]
    tard_b = b["tard_min"].reindex(in_s.index).fillna(0.0)   # injected orders: 0
    event = EVENTS[row.scenario]
    tours, tours_b = (pd.read_csv(p / "facts" / "tours.csv").query("status == 'done'")
                      for p in (out, ref))
    start = tours.set_index("order_ids")["start"]
    start_b = tours_b.set_index("order_ids")["start"]
    common = start.index.intersection(start_b.index)
    after = (start_b.loc[common] >= event) | (start.loc[common] >= event)
    moved = (start.loc[common] - start_b.loc[common]).abs() > 60
    day = np.floor(event / DAY) * DAY
    present = ROSTER[[0, 2, 3, 4, 5, 6].index(int(day // DAY))]
    window = (event, event + 2 * 3600)
    busy = (tours["end"].clip(*window) - tours["start"].clip(*window)).clip(lower=0).sum()
    return {
        "affected": len(affected),
        "aff_on_time": float((affected["done"] <= affected["due_date"]).mean()),
        "aff_late": int((affected["done"] > affected["due_date"]).sum()),
        "aff_tard_min": float(affected["tard_min"].sum()),
        "aff_max_late_min": float(affected["tard_min"].max()),
        "d_unaff_late_in": int((unaff["tard_min"] > 0)[unaff["inside"]].sum()
                               - (ub["tard_min"] > 0)[unaff["inside"]].sum()),
        "d_unaff_tard_in": float(unaff["tard_min"][unaff["inside"]].sum()
                                 - ub["tard_min"][unaff["inside"]].sum()),
        "d_unaff_late_out": int((unaff["tard_min"] > 0)[~unaff["inside"]].sum()
                                - (ub["tard_min"] > 0)[~unaff["inside"]].sum()),
        "d_unaff_tard_out": float(unaff["tard_min"][~unaff["inside"]].sum()
                                  - ub["tard_min"][~unaff["inside"]].sum()),
        "dJ_in": float(in_s["tard_min"].sum() - tard_b.sum()),
        "base_late_all": int((b["tard_min"] > 0).sum()),
        "base_late_in": int(((b["tard_min"] > 0) & b["inside"]).sum()),
        "tours_moved_after_event": int((moved & after).sum()),
        "idle_share_2h": 1 - busy / (present * 2 * 3600),
        **decision_stats(out, event),
    }


def summarize(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    metrics = ["aff_on_time", "aff_late", "aff_tard_min", "aff_max_late_min",
               "d_unaff_late_in", "d_unaff_tard_in", "d_unaff_late_out", "d_unaff_tard_out",
               "dJ_in", "tours_moved_after_event", "idle_share_2h", "at_event_changed_tours",
               "at_event_commits", "solve_s", "wall_s"]
    agg = frame.groupby(keys)[metrics].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def analyze() -> None:
    runs = pd.read_csv(OUT / "runs.csv").fillna({"volume": ""})
    disrupted = runs[runs["scenario"] != "base"].copy()
    rows = [paired(row) for row in disrupted.itertuples(index=False)]
    frame = pd.concat([disrupted.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    frame.to_csv(OUT / "paired.csv", index=False)
    summarize(frame, ["sens", "scenario", "volume", "policy"]).to_csv(
        OUT / "summary.csv", index=False)
    base = runs[runs["scenario"] == "base"].copy()
    base_rows = []
    for row in base.itertuples(index=False):
        out = OUT / name(row.policy, "base", "", row.sens, row.seed)
        orders = orders_of(out)
        base_rows.append({"late_all": int((orders["tard_min"] > 0).sum()),
                          "late_in": int(((orders["tard_min"] > 0) & orders["inside"]).sum()),
                          "tard_in_min": float(orders["tard_min"][orders["inside"]].sum()),
                          "open_or_carried": int((np.floor(orders["done"] / DAY)
                                                  > np.floor(orders["due_date"] / DAY)).sum()),
                          **decision_stats(out, None)})
    pd.concat([base.reset_index(drop=True), pd.DataFrame(base_rows)], axis=1).to_csv(
        OUT / "baselines.csv", index=False)
    absolute(runs).to_csv(OUT / "absolute.csv", index=False)
    combined().to_csv(OUT / "combined.csv", index=False)
    sequences().to_csv(OUT / "sequences.csv", index=False)
    print(f"wrote {OUT / 'paired.csv'}, summary.csv, baselines.csv, absolute.csv, "
          "combined.csv, sequences.csv")


def absolute(runs: pd.DataFrame) -> pd.DataFrame:
    """Per run: tardiness and late orders inside the envelope, and tardiness of all orders."""
    rows = []
    for row in runs.itertuples(index=False):
        o = orders_of(OUT / name(row.policy, row.scenario, row.volume, row.sens, row.seed))
        inside = o["tard_min"][o["inside"]]
        rows.append({**row._asdict(), "J_in": float(inside.sum()),
                     "late_in": int((inside > 0).sum()), "J_all": float(o["tard_min"].sum())})
    return pd.DataFrame(rows)


def combined() -> pd.DataFrame:
    """S2+S4 (P4.4): the S2 and S4 orders and Wednesday and Thursday inside the envelope,
    for the baseline, S2, S4 and S2+S4 of each policy, volume and seed (main grid)."""
    rows = []
    for policy in CORE:
        for volume in ("V1", "V5"):
            for seed in SEEDS:
                runs = {"base": orders_of(OUT / name(policy, "base", "", "main", seed))}
                runs |= {s: orders_of(OUT / name(policy, s, volume, "main", seed))
                         for s in ("S2", "S4", "S24")}
                sets = {k: runs[k].index[runs[k]["affected"]] for k in ("S2", "S4")}
                for scenario, o in runs.items():
                    day = np.floor(o["due_date"] / DAY)
                    row = {"policy": policy, "volume": volume, "seed": seed,
                           "scenario": scenario}
                    for key, ids in sets.items():
                        x = o["tard_min"].reindex(ids)   # S4 orders: due on Thursday in base
                        row[f"{key}_on_time"] = float((x <= 0).mean())
                        row[f"{key}_tard"] = float(x.sum())
                    for label, d in (("wed", 4), ("thu", 5)):
                        x = o["tard_min"][(day == d) & o["inside"]]
                        row[f"{label}_in_tard"], row[f"{label}_in_late"] = (
                            float(x.sum()), int((x > 0).sum()))
                        x = o["tard_min"][(day == d) & ~o["inside"]]
                        row[f"{label}_out_tard"], row[f"{label}_out_late"] = (
                            float(x.sum()), int((x > 0).sum()))
                    rows.append(row)
    return pd.DataFrame(rows)


def sequences() -> pd.DataFrame:
    """Do the executed sequences differ? Orders started after the event on its day under two
    policies: rank correlation of their tour starts and the share on the same picker."""
    rows = []
    for scenario, volume in (("base", ""), ("S1", "V5"), ("S2", "V1"), ("S2", "V5"),
                             ("S3", "V5"), ("S4", "V5"), ("S24", "V5")):
        event = EVENTS.get(scenario, EVENTS["S2"])
        end = (np.floor(event / DAY) + 1) * DAY
        for seed in SEEDS:
            o = {p: pd.read_csv(OUT / name(p, scenario, volume, "main", seed) / "facts"
                                / "orders.csv").set_index("order_id") for p in CORE}
            for a, b in (("EDD", "SUB"), ("SUB", "APP"), ("SUB", "NOR")):
                x, y = o[a], o[b]
                both = x.index.intersection(y.index)
                x, y = x.loc[both], y.loc[both]
                keep = x["tour_start"].between(event, end) & y["tour_start"].between(event, end)
                x, y = x[keep], y[keep]
                rows.append({"scenario": scenario, "volume": volume, "seed": seed,
                             "pair": f"{a}-{b}", "orders": int(keep.sum()),
                             "rank_corr": float(x["tour_start"].rank().corr(
                                 y["tour_start"].rank())),
                             "same_picker": float((x["picker_id"] == y["picker_id"]).mean())})
    return pd.DataFrame(rows)


FIGURES = Path("docs/ijpe/figures")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
STYLE = {"EDD": ("#2a78d6", "o", "EDD pull"), "SUB": ("#eb6834", "s", "Re-plan unstarted"),
         "APP": ("#1baf7a", "^", "Append only"), "NOR": ("#eda100", "D", "No reaction")}
LABEL = {"S1": "S1", "S2": "S2", "S3": "S3", "S4": "S4", "S24": "S2+S4"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False,
                         "savefig.bbox": "tight", "savefig.dpi": 200})
    return plt


def _save(plt, figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(FIGURES / f"{stem}.{suffix}")
    plt.close(figure)


def _dots(axis, x, frame, column, policies, scale=1.0):
    """Mean per cell as a marker, the range over seeds as a thin line."""
    for k, policy in enumerate(policies):
        color, marker, label = STYLE[policy]
        offset = (k - (len(policies) - 1) / 2) * 0.17
        g = frame[frame["policy"] == policy].groupby("cell", sort=False)[column]
        stats_ = g.agg(["mean", "min", "max"]).reindex(x) * scale
        positions = np.arange(len(x)) + offset
        axis.vlines(positions, stats_["min"], stats_["max"], color=color, lw=1.2, zorder=2)
        axis.scatter(positions, stats_["mean"], s=30, marker=marker, color=color,
                     edgecolor="white", lw=0.8, zorder=3, label=label)


def figures() -> None:
    plt = _plt()
    p = pd.read_csv(OUT / "paired.csv").fillna({"volume": ""})
    m = p[p["sens"] == "main"].copy()
    m["cell"] = m["scenario"].map(LABEL) + "\n" + m["volume"].map({"V1": "real.", "V5": "sev."})
    cells = [f"{LABEL[s]}\n{v}" for s in ("S1", "S2", "S3", "S4", "S24")
             for v in ("real.", "sev.")]

    figure, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    _dots(axes[0], cells, m, "aff_on_time", CORE, scale=100)
    axes[0].set_ylabel("Affected orders on time (%)")
    axes[0].set_ylim(-4, 104)
    _dots(axes[1], cells, m.assign(h=m["dJ_in"] / 60), "h", CORE)
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].axhline(0, color=MUTED, lw=0.8)
    axes[1].set_ylabel("Disruption-induced tardiness,\ndeadlines to 12:00 (h)")
    for axis in axes:
        axis.grid(axis="y", color=GRID, lw=0.6)
        for k in range(1, 5):
            axis.axvline(2 * k - 0.5, color=GRID, lw=0.6)
    axes[1].set_xticks(range(len(cells)), cells, fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.5,
                  bbox_to_anchor=(0.5, 0.97))
    figure.text(0.99, -0.01, "Marker: mean over 10 seeds; line: min to max. "
                "Delta J paired with the undisturbed week of the same policy and seed.",
                ha="right", fontsize=6.5, color=MUTED)
    _save(plt, figure, "part2_policies")

    c = pd.read_csv(OUT / "combined.csv")
    c = c[c["volume"] == "V5"].copy()
    c["cell"] = c["scenario"].map({"base": "Baseline", "S2": "S2", "S4": "S4", "S24": "S2+S4"})
    order = ["Baseline", "S2", "S4", "S2+S4"]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for axis, day, title in ((axes[0], "wed", "Wednesday"), (axes[1], "thu", "Thursday")):
        _dots(axis, order, c.assign(h=c[f"{day}_in_tard"] / 60), "h", ["EDD", "SUB"])
        axis.set_title(f"{title}, deadlines to 12:00", fontsize=8.5)
        axis.set_xticks(range(4), order, fontsize=7.5)
        axis.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("Tardiness (h)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, fontsize=7.5,
                  bbox_to_anchor=(0.5, 1.06))
    figure.text(0.99, -0.03, "Severe volume; mean over 10 seeds, line min to max. "
                "S4 moves Thursday volume to Wednesday before the shift.",
                ha="right", fontsize=6.5, color=MUTED)
    _save(plt, figure, "part2_combined")

    s = p[(p["scenario"] == "S2") & (p["volume"] == "V5") & p["policy"].isin(["EDD", "SUB"])]
    order = ["main", "line-10", "line+10", "speed-10", "speed+10", "staff-2", "nostage"]
    names = {"main": "Main", "line-10": "Line time\n-10 %", "line+10": "Line time\n+10 %",
             "speed-10": "Walk speed\n-10 %", "speed+10": "Walk speed\n+10 %",
             "staff-2": "2 pickers\nfewer", "nostage": "No\nstaging"}
    s = s.assign(cell=s["sens"].map(names))
    figure, axis = plt.subplots(figsize=(7.2, 2.8))
    _dots(axis, [names[k] for k in order], s, "aff_on_time", ["EDD", "SUB"], scale=100)
    axis.set_ylabel("S2 orders on time (%)")
    axis.set_ylim(-4, 104)
    axis.grid(axis="y", color=GRID, lw=0.6)
    axis.set_xticks(range(len(order)), [names[k] for k in order], fontsize=7.5)
    axis.legend(loc="upper left", fontsize=7.5, ncol=2)
    figure.text(0.99, -0.1, "Scenario 2, severe volume; mean over 10 seeds, line min to max.",
                ha="right", fontsize=6.5, color=MUTED)
    _save(plt, figure, "part2_sensitivity")
    print(f"wrote {FIGURES}/part2_*.png and .pdf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "analyze", "figures"))
    parser.add_argument("--grid", choices=("main", "sensitivity", "rolling", "nominal"),
                        default="main")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--only", default=None, help="substring of run names")
    args = parser.parse_args()
    if args.action == "analyze":
        analyze()
        return
    if args.action == "figures":
        figures()
        return
    first, _, last = args.seeds.partition("-")
    todo = [task for task in tasks(args.grid, range(int(first), int(last or first) + 1))
            if args.only is None or args.only in name(*task)]
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = []
        for row in pool.imap_unordered(run_case, todo):
            rows.append(row)
            print(f"{len(rows)}/{len(todo)} {row['sens']} {row['policy']} "
                  f"{row['scenario']}{row['volume']} s{row['seed']} {row['wall_s']:.0f}s",
                  flush=True)
    path = OUT / "runs.csv"
    frame = pd.DataFrame(rows)
    if path.exists():
        keys = ["policy", "scenario", "volume", "sens", "seed"]
        old = pd.read_csv(path).fillna({"volume": ""})
        frame = pd.concat([old.merge(frame[keys], on=keys, how="left", indicator=True)
                           .query("_merge == 'left_only'").drop(columns="_merge"), frame])
    frame.sort_values(["sens", "scenario", "volume", "policy", "seed"]).to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
