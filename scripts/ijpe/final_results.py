"""Final IJPE results: consolidated Part II and Part III tables and figures.

Reads only recorded outputs; runs no simulation and changes no configuration.

- Part II (``scenarios/ijpe_week/outputs/part2``, written by ``scripts.ijpe.part2``):
  paired effect sizes per scenario and volume. Value of reacting: EDD pull and re-plan
  unstarted against no reaction. Value of replanning: re-plan unstarted against EDD pull.
  Rolling n = 1 against EDD pull and re-plan where it ran. The P4.5 sensitivities on S2
  at both volumes.
- Part III (``scenarios/ijpe_week/outputs/departure``, written by
  ``scripts.ijpe.departure_feasibility``): readiness probability per requested departure,
  and a deterministic workload-versus-capacity benchmark computed from the state at the
  request in the recorded runs; order-level on-time rates against the readiness of the
  whole requested group, with readiness quantiles.

The benchmark is what a planner could compute at 09:30 without simulation: the expected
work that EDD must finish before the affected group is complete (running tours' expected
remainder, unstarted orders due no later than the new deadline, the affected orders),
divided by the pickers present. Expected order durations are the mean realized tour
duration of that order over the 40 reference runs (one order per tour), so the benchmark
uses the model's own time model and no information from the run it is compared with
beyond the state at 09:30, which the WMS knows.

Writes CSV tables to ``scenarios/ijpe_week/outputs/final/`` (ignored) and figures with
aggregates only to ``docs/ijpe/figures/final_*``.

    python -m scripts.ijpe.final_results
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from scripts.ijpe.part2 import GRID, MUTED, STYLE, _plt, _save

ROOT = Path("scenarios/ijpe_week/outputs")
PART2, DEPART, OUT = ROOT / "part2", ROOT / "departure", ROOT / "final"
DAY = 86400.0
THU = 5 * DAY
REQUEST = THU + 9.5 * 3600
NOON = THU + 12 * 3600
DEPARTURES = ("11:00", "11:15", "11:30", "12:00", "12:30")
CELLS = [(s, v) for s in ("S1", "S2", "S3", "S4", "S24") for v in ("V1", "V5")]
NAMES = {"S1": "S1", "S2": "S2", "S3": "S3", "S4": "S4", "S24": "S2+S4",
         "V1": "realistic", "V5": "severe"}
INV = {v: k for k, v in NAMES.items()}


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
    if lo == hi:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def part2_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_csv(PART2 / "paired.csv").fillna({"volume": ""})
    p = p[p["sens"] == "main"]
    a = pd.read_csv(PART2 / "absolute.csv").fillna({"volume": ""})
    a = a[a["sens"] == "main"]
    key = ["scenario", "volume", "seed"]
    rows, effects = [], []
    for scenario, volume in CELLS:
        cell = p[(p["scenario"] == scenario) & (p["volume"] == volume)]
        absl = a[(a["scenario"] == scenario) & (a["volume"] == volume)]
        by = {k: g.set_index(key).sort_index() for k, g in cell.groupby("policy")}
        ab = {k: g.set_index(key).sort_index() for k, g in absl.groupby("policy")}
        for policy, g in by.items():
            rows.append({"scenario": NAMES[scenario], "volume": NAMES[volume],
                         "policy": policy, "affected": int(g["affected"].iloc[0]),
                         "on_time_mean": g["aff_on_time"].mean(),
                         "on_time_sd": g["aff_on_time"].std(),
                         "aff_tard_mean": g["aff_tard_min"].mean(),
                         "aff_tard_sd": g["aff_tard_min"].std(),
                         "d_unaff_late_in_mean": g["d_unaff_late_in"].mean(),
                         "d_unaff_late_in_sd": g["d_unaff_late_in"].std(),
                         "d_unaff_tard_in_mean": g["d_unaff_tard_in"].mean(),
                         "dJ_in_mean": g["dJ_in"].mean(), "dJ_in_sd": g["dJ_in"].std(),
                         "J_in_mean": ab[policy]["J_in"].mean(),
                         "J_in_sd": ab[policy]["J_in"].std()})
        contrasts = [("react_EDD", "EDD", "NOR"), ("react_SUB", "SUB", "NOR"),
                     ("replan", "SUB", "EDD")]
        if "ROL" in by:
            contrasts += [("rolling", "ROL", "EDD"), ("rolling_vs_SUB", "ROL", "SUB"),
                          ("react_ROL", "ROL", "NOR")]
        for label, x, y in contrasts:
            on = interval(100 * (by[x]["aff_on_time"] - by[y]["aff_on_time"]))
            tard = interval(by[x]["aff_tard_min"] - by[y]["aff_tard_min"])
            unaff = interval(by[x]["d_unaff_late_in"] - by[y]["d_unaff_late_in"])
            j_in = interval(ab[x]["J_in"] - ab[y]["J_in"])
            effects.append({"scenario": NAMES[scenario], "volume": NAMES[volume],
                            "contrast": label, "on_time_pp": on, "aff_tard_min": tard,
                            "unaff_extra_late_in": unaff, "J_in_min": j_in})
    return pd.DataFrame(rows), pd.DataFrame(effects)


def expected_durations(volume: str) -> pd.Series:
    """Mean realized tour duration per order over the reference runs (one order per tour)."""
    frames = []
    for path in sorted(DEPART.glob(f"{volume}__1400__s*")):
        t = pd.read_csv(path / "facts" / "tours.csv").query("status == 'done'")
        frames.append(t.assign(dur=t["end"] - t["start"])[["order_ids", "dur"]])
    t = pd.concat(frames)
    return t.groupby(t["order_ids"].astype(str))["dur"].mean()


def benchmark(volume: str) -> pd.DataFrame:
    """Deterministic workload-versus-capacity check at 09:30, per seed and candidate."""
    expected = expected_durations(volume)
    runs = pd.read_csv(DEPART / "runs.csv")
    runs = runs[runs["volume"] == volume]
    rows = []
    for path in sorted(DEPART.glob(f"{volume}__1400__s*")):
        seed = int(path.name.rsplit("__s", 1)[1])
        o = pd.read_csv(path / "facts" / "orders.csv")
        t = pd.read_csv(path / "facts" / "tours.csv").query("status == 'done'")
        thu = t[(t["start"] < THU + DAY) & (t["end"] > THU)]
        pickers = thu["picker_id"].nunique()
        running = t[(t["start"] < REQUEST) & (t["end"] > REQUEST)]
        exp_run = running["order_ids"].astype(str).map(expected)
        remainder = (exp_run - (REQUEST - running["start"])).clip(lower=0).sum()
        open_ = o[(o["tour_start"].isna() | (o["tour_start"] >= REQUEST))
                  & (o["due_date"] < THU + DAY)]
        open_ = open_.assign(exp=open_["order_id"].astype(str).map(expected))
        affected = open_[open_["affected"]]
        for departure in DEPARTURES:
            h, m = map(int, departure.split(":"))
            deadline = THU + h * 3600 + m * 60 - 1800
            # EDD does all unstarted work due before the new deadline first; work due at
            # the same deadline (the 12:00 slot for the 12:00 departure) ties with it.
            ahead = open_[~open_["affected"] & (open_["due_date"] <= deadline)]
            work = remainder + ahead["exp"].sum() + affected["exp"].sum()
            capacity = pickers * (deadline - REQUEST)
            # Spillover check: is the regular 12:00 slot (due 11:30) still covered if the
            # affected orders go first?
            slot = open_[~open_["affected"] & (open_["due_date"] <= THU + 11.5 * 3600)]
            spill_work = remainder + slot["exp"].sum() + (
                affected["exp"].sum() if deadline < THU + 11.5 * 3600 else 0.0)
            rows.append({"volume": volume, "seed": seed, "departure": departure,
                         "pickers": pickers, "work_h": work / 3600,
                         "capacity_h": capacity / 3600,
                         "est_ready_h": (REQUEST + work / pickers - THU) / 3600,
                         "feasible": bool(work <= capacity),
                         "slot_covered": bool(spill_work
                                              <= pickers * (THU + 11.5 * 3600 - REQUEST))})
    bench = pd.DataFrame(rows)
    sim = runs[["seed", "departure", "on_time", "ready_s", "unaff_late_thu_inside"]]
    ref = runs[runs["departure"] == "14:00"].set_index("seed")["unaff_late_thu_inside"]
    sim = sim.assign(spill=sim["unaff_late_thu_inside"].values
                     > ref.reindex(sim["seed"]).values)
    return bench.merge(sim, on=["seed", "departure"])


def part3_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    bench = pd.concat([benchmark("V1"), benchmark("V5")])
    rows = []
    for (volume, departure), g in bench.groupby(["volume", "departure"]):
        k, n = int(g["on_time"].sum()), len(g)
        lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
        hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
        agree = (g["feasible"] == g["on_time"]).mean()
        rows.append({"volume": NAMES[volume], "departure": departure, "n": n,
                     "sim_p": k / n, "sim_low": lo, "sim_high": hi,
                     "bench_feasible_share": g["feasible"].mean(),
                     "bench_work_h": g["work_h"].mean(),
                     "bench_capacity_h": g["capacity_h"].mean(),
                     "bench_est_ready": g["est_ready_h"].mean(),
                     "sim_ready_mean": ((g["ready_s"] - THU) / 3600).mean(),
                     "agreement": agree,
                     "bench_yes_sim_late": int((g["feasible"] & ~g["on_time"]).sum()),
                     "bench_no_sim_on_time": int((~g["feasible"] & g["on_time"]).sum()),
                     "bench_slot_covered_share": g["slot_covered"].mean(),
                     "sim_spill_share": g["spill"].mean()})
    return bench, pd.DataFrame(rows)


SENS = ["main", "line-10", "line+10", "speed-10", "speed+10", "staff-2", "nostage"]
SENS_NAMES = {"main": "Main", "line-10": "Line time -10 %", "line+10": "Line time +10 %",
              "speed-10": "Walk speed -10 %", "speed+10": "Walk speed +10 %",
              "staff-2": "Two pickers fewer", "nostage": "No staging"}


def sensitivity_table() -> pd.DataFrame:
    """P4.5 on S2 at both volumes: EDD pull and re-plan, each against its own baseline."""
    p = pd.read_csv(PART2 / "paired.csv").fillna({"volume": ""})
    a = pd.read_csv(PART2 / "absolute.csv").fillna({"volume": ""})
    b = pd.read_csv(PART2 / "baselines.csv").fillna({"volume": ""})
    rows = []
    for volume in ("V1", "V5"):
        for sens in SENS:
            cell = p[(p["scenario"] == "S2") & (p["volume"] == volume) & (p["sens"] == sens)]
            if cell["policy"].nunique() < 2:
                continue
            by = {k: g.set_index("seed").sort_index() for k, g in cell.groupby("policy")}
            ab = {k: g.set_index("seed").sort_index() for k, g in a[
                (a["scenario"] == "S2") & (a["volume"] == volume) & (a["sens"] == sens)
            ].groupby("policy")}
            row = {"volume": NAMES[volume], "setting": SENS_NAMES[sens],
                   "n_seeds": len(by["EDD"])}
            for k in ("EDD", "SUB"):
                base = b[(b["sens"] == sens) & (b["policy"] == k)]
                row |= {f"{k}_on_time": by[k]["aff_on_time"].mean(),
                        f"{k}_on_time_sd": by[k]["aff_on_time"].std(),
                        f"{k}_group_ready": (by[k]["aff_late"] == 0).mean(),
                        f"{k}_aff_tard": by[k]["aff_tard_min"].mean(),
                        f"{k}_unaff_extra_late_in": by[k]["d_unaff_late_in"].mean(),
                        f"{k}_J_in": ab[k]["J_in"].mean(),
                        f"{k}_base_late_in": base["late_in"].mean(),
                        f"{k}_base_tard_in": base["tard_in_min"].mean()}
            row["SUB_minus_EDD_aff_tard"] = fmt(interval(
                by["SUB"]["aff_tard_min"] - by["EDD"]["aff_tard_min"]))
            row["SUB_minus_EDD_J_in"] = fmt(interval(ab["SUB"]["J_in"] - ab["EDD"]["J_in"]))
            row["SUB_minus_EDD_on_time_pp"] = fmt(interval(
                100 * (by["SUB"]["aff_on_time"] - by["EDD"]["aff_on_time"])))
            rows.append(row)
    return pd.DataFrame(rows)


def quantile_ci(x: np.ndarray, q: float) -> tuple[float, float, float]:
    """Sample quantile with a distribution-free 95 % interval from order statistics."""
    x = np.sort(x)
    n = len(x)
    lo = int(stats.binom.ppf(0.025, n, q))
    hi = int(stats.binom.ppf(0.975, n, q))
    return float(np.quantile(x, q)), float(x[max(lo - 1, 0)]), float(x[min(hi, n - 1)])


def readiness_table() -> pd.DataFrame:
    """Per volume and departure: share of affected orders on time (order level) against the
    share of runs with the whole group ready, and readiness quantiles (clock hours)."""
    rows = []
    for volume in ("V1", "V5"):
        for departure in DEPARTURES:
            per_run, ready = [], []
            for path in sorted(DEPART.glob(f"{volume}__{departure.replace(':', '')}__s*")):
                o = pd.read_csv(path / "facts" / "orders.csv")
                aff = o[o["affected"]]
                done = aff["completion"].fillna(np.inf)
                per_run.append((done <= aff["due_date"]).mean())
                ready.append((done.max() - THU) / 3600)
            per_run, ready = np.array(per_run), np.array(ready)
            q50, q90 = quantile_ci(ready, 0.5), quantile_ci(ready, 0.9)
            rows.append({"volume": NAMES[volume], "departure": departure, "n": len(ready),
                         "order_on_time": per_run.mean(),
                         "order_on_time_min": per_run.min(),
                         "group_ready": (per_run == 1).mean(),
                         "ready_min": ready.min(), "ready_p50": q50[0],
                         "ready_p50_low": q50[1], "ready_p50_high": q50[2],
                         "ready_p90": q90[0], "ready_p90_low": q90[1],
                         "ready_p90_high": q90[2], "ready_max": ready.max()})
    return pd.DataFrame(rows)


def clock(h: float) -> str:
    minutes = int(round(h * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def figures(summary: pd.DataFrame, bench: pd.DataFrame, effects: pd.DataFrame,
            readiness: pd.DataFrame) -> None:
    """Three figures, nominal volume only, one message each."""
    plt = _plt()
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "legend.fontsize": 8.5})
    blue, orange, purple, grey = "#2a78d6", "#eb6834", "#7b5ea7", "#8a8984"

    # Figure 1, Part II: affected orders on time by scenario and policy.
    p = pd.read_csv(PART2 / "paired.csv").fillna({"volume": ""})
    m = p[(p["sens"] == "main") & (p["volume"] == "V1")]
    scenarios = ["S1", "S2", "S3", "S4", "S24"]
    policies = (("EDD", blue, "o", "EDD pull"), ("ROL", purple, "D", "Rolling, n = 1"),
                ("SUB", orange, "s", "Re-plan unstarted"), ("NOR", grey, "v", "No reaction"))
    figure, axis = plt.subplots(figsize=(6.6, 3.2))
    for k, (policy, color, marker, label) in enumerate(policies):
        x = np.arange(len(scenarios)) + (k - 1.5) * 0.17
        ci = [interval(100 * m[(m["scenario"] == sc) & (m["policy"] == policy)]
                       ["aff_on_time"]) for sc in scenarios]
        mean = np.array([c[0] for c in ci])
        lo = np.clip([c[1] for c in ci], 0, 100)
        hi = np.clip([c[2] for c in ci], 0, 100)
        axis.vlines(x, lo, hi, color=color, lw=1.5)
        axis.scatter(x, mean, color=color, marker=marker, s=34, zorder=3,
                     edgecolor="white", lw=0.6, label=label)
    affected = m.groupby("scenario")["affected"].first()
    axis.set_xticks(range(len(scenarios)),
                    [f"{NAMES[sc]}\n{affected[sc]} order{'s' if affected[sc] > 1 else ''}"
                     for sc in scenarios])
    axis.set_ylabel("Affected orders on time (%)")
    axis.set_ylim(-5, 105)
    axis.grid(axis="y", color=GRID, lw=0.6)
    axis.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.16), frameon=False,
                handletextpad=0.3, columnspacing=1.2)
    _save(plt, figure, "final_part2")

    # Figure 2, Part III: is the whole requested group ready in time?
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.0),
                                         gridspec_kw={"width_ratios": [1.15, 1]})
    s = summary[summary["volume"] == "realistic"].set_index("departure").loc[list(DEPARTURES)]
    r = readiness[readiness["volume"] == "realistic"].set_index("departure").loc[
        list(DEPARTURES)]
    x = np.arange(len(DEPARTURES))
    left.plot(x, 100 * s["bench_feasible_share"], color=grey, ls=":", lw=1.5,
              label="Capacity check says feasible")
    left.plot(x, 100 * r["order_on_time"], color=grey, ls="-", lw=1.2, marker="s", ms=3.5,
              label="Single orders on time")
    left.errorbar(x, 100 * s["sim_p"], yerr=[100 * (s["sim_p"] - s["sim_low"]),
                                             100 * (s["sim_high"] - s["sim_p"])],
                  color=blue, marker="o", ms=5, lw=1.8, capsize=3,
                  label="Whole request ready (95 % CI)")
    left.legend(loc="lower right", frameon=False, fontsize=8)
    left.set_xticks(x, DEPARTURES)
    left.set_xlabel("Requested departure")
    left.set_ylabel("Share (%)")
    left.set_ylim(0, 110)
    left.grid(axis="y", color=GRID, lw=0.6)

    g = bench[(bench["volume"] == "V1") & (bench["departure"] == "11:00")]
    ready = np.sort((g["ready_s"] - THU) / 3600)
    right.step(ready, 100 * np.arange(1, len(ready) + 1) / len(ready), where="post",
               color=blue, lw=1.8)
    est = g["est_ready_h"].mean()
    right.axvline(est, color=grey, ls=":", lw=1.5)
    right.text(est + 0.02, 88, "capacity\nestimate", color=grey, fontsize=8)
    for departure in ("11:00", "11:30"):
        h, mm = map(int, departure.split(":"))
        deadline = h + mm / 60 - 0.5
        right.axvline(deadline, color=MUTED, lw=0.8, ls="--")
        right.text(deadline + 0.02, 8, f"deadline for\n{departure}", fontsize=7.5,
                   color=MUTED)
    right.set_xlim(9.85, 11.35)
    right.set_xticks([10, 10.5, 11], ["10:00", "10:30", "11:00"])
    right.set_xlabel("Whole request picked at")
    right.set_ylabel("Runs (%)")
    right.set_ylim(0, 105)
    right.grid(axis="y", color=GRID, lw=0.6)
    figure.tight_layout()
    _save(plt, figure, "final_part3")

    # Figure 3, sensitivity: S2 at nominal volume under EDD pull and re-plan.
    q = p[(p["scenario"] == "S2") & (p["volume"] == "V1") & p["policy"].isin(["EDD", "SUB"])]
    figure, axis = plt.subplots(figsize=(6.0, 3.0))
    y = np.arange(len(SENS))[::-1]
    for k, (policy, color, marker, label) in enumerate(
            (("EDD", blue, "o", "EDD pull"), ("SUB", orange, "s", "Re-plan unstarted"))):
        ci = [interval(100 * q[(q["sens"] == sens) & (q["policy"] == policy)]
                       ["aff_on_time"]) for sens in SENS]
        yy = y + (0.13 if k == 0 else -0.13)
        axis.hlines(yy, np.clip([c[1] for c in ci], 0, 100),
                    np.clip([c[2] for c in ci], 0, 100), color=color, lw=1.5)
        axis.scatter([c[0] for c in ci], yy, color=color, marker=marker, s=30, zorder=3,
                     edgecolor="white", lw=0.6, label=label)
    axis.set_yticks(y, [SENS_NAMES[k] for k in SENS])
    axis.set_xlabel("S2 affected orders on time (%)")
    axis.set_xlim(-3, 103)
    axis.grid(axis="x", color=GRID, lw=0.6)
    axis.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13), frameon=False)
    _save(plt, figure, "final_sensitivity")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cells, effects = part2_tables()
    cells.to_csv(OUT / "part2_cells.csv", index=False)
    flat = effects.copy()
    for column in ("on_time_pp", "aff_tard_min", "unaff_extra_late_in", "J_in_min"):
        flat[column] = flat[column].map(lambda t: fmt(t, 1 if column == "unaff_extra_late_in"
                                                      else 0))
    flat.to_csv(OUT / "part2_effects.csv", index=False)
    bench, summary = part3_tables()
    bench.to_csv(OUT / "part3_benchmark_runs.csv", index=False)
    summary.to_csv(OUT / "part3_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(cells.round(2).to_string(index=False))
    print(flat.to_string(index=False))
    print(summary.round(3).to_string(index=False))
    sens = sensitivity_table()
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    readiness = readiness_table()
    readiness.to_csv(OUT / "part3_readiness.csv", index=False)
    print(sens.round(2).to_string(index=False))
    print(readiness.round(3).to_string(index=False))
    figures(summary, bench, effects, readiness)
    print(f"wrote {OUT} and docs/ijpe/figures/final_*")


if __name__ == "__main__":
    main()
