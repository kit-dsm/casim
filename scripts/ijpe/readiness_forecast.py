"""Readiness forecast for Scenario 2's request (Part III), from two casim sweeps.

``sweep=forecast_request`` runs each case of sweep departure with a request under
EDD pull (``decisions/edd_F0.yaml``), saves a checkpoint at the request and runs
on: its orders give the realized readiness, the label. ``sweep=forecast_rollouts``
continues each checkpoint with the future redrawn from the planner's belief
(``source.times.redraw.seed``, one rollout per seed) to Thursday 13:00. A
rollout's readiness is the latest completion of an affected order (never, if
one is open at 13:00); the forecast for a departure is the share of rollouts
ready by its deadline (the departure minus staging). Everything is read from
the runs' facts.

A setup under way at the request is redrawn in the rollouts, given the time it
has lasted (``in_setup``: the pickers in a setup at the request in the label
run, ``setup_left_min``: their mean realized remainder, which the rollouts do
not know). What the rollouts know beyond the planner: a pick under way keeps its
realized end, and the orders released after the request stay in the run
(``later_competing``: those due no later than the affected orders, the ones EDD
would put first).

    casim run scenarios/ijpe sweep=forecast_request --workers 10
    casim run scenarios/ijpe sweep=forecast_rollouts --workers 10
    python -m scripts.ijpe.readiness_forecast
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.ijpe import OUTPUTS
from scripts.ijpe import report as R

DEPARTURES = ("11:00", "11:15", "11:30")
LABELS, ROLLOUTS = "forecast_request", "forecast_rollouts"
CASES = R.sweep(LABELS)["case"]


def ready_at(path) -> float:
    """The latest completion of an affected order of the run at ``path``."""
    orders = pd.read_csv(path / "facts" / "orders.csv",
                         usecols=["affected", "completion"])
    return float(orders.loc[orders.affected, "completion"].fillna(np.inf).max())


def information(case: str, path) -> dict:
    """What a rollout of the label run at ``path`` knows beyond the planner."""
    request = R.request(CASES[case])
    tours = pd.read_csv(path / "facts" / "tours.csv", usecols=["start", "setup_end"])
    in_setup = tours[(tours.start < request) & (tours.setup_end > request)]
    orders = pd.read_csv(path / "facts" / "orders.csv",
                         usecols=["affected", "release_time", "due_date"])
    due = orders.loc[orders.affected, "due_date"].max()
    later = orders[~orders.affected & (orders.release_time > request)
                   & (orders.due_date <= due)]
    return {"in_setup": len(in_setup),
            "setup_left_min": float((in_setup.setup_end - request).mean() / 60)
            if len(in_setup) else 0.0,
            "later_competing": len(later)}


def table() -> pd.DataFrame:
    labels = R.runs(LABELS).set_index(["case", "seed"])
    rollouts = R.runs(ROLLOUTS)
    if "case" not in rollouts:
        # A sweep with one case leaves it out of its folder names.
        (rollouts["case"],) = R.sweep(ROLLOUTS)["case"]
    rollouts["seed"] = rollouts["source.times.seed"].astype(int)
    rollouts["ready_s"] = [ready_at(p) for p in rollouts.path]
    rows = []
    for (case, seed), group in rollouts.groupby(["case", "seed"]):
        label = labels.loc[(case, seed), "path"]
        request = R.request(CASES[case])
        thursday = np.floor(request / R.DAY) * R.DAY
        realized = ready_at(label)
        ends = group.ready_s.to_numpy()
        for departure in DEPARTURES:
            hour, minute = map(int, departure.split(":"))
            deadline = thursday + hour * 3600 + minute * 60 - R.STAGING
            rows.append(dict(
                case=case, seed=seed, departure=departure, rollouts=len(ends),
                forecast_p=float((ends <= deadline).mean()),
                forecast_q50_h=(np.median(ends) - thursday) / 3600,
                realized_h=(realized - thursday) / 3600, ready=bool(realized <= deadline),
                **information(case, label)))
    return pd.DataFrame(rows)


def main() -> None:
    frame = table()
    frame.to_csv(OUTPUTS / "readiness_forecast.csv", index=False)
    frame["sq"] = (frame.forecast_p - frame.ready) ** 2
    frame["base"] = frame.groupby(["case", "departure"]).ready.transform("mean")
    frame["sq_base"] = (frame.base - frame.ready) ** 2
    summary = frame.groupby(["case", "departure"]).agg(
        seeds=("seed", "size"), rollouts=("rollouts", "min"),
        realized=("ready", "mean"), forecast=("forecast_p", "mean"),
        brier=("sq", "mean"), brier_base_rate=("sq_base", "mean"),
        median_forecast_h=("forecast_q50_h", "median"),
        median_realized_h=("realized_h", "median"),
        in_setup=("in_setup", "mean"), setup_left_min=("setup_left_min", "mean"),
        later_competing=("later_competing", "max"))
    capacity = OUTPUTS / "report" / "paper" / "paper_departure_capacity_seed.csv"
    if capacity.exists():
        check = pd.read_csv(capacity).rename(columns={"candidate_departure": "departure"})
        merged = frame[frame.case == "realistic"].merge(
            check[["seed", "departure", "capacity_feasible"]], on=["seed", "departure"])
        merged["sq_check"] = (merged.capacity_feasible.astype(float) - merged.ready) ** 2
        for departure, value in merged.groupby("departure").sq_check.mean().items():
            summary.loc[("realistic", departure), "brier_capacity_check"] = value
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    bins = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001])
    frame["bin"] = pd.cut(frame.forecast_p, bins, right=False)
    calibration = frame.groupby("bin", observed=True).agg(
        n=("ready", "size"), forecast=("forecast_p", "mean"), realized=("ready", "mean"))
    print("\nCalibration, every case and departure pooled")
    print(calibration.round(3).to_string())


if __name__ == "__main__":
    main()
