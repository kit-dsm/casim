"""Readiness forecast for Scenario 2's request (Part III), from two casim sweeps.

``sweep=forecast_request`` runs each case of sweep departure with a request under
EDD pull (``decisions/algo_edd.yaml``), saves a checkpoint at the request and runs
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
    python -m scripts.ijpe.readiness_forecast audit   (the checks below, to report/forecast/)

The audit writes, for the main case:

- ``checkpoints.csv``: per seed, the state at the request in the label run: pickers in a
  setup, pickers picking, picks under way, orders partly picked (their lines left), the
  affected orders done, under way and open, the competing orders open at the request and
  arriving later, and the orders that would break the priority equivalence (below);
- ``predictions.csv``: per seed and departure, the forecast, the outcome, the capacity
  check's answer and the leave-one-out base rate (the share of the other 49 seeds ready);
- ``scores.csv``: per departure and predictor, the Brier score, its Murphy decomposition,
  the area under the ROC curve, and the paired difference to the forecast's Brier score
  with its 95 % t interval;
- ``calibration.csv``: per departure, the forecasts in bins with the share ready;
- ``bootstrap.csv``: the paired Brier differences again, with label and redraw seeds
  resampled (every seed's rollout r shares redraw seed r, so the forecasts share draws);
- ``rollouts.csv``: per rollout, its label seed, redraw seed and readiness time;
- ``common_draws.csv``: how much the rollouts of different seeds share (see the code);
- ``order_factor.csv``: the fitted order factor and whether the pace of the affected orders
  under way at the request predicts the forecast's error;
- ``continuation.csv``: per rollout of the label seeds checked, its agreement with the label
  run before the request and its redraws after it.

Priority equivalence: the rollouts run with the affected orders due for 11:00 and are read
for 11:15 and 11:30 too. EDD then puts them in the same place for every departure if no other
order open at the request or arriving later is due between the earliest and the latest of
those deadlines (both included); such orders are counted per seed.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

from scripts.ijpe import DATA, OUTPUTS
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


def rollout_ready() -> pd.DataFrame:
    """Per rollout: its label seed, its redraw seed and the time its group is ready."""
    rollouts = R.runs(ROLLOUTS)
    if "case" not in rollouts:
        # A sweep with one case leaves it out of its folder names.
        (rollouts["case"],) = R.sweep(ROLLOUTS)["case"]
    rollouts["seed"] = rollouts["source.times.seed"].astype(int)
    rollouts["redraw"] = rollouts["source.times.redraw.seed"].astype(int)
    rollouts["ready_s"] = [ready_at(p) for p in rollouts.path]
    return rollouts


def table(rollouts: pd.DataFrame | None = None) -> pd.DataFrame:
    labels = R.runs(LABELS).set_index(["case", "seed"])
    rollouts = rollout_ready() if rollouts is None else rollouts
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


# The audit


AUDIT = OUTPUTS / "report" / "forecast"
MAIN = "realistic"


def deadlines(request: float) -> dict[str, float]:
    thursday = np.floor(request / R.DAY) * R.DAY
    return {d: thursday + int(d[:2]) * 3600 + int(d[3:]) * 60 - R.STAGING for d in DEPARTURES}


def checkpoint_state(path, request: float) -> dict:
    """The label run at ``path`` at the request: what a rollout continues from."""
    tours = pd.read_csv(path / "facts" / "tours.csv",
                        usecols=["tour_id", "start", "setup_end", "end"])
    picks = pd.read_csv(path / "facts" / "picks.csv",
                        usecols=["order_id", "pick_start", "pick_end"])
    picks["line_s"] = picks.pick_end - picks.pick_start
    orders = pd.read_csv(path / "facts" / "orders.csv",
                         usecols=["order_id", "affected", "release_time", "due_date",
                                  "first_pick_start", "completion"])
    done = orders.completion <= request
    started = orders.first_pick_start < request
    partly = orders[started & ~done]
    affected = orders[orders.affected]
    lows = deadlines(request)
    due = lows[DEPARTURES[0]]       # the affected orders' deadline in the run (one done
                                    # before the request keeps its old due date)
    others = orders[~orders.affected & ~done]
    thursday = np.floor(request / R.DAY) * R.DAY
    # Pace of the affected orders under way: their lines done so far against all lines done
    # so far (mean seconds per line). The order factor makes an order's lines slow or fast
    # together; a rollout redraws the factor of the lines left.
    before = picks[picks.pick_end <= request]
    mine = before[before.order_id.isin(partly.order_id[partly.affected])]
    pace = (mine.line_s.mean() / before.line_s.mean()) if len(mine) else np.nan
    between = others[(others.due_date >= min(lows.values()))
                     & (others.due_date <= max(lows.values()))]
    return {
        "in_setup": int(((tours.start < request) & (tours.setup_end > request)).sum()),
        "picking": int(((tours.setup_end <= request) & (tours.end > request)).sum()),
        "picks_under_way": int(((picks.pick_start < request)
                                & (picks.pick_end > request)).sum()),
        "orders_partly_picked": len(partly),
        "lines_left_partly_picked": int((picks.order_id.isin(partly.order_id)
                                         & (picks.pick_start >= request)).sum()),
        "affected": len(affected),
        "affected_done": int((affected.completion <= request).sum()),
        "affected_partly_picked": int(partly.affected.sum()),
        "competing_open": int(((others.release_time <= request)
                               & (others.due_date <= due)).sum()),
        "competing_arriving": int(((others.release_time > request)
                                   & (others.due_date <= due)).sum()),
        "between_deadlines": len(between),
        "earliest_other_due_h": float((others.due_date.min() - thursday) / 3600)
        if len(others) else np.nan,
        "affected_lines_left_partly_picked": int(
            (picks.order_id.isin(partly.order_id[partly.affected])
             & (picks.pick_start >= request)).sum()),
        "affected_partly_picked_pace": float(pace),
    }


def continuation(label, rollout, request: float) -> dict:
    """A rollout against its label run, tour by tour (a tour holds one order; rollouts
    write no pick facts): equal before the request, redrawn after it."""
    columns = ["order_ids", "picker_id", "start", "setup_end", "end"]
    a = pd.read_csv(label / "facts" / "tours.csv", usecols=columns)
    b = pd.read_csv(rollout / "facts" / "tours.csv", usecols=columns)
    done_a = a[a.end <= request].sort_values("order_ids").reset_index(drop=True)
    done_b = b[b.end <= request].sort_values("order_ids").reset_index(drop=True)
    both = a.merge(b, on="order_ids", suffixes=("", "_r"))
    setup = both[(both.start < request) & (both.setup_end > request)]
    picking = both[(both.setup_end <= request) & (both.end > request)]
    later = both[(both.start >= request) & (both.start_r >= request)]
    picking_s, picking_r = later.end - later.setup_end, later.end_r - later.setup_end_r
    setup_s, setup_r = later.setup_end - later.start, later.setup_end_r - later.start_r
    return {
        "tours_done_before_equal": bool(done_a.equals(done_b)),
        "tours_done_before": len(done_a),
        "setups_under_way": len(setup),
        "setups_under_way_redrawn": int((np.abs(setup.setup_end - setup.setup_end_r)
                                         > 1e-6).sum()),
        "setups_under_way_end_after_request": int((setup.setup_end_r >= request).sum()),
        "tours_picking": len(picking),
        "tours_picking_same_end": int((np.abs(picking.end - picking.end_r) < 1e-6).sum()),
        "tours_after": len(later),
        "tours_after_same_picking_time": int((np.abs(picking_s - picking_r) < 1e-6).sum()),
        "tours_after_same_setup": int((np.abs(setup_s - setup_r) < 1e-6).sum()),
    }


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve: the chance that a ready seed gets a higher forecast than a
    late one, ties counting half; undefined when every seed has the same outcome."""
    pos, neg = p[y], p[~y]
    if not len(pos) or not len(neg):
        return np.nan
    greater = (pos[:, None] > neg[None, :]).mean()
    return float(greater + 0.5 * (pos[:, None] == neg[None, :]).mean())


def murphy(p: np.ndarray, y: np.ndarray) -> dict:
    """Brier = reliability - resolution + uncertainty (Murphy), the forecasts grouped in bins
    of 0.1; with bins the three terms add up to the Brier score up to the spread of the
    forecasts within a bin."""
    base = y.mean()
    frame = pd.DataFrame({"p": p, "y": y.astype(float),
                          "bin": np.minimum((p * 10).astype(int), 9)})
    groups = frame.groupby("bin").agg(size=("y", "size"), mean=("y", "mean"), p=("p", "mean"))
    n = len(frame)
    reliability = float((groups["size"] * (groups["p"] - groups["mean"]) ** 2).sum() / n)
    resolution = float((groups["size"] * (groups["mean"] - base) ** 2).sum() / n)
    return {"reliability": reliability, "resolution": resolution,
            "uncertainty": float(base * (1 - base))}


def order_sd() -> float:
    """The fitted spread of the order factor (standard deviation; the factor has mean 1)."""
    import json
    return float(json.loads((DATA / str(R.SOURCE.times.fit)).read_text())["order_sd"])


def capacity_check() -> pd.DataFrame:
    """The capacity check's answer per seed and departure for the main case."""
    path = OUTPUTS / "report" / "departure_capacity_check.csv"
    check = pd.read_csv(path)
    check = check[check.case == MAIN]
    return check[["seed", "departure", "feasible"]].rename(columns={"feasible": "capacity"})


def bootstrap(ready: pd.DataFrame, predictions: pd.DataFrame, request: float,
              reps: int = 4000) -> pd.DataFrame:
    """Brier differences with a two-way bootstrap: label seeds and redraw seeds resampled
    independently, so the interval also covers the rollouts that every seed shares."""
    rng = np.random.default_rng(0)
    times = ready.pivot(index="seed", columns="redraw", values="ready_s").sort_index()
    rows = []
    for departure, deadline in deadlines(request).items():
        hit = (times.to_numpy() <= deadline).astype(float)          # seeds x redraws
        group = predictions[predictions.departure == departure].set_index("seed").loc[
            times.index]
        y = group.ready.to_numpy(float)
        capacity = group.capacity.astype(float).to_numpy()
        n, m = hit.shape
        diffs = {"capacity_check": [], "loo_base_rate": []}
        for _ in range(reps):
            i = rng.integers(0, n, n)
            j = rng.integers(0, m, m)
            p = hit[np.ix_(i, j)].mean(1)
            yi = y[i]
            loo = (yi.sum() - yi) / (n - 1)
            brier = ((p - yi) ** 2).mean()
            diffs["capacity_check"].append(((capacity[i] - yi) ** 2).mean() - brier)
            diffs["loo_base_rate"].append(((loo - yi) ** 2).mean() - brier)
        for name, values in diffs.items():
            rows.append({"departure": departure, "predictor": name, "reps": reps,
                         "brier_minus_forecast_median": float(np.median(values)),
                         "ci_low": float(np.quantile(values, 0.025)),
                         "ci_high": float(np.quantile(values, 0.975)),
                         "share_forecast_better": float(np.mean(np.array(values) > 0))})
    return pd.DataFrame(rows)


def audit(check_seeds: int = 5) -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    labels = R.runs(LABELS)
    labels = labels[labels.case == MAIN].set_index("seed").sort_index()
    request = R.request(CASES[MAIN])
    state = pd.DataFrame([{"seed": seed, **checkpoint_state(path, request)}
                          for seed, path in labels.path.items()])
    state.to_csv(AUDIT / "checkpoints.csv", index=False)

    ready = rollout_ready()
    frame = table(ready)
    frame = frame[frame.case == MAIN].merge(capacity_check(), on=["seed", "departure"],
                                            how="left")
    frame["ready"] = frame.ready.astype(bool)
    total = frame.groupby("departure").ready.transform("sum")
    count = frame.groupby("departure").ready.transform("size")
    frame["loo_base_rate"] = (total - frame.ready) / (count - 1)
    frame["deadline_h"] = frame.departure.map(
        {d: (t % R.DAY) / 3600 for d, t in deadlines(request).items()})
    predictions = frame[["seed", "departure", "deadline_h", "forecast_p", "capacity",
                         "loo_base_rate", "ready", "forecast_q50_h", "realized_h"]]
    predictions.to_csv(AUDIT / "predictions.csv", index=False)

    rows, bins = [], []
    edges = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001])
    for departure, group in predictions.groupby("departure"):
        y = group.ready.to_numpy(bool)
        forecast = (group.forecast_p.to_numpy() - y) ** 2
        for name, column in (("forecast", "forecast_p"), ("capacity_check", "capacity"),
                             ("loo_base_rate", "loo_base_rate")):
            p = group[column].astype(float).to_numpy()
            sq = (p - y) ** 2
            d = sq - forecast
            half = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
            rows.append({"departure": departure, "predictor": name, "seeds": len(y),
                         "ready": int(y.sum()), "mean_p": float(p.mean()),
                         "brier": float(sq.mean()), **murphy(p, y),
                         # Only the forecast ranks the seeds: the capacity check is constant,
                         # and the leave-one-out rate is lower exactly where a seed was ready.
                         "auc": auc(p, y) if name == "forecast" else np.nan,
                         "brier_minus_forecast": float(d.mean()),
                         "ci_low": float(d.mean() - half), "ci_high": float(d.mean() + half),
                         "forecast_better": int((d > 1e-12).sum()),
                         "equal": int((np.abs(d) <= 1e-12).sum()),
                         "forecast_worse": int((d < -1e-12).sum())})
        cut = pd.cut(group.forecast_p, edges, right=False)
        for interval, part in group.groupby(cut, observed=True):
            bins.append({"departure": departure, "bin": str(interval), "seeds": len(part),
                         "mean_forecast": part.forecast_p.mean(),
                         "share_ready": part.ready.mean()})
    pd.DataFrame(rows).to_csv(AUDIT / "scores.csv", index=False)
    # Would the pace of the affected orders under way have told more? Its rank correlation
    # with the forecast's error in time (realized minus median rollout readiness).
    error = predictions[predictions.departure == DEPARTURES[0]].set_index("seed")
    error = (error.realized_h - error.forecast_q50_h).rename("error_h")
    pace = state.set_index("seed").affected_partly_picked_pace.dropna()
    joined = pd.concat([pace, error], axis=1, join="inner")
    rho, p_value = stats.spearmanr(joined.affected_partly_picked_pace, joined.error_h)
    pd.DataFrame([{"seeds_with_affected_under_way": len(joined), "spearman_rho": rho,
                   "p_value": p_value, "order_sd": order_sd()}]).to_csv(
        AUDIT / "order_factor.csv", index=False)
    pd.DataFrame(bins).to_csv(AUDIT / "calibration.csv", index=False)

    rollouts = R.runs(ROLLOUTS)
    rollouts["seed"] = rollouts["source.times.seed"].astype(int)
    checks = []
    for seed in labels.index[:check_seeds]:
        for path in rollouts[rollouts.seed == seed].path:
            checks.append({"seed": seed, "rollout": path.name,
                           **continuation(labels.loc[seed, "path"], path, request)})
    pd.DataFrame(checks).to_csv(AUDIT / "continuation.csv", index=False)

    # Every label seed's rollout r redraws with the same streams (redraw seed r), so the
    # forecasts of different seeds share their draws. The mean correlation, over pairs of
    # label seeds, of their rollouts' readiness matched by r, against r shuffled.
    times = ready[ready.case == MAIN].pivot(index="redraw", columns="seed", values="ready_s")
    times = times.replace(np.inf, np.nan).apply(lambda c: c.fillna(c.max()))
    def mean_pair_corr(matrix: np.ndarray) -> float:
        c = np.corrcoef(matrix, rowvar=False)
        return float(c[np.triu_indices_from(c, 1)].mean())
    rng = np.random.default_rng(0)
    shuffled = np.column_stack([rng.permutation(times[c].to_numpy()) for c in times])
    ready[ready.case == MAIN][["seed", "redraw", "ready_s"]].to_csv(AUDIT / "rollouts.csv",
                                                                   index=False)
    bootstrap(ready[ready.case == MAIN], predictions, request).to_csv(
        AUDIT / "bootstrap.csv", index=False)
    pd.DataFrame([{"labels": times.shape[1], "rollouts": times.shape[0],
                   "mean_pair_corr_matched": mean_pair_corr(times.to_numpy()),
                   "mean_pair_corr_shuffled": mean_pair_corr(shuffled)}]).to_csv(
        AUDIT / "common_draws.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(state.describe().T[["mean", "min", "max"]].round(2).to_string())
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(checks).drop(columns="rollout").describe().T[
        ["mean", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    audit() if sys.argv[1:] == ["audit"] else main()
