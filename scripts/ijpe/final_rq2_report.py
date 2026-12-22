"""RQ2 outcomes and scheduler decision logs of the final runs."""

import csv
import gzip
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from scripts.ijpe import OUTPUTS
from scripts.ijpe.departure_readiness import case_definitions, interval
from scripts.ijpe.report import orders_of


ROOT = OUTPUTS / "final_report"
INDEX = pd.read_csv(ROOT / "rq2_run_index.csv")
assert len(INDEX) == 2200
CASES, _, _, _ = case_definitions(Path.cwd() / "scenarios/ijpe")
EPOCH = datetime(2026, 4, 11)
SCHEDULERS = ("EDD", "EDDThenSPT", "EDDGiveUp")
rows = []
decision_rows = []
for number, run in enumerate(INDEX.itertuples(), 1):
    path = OUTPUTS / run.run_dir
    orders = orders_of(path)
    affected = orders[orders.affected]
    data = json.loads((path / "decisions.json").read_text())
    counts = Counter()
    scores_differ = 0
    pulls = 0
    if run.policy == "algo_selection":
        components = data["pipeline_components"]["replan"]
        schedulers = {
            key: next(part.removesuffix("Scheduler") for part in value
                      if part.endswith("Scheduler"))
            for key, value in components.items()
        }
        assert set(schedulers.values()) == set(SCHEDULERS)
        disruptions = CASES[run.scenario]
        for entry in data["decision_log"]:
            if entry["decision"] != "replan" or not entry["candidates"]:
                continue
            pulls += 1
            score_map = {
                schedulers[item["pipeline"].split(":")[0]]: item["score"]
                for item in entry["candidates"]
            }
            assert set(score_map) == set(SCHEDULERS)
            winner = schedulers[entry["chosen_pipeline"].split(":")[0]]
            assert score_map[winner] == entry["chosen_score"]
            counts[winner] += 1
            values = [value for value in score_map.values() if value is not None]
            different = len(values) > 1 and max(values) - min(values) > 1e-12
            scores_differ += int(different)
            seconds = float(entry["time"])
            nearest = min(disruptions, key=lambda rule: abs(
                seconds - rule["event_s"])) if disruptions else None
            offset = seconds - nearest["event_s"] if nearest else None
            window = ("no_disruption" if offset is None else
                      "pre_60m" if -3600 <= offset < 0 else
                      "post_60m" if 0 <= offset <= 3600 else "other")
            decision_rows.append({
                "scenario": run.scenario, "seed": run.seed,
                "time_s": seconds,
                "time_iso": (EPOCH + timedelta(seconds=seconds)).isoformat(),
                "decision": entry["decision"],
                "triggers": ";".join(entry["trigger"]),
                "selected_algorithm": winner,
                "candidate_scores_differ": int(different),
                "selected_score": entry["chosen_score"],
                "score_EDD": score_map["EDD"],
                "score_EDDThenSPT": score_map["EDDThenSPT"],
                "score_EDDGiveUp": score_map["EDDGiveUp"],
                "created_tours": entry["created_tours"],
                "changed_tours": entry["changed_tours"],
                "cancelled_tours": entry["cancelled_tours"],
                "disruption_events": ";".join(rule["name"] for rule in disruptions),
                "disruption_times_iso": ";".join(
                    (EPOCH + timedelta(seconds=rule["event_s"])).isoformat()
                    for rule in disruptions),
                "nearest_disruption": nearest["name"] if nearest else "",
                "seconds_from_nearest_disruption": offset,
                "disruption_window": window,
            })
    rows.append({
        "scenario": run.scenario, "volume": run.volume, "strategy": run.policy,
        "seed": run.seed, "run_dir": run.run_dir,
        "late_orders": int(orders.late.sum()),
        "tardiness_min": float(orders.tard_min.sum()),
        "affected_late_orders": int(affected.late.sum()),
        "open_late_orders": int(orders.open_late.sum()),
        "handed_over_orders": int(orders.handed_over.sum()),
        "total_orders": len(orders), "pull_decisions": pulls,
        "candidate_scores_differ": scores_differ,
        **{f"selected_{name}": counts[name] for name in SCHEDULERS},
        "solve_seconds": float(data["solve_seconds"]),
    })
    if number % 500 == 0:
        print(f"RQ2 outcomes read {number}/{len(INDEX)} runs", flush=True)

frame = pd.DataFrame(rows).sort_values(["scenario", "strategy", "seed"])
assert frame.groupby(["scenario", "strategy"]).seed.nunique().eq(50).all()
reference = frame[frame.strategy == "algo_edd"].set_index(["scenario", "seed"])
for measure in ("late_orders", "tardiness_min", "affected_late_orders"):
    frame[f"delta_vs_edd_{measure}"] = (
        frame[measure].to_numpy() - reference[measure].reindex(
            pd.MultiIndex.from_frame(frame[["scenario", "seed"]])).to_numpy()
    )
frame.to_csv(ROOT / "rq2_strategy_runs.csv", index=False)
summary = frame.groupby(["scenario", "volume", "strategy"], dropna=False).agg(
    replications=("seed", "nunique"), mean_late_orders=("late_orders", "mean"),
    mean_tardiness_min=("tardiness_min", "mean"),
    mean_affected_late_orders=("affected_late_orders", "mean"),
    mean_pull_decisions=("pull_decisions", "mean"),
    mean_candidate_scores_differ=("candidate_scores_differ", "mean"),
    **{f"mean_selected_{name}": (f"selected_{name}", "mean")
       for name in SCHEDULERS},
).reset_index()
summary.to_csv(ROOT / "rq2_strategy_summary.csv", index=False)
paired = []
for (case, volume), cell in frame.groupby(["scenario", "volume"], dropna=False):
    baseline = cell[cell.strategy == "algo_edd"].set_index("seed")
    restricted = cell[cell.strategy == "algo_selection"].set_index("seed")
    for strategy, current in cell.groupby("strategy"):
        current = current.set_index("seed")
        for measure in ("late_orders", "tardiness_min", "affected_late_orders"):
            for label, other in (("algo_edd", baseline),
                                 ("algo_selection", restricted)):
                if label == "algo_selection" and strategy != "algo_selection":
                    continue
                n, mean, low, high = interval(
                    current[measure].sort_index() - other[measure].sort_index())
                paired.append({"scenario": case, "volume": volume,
                               "strategy": strategy, "reference": label,
                               "measure": measure, "paired_n": n,
                               "mean_difference": mean, "ci95_low": low,
                               "ci95_high": high})
pd.DataFrame(paired).to_csv(ROOT / "rq2_strategy_paired_95ci.csv", index=False)
with gzip.open(ROOT / "rq2_selection_decisions.csv.gz", "wt", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(decision_rows[0]))
    writer.writeheader()
    writer.writerows(decision_rows)
counts = pd.DataFrame(decision_rows).groupby(
    ["scenario", "seed", "selected_algorithm"]).size().rename(
    "selections").reset_index()
counts.to_csv(ROOT / "rq2_selection_counts_by_replication.csv", index=False)
pd.DataFrame(decision_rows).groupby(
    ["scenario", "seed", "disruption_window", "selected_algorithm"]).size(
).rename("selections").reset_index().to_csv(
    ROOT / "rq2_selection_by_disruption_window.csv", index=False)
print(f"RQ2: {len(frame)} runs, {len(decision_rows)} scheduler selections", flush=True)
