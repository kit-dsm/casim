"""Pilot report: the S4 pilot runs together with the S2 pilot runs."""

import csv
import gzip
import json
from pathlib import Path

import pandas as pd

from scripts.ijpe import OUTPUTS
from scripts.ijpe.departure_readiness import interval
from scripts.ijpe.report import orders_of


SCHEDULERS = ("EDD", "EDDThenSPT", "EDDGiveUp", "SPT", "LPT", "FIFO", "ERD")
OLD = OUTPUTS  # the earlier selection_pilot runs, kept beside the final runs
OUT = OUTPUTS / "final_report/pilot"
OUT.mkdir(parents=True, exist_ok=True)
rows = []
decisions = []
for case in ("S2_full", "S4_full"):
    for seed in range(10):
        for policy in ("immediate", "replan_rebalance"):
            source = OLD if case == "S2_full" else OUTPUTS
            sweep = "selection_pilot" if case == "S2_full" else "final_pilot_s4"
            run_name = (f"scenario={case},policy={policy},seed={seed}"
                        if case == "S2_full" else f"policy={policy},seed={seed}")
            path = source / sweep / run_name
            assert (path / "service.json").exists(), path
            orders = orders_of(path)
            log = json.loads((path / "decisions.json").read_text())
            selected = (("replan",) if policy == "immediate" else
                        ("replan_due", "replan_arrival", "rebalance"))
            counts = {name: 0 for name in SCHEDULERS}
            for entry in log["decision_log"]:
                decision = entry["decision"]
                if decision not in selected or not entry["candidates"]:
                    continue
                names = {index: next(component.removesuffix("Scheduler")
                                     for component in components
                                     if component.endswith("Scheduler"))
                         for index, components in log["pipeline_components"][decision].items()}
                assert tuple(names[str(i)] for i in range(7)) == SCHEDULERS
                assert len(entry["candidates"]) == 7
                scores = {candidate["pipeline"]: candidate["score"]
                          for candidate in entry["candidates"]}
                best = min(scores, key=lambda key: (scores[key], int(key.split(":")[0])))
                assert entry["chosen_pipeline"] == best
                winner = names[best.split(":")[0]]
                counts[winner] += 1
                score_by_name = {names[key.split(":")[0]]: value
                                 for key, value in scores.items()}
                decisions.append({"scenario": case, "seed": seed, "policy": policy,
                                  "time_s": entry["time"], "decision": decision,
                                  "triggers": ";".join(entry["trigger"]),
                                  "selected_algorithm": winner,
                                  **{f"score_{name}": score_by_name[name]
                                     for name in SCHEDULERS}})
            method = "expanded_immediate" if policy == "immediate" else "expanded_push"
            rows.append({"scenario": case, "seed": seed, "method": method,
                         "provenance": "reused_unchanged_S2" if case == "S2_full"
                         else "corrected_S4", "late_orders": int(orders.late.sum()),
                         "tardiness_min": float(orders.tard_min.sum()),
                         "order_count": len(orders),
                         **{f"selected_{name}": counts[name] for name in SCHEDULERS}})
        for method, sweep, label in (
                ("fixed_immediate", "final_rq2", "edd_F0"),
                ("restricted_immediate", "final_rq2", "select_F0_mean"),
                ("fixed_push", "final_rq1", "submitted_rebalance")):
            path = OUTPUTS / sweep / f"scenario={case},decisions={label},seed={seed}"
            assert (path / "service.json").exists(), path
            orders = orders_of(path)
            rows.append({"scenario": case, "seed": seed, "method": method,
                         "provenance": "corrected_final_main",
                         "late_orders": int(orders.late.sum()),
                         "tardiness_min": float(orders.tard_min.sum()),
                         "order_count": len(orders)})
frame = pd.DataFrame(rows)
assert len(frame) == 100
assert frame.groupby(["scenario", "seed"]).order_count.nunique().eq(1).all()
frame.sort_values(["scenario", "seed", "method"]).to_csv(
    OUT / "pilot_runs.csv", index=False)
with gzip.open(OUT / "pilot_selected_decisions.csv.gz", "wt", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(decisions[0]))
    writer.writeheader()
    writer.writerows(decisions)
pd.DataFrame(decisions).groupby(["scenario", "policy", "selected_algorithm"]).size(
).rename("selections").reset_index().to_csv(OUT / "pilot_selection_counts.csv", index=False)
comparisons = []
for case, group in frame.groupby("scenario"):
    indexed = group.set_index(["method", "seed"])
    for first, reference in (("expanded_immediate", "fixed_immediate"),
                             ("expanded_immediate", "restricted_immediate"),
                             ("expanded_push", "fixed_push")):
        for measure in ("late_orders", "tardiness_min"):
            differences = (indexed.loc[first, measure].sort_index()
                           - indexed.loc[reference, measure].sort_index())
            n, mean, low, high = interval(differences)
            comparisons.append({"scenario": case, "method": first,
                                "reference": reference, "measure": measure,
                                "paired_n": n, "mean_difference": mean,
                                "ci95_low": low, "ci95_high": high})
pd.DataFrame(comparisons).to_csv(OUT / "pilot_paired_95ci.csv", index=False)
print(f"Pilot: {len(frame)} method-seed rows, {len(decisions)} selected decisions",
      flush=True)
