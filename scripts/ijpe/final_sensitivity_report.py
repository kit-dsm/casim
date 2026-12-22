"""Summary of the S4 lower-workload sensitivity runs."""

from pathlib import Path

import pandas as pd

from scripts.ijpe import OUTPUTS
from scripts.ijpe.departure_readiness import interval
from scripts.ijpe.report import orders_of


out = OUTPUTS / "final_report/sensitivity"
out.mkdir(parents=True, exist_ok=True)
rows = []
for case in ("S4_full", "S24_full"):
    for policy in ("algo_edd", "algo_selection"):
        for seed in range(50):
            name = f"scenario={case},decisions={policy},seed={seed}"
            for fit, sweep in (("lower_workload", "final_nogaps_s4"),
                               ("main_fit", "final_rq2")):
                path = OUTPUTS / sweep / name
                assert (path / "service.json").exists(), path
                orders = orders_of(path)
                rows.append({"scenario": case, "policy": policy, "seed": seed,
                             "fit": fit, "run_dir": path.relative_to(OUTPUTS).as_posix(),
                             "late_orders": int(orders.late.sum()),
                             "tardiness_min": float(orders.tard_min.sum()),
                             "order_count": len(orders)})
frame = pd.DataFrame(rows)
assert len(frame) == 400
assert frame.groupby(["scenario", "seed"]).order_count.nunique().eq(1).all()
frame.to_csv(out / "s4_lower_workload_runs.csv", index=False)
frame.groupby(["scenario", "fit", "policy"])[
    ["late_orders", "tardiness_min"]].mean().reset_index().to_csv(
        out / "s4_lower_workload_summary.csv", index=False)
paired = []
for case, group in frame.groupby("scenario"):
    indexed = group.set_index(["fit", "policy", "seed"])
    contrasts = (("lower_workload", "algo_selection", "lower_workload", "algo_edd"),
                 ("main_fit", "algo_selection", "main_fit", "algo_edd"),
                 ("lower_workload", "algo_selection", "main_fit", "algo_selection"),
                 ("lower_workload", "algo_edd", "main_fit", "algo_edd"))
    for fit, policy, ref_fit, ref_policy in contrasts:
        for measure in ("late_orders", "tardiness_min"):
            current = indexed.loc[(fit, policy), measure].sort_index()
            reference = indexed.loc[(ref_fit, ref_policy), measure].sort_index()
            n, mean, low, high = interval(current - reference)
            paired.append({"scenario": case, "fit": fit, "policy": policy,
                           "reference_fit": ref_fit, "reference_policy": ref_policy,
                           "measure": measure, "paired_n": n,
                           "mean_difference": mean, "ci95_low": low,
                           "ci95_high": high})
pd.DataFrame(paired).to_csv(out / "s4_lower_workload_paired_95ci.csv", index=False)
print(f"Sensitivity: {len(frame)} fit-policy-seed rows", flush=True)
