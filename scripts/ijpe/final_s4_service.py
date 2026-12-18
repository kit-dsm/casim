"""S4 early release and the paired Wednesday/Thursday service."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.ijpe.departure_readiness import case_definitions, interval
from scripts.ijpe.report import orders_of


DAY = 86400
WED = 4 * DAY
THU = 5 * DAY
WED_SHIFT_END = WED + 14 * 3600 + 30 * 60


def metrics(path: Path, selected: set[int]) -> dict:
    orders = orders_of(path)
    assert selected <= set(orders.index)
    chosen = orders.loc[sorted(selected)]
    done = chosen.completion.fillna(np.inf)
    after_shift = chosen[(done > WED_SHIFT_END) & (done < THU)]
    assert after_shift.tour_start.le(WED_SHIFT_END).all()
    due_day = np.floor(orders.due_date / DAY).astype(int) * DAY
    result = {"order_count": len(orders), "s4_selected_orders": len(chosen),
              "s4_completed_wednesday": int((done < THU).sum()),
              "s4_completed_by_wednesday_shift_end": int((done <= WED_SHIFT_END).sum()),
              "s4_completed_after_shift_wednesday": int(
                  len(after_shift)),
              "s4_not_completed_wednesday": int((done >= THU).sum()),
              "s4_completed_thursday": int(((done >= THU) & (done < THU + DAY)).sum()),
              "s4_unobserved": int(chosen.completion.isna().sum()),
              "s4_late_thursday": int(chosen.late.sum()),
              "s4_tardiness_thursday_min": float(chosen.tard_min.sum()),
              "week_late_orders": int(orders.late.sum()),
              "week_tardiness_min": float(orders.tard_min.sum())}
    for label, day in (("wed", WED), ("thu", THU)):
        part = orders[due_day == day]
        result[f"{label}_due_orders"] = len(part)
        result[f"{label}_late_orders"] = int(part.late.sum())
        result[f"{label}_tardiness_min"] = float(part.tard_min.sum())
        result[f"{label}_open_late"] = int(part.open_late.sum())
        result[f"{label}_handed_over"] = int(part.handed_over.sum())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scenario = Path.cwd() / "scenarios/ijpe"
    cases, _, _, _ = case_definitions(scenario)
    index = pd.read_csv(args.index).fillna({"volume": ""})
    lookup = {(r.scenario, r.policy, int(r.seed)): r.run_dir for r in index.itertuples()}
    cells = ("S4", "S4_full", "S24", "S24_full")
    rows = []
    for case in cells:
        selected = next(rule["ids"] for rule in cases[case]
                        if rule["name"] == "scenario4")
        reference = ("base" if case.startswith("S4") else
                     "S2_full" if case.endswith("_full") else "S2")
        for r in index[index.scenario == case].itertuples():
            path = args.outputs / r.run_dir
            old_path = args.outputs / lookup[reference, r.policy, int(r.seed)]
            current, baseline = metrics(path, selected), metrics(old_path, selected)
            assert current["order_count"] == baseline["order_count"]
            assert current["s4_selected_orders"] == baseline["s4_selected_orders"]
            row = {"scenario": case, "volume": r.volume, "policy": r.policy,
                   "seed": int(r.seed), "reference": reference, **current}
            for name, value in current.items():
                row[f"reference_{name}"] = baseline[name]
                if name not in ("order_count", "s4_selected_orders"):
                    row[f"delta_{name}"] = value - baseline[name]
            rows.append(row)
    frame = pd.DataFrame(rows)
    assert len(frame) == (1200 if len(index) == 3300 else 800)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "s4_service_by_replication.csv", index=False)
    metrics_to_report = ("s4_completed_wednesday", "s4_not_completed_wednesday",
                         "s4_completed_after_shift_wednesday", "s4_late_thursday",
                         "s4_tardiness_thursday_min", "wed_late_orders",
                         "wed_tardiness_min", "thu_late_orders", "thu_tardiness_min",
                         "week_late_orders", "week_tardiness_min")
    means = frame.groupby(["scenario", "volume", "policy"])[
        list(metrics_to_report)].mean().reset_index()
    means.to_csv(args.out / "s4_service_summary.csv", index=False)
    paired = []
    for (case, volume, policy), group in frame.groupby(
            ["scenario", "volume", "policy"]):
        assert len(group) == 50
        for metric in metrics_to_report:
            n, mean, low, high = interval(group[f"delta_{metric}"])
            paired.append({"scenario": case, "volume": volume, "policy": policy,
                           "reference": group.reference.iloc[0], "measure": metric,
                           "paired_n": n, "mean_difference": mean,
                           "ci95_low": low, "ci95_high": high})
    pd.DataFrame(paired).to_csv(args.out / "s4_service_paired_95ci.csv", index=False)
    print(f"Read {len(frame)} S4-dependent completed runs", flush=True)


if __name__ == "__main__":
    main()
