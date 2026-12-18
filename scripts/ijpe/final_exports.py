"""Index of the final runs and their KPIs, with the KPI definitions of RQ1."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from scripts.ijpe import OUTPUTS
from scripts.ijpe import report


SWEEPS = {"rq1": "final_rq1", "rq2": "final_rq2"}
EXPECTED = {"rq1": 3300, "rq2": 2200}
POLICY_NAMES = {"APP": "Append only", "EDD": "EDD pull",
                "NOR": "No reaction", "ROL": "Rolling", "SUB": "Replan",
                "SR": "Replan + rebalance"}


def index(mode: str, output: Path) -> pd.DataFrame:
    sweep = SWEEPS[mode]
    runs = report.runs(sweep)
    assert len(runs) == EXPECTED[mode], (sweep, len(runs))
    rows = []
    for r in runs.itertuples():
        case = r.scenario
        policy = report.POLICIES[r.decisions] if mode == "rq1" else r.decisions
        trace = json.loads((r.path / "trace.json").read_text())
        rows.append({"dataset": mode, "scenario": case,
                     "volume": ("full" if case.endswith("_full") else
                                "" if case == "base" else "realistic"),
                     "policy": policy, "seed": r.seed,
                     "run_dir": r.path.relative_to(OUTPUTS).as_posix(),
                     "trace_digest": trace["trace_digest"],
                     "event_count": trace["event_count"]})
    frame = pd.DataFrame(rows).sort_values(["scenario", "policy", "seed"])
    assert frame.groupby(["scenario", "policy"]).seed.nunique().eq(50).all()
    assert not frame.duplicated(["scenario", "policy", "seed"]).any()
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / f"{mode}_run_index.csv", index=False)
    return frame


def rq1_kpis(frame: pd.DataFrame, output: Path) -> None:
    base = frame[frame.scenario == "base"].set_index(["policy", "seed"]).run_dir
    cases = report.sweep("final_rq1")["scenario"]
    events = {name: report.request(case) for name, case in cases.items()
              if name != "base"}
    picker_days = int(sum(report.SOURCE.roster.pickers))
    shift_h = report.SHIFT_END_H - report.SHIFT_START_H
    rows = []
    for i, r in enumerate(frame.itertuples(), 1):
        path = OUTPUTS / r.run_dir
        absolute = report.absolute_measures(path)
        tours = pd.read_csv(path / "facts/tours.csv").query("status == 'done'")
        busy_h = float((tours["end"] - tours["start"]).sum()) / 3600
        row = {"policy": r.policy, "name": POLICY_NAMES[r.policy],
               "scenario": r.scenario.removesuffix("_full"), "volume": r.volume,
               "seed": r.seed, "run_dir": r.run_dir, "trace_digest": r.trace_digest,
               "late_shift": absolute["late_shift"],
               "tard_shift_min": absolute["J_shift"],
               "open_late": absolute["open_late"],
               "handed_over": absolute["handed_over"],
               "idle_while_waiting_h": absolute["idle_while_waiting_min"] / 60,
               "busy_shift": busy_h / (picker_days * shift_h),
               "busy_net": busy_h / (picker_days * (shift_h - report.BREAKS_H))}
        if r.scenario != "base":
            reference = OUTPUTS / base[r.policy, r.seed]
            pair = report.paired(SimpleNamespace(path=path), reference,
                                 events[r.scenario],
                                 report.present(report.SOURCE.roster, events[r.scenario]))
            row.update({"affected": pair["affected"],
                        "aff_on_time": pair["aff_on_time"],
                        "aff_late": pair["aff_late"],
                        "aff_tard_min": pair["aff_tard_min"],
                        "d_unaff_late": (pair["d_unaff_late_in"]
                                         + pair["d_unaff_late_out"]),
                        "d_unaff_late_in": pair["d_unaff_late_in"],
                        "d_unaff_handed_over": pair["d_unaff_handed_over"]})
        rows.append(row)
        if i % 500 == 0:
            print(f"RQ1 KPIs read {i}/{len(frame)} runs", flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == 3300
    table.to_csv(output / "rq1_policy_kpis_runs.csv", index=False)
    measures = ("late_shift", "tard_shift_min", "open_late", "handed_over",
                "idle_while_waiting_h", "busy_shift", "busy_net", "affected",
                "aff_on_time", "aff_late", "aff_tard_min", "d_unaff_late",
                "d_unaff_handed_over")
    means = table.groupby(["scenario", "volume", "policy"])[list(measures)].mean(
        numeric_only=True).reset_index()
    means.to_csv(output / "rq1_policy_kpis_summary.csv", index=False)
    paired = []
    for (case, volume), cell in table.groupby(["scenario", "volume"]):
        ref = cell[cell.policy == "EDD"].set_index("seed")
        for policy, mine in cell.groupby("policy"):
            mine = mine.set_index("seed")
            for measure in measures:
                if measure == "affected":
                    continue
                values = (mine[measure].sort_index() - ref[measure].sort_index()).dropna()
                if not len(values):
                    continue
                mean, low, high = report.interval(values)
                paired.append({"scenario": case, "volume": volume,
                               "policy": policy, "reference": "EDD",
                               "measure": measure, "paired_n": len(values),
                               "mean_difference": mean, "ci95_low": low,
                               "ci95_high": high})
    pd.DataFrame(paired).to_csv(output / "rq1_policy_kpis_paired_95ci.csv",
                                index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rq1", "rq2"))
    parser.add_argument("--out", type=Path, default=OUTPUTS / "final_report")
    args = parser.parse_args()
    frame = index(args.mode, args.out)
    if args.mode == "rq1":
        rq1_kpis(frame, args.out)
    print(f"Indexed {len(frame)} completed {args.mode.upper()} runs", flush=True)


if __name__ == "__main__":
    main()
