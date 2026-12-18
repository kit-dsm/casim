"""Package the aggregate results of the final IJPE runs."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.ijpe import OUTPUTS


root = Path.cwd()
scenario = root / "scenarios/ijpe"
report = OUTPUTS / "final_report"
provenance = OUTPUTS / "final_provenance"
archive = OUTPUTS / "ijpe_final_evidence_corrected_s4_2026-12-15.zip"
required = [
    report / "rq1_run_index.csv",
    report / "rq1_policy_kpis_runs.csv",
    report / "rq1_policy_kpis_summary.csv",
    report / "rq1_policy_kpis_paired_95ci.csv",
    report / "rq2_run_index.csv",
    report / "rq2_strategy_runs.csv",
    report / "rq2_strategy_summary.csv",
    report / "rq2_strategy_paired_95ci.csv",
    report / "rq2_selection_decisions.csv.gz",
    report / "rq2_selection_counts_by_replication.csv",
    report / "rq2_selection_by_disruption_window.csv",
    report / "resolved_config_index.csv",
    *(report / f"resolved_{name}.jsonl.gz" for name in (
        "final_rq1", "final_rq2", "final_nogaps_s4", "final_pilot_s4")),
    report / "scenario_membership.csv",
    report / "verification.json",
    *(report / mode / name for mode in ("rq1_departures", "rq2_departures")
      for name in ("departure_groups_by_replication.csv", "replication_summary.csv",
                   "summary.csv", "paired_95ci.csv",
                   "weekly_not_ready_by_replication.csv",
                   "weekly_not_ready_summary.csv",
                   "weekly_not_ready_paired_95ci.csv",
                   "unaffected_vs_base_by_replication.csv",
                   "unaffected_vs_base_replication_summary.csv",
                   "unaffected_vs_base_95ci.csv")),
    *(report / mode / name for mode in ("rq1_s4_service", "rq2_s4_service")
      for name in ("s4_service_by_replication.csv", "s4_service_summary.csv",
                   "s4_service_paired_95ci.csv")),
    *(report / "pilot" / name for name in (
        "pilot_runs.csv", "pilot_selected_decisions.csv.gz",
        "pilot_selection_counts.csv", "pilot_paired_95ci.csv",
        "resolved_reused_s2_pilot.jsonl.gz",
        "reused_s2_pilot_config_index.csv",
        "reused_s2_pilot_config_check.json")),
    *(report / "sensitivity" / name for name in (
        "s4_lower_workload_runs.csv", "s4_lower_workload_summary.csv",
        "s4_lower_workload_paired_95ci.csv")),
    report / "timing_final_rq2.csv",
    report / "timing_final_rq2_summary.csv",
    provenance / "freeze.json",
]
assert all(path.is_file() for path in required), [
    str(path) for path in required if not path.is_file()]
for name in ("rq1", "rq2", "nogaps_s4", "pilot_s4", "configs"):
    assert (provenance / f"{name}.exit").read_text().strip() == "0", name
verification = json.loads((report / "verification.json").read_text())
assert verification["runs_checked"] == 5500

config_files = [scenario / "scenario.yaml"]
for folder in ("variants", "decisions", "data_card", "cosy_repo", "sweep"):
    config_files.extend(sorted((scenario / folder).rglob("*.yaml")))
files = sorted(set(required + config_files))
readme = """# Final IJPE evidence, corrected S4

It contains 3,300 RQ1 and
2,200 RQ2 completed main runs on the same Linux server, plus 200 corrected S4
lower-workload runs and 20 corrected S4 expanded-portfolio runs. The S2 expanded
pilot rows reuse unchanged earlier runs. Seeds and run configurations are recorded
in the resolved configuration files, including the 20 reused S2 pilot runs.
All simulation timestamps use 11 April 2026
as time zero.
The RQ1 and RQ2 sweeps each used six workers; the S4 sensitivity and pilot
used two workers. Timing repeats ran in one process after the sweeps.

S4 releases selected Thursday work on Wednesday at 06:30. Its original Thursday
10:00 synthetic dispatch and 09:30 picking deadline remain in force. In S2+S4,
the S4 Thursday 10:00 group and S2 Thursday 11:00 group are separate.

The departure group is a synthetic day-and-dispatch-slot cohort formed by
hash-assigning stores to configured dispatch slots, not an observed truck
assignment. It includes ordinary
orders sharing a target slot and selected orders completed before notification.
The primary bounded readiness delay is max(0, min(C,H)-b), where C is the latest
required completion (infinity if unobserved), b is the synthetic dispatch time
minus 30 minutes, and H is 14:30 on the dispatch day. Groups with b after H are
excluded from readiness KPIs. Exact same-day delay is separate and is unavailable
when completion is unobserved or occurs on another day. These measures are
simulated picking readiness, not actual truck waiting time.

Candidate ranking uses planned cumulative tardiness on planned completion times.
Operational evaluation uses realized completion times and shift-bounded tardiness,
including unfinished orders capped at the end of the modeled shift. Plans can
therefore rank differently from realized outcomes, especially for deadlines
after shift end or orders left unfinished.

All contrasts pair the same scenario, seed and policy or strategy, as identified
in their CSV columns. CI columns are two-sided 95% Student-t intervals across
paired replications. `rq2_selection_decisions.csv.gz` has the existing decision
timestamp, candidate scores, winner and scenario disruption timestamps. Pilot
decision metadata is in `pilot/pilot_selected_decisions.csv.gz`.
`rq2_selection_by_disruption_window.csv` counts selections in the hour before
and after the nearest scenario disruption, with other times kept separate.

The package holds group counts, latest completion, completion coverage, the
matched same-slot baseline, selected cohort counts and provenance hashes. Per-order
records are in each run's `facts/orders.csv`; the `run_dir` columns name the run.

`provenance/freeze.json` records server environment, dependencies and hashes of
code, data and algorithm source. `verification.json` reports cross-run and
unchanged-case checks. Configuration YAML and fully resolved per-run JSONL files
are included.
"""

prefix = "ijpe_final_evidence/"
manifest = []
with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as handle:
    handle.writestr(prefix + "README.md", readme)
    for path in files:
        if path.is_relative_to(report):
            name = "results/" + path.relative_to(report).as_posix()
        elif path.is_relative_to(provenance):
            name = "provenance/" + path.relative_to(provenance).as_posix()
        else:
            name = "configuration/" + path.relative_to(scenario).as_posix()
        blob = path.read_bytes()
        handle.writestr(prefix + name, blob)
        manifest.append({"path": name, "bytes": len(blob),
                         "sha256": hashlib.sha256(blob).hexdigest()})
    handle.writestr(prefix + "manifest.json", json.dumps({
        "created_at": datetime.now().astimezone().isoformat(),
        "archive": archive.name, "entries": manifest}, indent=2) + "\n")
print(f"Package: {archive} ({archive.stat().st_size} bytes, "
      f"{len(manifest)} source files)", flush=True)
