"""Checks of the final runs and of the cases they share with sweep select_common."""

import csv
import hashlib
import os
import json
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from scripts.ijpe import OUTPUTS
from scripts.ijpe.departure_readiness import case_definitions


root = Path.cwd()
scenario = root / "scenarios/ijpe"
report = OUTPUTS / "final_report"
freeze = json.loads((OUTPUTS / "final_provenance/freeze.json").read_text())
for key in ("code_files", "input_files"):
    for record in freeze[key]:
        path = root / record["path"]
        data = path.read_bytes()   # the freeze hashed the server copy, whose files had CRLF endings
        assert record["sha256"] in {hashlib.sha256(data).hexdigest(),
                                    hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()}, path
algorithms = Path(os.environ.get("IJPE_ALGORITHMS_SOURCE", root.parent / "ware_ops_algos-pub"))
algorithms_hash = hashlib.sha256()
for path in sorted(algorithms.rglob("*.py")):
    algorithms_hash.update(path.relative_to(algorithms).as_posix().encode() + b"\0")
    algorithms_hash.update(hashlib.sha256(path.read_bytes()).digest())
assert algorithms_hash.hexdigest() == freeze["algorithms_source_sha256"]

cases, _, _, _ = case_definitions(scenario)
membership = defaultdict(set)
counts = defaultdict(set)
checked = 0
for mode, expected in (("rq1", 3300), ("rq2", 2200)):
    index = pd.read_csv(report / f"{mode}_run_index.csv")
    assert len(index) == expected
    for r in index.itertuples():
        path = OUTPUTS / r.run_dir
        assert (path / "service.json").exists()
        s4_ids = (next(rule["ids"] for rule in cases[r.scenario]
                       if rule["name"] == "scenario4")
                  if r.scenario in ("S4", "S4_full", "S24", "S24_full") else set())
        ids = set()
        affected = set()
        with (path / "facts/orders.csv").open(newline="") as handle:
            for order in csv.DictReader(handle):
                order_id = int(order["order_id"])
                assert order_id not in ids, r.run_dir
                ids.add(order_id)
                if order["affected"] == "True":
                    affected.add(order_id)
                release = float(order["release_time"])
                assert math.isfinite(float(order["due_date"]))
                if order["tour_start"]:
                    assert float(order["tour_start"]) >= release - 1e-9
                if order["completion"]:
                    assert float(order["completion"]) >= release - 1e-9
                if order_id in s4_ids:
                    assert release == 4 * 86400 + 6 * 3600 + 30 * 60
                    assert float(order["due_date"]) == (
                        5 * 86400 + 9 * 3600 + 30 * 60)
        selected = {i for rule in cases[r.scenario] for i in rule["ids"]}
        assert affected == selected, (r.run_dir, len(affected), len(selected))
        digest = hashlib.sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()
        membership[(mode, r.scenario)].add(digest)
        counts[(mode, r.scenario)].add(len(ids))
        checked += 1
assert checked == 5500
assert all(len(value) == 1 for value in membership.values())
assert all(len(value) == 1 for value in counts.values())
for mode in ("rq1", "rq2"):
    base = membership[mode, "base"]
    for case in ("S1", "S1_full", "S2", "S2_full", "S4", "S4_full",
                 "S24", "S24_full"):
        assert membership[mode, case] == base

old = OUTPUTS / "select_common"
index = pd.read_csv(report / "rq2_run_index.csv")
unaffected = {"base", "S1", "S1_full", "S2", "S2_full", "S3", "S3_full"}
same_traces = 0
for r in index[index.scenario.isin(unaffected)].itertuples():
    name = f"scenario={r.scenario},decisions={r.policy},seed={r.seed}"
    prior = json.loads((old / name / "trace.json").read_text())
    assert r.trace_digest == prior["trace_digest"], name
    same_traces += 1
assert same_traces == 1400

old_rq1 = pd.read_csv(report / "previous_policy_kpis_runs.csv").fillna({"volume": ""})
new_rq1 = pd.read_csv(report / "rq1_policy_kpis_runs.csv").fillna({"volume": ""})
keys = ["scenario", "volume", "policy", "seed"]
matched = new_rq1.merge(old_rq1, on=keys, suffixes=("_new", "_old"))
matched = matched[~matched.scenario.isin(("S4", "S24"))]
assert len(matched) == 2100
maximum = {}
for measure in ("late_shift", "tard_shift_min", "open_late", "handed_over",
                "affected", "aff_on_time", "aff_late", "aff_tard_min",
                "d_unaff_late", "d_unaff_handed_over"):
    a = matched[f"{measure}_new"]
    b = matched[f"{measure}_old"]
    delta = (a - b).abs().dropna()
    maximum[measure] = float(delta.max()) if len(delta) else 0.0
    assert maximum[measure] < 1e-7, (measure, maximum[measure])

checks = {"runs_checked": checked, "unaffected_rq2_trace_matches": same_traces,
          "unaffected_rq1_matched_runs": len(matched),
          "unaffected_rq1_max_abs_differences": maximum,
          "order_counts": {f"{mode}:{case}": next(iter(value))
                           for (mode, case), value in counts.items()},
          "code_input_algorithm_hashes_match_freeze": True,
          "scenario_membership_policy_independent": True}
(report / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
print(json.dumps({key: value for key, value in checks.items()
                  if key not in ("order_counts", "unaffected_rq1_max_abs_differences")},
                 indent=2), flush=True)
