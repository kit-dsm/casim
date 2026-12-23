"""Resolved configurations of the S2 runs of sweep selection_pilot."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

from casim.run import compose_scenario, sweep_overrides
from scripts.ijpe import OUTPUTS


prior = Path.cwd() / "scenarios/ijpe"
current = Path.cwd() / "scenarios/ijpe"
report = OUTPUTS / "final_report/pilot"
report.mkdir(parents=True, exist_ok=True)
tasks = sweep_overrides(compose_scenario(prior, ["sweep=selection_pilot"]))
tasks = [(name, overrides) for name, overrides in tasks
         if name.startswith("scenario=S2_full,")]
assert len(tasks) == 20
rows = []
with gzip.open(report / "resolved_reused_s2_pilot.jsonl.gz", "wt") as handle:
    for name, overrides in tasks:
        run = prior / "outputs/selection_pilot" / name
        assert (run / "service.json").exists(), run
        cfg = compose_scenario(prior, ["sweep=selection_pilot", *overrides], run)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        present = OmegaConf.to_container(compose_scenario(
            current, ["sweep=selection_pilot", *overrides]), resolve=True)
        for section in ("source", "decisions", "data_card"):
            assert resolved[section] == present[section], (name, section)
        payload = json.dumps(resolved, sort_keys=True)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        handle.write(json.dumps({"run_name": name, "sha256": digest,
                                 "configuration": resolved}) + "\n")
        axes = dict(part.split("=", 1) for part in name.split(","))
        rows.append({"run_name": name, "scenario": axes["scenario"],
                     "policy": axes["policy"], "seed": axes["seed"],
                     "resolved_sha256": digest})
with (report / "reused_s2_pilot_config_index.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(report / "reused_s2_pilot_config_check.json").write_text(json.dumps({
    "runs_checked": len(rows), "scenario": "S2_full",
    "sections_identical_to_corrected_checkout": ["source", "decisions", "data_card"],
    "algorithm_source": "ware_ops_algos-pub"}, indent=2) + "\n")
print("Resolved 20 reused S2 pilot configurations", flush=True)
