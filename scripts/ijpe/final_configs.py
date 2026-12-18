"""Fully resolved configuration of every final run."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

from casim.run import compose_scenario, sweep_overrides


scenario = Path("scenarios/ijpe")
output = scenario / "outputs/final_report"
output.mkdir(parents=True, exist_ok=True)
sizes = {"final_rq1": 3300, "final_rq2": 2200,
         "final_nogaps_s4": 200, "final_pilot_s4": 20}
rows = []
for sweep, expected in sizes.items():
    tasks = sweep_overrides(compose_scenario(scenario, [f"sweep={sweep}"]))
    assert len(tasks) == expected, (sweep, len(tasks))
    with gzip.open(output / f"resolved_{sweep}.jsonl.gz", "wt",
                   encoding="utf-8") as handle:
        for name, overrides in tasks:
            run_dir = scenario / "outputs" / sweep / name
            cfg = compose_scenario(scenario, [f"sweep={sweep}", *overrides], run_dir)
            resolved = OmegaConf.to_container(cfg, resolve=True)
            payload = json.dumps(resolved, sort_keys=True)
            digest = hashlib.sha256(payload.encode()).hexdigest()
            handle.write(json.dumps({"run_name": name, "sha256": digest,
                                     "configuration": resolved}) + "\n")
            axes = dict(part.split("=", 1) for part in name.split(","))
            case = axes.get("scenario", "S4_full")
            rows.append({"sweep": sweep, "run_name": name, "scenario": case,
                         "policy": axes.get("decisions", axes.get("policy")),
                         "seed": axes["seed"], "resolved_sha256": digest})
    print(f"Resolved {expected} configurations for {sweep}", flush=True)
with (output / "resolved_config_index.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
