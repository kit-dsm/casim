"""Single-process timing of the RQ2 configurations."""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from scripts.ijpe import OUTPUTS


CONFIGS = ("edd_F0", "edd_spt_F0", "giveup_F0", "select_F0_mean")
REPORT = OUTPUTS / "final_report"
REPORT.mkdir(parents=True, exist_ok=True)


def available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    raise ValueError("MemAvailable is unavailable")


def processor() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


rows = []
casim = Path(sys.executable).with_name("casim")
for repetition in range(2):
    for decision in CONFIGS:
        run = REPORT / "timing" / f"{decision},rep={repetition}"
        command = [str(casim), "run", "scenarios/ijpe", f"decisions={decision}",
                   "variants=scenario2_full", "data_card.objective=tardiness",
                   "source.times.seed=0", "--output-dir", str(run)]
        before_load = os.getloadavg()[0]
        before_memory = available_gib()
        start = time.perf_counter()
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        elapsed = time.perf_counter() - start
        data = json.loads((run / "decisions.json").read_text())
        trace = json.loads((run / "trace.json").read_text())["trace_digest"]
        swept = OUTPUTS / "final_rq2" / (
            f"scenario=S2_full,decisions={decision},seed=0")
        expected = json.loads((swept / "trace.json").read_text())["trace_digest"]
        assert trace == expected
        solved = [entry for entry in data["decision_log"]
                  if entry["decision"] == "replan" and entry["candidates"]]
        rows.append({"decision": decision, "scenario": "S2_full", "seed": 0,
                     "repetition": repetition, "wall_s": elapsed,
                     "decision_s": sum(data[key] for key in (
                         "solve_seconds", "conversion_seconds", "apply_seconds")),
                     "solve_s": data["solve_seconds"],
                     "assignment_decisions": len(solved),
                     "solve_ms_per_assignment": 1000 * sum(
                         entry["solve_seconds"] for entry in solved) / len(solved),
                     "trace_matches_final_sweep": True, "workers": 1,
                     "load_before": before_load, "load_after": os.getloadavg()[0],
                     "mem_available_before_gib": before_memory,
                     "mem_available_after_gib": available_gib(),
                     "cpu": processor(), "logical_cpus": os.cpu_count(),
                     "os": platform.platform(), "python": platform.python_version()})
        print(f"timed {decision} repetition {repetition}: {elapsed:.2f} s", flush=True)
table = pd.DataFrame(rows)
table.to_csv(REPORT / "timing_final_rq2.csv", index=False)
table.groupby("decision")[["wall_s", "decision_s", "solve_ms_per_assignment"]].mean(
).reset_index().to_csv(REPORT / "timing_final_rq2_summary.csv", index=False)
