"""Wall-clock time of one simulated week per configuration of sweep ``select_common``.

Runs S2 at full volume, seed 0, once per configuration and repetition, one run at a time
in one process (``casim run`` without a sweep), and records the wall-clock time, the time the
run spent in decisions (solve, conversion, apply; from ``decisions.json``), the solved
assignment decisions, the load average before and after, and the processor. Each run's
trace digest is compared with the run of the same case and seed in the sweep, so the timed
run is the run that was analysed. Writes ``outputs/report/selection/timing_select_common.csv``.

    python -m scripts.ijpe.selection_timing [repetitions]     (default 2)
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time

import pandas as pd

from scripts.ijpe import OUTPUTS, ROOT

CONFIGS = ("edd_F0", "edd_spt_F0", "giveup_F0", "select_F0_mean")
REPETITIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
CASE = ("S2_full", "scenario2_full", 0)


def processor() -> str:
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main() -> None:
    scenario, variant, seed = CASE
    casim = os.path.join(os.path.dirname(sys.executable), "casim")
    rows = []
    for repetition in range(REPETITIONS):
        for config in CONFIGS:
            out = OUTPUTS / "select_common_timing" / f"{config},rep={repetition}"
            command = [casim, "run", "scenarios/ijpe", f"decisions={config}",
                       f"variants={variant}", "data_card.objective=tardiness",
                       f"source.times.seed={seed}", "--output-dir", str(out)]
            load_before = os.getloadavg()[0]
            started = time.perf_counter()
            subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            wall = time.perf_counter() - started
            load_after = os.getloadavg()[0]
            data = json.loads((out / "decisions.json").read_text())
            digest = json.loads((out / "trace.json").read_text())["trace_digest"]
            swept = OUTPUTS / "select_common" / f"scenario={scenario},decisions={config},seed={seed}"
            solved = [e for e in data["decision_log"] if e["decision"] == "replan"
                      and e["candidates"]]
            rows.append({"decisions": config, "case": scenario, "seed": seed,
                         "repetition": repetition, "wall_s": wall,
                         "decision_s": data["solve_seconds"] + data["conversion_seconds"]
                         + data["apply_seconds"],
                         "solve_s": data["solve_seconds"], "assignment_decisions": len(solved),
                         "solve_ms_per_assignment": 1e3 * sum(e["solve_seconds"] for e in solved)
                         / len(solved),
                         "same_trace_as_sweep": digest == json.loads(
                             (swept / "trace.json").read_text())["trace_digest"],
                         "workers": 1, "load_before": load_before, "load_after": load_after,
                         "cpu": processor(), "logical_cpus": os.cpu_count(),
                         "python": platform.python_version()})
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    path = OUTPUTS / "report" / "selection" / "timing_select_common.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(table.groupby("decisions")[["wall_s", "decision_s", "solve_ms_per_assignment"]]
          .mean().round(2).to_string())


if __name__ == "__main__":
    main()
