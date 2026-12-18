"""Check that the configurations of sweep ``select_common`` differ only in the scheduler.

For every case of the sweep, composes the run of each decision file (seed 0) as
``casim run`` composes it, replaces the scheduler components of the decision ``replan`` by
one placeholder, drops the record of the chosen decision file, and asserts that the four
resolved configurations are then equal. Writes per case and decision file the scheduler
components, the hash of the resolved configuration without the seed (``config_hash``) and
the hash of the input data (``input_hash``: the data checksums and the time fit), to
``outputs/report/selection/configs_<sweep>.csv``.

    python -m scripts.ijpe.selection_configs [sweep]     (default select_common)
"""

from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd
from omegaconf import OmegaConf

from casim.run import compose_scenario, sweep_overrides
from scripts.ijpe import OUTPUTS, SCENARIO

SWEEP = sys.argv[1] if len(sys.argv) > 1 else "select_common"
SCHEDULER = "casim.pipelines.subproblems.scheduling."
VARYING = ("choices", "sweep")       # the file names chosen, not their content
PATHS = ("scenario_dir", "project_root", "instances_base", "cache_base")   # where it runs


def resolved(overrides: list[str]) -> dict:
    cfg = compose_scenario(SCENARIO, overrides)
    return OmegaConf.to_container(cfg, resolve=True)


def normalized(cfg: dict) -> tuple[dict, list[str]]:
    """The configuration with the replan scheduler as a placeholder, and the schedulers."""
    cfg = json.loads(json.dumps(cfg))
    components = cfg["decisions"]["replan"]["solver"]["repo"]["components"]
    schedulers = [c.removeprefix(SCHEDULER) for c in components if c.startswith(SCHEDULER)]
    cfg["decisions"]["replan"]["solver"]["repo"]["components"] = (
        [c for c in components if not c.startswith(SCHEDULER)] + ["<scheduler>"])
    for key in (*VARYING, *PATHS):
        cfg.pop(key, None)
    cfg["experiment"].pop("output_dir", None)
    cfg["source"]["times"].pop("seed", None)
    return cfg, schedulers


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def input_hash(cfg: dict) -> str:
    data = SCENARIO / "data"
    blob = (data / "SHA256SUMS.txt").read_bytes() + (data / cfg["source"]["times"]["fit"]).read_bytes()
    return hashlib.sha256(blob).hexdigest()[:16]


def main() -> None:
    runs = sweep_overrides(compose_scenario(SCENARIO, [f"sweep={SWEEP}"]))
    rows, by_case = [], {}
    for name, overrides in runs:
        parts = dict(part.split("=", 1) for part in name.split(","))
        if parts.get("seed", "0") != "0":
            continue
        cfg = resolved([f"sweep={SWEEP}", *overrides])
        rest, schedulers = normalized(cfg)
        case = parts.get("scenario", "base")
        by_case.setdefault(case, {})[cfg["choices"]["decisions"]] = rest
        rows.append({"case": case, "decisions": cfg["choices"]["decisions"],
                     "replan_schedulers": " ".join(schedulers),
                     "shift_start_schedulers": " ".join(
                         c.removeprefix(SCHEDULER) for c in
                         cfg["decisions"]["shift_start"]["solver"]["repo"]["components"]
                         if c.startswith(SCHEDULER)),
                     "replan_commitment": json.dumps(cfg["decisions"]["replan"]
                                                     ["commitment_policy"]),
                     "objective": cfg["data_card"]["objective"],
                     "fit": cfg["source"]["times"]["fit"],
                     "config_hash": digest(rest), "input_hash": input_hash(cfg)})
    table = pd.DataFrame(rows)
    for case, configs in by_case.items():
        first, *others = configs.values()
        for decisions, other in zip(list(configs)[1:], others):
            assert other == first, f"{case}: {decisions} differs beyond the scheduler"
    # Within a case the configurations hash equal once the scheduler is a placeholder.
    assert (table.groupby("case")["config_hash"].nunique() == 1).all()
    out = OUTPUTS / "report" / "selection"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"configs_{SWEEP}.csv", index=False)
    print(table.drop(columns=["replan_commitment"]).to_string(index=False))
    print(f"{len(by_case)} cases: the {table['decisions'].nunique()} configurations differ "
          "only in the replan scheduler")


if __name__ == "__main__":
    main()
