"""Run four final-sweep cells and check S4 propagation and unaffected traces."""

import json
from pathlib import Path

import pandas as pd

from casim.run import compose_scenario, run, sweep_overrides


scenario = Path("scenarios/ijpe")
root = scenario / "outputs/final_rq1"
old = scenario / "outputs"
base = compose_scenario(scenario, ["sweep=final_rq1"])
tasks = {name: overrides for name, overrides in sweep_overrides(base)}
selected = (
    "scenario=base,decisions=edd_pull,seed=0",
    "scenario=S2_full,decisions=edd_pull,seed=0",
    "scenario=S4_full,decisions=edd_pull,seed=0",
    "scenario=S24_full,decisions=edd_pull,seed=0",
)
for name in selected:
    path = root / name
    if not (path / "service.json").exists():
        cfg = compose_scenario(scenario, ["sweep=final_rq1", *tasks[name]], path)
        result = run(cfg)
        print(f"completed {name}: {result.event_count} events", flush=True)
    orders = pd.read_csv(path / "facts/orders.csv")
    assert orders.order_id.is_unique
    done = orders.dropna(subset=["completion"])
    assert (done.completion >= done.release_time).all()
    if name.startswith(("scenario=base", "scenario=S2_full")):
        archived = old / "rq1_check" / name
        assert (archived / "trace.json").exists(), archived
        assert json.loads((path / "trace.json").read_text()) == json.loads(
            (archived / "trace.json").read_text())
        pd.testing.assert_frame_equal(
            orders, pd.read_csv(archived / "facts/orders.csv"),
            check_exact=False, rtol=0, atol=1e-9)
        print(f"archived unaffected trace and orders match: {name}", flush=True)
    else:
        lists = pd.read_csv(scenario / "data/canonical/lists.csv")
        chosen = set(lists.loc[lists["list"] == "S4_full", "order_id"].astype(int))
        moved = orders[orders.order_id.isin(chosen)]
        assert len(moved) == 72
        wed_release = 4 * 86400 + 6 * 3600 + 30 * 60
        thu_due = 5 * 86400 + 9 * 3600 + 30 * 60
        assert moved.release_time.eq(wed_release).all()
        assert moved.due_date.eq(thu_due).all()
        completed_wed = moved.completion.lt(5 * 86400).sum()
        unfinished_wed = len(moved) - completed_wed
        log = json.loads((path / "decisions.json").read_text())["decision_log"]
        thursday_start = 5 * 86400 + 5 * 3600 + 30 * 60
        shift_start = [entry for entry in log if entry["time"] == thursday_start
                       and "PickerArrival" in entry["trigger"]]
        assert shift_start
        print(f"{name}: {completed_wed} S4 orders completed Wednesday, "
              f"{unfinished_wed} unfinished; {len(shift_start)} Thursday "
              "shift-start decisions", flush=True)
