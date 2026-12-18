"""The study of docs/tutorial.md (scenarios/tutorial): fixing only the next tour lets the order
that arrives at 20 s join the second tour; fixing every tour gives it a tour of its own."""

import csv
import json

import pytest

from casim.run import compose_scenario, run
from tests.test_scenarios import ROOT

SCENARIO = ROOT / "scenarios" / "tutorial"


def _run(tmp_path, decisions):
    run(compose_scenario(SCENARIO, [f"decisions={decisions}"], tmp_path))
    kpis = json.loads((tmp_path / "kpis.json").read_text(encoding="utf-8"))
    with open(tmp_path / "facts" / "tours.csv", newline="", encoding="utf-8") as handle:
        tours = [(float(t["commit_time"]), float(t["start"]), float(t["end"]))
                 for t in csv.DictReader(handle)]
    log = json.loads((tmp_path / "decisions.json").read_text(encoding="utf-8"))["decision_log"]
    return kpis, tours, log


@pytest.mark.parametrize("decisions, n_tours, distance, makespan, mean, tours", [
    ("commit_all", 3, 108, 112, 62.75, [(0, 0, 42), (0, 42, 75), (75, 75, 112)]),
    ("commit_next", 2, 76, 80, 56.0, [(0, 0, 42), (42, 42, 80)])])
def test_the_tables_of_the_tutorial(tmp_path, decisions, n_tours, distance, makespan, mean,
                                    tours):
    kpis, actual, _ = _run(tmp_path, decisions)
    assert (kpis["num_tours"], kpis["total_distance"], kpis["makespan"]) == (
        n_tours, distance, makespan)
    assert kpis["mean_order_completion_time"] == pytest.approx(mean)
    assert actual == tours


def test_commit_next_extends_the_planned_tour_when_the_picker_returns(tmp_path):
    _, _, log = _run(tmp_path, "commit_next")
    by_time = {entry["time"]: entry for entry in log}
    assert by_time[20.0]["commands"] == []
    assert by_time[42.0]["commands"] == ["ReplaceSuffix", "Reschedule", "CommitTour"]
