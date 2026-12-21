"""Published-plan replay checks on the downloaded public Kris benchmark."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "scenarios" / "kris_replay"
INSTANCES = ROOT / "scenarios" / "casop_static" / "data" / "instances"
HAS_DATA = ((SCENARIO / "data" / "allSolutions.zip").exists() and
            (INSTANCES / "KrisSmallDataCorrected" / "instances_100_1.txt").exists())


def run_case(output: Path, *overrides: str) -> Path:
    result = subprocess.run(
        [sys.executable, "-m", "casim", "run", str(SCENARIO), *overrides,
         "--audit", "--output", str(output)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return output


@pytest.mark.skipif(not HAS_DATA, reason="public Kris archives have not been fetched")
def test_published_plan_replays_exact_tour_ends(tmp_path):
    output = run_case(tmp_path / "published")
    with (output / "facts" / "tours.csv").open(newline="") as handle:
        tours = list(csv.DictReader(handle))
    assert sorted(float(tour["end"]) for tour in tours) == [22272, 28476, 49152]
    assert sum(float(tour["end"]) - float(tour["start"]) for tour in tours) == 77628
    kpis = json.loads((output / "kpis.json").read_text())
    assert kpis["total_distance"] == 16976
    assert kpis["total_delayed"] == 0


def test_max_slack_assignment_enumerates_pickers():
    """Two tours due at 10 and one due at 30: the short-deadline tours go to different pickers."""
    spec = importlib.util.spec_from_file_location("kris_replay_source", SCENARIO / "source.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    max_slack_assignment = module.max_slack_assignment
    assignment = max_slack_assignment([8.0, 8.0, 12.0], [10.0, 10.0, 30.0], 2)
    assert assignment[0] != assignment[1]
    assert max_slack_assignment([5.0], [10.0], 2) == (0,)


@pytest.mark.skipif(not HAS_DATA, reason="public Kris archives have not been fetched")
def test_max_slack_redistributes_published_tours(tmp_path):
    """Same tours and total time as the published plan, more slack (840 s to 16,890 s)."""
    ends = {}
    for name, overrides in (("published", ()), ("max_slack", ("source.assignment=max_slack",))):
        output = run_case(tmp_path / name, "source.instance=instances_30_1", *overrides)
        with (output / "facts" / "tours.csv").open(newline="") as handle:
            tours = list(csv.DictReader(handle))
        with (output / "facts" / "orders.csv").open(newline="") as handle:
            orders = list(csv.DictReader(handle))
        ends[name] = sum(float(tour["end"]) - float(tour["start"]) for tour in tours)
        slack = min(float(order["due_date"]) - float(order["completion"]) for order in orders)
        assert slack == {"published": 840, "max_slack": 16890}[name]
    assert ends["published"] == ends["max_slack"] == 118860


@pytest.mark.skipif(not HAS_DATA, reason="public Kris archives have not been fetched")
def test_paired_policies_use_identical_line_times(tmp_path):
    draws = {}
    for policy, overrides in (
            ("published", ()),
            ("pull_published", ("decisions=pull_published", "cosy_repo=published_pull")),
            ("pull_simple", ("decisions=pull_simple", "cosy_repo=simple"))):
        output = run_case(tmp_path / policy, "source.instance=instances_138_1",
                          "source.pick_cv=0.5", "source.seed=11", *overrides)
        with (output / "facts" / "picks.csv").open(newline="") as handle:
            draws[policy] = {
                (int(row["order_id"]), int(row["article_id"])):
                    float(row["pick_end"]) - float(row["pick_start"])
                for row in csv.DictReader(handle)
            }
    assert draws["published"].keys() == draws["pull_published"].keys()
    assert draws["published"].keys() == draws["pull_simple"].keys()
    for key, duration in draws["published"].items():
        assert draws["pull_published"][key] == pytest.approx(duration, abs=1e-8)
        assert draws["pull_simple"][key] == pytest.approx(duration, abs=1e-8)
