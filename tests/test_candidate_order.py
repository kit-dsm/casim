"""The CoSy candidates are numbered in the order of the configured components, in
every process, and the ranker breaks equal scores by that number."""

import subprocess
import sys
from pathlib import Path

from casim.decision_engine.decision_engine import candidate_order
from casim.run import compose_scenario, prepare

ROOT = Path(__file__).resolve().parents[1]
MINIMAL = ROOT / "scenarios" / "minimal"
P = "casim.pipelines"
# Deliberately in no sorted order: the candidates must follow this list.
SCHEDULERS = ["FIFOScheduler", "EDDGiveUpScheduler", "SPTScheduler", "EDDScheduler",
              "LPTScheduler", "EDDThenSPTScheduler"]
COMPONENTS = ([f"{P}.problem_based_template.InstanceLoader",
               f"{P}.problem_based_template.OrdersProvider",
               f"{P}.subproblems.item_assingment.GreedyIA",
               f"{P}.subproblems.batching.FiFo",
               f"{P}.subproblems.picker_routing.SShape"]
              + [f"{P}.subproblems.scheduling.{name}" for name in SCHEDULERS]
              + [f"{P}.subproblems.waiting.NoWaitingNode"])
OVERRIDE = f"cosy_repo.components=[{','.join(COMPONENTS)}]"

ORDER_SCRIPT = """
import sys
from pathlib import Path
from casim.run import compose_scenario, prepare
cfg = compose_scenario(Path(sys.argv[1]), [sys.argv[3]], Path(sys.argv[2]))
solver = prepare(cfg).engine.solver_map["OBRSP"]
print(",".join(next(c for c in components if c.endswith("Scheduler"))
               for _, components in sorted(solver.components().items(),
                                           key=lambda item: int(item[0]))))
"""


def schedulers(tmp_path) -> list[str]:
    cfg = compose_scenario(MINIMAL, [OVERRIDE], tmp_path)
    solver = prepare(cfg).engine.solver_map["OBRSP"]
    return [next(c for c in components if c.endswith("Scheduler"))
            for _, components in sorted(solver.components().items(),
                                        key=lambda item: int(item[0]))]


def test_candidates_follow_the_configured_components(tmp_path):
    assert schedulers(tmp_path) == SCHEDULERS


def test_candidate_order_is_the_same_in_every_process(tmp_path):
    orders = {subprocess.run([sys.executable, "-c", ORDER_SCRIPT, str(MINIMAL),
                              str(tmp_path / str(i)), OVERRIDE], capture_output=True,
                             text=True, check=True).stdout.strip().splitlines()[-1]
              for i in range(3)}
    assert len(orders) == 1


def test_equal_scores_go_to_the_lowest_number():
    names = ["10:endpoint", "2:endpoint", "1:endpoint"]
    assert sorted(names, key=candidate_order) == ["1:endpoint", "2:endpoint", "10:endpoint"]
    scores = {"10:endpoint": 5.0, "2:endpoint": 5.0, "1:endpoint": 7.0}
    assert min(scores, key=lambda name: (scores[name], candidate_order(name))) == "2:endpoint"
