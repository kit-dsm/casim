"""EDD with a shortest-first tie-break (IJPE: tours of one dispatch slot share a due date)."""

from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.algorithms.algorithm_interfaces import BatchObject, Job, Route
from ware_ops_algos.domain_models import Resource, Resources, ResourceType

from casim.pipelines.card_components import card_matches_component
from casim.pipelines.subproblems.scheduling import EDDScheduler, EDDThenSPTScheduler


def _order(scheduler_class, specs):
    jobs = [Job(job_id, duration, 0.0, due, 0,
                route=Route(duration, item_sequence=[], batch=BatchObject(job_id, [])))
            for job_id, duration, due in specs]
    resources = Resources(ResourceType.HUMAN, [
        Resource(id=1, speed=1, time_per_pick=0, tour_setup_time=0)])
    component = scheduler_class.__new__(scheduler_class)
    component._load_resources = lambda: resources
    scheduled = component._get_inited_scheduler({1: 0.0}).solve(jobs).jobs
    return [entry.job.job_id for entry in scheduled]


def test_ties_in_due_date_go_shortest_first_and_due_dates_still_lead():
    # (job id, duration, due): jobs 1 to 3 share a slot, job 4 is due later and short
    specs = ((1, 30, 100), (2, 10, 100), (3, 20, 100), (4, 5, 200))
    assert _order(EDDScheduler, specs) == [1, 2, 3, 4]
    assert _order(EDDThenSPTScheduler, specs) == [2, 3, 1, 4]


def test_the_edd_card_applies_to_the_tie_break_variant():
    cards = [card for card in load_packaged_algo_cards()
             if card_matches_component(card, EDDThenSPTScheduler)]
    assert [card.algo_name for card in cards] == ["EDDScheduler"]
