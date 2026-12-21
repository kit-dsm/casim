"""The ranker's expectation over the planner's belief (``sampled_ranking``)."""

from types import SimpleNamespace

import numpy as np
import pytest
from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, PickPosition, Route, WarehouseOrder,
)
from ware_ops_algos.algorithms.scheduling.scheduling import (
    EDDScheduling, SPTScheduling, build_jobs,
)
from ware_ops_algos.domain_models import Resource, Resources, ResourceType
from ware_ops_algos.domain_models.planner_information import (
    InformationType, PlannerInformation,
)

from casim.decision_engine.sampled_ranking import expected_objective
from casim.decision_engine.solution_ranker import SolutionRanker
from casim.domain_objects.process_truth import EmpiricalProcessingTimes

POINT = EmpiricalProcessingTimes((), ((30.0,),), (10.0,))
SPREAD = EmpiricalProcessingTimes((), ((10.0, 10.0, 10.0, 10.0, 90.0),),
                                  (5.0, 15.0), order_sd=0.3)


def _routes(specs):
    """One order per route: (order id, distance, due date, line amounts)."""
    routes = []
    for order_id, distance, due, amounts in specs:
        lines = tuple(PickPosition(order_id, k, amount, (0, 0), 0)
                      for k, amount in enumerate(amounts))
        order = WarehouseOrder(order_id=order_id, due_date=due, pick_positions=lines)
        routes.append(Route(distance, item_sequence=list(lines),
                            batch=BatchObject(order_id, [order])))
    return routes


def _case(belief, n_pickers=2, available_from=None):
    pickers = [Resource(id=i, speed=2.0, tour_setup_time=belief.expected_setup_s,
                        pick_time_model=belief.expected_pick_time())
               for i in range(n_pickers)]
    resources = Resources(ResourceType.HUMAN, pickers)
    available_from = available_from or {i: 0.0 for i in range(n_pickers)}
    jobs = build_jobs(_routes([(1, 40.0, 90.0, [1, 2]), (2, 10.0, 60.0, [1]),
                               (3, 80.0, 120.0, [3, 1, 1]), (4, 20.0, 70.0, [1])]),
                      resources, release_time=0.0)
    snapshot = SimpleNamespace(
        information=PlannerInformation(InformationType.PROCESS_INFORMATION,
                                       {"process_times": belief}),
        dynamic_warehouse_info=SimpleNamespace(
            plan=SimpleNamespace(time=0.0, available_from=available_from)),
        resources=resources)
    return resources, available_from, jobs, snapshot


@pytest.mark.parametrize("objective",
                         ["tardiness", "late_orders", "late_orders_then_tardiness"])
def test_a_point_belief_gives_the_planned_objective(objective):
    resources, available, jobs, snapshot = _case(POINT, available_from={0: 5.0, 1: 0.0})
    solution = EDDScheduling(resources, available_from=available).solve(jobs)
    planned = SolutionRanker(objective).objective_value(solution)
    sampled = SolutionRanker(objective, samples=8).objective_value(solution, snapshot)
    assert sampled == pytest.approx(planned, rel=0, abs=1e-9)


def test_candidates_meet_the_same_draws():
    # The same schedule scored by two rankers, and twice by one, gives one value;
    # a tour's draws do not depend on the candidate that lists it.
    resources, available, jobs, snapshot = _case(SPREAD)
    edd = EDDScheduling(resources, available_from=available).solve(jobs)
    spt = SPTScheduling(resources, available_from=available).solve(jobs)
    ranker = SolutionRanker("tardiness", samples=64, seed=3)
    first = ranker.objective_value(edd, snapshot)
    ranker.objective_value(spt, snapshot)
    assert ranker.objective_value(edd, snapshot) == first
    assert SolutionRanker("tardiness", samples=64, seed=3).objective_value(
        edd, snapshot) == first
    draws = ranker._draws
    by_tour = {job.job.order_numbers: job for job in spt.jobs}
    for job in edd.jobs:
        assert np.array_equal(draws.seconds(0.0, job, 2.0),
                              draws.seconds(0.0, by_tour[job.job.order_numbers], 2.0))


def test_sampled_times_vary_and_keep_the_belief_mean():
    resources, available, jobs, snapshot = _case(SPREAD)
    solution = EDDScheduling(resources, available_from=available).solve(jobs)
    ranker = SolutionRanker("tardiness", samples=4000)
    ranker.objective_value(solution, snapshot)
    job = solution.jobs[0]
    seconds = ranker._draws.seconds(0.0, job, 2.0)
    planned = job.end_time - job.start_time
    assert seconds.std() > 1.0
    assert seconds.mean() == pytest.approx(planned, rel=0.05)


def test_expected_objective_counts_orders_and_breaks_ties_by_tardiness():
    resources, available, jobs, snapshot = _case(POINT)
    solution = EDDScheduling(resources, available_from=available).solve(jobs)
    due = np.array([job.job.due_date for job in solution.jobs])
    ends = np.vstack([due - 1.0, due + 1.0])    # all on time, then all late by 1 s
    assert expected_objective(solution, ends, "late_orders") == 2.0
    assert expected_objective(solution, ends, "tardiness") == 2.0
    lexicographic = expected_objective(solution, ends, "late_orders_then_tardiness")
    assert 2.0 < lexicographic < 2.0 + 1e-6


def test_sampling_needs_the_belief():
    resources, available, jobs, snapshot = _case(POINT)
    solution = EDDScheduling(resources, available_from=available).solve(jobs)
    snapshot.information = None
    with pytest.raises(ValueError, match="process_times"):
        SolutionRanker("tardiness", samples=4).objective_value(solution, snapshot)


def _one_picker_case(roster):
    pickers = [Resource(id=0, speed=2.0, tour_setup_time=POINT.expected_setup_s,
                        pick_time_model=POINT.expected_pick_time())]
    resources = Resources(ResourceType.HUMAN, pickers)
    # Three single-line tours of 40 s each (setup 10, line 30, no walk).
    jobs = build_jobs(_routes([(1, 0.0, 1e6, [1]), (2, 0.0, 1e6, [1]), (3, 0.0, 1e6, [1])]),
                      resources, release_time=0.0)
    snapshot = SimpleNamespace(
        information=PlannerInformation(InformationType.PROCESS_INFORMATION,
                                       {"process_times": POINT, "roster": roster}),
        dynamic_warehouse_info=SimpleNamespace(
            plan=SimpleNamespace(time=0.0, available_from={0: 0.0})),
        resources=resources)
    solution = EDDScheduling(resources, available_from={0: 0.0}).solve(jobs)
    return solution, snapshot


def test_the_roster_delays_tours_as_the_simulator_does():
    from casim.decision_engine.sampled_ranking import BeliefDraws, sampled_ends
    from casim.domain_objects.roster import RosterCalendar
    # A break at 50 for 30 s, taken when the tour running then ends (80), so the
    # third tour starts at 110; a shift end at 120 holds nothing back here.
    roster = RosterCalendar(arrivals=((0, 0.0), (0, 1000.0)),
                            departures=((0, 50.0, 30.0), (0, 120.0, None)))
    solution, snapshot = _one_picker_case(roster)
    ends = sampled_ends(solution, snapshot, BeliefDraws(POINT, 2, 0))
    assert ends.tolist() == [[40.0, 80.0, 150.0]] * 2
    # A shift end at 70: the third tour waits for the next arrival.
    roster = RosterCalendar(arrivals=((0, 0.0), (0, 1000.0)),
                            departures=((0, 70.0, None),))
    solution, snapshot = _one_picker_case(roster)
    ends = sampled_ends(solution, snapshot, BeliefDraws(POINT, 1, 0))
    assert ends.tolist() == [[40.0, 80.0, 1040.0]]


def test_mean_draws_are_the_belief_means():
    resources, available, jobs, snapshot = _case(SPREAD)
    solution = EDDScheduling(resources, available_from=available).solve(jobs)
    planned = SolutionRanker("tardiness").objective_value(solution)
    at_mean = SolutionRanker("tardiness", samples=1, mean=True).objective_value(
        solution, snapshot)
    assert at_mean == pytest.approx(planned, rel=0, abs=1e-9)
