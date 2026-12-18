"""The ranker's late_orders objective counts late orders, not their lateness."""

from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, Job, Route, ScheduledJob, SchedulingSolution, WarehouseOrder,
)

from casim.decision_engine.solution_ranker import SolutionRanker


def _job(job_id, end, dues, job_due=None):
    orders = [WarehouseOrder(order_id=10 * job_id + k, due_date=due)
              for k, due in enumerate(dues)]
    route = Route(0.0, item_sequence=[], batch=BatchObject(job_id, orders))
    job = Job(job_id, 0.0, 0.0, min(dues) if dues else job_due, 0, route=route)
    return ScheduledJob(job=job, picker_id=1, start_time=0.0, end_time=end)


def _solution(*jobs):
    return SchedulingSolution(jobs=list(jobs), algo_name="test")


def test_each_order_counts_against_its_own_due_date():
    # Two orders on one tour ending at 100: one due at 90 (late), one at 120 (on time).
    ranker = SolutionRanker("late_orders")
    assert ranker.objective_value(_solution(_job(1, 100.0, [90.0, 120.0]))) == 1.0


def test_count_and_tardiness_rank_candidates_differently():
    # A: two orders slightly late (tardiness 2, two late); B: one order very late
    # (tardiness 50, one late).
    a = _solution(_job(1, 101.0, [100.0]), _job(2, 101.0, [100.0]))
    b = _solution(_job(1, 150.0, [100.0]), _job(2, 90.0, [100.0]))
    late, tardiness = SolutionRanker("late_orders"), SolutionRanker("tardiness")
    assert late.objective_value(a) > late.objective_value(b)
    assert tardiness.objective_value(a) < tardiness.objective_value(b)


def test_a_job_without_orders_counts_by_its_own_due_date():
    ranker = SolutionRanker("late_orders")
    assert ranker.objective_value(_solution(_job(1, 100.0, [], job_due=90.0))) == 1.0
    assert ranker.objective_value(_solution(_job(1, 80.0, [], job_due=90.0))) == 0.0


def test_late_orders_then_tardiness_prioritizes_count_and_breaks_ties():
    ranker = SolutionRanker("late_orders_then_tardiness")
    two_late = _solution(_job(1, 101.0, [100.0]), _job(2, 101.0, [100.0]))
    one_late = _solution(_job(1, 150.0, [100.0]), _job(2, 90.0, [100.0]))
    less_tard = _solution(_job(1, 125.0, [100.0]), _job(2, 90.0, [100.0]))
    assert ranker.objective_value(one_late) < ranker.objective_value(two_late)
    assert ranker.objective_value(less_tard) < ranker.objective_value(one_late)
