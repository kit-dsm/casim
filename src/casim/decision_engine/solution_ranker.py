"""Score feasible plan candidates using the warehouse objective and edit cost."""

from __future__ import annotations

from functools import singledispatch

from ware_ops_algos.algorithms.algorithm_interfaces import (
    AlgorithmSolution, CombinedRoutingSolution, SchedulingSolution, WaitingSolution,
)
from casim.planning.commands import CancelTour, ReplaceSuffix, Reschedule

# late_orders_then_tardiness: late orders first, tardiness (seconds) only between plans
# with as many late orders; small enough that a week of tardiness stays below one order.
TARDINESS_WEIGHT = 1e-10

from casim.decision_engine.sampled_ranking import (
    TARDINESS_WEIGHT, BeliefDraws, belief_of, expected_objective, sampled_ends,
)


def _jobs_objective(jobs, objective: str) -> float:
    if objective == "distance":
        return sum(job.job.distance for job in jobs)
    if objective == "makespan":
        return max((job.end_time for job in jobs), default=0.0)
    if objective == "mean_order_completion_time":
        count = sum(len(job.order_numbers) for job in jobs)
        return (sum(job.end_time * len(job.order_numbers) for job in jobs)
                / count if count else 0.0)
    if objective == "tardiness":
        return sum(job.tardiness for job in jobs)
    if objective == "late_orders":
        # Orders of the plan that end after their own due date; a job without
        # orders counts once if it ends after its due date. Ties between
        # candidates go by candidate name, as for every objective.
        late = 0
        for job in jobs:
            batch = job.job.route.batch if job.job.route is not None else None
            if batch is None or not batch.orders:
                late += job.tardiness > 0
                continue
            late += sum(order.due_date is not None and job.end_time > order.due_date
                        for order in batch.orders)
        return float(late)
    if objective == "late_orders_then_tardiness":
        return (_jobs_objective(jobs, "late_orders")
                + TARDINESS_WEIGHT * _jobs_objective(jobs, "tardiness"))
    raise ValueError(f"No {objective} objective for scheduled jobs")


@singledispatch
def _objective_value(solution: AlgorithmSolution, objective: str) -> float:
    raise ValueError(f"No {objective} objective for {type(solution).__name__}")


@_objective_value.register
def _(solution: SchedulingSolution, objective: str) -> float:
    return _jobs_objective(solution.jobs, objective)


@_objective_value.register
def _(solution: WaitingSolution, objective: str) -> float:
    return _jobs_objective(solution.jobs, objective)


@_objective_value.register
def _(solution: CombinedRoutingSolution, objective: str) -> float:
    if objective == "distance":
        return sum(route.distance for route in solution.routes)
    raise ValueError(f"No {objective} objective for {type(solution).__name__}")


class SolutionRanker:
    """Objective plus ``change_penalty`` per changed tour; lower is better.

    With ``samples`` > 0 a schedule's objective is its expectation over that
    many draws of the planner's belief (``sampled_ranking``; ``mean``: every draw at
    the belief's mean), dispatched with the roster if the planner holds it; otherwise,
    and for
    a solution that is not a schedule, the objective of the plan as planned.
    """

    def __init__(self, objective: str, change_penalty: float = 0.0,
                 samples: int = 0, seed: int = 0, mean: bool = False):
        if change_penalty < 0:
            raise ValueError("change_penalty must be nonnegative")
        if samples < 0:
            raise ValueError("samples must be nonnegative")
        self.objective = objective
        self.change_penalty = change_penalty
        self.samples = samples
        self.seed = seed
        self.mean = mean
        self._draws: BeliefDraws | None = None

    def objective_value(self, solution: AlgorithmSolution, snapshot=None) -> float:
        if (self.samples and snapshot is not None and isinstance(solution, SchedulingSolution)
                and solution.jobs):
            if self._draws is None:
                self._draws = BeliefDraws(belief_of(snapshot), self.samples, self.seed,
                                          self.mean)
            ends = sampled_ends(solution, snapshot, self._draws)
            return expected_objective(solution, ends, self.objective)
        return _objective_value(solution, self.objective)

    @staticmethod
    def changed(commands) -> int:
        return len({command.tour_id for command in commands
                    if isinstance(command, (CancelTour, ReplaceSuffix, Reschedule))})

    def score(self, solution, commands, snapshot=None) -> float:
        return (self.objective_value(solution, snapshot)
                + self.change_penalty * self.changed(commands))

    def select_best(self, feasible: dict[str, tuple[object, tuple]]):
        if not feasible:
            raise ValueError("No feasible candidate solution")
        scores = {name: self.score(solution, commands)
                  for name, (solution, commands) in feasible.items()}
        name = min(scores, key=lambda candidate: (scores[candidate], candidate))
        solution, commands = feasible[name]
        return solution, commands, name, scores[name]
