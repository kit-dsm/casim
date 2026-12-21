"""Choose a feasible decision candidate and its plan commitments."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from functools import singledispatch
from time import perf_counter

from ware_ops_algos.algorithms.algorithm_interfaces import (
    AlgorithmSolution, BatchingSolution, CombinedRoutingSolution,
    SchedulingSolution, WaitingSolution,
)
from casim.planning.commands import Command, CreateTour, Reschedule
from casim.planning.conversion import decision_effects, to_commands
from casim.planning.validation import check as validate_commands

from casim.decision_engine.commitment_policies import CommitmentPolicy
from casim.decision_engine.interfaces import DecisionSolver
from casim.decision_engine.solution_ranker import SolutionRanker
from casim.domain_objects.sim_domain import SimWarehouseDomain
from casim.outputs.tracker import DecisionTracker


@singledispatch
def _solution_order_ids(solution: AlgorithmSolution) -> frozenset[int]:
    return frozenset()


@_solution_order_ids.register
def _(solution: BatchingSolution) -> frozenset[int]:
    return frozenset(order_id for batch in solution.batches
                     for order_id in batch.order_numbers)


@_solution_order_ids.register
def _(solution: SchedulingSolution) -> frozenset[int]:
    return frozenset(order_id for job in solution.jobs
                     for order_id in job.order_numbers)


@_solution_order_ids.register
def _(solution: WaitingSolution) -> frozenset[int]:
    return frozenset(order_id for job in solution.jobs
                     for order_id in job.order_numbers)


@_solution_order_ids.register
def _(solution: CombinedRoutingSolution) -> frozenset[int]:
    return frozenset(order_id for route in solution.routes
                     for order_id in route.batch.order_numbers)


@dataclass(frozen=True)
class DecisionResult:
    commands: tuple[Command, ...]
    waiting: bool = False
    reconsider_at: float | None = None
    solver_name: str | None = None
    objective_value: float | None = None
    solve_seconds: float = 0.0
    conversion_seconds: float = 0.0
    candidate_scores: tuple[tuple[str, float | None], ...] = ()


def bind_start_times(commands: tuple[Command, ...], mode: str) -> tuple[Command, ...]:
    """Set each new or rescheduled tour's earliest start by the decision's ``start_times``.

    ``binding``: the scheduled start is the earliest start; ``forecast``: none.
    """
    bound = []
    for command in commands:
        if isinstance(command, CreateTour):
            command = replace(command, earliest_start=(
                command.job.start_time if mode == "binding" else None))
        elif isinstance(command, Reschedule):
            command = replace(command, earliest_start=(
                command.start_time if mode == "binding" else None))
        bound.append(command)
    return tuple(bound)


def candidate_order(name: str) -> tuple:
    """A candidate's place: its number (``"<number>:<endpoint>"``, numbered by the
    solver in the order of its configured components), then its name."""
    number, _, _ = name.partition(":")
    return (int(number), name) if number.isdigit() else (float("inf"), name)


class DecisionEngine:
    def __init__(self, solver_map: dict[str, DecisionSolver],
                 solution_rankers: dict[str, SolutionRanker],
                 commitment_policies: dict[str, CommitmentPolicy],
                 start_times: dict[str, str] | None = None):
        if set(solver_map) != set(solution_rankers):
            raise ValueError("solver_map and solution_rankers must have the same decision names")
        self.solver_map = solver_map
        self.solution_rankers = solution_rankers
        self.commitment_policies = commitment_policies
        self.start_times = start_times or {}
        self.decision_tracker = DecisionTracker()
        self._accepted_choices: dict[str, tuple[AlgorithmSolution, str]] = {}

    def on_trigger(self, state_snapshot: SimWarehouseDomain, action=None) -> DecisionResult:
        dynamic = state_snapshot.dynamic_warehouse_info
        decision = dynamic.context.decision
        plan = dynamic.plan
        commands: tuple[Command, ...] = ()
        waiting = dynamic.memory.waiting
        reconsider_at = dynamic.memory.reconsider_at
        chosen_name = None
        objective_value = None
        solve_seconds = 0.0
        conversion_seconds = 0.0
        candidate_scores: tuple[tuple[str, float | None], ...] = ()

        if dynamic.context.solve and decision in self.solver_map:
            started = perf_counter()
            candidates = self.solver_map[decision].solve(state_snapshot)
            solve_seconds = perf_counter() - started
            conversion_start = perf_counter()
            feasible = {}
            for name, solution in candidates.items():
                proposal = to_commands(solution, plan)
                if not validate_commands(proposal, plan):
                    feasible[name] = (solution, proposal)
            conversion_seconds = perf_counter() - conversion_start
            if not feasible:
                raise ValueError(f"{decision}: no feasible candidate solution")
            scores = {}
            for name, (candidate, proposal) in feasible.items():
                try:
                    scores[name] = self.solution_rankers[decision].score(
                        candidate, proposal, state_snapshot)
                except ValueError:
                    # A single candidate can be accepted without a rankable
                    # objective, as before; its unavailable score is explicit.
                    if len(feasible) != 1:
                        raise
                    scores[name] = None
            candidate_scores = tuple(sorted(scores.items()))
            if action is None:
                if len(feasible) == 1:
                    chosen_name = next(iter(feasible))
                    solution, commands = feasible[chosen_name]
                    objective_value = scores[chosen_name]
                else:
                    # Equal scores: the candidate with the lowest number.
                    chosen_name = min(scores, key=lambda name: (scores[name],
                                                                candidate_order(name)))
                    solution, commands = feasible[chosen_name]
                    objective_value = scores[chosen_name]
            else:
                names = tuple(sorted(feasible, key=candidate_order))
                chosen_name = names[action] if isinstance(action, int) else action
                if chosen_name not in feasible:
                    raise ValueError(f"{decision}: action {action!r} is not a feasible candidate")
                solution, commands = feasible[chosen_name]
                objective_value = scores[chosen_name]
            waiting, reconsider_at = decision_effects(solution)
            self._accepted_choices[decision] = solution, chosen_name

        if not waiting and decision in self.commitment_policies:
            policy_snapshot = copy(state_snapshot)
            policy_snapshot.dynamic_warehouse_info = replace(
                dynamic, memory=replace(dynamic.memory, waiting=False))
            commits, policy_reconsider = self.commitment_policies[decision].apply(
                commands, policy_snapshot)
            commands = (*commands, *commits)
            if policy_reconsider is not None:
                reconsider_at = policy_reconsider
        commands = bind_start_times(commands, self.start_times.get(decision, "binding"))
        return DecisionResult(
            commands=commands, waiting=waiting, reconsider_at=reconsider_at,
            solver_name=chosen_name,
            objective_value=objective_value, solve_seconds=solve_seconds,
            conversion_seconds=conversion_seconds,
            candidate_scores=candidate_scores,
        )

    def on_accepted(self, result: DecisionResult,
                    snapshot: SimWarehouseDomain) -> None:
        decision = snapshot.dynamic_warehouse_info.context.decision
        choice = self._accepted_choices.pop(decision, None)
        if choice is None:
            return
        solution, name = choice
        ids = _solution_order_ids(solution)
        self.decision_tracker.on_decision(
            problem_class=decision, input_ids=len(ids), selected_pipeline=name,
            kpi_value=result.objective_value, kpi=snapshot.objective,
            runtime=solution.execution_time,
            elapsed=result.solve_seconds,
        )
