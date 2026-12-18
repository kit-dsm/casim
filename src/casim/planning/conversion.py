"""Convert algorithm solutions into simulator-independent plan edits."""

from __future__ import annotations

from functools import singledispatch

from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchingSolution, CombinedRoutingSolution,
    SchedulingSolution, WaitingSolution,
)

from .commands import (
    CancelTour, Command, CreatePickList, CreateTour, ReplaceSuffix, Reschedule,
)
from .lifecycle import Accepts
from .models import PlanView, TourView


def _same_route(view: TourView, route) -> bool:
    return (view.route is not None
            and tuple(view.route.annotated_route) == tuple(route.annotated_route)
            and view.route.distance == route.distance
            and view.route.batch.order_numbers == route.batch.order_numbers)


def _matching_candidates(jobs, drafts: tuple[TourView, ...]):
    """Pair each revisable tour with the candidate that revises it.

    A candidate holding exactly a tour's orders revises that tour (a tour's
    orders are unique, since an order is in one tour). Of the rest, a
    candidate containing a tour's orders revises it, by largest overlap, then
    lowest tour ID and candidate index; this is needed only when the
    decision batches anew.
    """
    matched_indices = {}
    matched_ids = set()
    by_orders = {view.batch.order_numbers: view for view in drafts}
    for index, job in enumerate(jobs):
        view = by_orders.get(job.order_numbers)
        if view is not None and view.tour_id not in matched_ids:
            matched_indices[index] = view
            matched_ids.add(view.tour_id)
    pairs = []
    for index, job in enumerate(jobs):
        if index in matched_indices:
            continue
        for view in drafts:
            if view.tour_id in matched_ids:
                continue
            overlap = len(view.batch.order_numbers & job.order_numbers)
            if overlap and view.batch.order_numbers <= job.order_numbers:
                pairs.append((-overlap, view.tour_id, index, view))
    pairs.sort(key=lambda pair: pair[:3])
    for _, tour_id, index, view in pairs:
        if index not in matched_indices and tour_id not in matched_ids:
            matched_indices[index] = view
            matched_ids.add(tour_id)
    return matched_indices, matched_ids


def _schedule_commands(jobs, plan: PlanView) -> tuple[Command, ...]:
    jobs = tuple(jobs)
    # The tours a decision may rebuild: the same set the pipelines receive
    # (every tour whose scope gives REBUILD, planned or scheduled).
    drafts = tuple(tour for tour in plan.tours
                   if tour.accepts is Accepts.REBUILD and tour.batch is not None)
    matches, matched_ids = _matching_candidates(jobs, drafts)
    commands: list[Command] = [CancelTour(tour.tour_id) for tour in drafts
                               if tour.tour_id not in matched_ids]
    for index, job in enumerate(jobs):
        view = matches.get(index)
        if view is None:
            commands.append(CreateTour(job))
            continue
        if not _same_route(view, job.job.route):
            added = tuple(sorted(job.order_numbers - view.batch.order_numbers))
            commands.append(ReplaceSuffix(view.tour_id, job.job.route, added))
        if (view.picker_id != job.picker_id or view.start_time != job.start_time
                or view.end_time != job.end_time):
            commands.append(Reschedule(view.tour_id, job.picker_id,
                                       job.start_time, job.end_time))
    return tuple(commands)


@singledispatch
def to_commands(solution, plan: PlanView) -> tuple[Command, ...]:
    """Return the delta a candidate solution proposes for the visible plan."""
    raise TypeError(f"No command conversion for {type(solution).__name__}")


@to_commands.register
def _(solution: BatchingSolution, plan: PlanView) -> tuple[Command, ...]:
    return tuple(CreatePickList(batch) for batch in solution.batches)


@to_commands.register
def _(solution: SchedulingSolution, plan: PlanView) -> tuple[Command, ...]:
    return _schedule_commands(solution.jobs, plan)


@to_commands.register
def _(solution: WaitingSolution, plan: PlanView) -> tuple[Command, ...]:
    return _schedule_commands(solution.jobs, plan)


@to_commands.register
def _(solution: CombinedRoutingSolution, plan: PlanView) -> tuple[Command, ...]:
    return ()


@singledispatch
def decision_effects(solution) -> tuple[bool, float | None]:
    """Return whether a solution waits, and until when."""
    return False, None


@decision_effects.register
def _(solution: WaitingSolution) -> tuple[bool, float | None]:
    return solution.action == "wait", solution.reconsider_at
