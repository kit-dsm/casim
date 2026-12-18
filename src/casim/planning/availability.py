"""When a resource can begin its next tour, from facts and its planning model.

The simulator holds facts only (``ResourceFacts``, ``TourView``) and gives a
decision the result as ``PlanView.available_from``. The current tour ends after
what is left of it at expected times: the rest of a pending tour's setup, then
its route; for a started tour the remaining walk at the resource's speed and the
expected time of each remaining pick under the resource's planning model (a pick
in progress until its end). The requested breaks follow; an absent resource is
free at its known return. A resource that asked to leave until the next shift
(``leaving``) is free at the end of its current tour, after which it leaves.
Each committed tour the decision must keep, other than the current one, follows
in queue order with its planned duration, from the later
of its predecessor's end and its binding earliest start, as the engine projects
its queue. Their stored planned times are not used: the engine projected them
from the current tour's planned end, which a tour behind its plan has passed.
Missing facts are an error, never replaced by a stored planned end.

A tour that runs to plan ends at its planned end either way; a tour that is
behind its plan keeps its resource busy for what is left of it, and the kept
tours behind it move with it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from ware_ops_algos.domain_models.resources.models import pick_time

from .lifecycle import TourStates
from .models import ResourceFacts, TourView

if TYPE_CHECKING:
    from ware_ops_algos.domain_models.resources.models import Resource


def next_tour_start(now: float, facts: ResourceFacts, resource: Resource,
                    kept: Iterable[TourView] = ()) -> float:
    """The earliest time ``resource`` can begin a new tour.

    ``kept`` are its committed tours the decision must keep (scheduled, pending
    or started and not rebuildable), in queue order; the current tour among them
    counts through what is left of it, each other one through its planned
    duration after its predecessor."""
    current = facts.current_tour
    free = now if current is None else max(now, tour_end(current, resource, now))
    if not facts.present:
        free = facts.return_at
    if facts.present and None in facts.requested_breaks:
        start = free      # leaving: the end of its current tour (casim C25)
    elif free is None or None in facts.requested_breaks:
        start = now
    else:
        start = free + sum(facts.requested_breaks)
    for view in kept:
        if current is not None and view.tour_id == current.tour_id:
            continue
        if view.start_time is None or view.end_time is None:
            raise ValueError(f"Kept tour {view.tour_id} has no planned times")
        if view.earliest_start is not None:
            start = max(start, view.earliest_start)
        start += view.end_time - view.start_time
    return start


def tour_end(view: TourView, resource: Resource, now: float) -> float:
    """When the pending or started tour ``view`` ends at expected times from ``now``.

    A started tour needs its progress with the remaining walk; a pending tour its
    dispatch time (``start_time``, set when its setup began), route and batch."""
    if view.status is TourStates.STARTED:
        progress = view.progress
        if progress is None or progress.remaining_distance is None:
            raise ValueError(f"Started tour {view.tour_id} has no progress")
        begin = now if progress.picking_until is None else max(now, progress.picking_until)
        return (begin + progress.remaining_distance / resource.speed
                + sum(pick_time(resource, pick.amount) for pick in progress.remaining_picks))
    if view.status is TourStates.PENDING:
        if view.start_time is None or view.route is None or view.batch is None:
            raise ValueError(f"Pending tour {view.tour_id} lacks its dispatch time, "
                             f"route or batch")
        setup_end = max(now, view.start_time + (resource.tour_setup_time or 0.0))
        return (setup_end + view.route.distance / resource.speed
                + sum(pick_time(resource, pick.amount) for pick in view.batch.pick_positions))
    raise ValueError(f"Tour {view.tour_id} is {view.status.value}: "
                     f"only a pending or started tour is current")
