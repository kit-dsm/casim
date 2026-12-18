"""Decision-visible facts about a warehouse plan."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping

from .lifecycle import Accepts, TourStates

if TYPE_CHECKING:
    from ware_ops_algos.algorithms.algorithm_interfaces import (
        BatchObject, PickPosition, Route, RouteNode, RoutingOrigin, WarehouseOrder,
    )
    from ware_ops_algos.domain_models.resources.models import PickCart, Resource


@dataclass(frozen=True)
class TourProgress:
    """Execution facts of a tour that has started (status started or done).

    ``active_order_ids`` are the orders with an unpicked position; ``cursor``
    indexes the route node last reached; ``pinned_prefix`` is the executed part
    of the route, including an edge in progress; ``remaining_route`` the
    positions still to visit; ``routing_origin`` where a new route must start;
    ``occupied_bins`` the cart boxes in use; ``picking_until`` the end of a pick
    in progress. ``remaining_picks`` are the positions
    not yet picked, without one in progress (``picking_until`` covers it);
    ``remaining_distance`` is the walk still ahead along the route, from where
    the picker is (inside an edge, the rest of that edge) to the route's end.
    """

    active_order_ids: frozenset[int]
    cursor: int
    pinned_prefix: tuple[RouteNode, ...]
    remaining_route: tuple[tuple[float, float], ...]
    routing_origin: RoutingOrigin
    occupied_bins: int
    picking_until: float | None = None
    remaining_picks: tuple[PickPosition, ...] = ()
    remaining_distance: float | None = None

    def __deepcopy__(self, memo):
        # Immutable: a deep copy shares it, as it shares a tuple of atoms.
        return self


@dataclass(frozen=True)
class TourView:
    """A tour as a decision sees it; ``progress`` is set once the tour has started.

    ``start_time`` and ``end_time`` are the planned times, projected by the
    simulator from the resource's queue; ``earliest_start`` is the binding
    earliest start, if any. ``picker`` is the assigned resource itself, so a
    decision that revises a started tour reaches its picker without exposing
    it among the decision's resources.
    """

    tour_id: int
    picker_id: int | None
    status: TourStates
    accepts: Accepts
    batch: BatchObject | None = None
    route: Route | None = None
    start_time: float | None = None
    end_time: float | None = None
    processing_time: float | None = None
    pick_cart: PickCart | None = None
    progress: TourProgress | None = None
    earliest_start: float | None = None
    picker: Resource | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ResourceFacts:
    """What the state knows about one visible resource, without any forecast.

    ``current_tour`` is the tour it is setting up (pending) or picking
    (started), whether or not the decision's state information exposes that
    tour among ``PlanView.tours``. ``present`` is False while it is away;
    ``return_at`` is then its known return (the end of a break), or None.
    ``requested_breaks`` are the absences it asked for and takes after its
    current tour, in order: a duration in seconds, or None for leaving until the
    next shift. When it can begin its next tour follows from these facts and its
    planning model (``casim.planning.availability``); the simulator
    gives that time to a decision as ``PlanView.available_from``.
    """

    resource_id: int
    current_tour: TourView | None = None
    present: bool = True
    return_at: float | None = None
    requested_breaks: tuple[float | None, ...] = ()


@dataclass(frozen=True)
class PlanView:
    time: float
    order_buffer: tuple[WarehouseOrder, ...] = ()
    pick_list_buffer: tuple[BatchObject, ...] = ()
    tours: tuple[TourView, ...] = ()
    available_from: Mapping[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.order_buffer, key=lambda order:
                               (float("-inf") if order.order_date is None
                                else order.order_date, order.order_id)))
        object.__setattr__(self, "order_buffer", ordered)
