"""Project the selected operational state into a typed decision snapshot."""

from __future__ import annotations

from copy import deepcopy

from ware_ops_algos.algorithms import RoutingOrigin
from ware_ops_algos.domain_models import (
    Order, OrderPosition, OrdersDomain, OrderType, ResourceType, Resources,
)
from ware_ops_algos.planning import (
    Accepts, PHYSICAL, PlanView, ResourceFacts, RevisionScope, StateInformation,
    TourProgress, TourStates, TourView,
    check_scope, next_tour_start,
)
from ware_ops_algos.planning.lifecycle import TimeAttribute

from casim.domain_objects.sim_domain import (
    DecisionContext, DecisionMemory, DynamicInfo, SimWarehouseDomain,
)
from casim.state import State


class StateAdapter:
    """Expose only the plan facts configured for one decision."""

    def __init__(self, state_information: StateInformation,
                 scope: RevisionScope):
        self.state_information = state_information
        self.scope = scope
        # tour_id -> (live batch, live route, their detached copies)
        self._detached: dict[int, tuple] = {}
        # order_id -> (live order, its detached copy)
        self._detached_orders: dict[int, tuple] = {}
        self._detached_information: tuple | None = None
        self._order_revision = 0
        forbidden = check_scope(state_information, scope)
        if forbidden:
            status = forbidden[0]
            raise ValueError(
                f"state_information.tours includes {status.value}: scope gives "
                f"{scope.accepts(status).value}, physical bound is "
                f"{PHYSICAL[status].value}"
            )

    def transform_state(self, state: State, decision: str,
                        problem_class: str) -> SimWarehouseDomain:
        """Build one detached snapshot from manager accessors."""
        info = self.state_information
        now = state.current_time
        buffered = state.order_manager.get_order_buffer() if info.orders else []
        pick_lists = (state.order_manager.get_pick_list_buffer()
                      if info.pick_lists else [])
        tours = [tour for tour in state.tour_manager.get_all_tours()
                 if tour.status in info.tours]
        if info.window is not None:
            end = now + info.window.horizon_s
            if info.window.by is TimeAttribute.DUE_DATE:
                buffered = [order for order in buffered
                            if order.due_date is not None and order.due_date <= end]
                pick_lists = [batch for batch in pick_lists
                              if batch.earliest_due_date <= end]
            if info.window.by is TimeAttribute.START_TIME:
                tours = [tour for tour in tours
                         if tour.planned_start is None or now <= tour.planned_start <= end]

        manager = state.resource_manager
        selected = [resource for resource in manager.get_resources().resources
                    if manager.resource_status(resource.id, state.tour_manager)
                    in info.resources]

        tour_views = tuple(self._tour_view(state, tour) for tour in tours)
        residual = self._residual_orders(state, tours, tour_views)
        # A resource is free when it can begin its next tour: after what is left
        # of its current tour at expected times and the breaks it asked for, or
        # at the end of its break; now if the state knows no such time; then
        # after the other committed tours the decision must keep, in queue order
        # with their planned durations (not their stored planned times, which
        # the engine projected from the current tour's planned end). A tour it
        # may rebuild is planned again and holds no time (C14, C19, C21:
        # ware_ops_algos.planning.availability).
        views_by_id = {view.tour_id: view for view in tour_views}
        available_from = {}
        for resource in selected:
            current = state.tour_manager.current_tour(resource.id)
            current_view = None
            if current is not None:
                current_view = views_by_id.get(current) or self._tour_view(
                    state, state.tour_manager.get_tour(current))
            present, return_at, breaks = manager.presence(resource.id)
            facts = ResourceFacts(resource_id=resource.id, current_tour=current_view,
                                  present=present, return_at=return_at,
                                  requested_breaks=breaks)
            queue = {tour_id: index for index, tour_id
                     in enumerate(state.tour_manager.queue(resource.id))}
            kept = sorted((view for view in tour_views
                           if view.picker_id == resource.id
                           and view.status in (TourStates.SCHEDULED, TourStates.PENDING,
                                               TourStates.STARTED)
                           and view.accepts is not Accepts.REBUILD),
                          key=lambda view: queue.get(view.tour_id, -1))
            available_from[resource.id] = next_tour_start(now, facts, resource, kept)
        plan = PlanView(
            time=now, order_buffer=tuple(buffered),
            pick_list_buffer=tuple(pick_lists), tours=tour_views,
            available_from=available_from,
        )
        dynamic = DynamicInfo(
            context=DecisionContext(
                decision=decision, cause=(), reconsider=(),
                input_closed=state.done_flag, solve=True,
            ),
            plan=plan,
            memory=DecisionMemory(
                considered_active_orders=frozenset(
                    state.decision_considered_active_orders.get(decision, ())),
                last_information_version=state.last_solved_information_version.get(
                    decision, -1),
                current_information_version=state.information_version,
                waiting=state.decision_waiting.get(decision, False),
                reconsider_at=state.decision_reconsider_at.get(decision),
            ),
        )
        snapshot = SimWarehouseDomain(
            problem_class=problem_class, objective=state.active_objective,
            layout=state.layout_manager.get_layout(),
            orders=OrdersDomain(tpe=OrderType.STANDARD,
                                orders=[*buffered, *residual]),
            resources=Resources(ResourceType.HUMAN, selected),
            articles=state.storage_manager.get_articles(),
            storage=state.get_storage(),
            warehouse_info=state.warehouse_info,
            information=state.information,
            dock=state.dock_manager.dock,
            dynamic_warehouse_info=dynamic,
        )
        return deepcopy(snapshot, self._copy_memo(snapshot, tours,
                                                  state.order_revision))

    def _copy_memo(self, snapshot, tours,
                   order_revision: int) -> dict[int, object]:
        """Seed the snapshot's deep copy with what need not be copied again.

        The layout, the articles and the storage never change during a run
        and are shared (``State._SHARED_FIELDS``). The planner information is copied once and the copy reused
        while the state holds the same object. A tour's batch and route
        change only by replacement or by an in-place change of a known order,
        so each is copied once and the copy reused until the tour holds
        another object or the state's order revision changes; an order
        likewise. The snapshot stays detached from live state.
        """
        memo = {id(snapshot.layout): snapshot.layout,
                id(snapshot.articles): snapshot.articles,
                id(snapshot.storage): snapshot.storage}
        information = snapshot.information
        if information is not None:
            if (self._detached_information is None
                    or self._detached_information[0] is not information):
                self._detached_information = (information, deepcopy(information))
            memo[id(information)] = self._detached_information[1]
        if self._order_revision != order_revision:
            # Known orders changed in place (a due date): copy them afresh.
            self._detached.clear()
            self._detached_orders.clear()
            self._order_revision = order_revision
        for order in snapshot.orders.orders:
            cached = self._detached_orders.get(order.order_id)
            if cached is None or cached[0] is not order:
                cached = (order, deepcopy(order))
                self._detached_orders[order.order_id] = cached
            memo[id(order)] = cached[1]
        for tour in tours:
            cached = self._detached.get(tour.tour_id)
            if cached is None or cached[0] is not tour.batch or cached[1] is not tour.route:
                cached = (tour.batch, tour.route, *deepcopy((tour.batch, tour.route)))
                self._detached[tour.tour_id] = cached
            for live, copied in ((cached[0], cached[2]), (cached[1], cached[3])):
                if live is not None:
                    memo[id(live)] = copied
        return memo

    def full_plan_view(self, state: State) -> PlanView:
        """Project the complete plan for optional independent auditing."""
        return PlanView(
            time=state.current_time,
            order_buffer=tuple(state.order_manager.get_order_buffer()),
            pick_list_buffer=tuple(state.order_manager.get_pick_list_buffer()),
            tours=tuple(self._tour_view(state, tour)
                        for tour in state.tour_manager.get_all_tours()),
        )

    def _tour_view(self, state: State, tour) -> TourView:
        status = TourStates(tour.status)
        picker_id = tour.assigned_resource
        picker = (state.resource_manager.get_resource(picker_id)
                  if picker_id is not None else None)
        # The edge walked now, also inside a multi-edge leg (travel: pick).
        edge = tour.edge_at(state.current_time)
        offset = edge[0] if edge is not None else 0
        traveling = edge is not None and state.current_time < edge[4]
        edge_in_progress = edge is not None
        if traveling:
            _, _, destination, start, end, distance = edge
            duration = end - start
            fraction = (1.0 if duration == 0 else
                        (state.current_time - start) / duration)
            origin = RoutingOrigin(
                position=tour.position_at(state.current_time),
                edge_destination=destination.position,
                distance_to_destination=distance * (1.0 - fraction),
            )
        else:
            position = (tour.position_at(state.current_time)
                        if status is TourStates.STARTED
                        else tour.annotated_route[0].position)
            origin = RoutingOrigin(position=position)
        pinned_end = tour.cursor + offset + int(edge_in_progress)
        started = status in (TourStates.STARTED, TourStates.DONE)
        remaining_distance, remaining_picks = None, ()
        if started:
            # The pick in progress counts through picking_until, not as a remaining pick.
            picks = list(tour.remaining_picks)
            if tour.picking_until is not None:
                in_progress = tour.pick_at(tour.current_node().position)
                picks = [pick for pick in picks if pick is not in_progress]
            remaining_picks = tuple(picks)
            # The walk still ahead, edge by edge as execution walks it
            # (TravelEvent): a route that begins inside an edge first walks the
            # rest of that edge.
            route_nodes, start = tour.annotated_route, tour.routing_origin
            remaining_distance = origin.distance_to_destination if traveling else 0.0
            for node in range(pinned_end, len(route_nodes) - 1):
                if node == 0 and start is not None and start.edge_destination:
                    remaining_distance += start.distance_to_destination
                else:
                    remaining_distance += state.layout_manager.get_distance(
                        route_nodes[node], route_nodes[node + 1])
        progress = TourProgress(
            active_order_ids=frozenset(pick.order_number
                                       for pick in tour.remaining_picks),
            cursor=tour.cursor + offset,
            pinned_prefix=tour.pinned_prefix(edge_in_progress, offset),
            remaining_route=tuple(node.position for node in
                                  tour.annotated_route[pinned_end:]),
            routing_origin=origin,
            occupied_bins=len(set(tour.cart_bins.values())),
            picking_until=tour.picking_until,
            holding=(status is TourStates.STARTED and tour.at_end()
                     and tour.annotated_route[-1].position !=
                     state.layout_manager.get_layout().layout_network.end_node),
            remaining_picks=remaining_picks,
            remaining_distance=remaining_distance,
        ) if started else None
        return TourView(
            tour_id=tour.tour_id, picker_id=picker_id, status=status,
            accepts=self.scope.accepts(status),
            batch=tour.batch, route=tour.route,
            start_time=tour.planned_start, end_time=tour.planned_end,
            earliest_start=tour.earliest_start,
            processing_time=tour.processing_time,
            pick_cart=picker.pick_cart if picker else None,
            picker=picker,
            progress=progress,
        )

    @staticmethod
    def _residual_orders(state: State, tours,
                         views: tuple[TourView, ...]) -> list[Order]:
        orders = []
        for tour, view in zip(tours, views):
            if view.accepts is Accepts.NONE:
                continue
            if tour.status in (TourStates.PLANNED, TourStates.SCHEDULED):
                orders.extend(state.order_manager.get_order_from_history(order_id)
                              for order_id in tour.order_numbers)
                continue
            if tour.status is not TourStates.STARTED:
                continue
            for order_id in tour.order_numbers:
                picks = [pick for pick in tour.remaining_picks
                         if pick.order_number == order_id]
                if not picks:
                    continue
                known = state.order_manager.get_order_from_history(order_id)
                orders.append(Order(
                    order_id=order_id, order_date=known.order_date,
                    due_date=known.due_date,
                    order_positions=[OrderPosition(
                        order_number=order_id, article_id=pick.article_id,
                        amount=pick.amount) for pick in picks],
                ))
        return orders
