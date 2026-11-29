from ware_ops_algos.algorithms import Route, RouteNode, NodeType, WarehouseOrder, BatchObject, ScheduledJob
from ware_ops_algos.domain_models import LayoutData, Articles, StorageLocations, Resources, WarehouseInfo, PlannerInformation, Dock, pick_time
from ware_ops_algos.planning.lifecycle import TourStates

from .order_manager import OrderManager
from .resource_manager import ResourceManager
from .tour_manager import TourManager
from .layout_manager import LayoutManager
from .storage_manager import StorageManager
from .dock_manager import DockManager
from ..outputs.tracker import ExperimentTracker


class State:
    """
    Holds all mutable simulation data.
    """
    _SHARED_FIELDS = {'_layout', '_articles', '_storage', '_resources'}

    def __init__(self,
                 layout: LayoutData,
                 articles: Articles,
                 storage: StorageLocations,
                 resources: Resources,
                 active_objective,
                 warehouse_info: WarehouseInfo | None = None,
                 information: PlannerInformation | None = None,
                 dock: Dock | None = None,
                 truth=None):
        # time is a float (simulation time units)
        self.current_time: float = 0.0
        # "edge": one travel event per graph edge; "pick": one per leg up to the
        # next pick node, with the same times and distances (scenario key travel).
        self.travel = "edge"
        self.current_picker_id = None
        self.resource_manager = ResourceManager(resources=resources)
        self.storage_manager = StorageManager(articles=articles,
                                              storage=storage)
        self.order_manager = OrderManager()
        self.tour_manager = TourManager()
        self.layout_manager = LayoutManager(layout=layout)
        self.dock_manager = DockManager(dock)

        self._layout = layout
        self._articles = articles
        self._storage = storage
        self._resources = resources
        self.tracker = ExperimentTracker(
            n_pickers=len(resources.resources),
            )
        self.statistics = []
        self.done_flag = False
        self.decision_versions: dict[str, int] = {}
        self.information_version = 0
        # Counts in-place changes of known orders (for snapshot caches).
        self.order_revision = 0
        self.last_solved_information_version: dict[str, int] = {}
        self.considered_active_orders: set[tuple[int, int]] = set()
        self.decision_considered_active_orders: dict[str, set[tuple[int, int]]] = {}
        self.decision_waiting: dict[str, bool] = {}
        self.decision_reconsider_at: dict[str, float | None] = {}
        self.tour_source: dict[int, str] = {}
        self.active_objective = active_objective
        self.warehouse_info = warehouse_info
        self.information = information
        # Realized process times (casim.domain_objects.process_truth); part of
        # the warehouse, never of a decision snapshot.
        self.truth = truth

    def apply_all(self, decision, commands, rebuildable=None):
        """Apply one decision's prevalidated commands and advance its version."""
        events = apply(self, tuple(commands), rebuildable)
        self.decision_versions[decision] = self.decision_versions.get(decision, 0) + 1
        return events


    def get_storage(self) -> StorageLocations:
        return self._storage

    def add_statistic(self, picker_id: int,
                      time_value: float,
                      order_id: int) -> None:
        self.statistics.append([picker_id, time_value, order_id])

    def add_selected_order_to_planning_state(self,
                                             order: WarehouseOrder,
                                             picker_id: int | None = None):
        self.tour_manager.add_selected_order(order,
                                             picker_id)

    def add_ia_to_planning_state(self, resolved_orders):
        # TODO What to do here?
        pass

    def add_pick_list_to_planning_state(self, pick_list: BatchObject) -> None:
        self.order_manager.add_pick_list_to_buffer(pick_list)

    def add_selected_pick_list_to_planning_state(self, pick_list: BatchObject,
                                                 picker_id: int) -> None:
        self.order_manager.add_selected_pick_list(pick_list,
                                                  picker_id)

    # -> All of these functions fill the TourExecution Dataclass
    # which is maintained by the tour manager
    def add_route_to_planning_state(self, route: Route, picker_id: int | None = None) -> None:
        tour_id = self.tour_manager.create_tour(route)
        assert picker_id >= 0
        if picker_id is not None:
            self.tour_manager.assign_tour(tour_id, picker_id)

    def add_sequencing_to_planning_state(self, scheduled_job: ScheduledJob,
                                         earliest_start: float | None = None) -> int:
        picker = self.resource_manager.get_resource(scheduled_job.picker_id)
        cart = picker.pick_cart
        order_ids = sorted(scheduled_job.order_numbers)
        bins = {}
        if cart is not None:
            if cart.box_can_mix_orders:
                bins = {order_id: 0 for order_id in order_ids}
            else:
                bins = {order_id: index for index, order_id in enumerate(order_ids)}
        tour_id = self.tour_manager.create_tour(scheduled_job.job.route, scheduled_job.job.processing_time)
        self.tour_manager.assign_tour(tour_id, scheduled_job.picker_id)
        self.tour_manager.schedule_tour(tour_id,
                                        scheduled_job.start_time,
                                        scheduled_job.end_time,
                                        earliest_start)
        self.tour_manager.get_tour(tour_id).cart_bins = bins
        return tour_id

    def project_queue(self, picker_id: int) -> None:
        """Project the planned times of a resource's committed tours.

        The first tour is planned at the later of its earliest start and the
        time the resource becomes free (now, the planned end of its current
        tour, or the end of its absence), every later tour at the later of its
        earliest start and its predecessor's planned end; each keeps its
        planned duration. The projection never reorders the queue. The
        resource's planned drafts follow its queue in planned start order, by
        the same rule, so a decision that reads their times sees times the
        resource can keep. For a resource absent without a known return the
        times stay as they are.
        """
        free_at = self.resource_manager.free_at(
            picker_id, self.current_time, self.tour_manager)
        if free_at is None:
            return
        drafts = sorted((tour for tour in self.tour_manager.get_all_tours()
                         if tour.status is TourStates.PLANNED
                         and tour.assigned_resource == picker_id
                         and tour.planned_start is not None),
                        key=lambda tour: (tour.planned_start, tour.tour_id))
        for tour in (*map(self.tour_manager.get_tour, self.tour_manager.queue(picker_id)),
                     *drafts):
            duration = tour.planned_end - tour.planned_start
            start = (free_at if tour.earliest_start is None
                     else max(free_at, tour.earliest_start))
            tour.planned_start, tour.planned_end = start, start + duration
            free_at = tour.planned_end

    def commit_active_route(self, tour_id: int, route: Route,
                            admitted_order_ids: tuple[int, ...]) -> int:
        """Apply a routed admission decision to the running tour."""
        tour = self.tour_manager.get_tour(tour_id)
        picker_id = tour.assigned_resource
        origin = tour.position_at(self.current_time)
        tour.executed_prefix = list(tour.pinned_prefix(
            tour.edge_destination is not None))
        picker = self.resource_manager.get_resource(picker_id)
        # travel: pick is refused when a decision may revise a started tour
        # (casim.run.check), so a leg in progress here is one edge.
        assert len(tour.leg_distances) <= 1, "route replaced inside a multi-edge leg"
        if tour.edge_destination is not None:
            duration = tour.edge_end_time - tour.edge_start_time
            fraction = 1.0 if duration == 0 else min(1.0, max(0.0,
                (self.current_time - tour.edge_start_time) / duration))
            self.tracker.on_travel(picker_id=picker_id, distance=tour.edge_distance * fraction)
        self.order_manager.clear_order_buffer_by_ids(admitted_order_ids)
        tour.order_numbers = sorted(set(tour.order_numbers) | set(admitted_order_ids))
        known = {order.order_id: order for order in tour.batch.orders}
        known.update((order.order_id, order) for order in route.batch.orders)
        tour.batch = BatchObject(batch_id=tour.batch.batch_id,
                                 orders=[known[order_id] for order_id in tour.order_numbers])
        tour.route = route
        tour.annotated_route = list(route.annotated_route)
        tour.remaining_picks = list(route.batch.pick_positions)
        occupied_bins = set(tour.cart_bins.values())
        free_bins = (index for index in range(picker.pick_cart.n_boxes)
                     if index not in occupied_bins)
        tour.cart_bins.update({order_id: (0 if picker.pick_cart.box_can_mix_orders
                                           else next(free_bins))
                               for order_id in sorted(admitted_order_ids)})
        tour.cursor = 0
        tour.routing_origin = route.routing_origin
        tour.edge_origin = tour.edge_destination = None
        tour.edge_start_time = tour.edge_end_time = tour.edge_distance = None
        tour.leg_ends, tour.leg_distances = [], []
        tour.route_version += 1
        tour.planned_end = (self.current_time + route.distance / picker.speed
                            + sum(pick_time(picker, pick.amount)
                                  for pick in tour.remaining_picks))
        self.resource_manager.update_resource_location(
            picker_id, RouteNode(origin, NodeType.ROUTE)
        )
        self.project_queue(picker_id)
        return tour.route_version


from .apply import apply

