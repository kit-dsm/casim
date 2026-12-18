from ware_ops_algos.algorithms import Route, WarehouseOrder, BatchObject, ScheduledJob
from ware_ops_algos.domain_models import LayoutData, Articles, StorageLocations, Resources, WarehouseInfo, PlannerInformation, Dock
from casim.planning.lifecycle import TourStates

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


from .apply import apply

