"""Conditions for solving a selected decision snapshot."""

from casim.planning.lifecycle import Accepts, TourStates

from casim.domain_objects.sim_domain import SimWarehouseDomain


class Condition:
    def get_decision(self, state_snapshot: SimWarehouseDomain) -> bool:
        raise NotImplementedError


class NewInformationCondition(Condition):
    """Solve only when information has changed since the last solution."""

    def get_decision(self, state_snapshot):
        memory = state_snapshot.dynamic_warehouse_info.memory
        return memory.current_information_version != memory.last_information_version


class NbrPickersCondition(Condition):
    def __init__(self, threshold: int):
        self.threshold = threshold

    def get_decision(self, state_snapshot):
        return len(state_snapshot.resources.resources) >= self.threshold


class NbrOrdersCondition(Condition):
    """Solve when the work open to the decision has at least ``threshold`` orders.

    Open work is the order buffer and the orders of planned, uncommitted tours
    the decision may rebuild: a waiting batch put into a planned tour stays
    open work, so the decision at the stream's end still solves.
    """

    def __init__(self, threshold: int, allow_when_done: bool = False):
        self.threshold = threshold
        self.allow_when_done = allow_when_done

    def get_decision(self, state_snapshot):
        dynamic = state_snapshot.dynamic_warehouse_info
        plan = dynamic.plan
        count = len(plan.order_buffer) + sum(
            len(tour.batch.order_numbers) for tour in plan.tours
            if tour.status is TourStates.PLANNED and tour.accepts is Accepts.REBUILD)
        return (count >= self.threshold or
                self.allow_when_done and dynamic.context.input_closed and count > 0)


class VisiblePlanningWorkCondition(Condition):
    """A horizon contains buffered work or a revisable draft."""

    def get_decision(self, state_snapshot):
        plan = state_snapshot.dynamic_warehouse_info.plan
        return bool(plan.order_buffer or any(
            tour.status is TourStates.PLANNED and tour.accepts is Accepts.REBUILD
            for tour in plan.tours))


class NbrBatchesCondition(Condition):
    def __init__(self, threshold: int):
        self.threshold = threshold

    def get_decision(self, state_snapshot):
        plan = state_snapshot.dynamic_warehouse_info.plan
        count = (len(plan.pick_list_buffer) +
                 sum(tour.accepts is Accepts.REBUILD for tour in plan.tours))
        return count >= self.threshold
