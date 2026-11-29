"""Check live references, then apply a validated plan delta through managers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ware_ops_algos.planning.commands import (
    CancelTour, Command, CommitTour, CreatePickList, CreateTour,
    ReplaceSuffix, Reschedule, ViolationCode,
)
from ware_ops_algos.planning.lifecycle import TourStates

from casim.events.decision_events import PickListCreated
from casim.events.operational_events import Dispatch, TravelEvent

if TYPE_CHECKING:
    from casim.state.state import State


class CommandViolation(ValueError):
    def __init__(self, code: ViolationCode, message: str):
        super().__init__(message)
        self.code = code


def _fail(message: str, code: ViolationCode = ViolationCode.STATE_INFORMATION):
    raise CommandViolation(code, message)


def _take_from_pick_lists(state: State, order_ids) -> None:
    """Unpack every buffered pick list that holds a taken order into the order buffer.

    Orders are free whether they wait in the order buffer or in a buffered pick list
    (F62: one rule for released work). A command that takes orders of a pick list
    without taking it whole dissolves the pick list: its orders return to the order
    buffer, from which the command then takes its own.
    """
    taken = set(order_ids)
    for batch in state.order_manager.get_pick_list_buffer():
        if taken & set(batch.order_numbers):
            state.order_manager.clear_pick_list_buffer([batch])
            for order_id in batch.order_numbers:
                state.order_manager.add_order_to_buffer(
                    state.order_manager.get_order_from_history(order_id))


def check(state: State, commands: tuple[Command, ...]) -> None:
    """Check all live references before making any mutation."""
    buffered = {order.order_id for order in state.order_manager.get_order_buffer()}
    free = set(buffered)
    free.update(order_id for batch in state.order_manager.get_pick_list_buffer()
                for order_id in batch.order_numbers)
    released = set()
    new_count = 0
    for command in commands:
        if isinstance(command, CancelTour):
            if not state.tour_manager.has_tour(command.tour_id):
                _fail(f"Tour {command.tour_id} no longer exists")
            tour = state.tour_manager.get_tour(command.tour_id)
            if tour.status not in (TourStates.PLANNED, TourStates.SCHEDULED):
                _fail(f"Tour {command.tour_id} cannot be cancelled",
                      ViolationCode.PHYSICAL)
            released.update(tour.order_numbers)
            free.update(tour.order_numbers)
        elif isinstance(command, CreatePickList):
            ids = set(command.batch.order_numbers)
            if not ids <= buffered:
                _fail(f"Pick-list orders are not buffered: {sorted(ids - buffered)}")
            buffered -= ids
            free -= ids
        elif isinstance(command, CreateTour):
            ids = set(command.job.order_numbers)
            if not ids <= free:
                _fail(f"Tour orders are not free: {sorted(ids - free)}")
            if not any(resource.id == command.job.picker_id for resource in
                       state.resource_manager.get_resources().resources):
                _fail(f"Picker {command.job.picker_id} no longer exists")
            free -= ids
            buffered -= ids
            new_count += 1
        elif isinstance(command, ReplaceSuffix):
            if not state.tour_manager.has_tour(command.tour_id):
                _fail(f"Tour {command.tour_id} no longer exists")
            ids = set(command.added_order_ids)
            if not ids <= free:
                _fail(f"Added orders are not free: {sorted(ids - free)}")
            tour = state.tour_manager.get_tour(command.tour_id)
            if tour.status is TourStates.STARTED and (
                    command.route.routing_origin.position !=
                    tour.position_at(state.current_time)):
                _fail("Running tour moved after projection", ViolationCode.EXECUTED_PREFIX)
            buffered -= ids
            free -= ids
        elif isinstance(command, Reschedule):
            if not state.tour_manager.has_tour(command.tour_id):
                _fail(f"Tour {command.tour_id} no longer exists")
            if not any(resource.id == command.picker_id for resource in
                       state.resource_manager.get_resources().resources):
                _fail(f"Picker {command.picker_id} no longer exists")
        elif isinstance(command, CommitTour):
            if command.creation_index is not None:
                if command.creation_index >= new_count:
                    _fail("CommitTour references an absent new tour",
                          ViolationCode.MEMBERSHIP)
            elif not state.tour_manager.has_tour(command.tour_id):
                _fail(f"Tour {command.tour_id} no longer exists")
            elif state.tour_manager.get_tour(command.tour_id).status is not TourStates.PLANNED:
                _fail(f"Tour {command.tour_id} is not planned", ViolationCode.PHYSICAL)
        else:
            _fail(f"Unknown command {type(command).__name__}", ViolationCode.MEMBERSHIP)


def apply(state: State, commands: tuple[Command, ...],
          rebuildable: frozenset[int] | None = None):
    """Apply a complete prechecked decision; return process events.

    ``rebuildable`` are the tours the decision may rebuild (all when None): a
    resource's committed tours outside it keep their place in its queue (C24)."""
    check(state, commands)
    events = []
    created_ids = []
    changed_queues: list[int] = []
    committed: set[int] = set()

    def queue_changed(picker_id):
        state.resource_manager.bump_version(picker_id)
        if picker_id not in changed_queues:
            changed_queues.append(picker_id)
    for command in commands:
        if isinstance(command, CreatePickList):
            state.order_manager.clear_order_buffer_by_ids(
                list(command.batch.order_numbers))
            state.add_pick_list_to_planning_state(command.batch)
            events.append(PickListCreated(state.current_time, command.batch))
        elif isinstance(command, CreateTour):
            batch = command.job.job.route.batch
            if state.order_manager.has_pick_list(batch):
                state.order_manager.clear_pick_list_buffer([batch])
                source = "pick_list"
            else:
                _take_from_pick_lists(state, command.job.order_numbers)
                state.order_manager.clear_order_buffer_by_ids(
                    list(command.job.order_numbers))
                source = "orders"
            tour_id = state.add_sequencing_to_planning_state(command.job,
                                                             command.earliest_start)
            state.tour_source[tour_id] = source
            created_ids.append(tour_id)
        elif isinstance(command, CancelTour):
            committed = state.tour_manager.get_tour(command.tour_id).status is TourStates.SCHEDULED
            tour = state.tour_manager.cancel_tour(command.tour_id)
            if committed:
                queue_changed(tour.assigned_resource)
            if state.tour_source.pop(tour.tour_id, "orders") == "pick_list":
                state.order_manager.add_pick_list_to_buffer(tour.batch)
            else:
                for order_id in tour.order_numbers:
                    state.order_manager.add_order_to_buffer(
                        state.order_manager.get_order_from_history(order_id))
        elif isinstance(command, ReplaceSuffix):
            tour = state.tour_manager.get_tour(command.tour_id)
            _take_from_pick_lists(state, command.added_order_ids)
            if tour.status is TourStates.STARTED:
                version = state.commit_active_route(tour.tour_id, command.route,
                                                    command.added_order_ids)
                events.append(TravelEvent(state.current_time, tour.tour_id, version))
            else:
                state.order_manager.clear_order_buffer_by_ids(
                    list(command.added_order_ids))
                state.tour_manager.replace_planned_route(
                    tour.tour_id, command.route, command.added_order_ids)
        elif isinstance(command, Reschedule):
            tour = state.tour_manager.get_tour(command.tour_id)
            old_picker = tour.assigned_resource
            state.tour_manager.reschedule(command.tour_id, command.picker_id,
                                          command.start_time, command.end_time,
                                          command.earliest_start)
            if tour.status is TourStates.SCHEDULED:
                for picker_id in dict.fromkeys((old_picker, command.picker_id)):
                    queue_changed(picker_id)
        elif isinstance(command, CommitTour):
            tour_id = (created_ids[command.creation_index]
                       if command.creation_index is not None else command.tour_id)
            tour = state.tour_manager.get_tour(tour_id)
            state.tour_manager.advance(tour_id, TourStates.SCHEDULED)
            state.tracker.on_commit(tour_id, tour.planned_start, tour.planned_end)
            committed.add(tour_id)
            queue_changed(tour.assigned_resource)
    movable = None if rebuildable is None else rebuildable | committed
    for picker_id in changed_queues:
        state.tour_manager.arrange_queue(picker_id, movable)
    events.extend(Dispatch(state.current_time, picker_id,
                           state.resource_manager.version(picker_id), priority=0)
                  for picker_id in changed_queues)
    return events
