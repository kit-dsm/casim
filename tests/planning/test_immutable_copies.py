"""A decision snapshot's deep copy shares immutable values; planning times stay exact."""

from copy import deepcopy
from dataclasses import replace

from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, NodeType, PickPosition, Route, RouteNode, RoutingOrigin, WarehouseOrder,
)
from casim.planning import Accepts, TourProgress, TourStates, TourView
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs, EDDScheduling
from ware_ops_algos.domain_models import Resource, Resources, pick_time
from ware_ops_algos.domain_models.planner_information import RecordedLine
from ware_ops_algos.domain_models.resources.models import ClassPickTime, ResourceType


def _route() -> Route:
    picks = tuple(PickPosition(order_number=1, article_id=article, amount=amount,
                               pick_node=(article, 0), in_store=10)
                  for article, amount in ((1, 1), (2, 3), (3, 7), (4, 2)))
    batch = BatchObject(batch_id=1, orders=[WarehouseOrder(order_id=1, pick_positions=picks)])
    nodes = [RouteNode((0, 0), NodeType.ROUTE),
             *(RouteNode(pick.pick_node, NodeType.PICK) for pick in picks)]
    return Route(distance=1234.5, item_sequence=list(picks), batch=batch,
                 annotated_route=nodes)


def test_deep_copy_shares_immutable_values_only():
    route = _route()
    copied = deepcopy(route)
    assert copied == route
    # Mutable containers are copied, so the snapshot stays detached ...
    assert copied is not route
    assert copied.batch is not route.batch
    assert copied.batch.orders[0] is not route.batch.orders[0]
    assert copied.annotated_route is not route.annotated_route
    # ... while the immutable values inside them are shared, like a tuple of atoms.
    assert all(a is b for a, b in zip(copied.annotated_route, route.annotated_route))
    assert all(a is b for a, b in zip(copied.batch.pick_positions, route.batch.pick_positions))
    line = RecordedLine(order_id=1, article_id=2, pick_node=(1.0, 2.0))
    assert deepcopy(line) is line
    progress = TourProgress(
        active_order_ids=frozenset({1}), cursor=1,
        pinned_prefix=tuple(route.annotated_route[:2]),
        remaining_route=tuple(node.position for node in route.annotated_route[1:]),
        routing_origin=RoutingOrigin(position=(1.0, 0.0)), occupied_bins=1,
        remaining_picks=tuple(route.batch.pick_positions[1:]), remaining_distance=3.0)
    assert deepcopy(progress) is progress
    view = TourView(tour_id=1, picker_id=0, status=TourStates.STARTED,
                    accepts=Accepts.NONE, batch=route.batch, route=route,
                    progress=progress)
    copied_view = deepcopy(view)
    assert copied_view.route is not route and copied_view.progress is progress


def test_processing_time_is_the_sum_of_line_pick_times():
    route = _route()
    model = ClassPickTime(bounds=(1.0, 4.0), means_s=(10.1, 17.3, 29.9))
    picker = Resource(id=0, speed=2306.0, tour_setup_time=215.0, pick_time_model=model)
    expected = route.distance / picker.speed
    expected += sum(pick_time(picker, pick.amount) for pick in route.batch.pick_positions)
    resources = Resources(ResourceType.HUMAN, [picker])
    (job,) = build_jobs([route], resources, release_time=0.0)
    assert job.processing_time == expected
    (scheduled,) = EDDScheduling(resources).solve([job]).jobs
    assert scheduled.job.processing_time == expected
    assert scheduled.end_time == picker.tour_setup_time + expected


def test_scheduler_times_a_job_again_only_for_a_picker_that_plans_differently():
    route = _route()
    model = ClassPickTime(bounds=(1.0, 4.0), means_s=(10.1, 17.3, 29.9))
    reference = Resource(id=0, speed=2306.0, tour_setup_time=215.0, pick_time_model=model)
    (job,) = build_jobs([route], Resources(ResourceType.HUMAN, [reference]))
    # A picker with equal planning parameters gives the same time, so it is kept;
    # a faster picker, or a job built by hand, is timed on the picker itself.
    alike = Resource(id=1, speed=2306.0, tour_setup_time=215.0,
                     pick_time_model=ClassPickTime(bounds=(1.0, 4.0),
                                                   means_s=(10.1, 17.3, 29.9)))
    faster = Resource(id=2, speed=4612.0, tour_setup_time=215.0, pick_time_model=model)
    by_hand = replace(job, processing_time=0.0, timed_with=None)
    for picker, given in ((alike, job), (faster, job), (alike, by_hand)):
        (scheduled,) = EDDScheduling(Resources(ResourceType.HUMAN, [picker])).solve(
            [given]).jobs
        expected = route.distance / picker.speed + sum(
            pick_time(picker, pick.amount) for pick in route.batch.pick_positions)
        assert scheduled.job.processing_time == expected
