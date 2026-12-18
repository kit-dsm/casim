from dataclasses import replace

from ware_ops_algos.algorithms import (
    BatchObject, PickPosition, Route, RouteNode, NodeType, WarehouseOrder,
)
from ware_ops_algos.domain_models import PickCart
from casim.planning.commands import ViolationCode
from casim.planning.invariants import check_plan, check_progress
from casim.planning.lifecycle import Accepts, TourStates
from ware_ops_algos.algorithms import RoutingOrigin
from casim.planning.models import PlanView, TourProgress, TourView


def _order(order_id=1, date=0):
    return WarehouseOrder(
        order_id=order_id, order_date=date,
        pick_positions=(PickPosition(order_id, 1, 1, (1, 1), 1),),
    )


def _tour(status=TourStates.STARTED):
    batch = BatchObject(1, [_order()])
    route = Route(2, batch=batch, annotated_route=[
        RouteNode((0, 0), NodeType.ROUTE),
        RouteNode((1, 1), NodeType.PICK),
        RouteNode((0, 0), NodeType.ROUTE),
    ])
    return TourView(
        tour_id=1, picker_id=0, status=status, accepts=Accepts.INSERT,
        batch=batch, route=route, start_time=0, end_time=10,
        pick_cart=PickCart(n_boxes=1),
        progress=TourProgress(
            active_order_ids=frozenset({1}), cursor=0,
            pinned_prefix=(route.annotated_route[0],),
            remaining_route=((1, 1), (0, 0)),
            routing_origin=RoutingOrigin((0, 0)), occupied_bins=1),
    )


def test_plan_detects_duplicate_order_and_lost_pick():
    tour = _tour()
    assert check_plan(PlanView(0, tours=(tour,))) == ()

    duplicate = PlanView(0, order_buffer=(_order(),), tours=(tour,))
    assert any(v.code is ViolationCode.MEMBERSHIP for v in check_plan(duplicate))

    short_route = replace(tour, progress=replace(tour.progress, remaining_route=((0, 0),)))
    assert any(v.code is ViolationCode.ROUTE for v in check_plan(PlanView(0, tours=(short_route,))))


def test_progress_detects_lost_order_and_backward_time():
    before = PlanView(10, order_buffer=(_order(),))
    after = PlanView(9)
    codes = {violation.code for violation in check_progress(before, after)}
    assert codes == {ViolationCode.MEMBERSHIP, ViolationCode.TIME}


def test_progress_keeps_order_when_tour_completes():
    before = PlanView(0, tours=(_tour(TourStates.STARTED),))
    after = PlanView(10, tours=(_tour(TourStates.DONE),))
    assert check_progress(before, after) == ()
