from ware_ops_algos.algorithms import (
    BatchObject, Route, RoutingOrigin, WarehouseOrder,
)
from casim.planning.commands import (
    CancelTour, CommitTour, CreatePickList, ReplaceSuffix, ViolationCode,
)
from casim.planning.lifecycle import Accepts, TourStates
from casim.planning.models import PlanView, TourProgress, TourView
from casim.planning.validation import check


def _order(order_id):
    return WarehouseOrder(order_id=order_id, order_date=0)


def _progress(origin, occupied_bins, active=frozenset()):
    return TourProgress(active_order_ids=active, cursor=0, pinned_prefix=(),
                        remaining_route=(), routing_origin=origin,
                        occupied_bins=occupied_bins)


def test_validation_uses_visible_tours_and_revision_level():
    tour = TourView(1, 0, TourStates.SCHEDULED, Accepts.NONE,
                    batch=BatchObject(1, [_order(1)]))
    plan = PlanView(0, tours=(tour,))
    assert check((CancelTour(99),), plan)[0].code is ViolationCode.STATE_INFORMATION
    assert check((CancelTour(1),), plan)[0].code is ViolationCode.ACCEPTS
    assert check((CommitTour(tour_id=1),), plan)[0].code is ViolationCode.PHYSICAL


def test_a_started_tour_is_not_revised():
    origin = RoutingOrigin((0, 0))
    tour = TourView(1, 0, TourStates.STARTED, Accepts.INSERT,
                    batch=BatchObject(1, [_order(1)]), progress=_progress(origin, 1))
    plan = PlanView(0, order_buffer=(_order(2),), tours=(tour,))
    route = Route(0, batch=BatchObject(1, [_order(1), _order(2)]), routing_origin=origin)
    assert check((ReplaceSuffix(1, route, (2,)),), plan)[0].code is (
        ViolationCode.EXECUTED_PREFIX)


def test_pick_list_uses_exposed_orders():
    plan = PlanView(0, order_buffer=(_order(1),))
    assert check((CreatePickList(BatchObject(1, [_order(1)])),), plan) == ()
    assert check((CreatePickList(BatchObject(2, [_order(2)])),), plan)[0].code is (
        ViolationCode.STATE_INFORMATION)


def test_a_planned_replacement_keeps_the_tours_orders_and_names_the_additions():
    tour = TourView(1, 0, TourStates.PLANNED, Accepts.REBUILD,
                    batch=BatchObject(1, [_order(0), _order(1)]))
    plan = PlanView(12, order_buffer=(_order(3),), tours=(tour,))
    route = Route(52, batch=BatchObject(1, [_order(0), _order(1), _order(3)]))
    assert check((ReplaceSuffix(1, route, (3,)),), plan) == ()
    route.batch = BatchObject(1, [_order(1), _order(3)])
    assert check((ReplaceSuffix(1, route, (3,)),), plan)[0].code is (
        ViolationCode.MEMBERSHIP)
