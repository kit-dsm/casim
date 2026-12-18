"""When a resource can begin its next tour: what is left of its current tour at
expected times, then its breaks, then the other committed tours it keeps (C21)."""

import pytest

from ware_ops_algos.algorithms import BatchObject, PickPosition, Route, RoutingOrigin
from ware_ops_algos.domain_models import ClassPickTime, Resource
from casim.planning.availability import next_tour_start, tour_end
from casim.planning.lifecycle import Accepts, TourStates
from casim.planning.models import ResourceFacts, TourProgress, TourView

PICKER = Resource(id=0, speed=2.0, tour_setup_time=100.0,
                  pick_time_model=ClassPickTime((6,), (10.0, 30.0)))


def _pick(node, amount):
    return PickPosition(order_number=1, article_id=node[0], amount=amount, pick_node=node,
                        in_store=1)


def _started(end_time, distance, picks, here=(0, 0), picking_until=None, tour_id=1):
    progress = TourProgress(active_order_ids=frozenset({1}), cursor=1, pinned_prefix=(),
                            remaining_route=(), routing_origin=RoutingOrigin(here),
                            occupied_bins=1, picking_until=picking_until,
                            remaining_picks=tuple(picks), remaining_distance=distance)
    return TourView(tour_id, 0, TourStates.STARTED, Accepts.NONE, start_time=0.0,
                    end_time=end_time, progress=progress)


def test_an_idle_resource_is_free_now_or_after_the_tours_it_keeps():
    assert next_tour_start(50.0, ResourceFacts(0), PICKER) == 50.0
    # Projected from now, the kept tour holds the picker for its planned 350 s.
    queued = TourView(2, 0, TourStates.SCHEDULED, Accepts.NONE, start_time=50.0,
                      end_time=400.0)
    assert next_tour_start(50.0, ResourceFacts(0), PICKER, [queued]) == 400.0
    # A binding earliest start delays it; it keeps its planned duration of 350 s.
    late = TourView(2, 0, TourStates.SCHEDULED, Accepts.NONE, start_time=50.0,
                    end_time=400.0, earliest_start=100.0)
    assert next_tour_start(50.0, ResourceFacts(0), PICKER, [late]) == 450.0


def test_a_started_tour_ends_after_what_is_left_of_it():
    # 40 m at 2 m/s and two picks of 10 and 30 s: 60 s after now, whatever the plan said.
    picks = [_pick((1, 1), 3), _pick((2, 2), 12)]
    behind = _started(end_time=500.0, distance=40.0, picks=picks)
    ahead = _started(end_time=2000.0, distance=40.0, picks=picks)
    for view in (behind, ahead):
        facts = ResourceFacts(0, current_tour=view)
        assert next_tour_start(700.0, facts, PICKER, [view]) == 760.0
    # The planned end of the current tour does not count.


def test_kept_tours_follow_an_overdue_tour_with_their_planned_durations():
    # The running tour was planned to end at 500; at 700 it still has 60 s to go.
    # The engine projected the two kept tours behind it from 500: 500 to 800 and
    # 800 to 1000. They keep their durations of 300 and 200 s behind the real end
    # (760), so the picker is free at 1260, not at the stale 1000.
    picks = [_pick((1, 1), 3), _pick((2, 2), 12)]
    running = _started(end_time=500.0, distance=40.0, picks=picks)
    first = TourView(2, 0, TourStates.SCHEDULED, Accepts.NONE, start_time=500.0,
                     end_time=800.0)
    second = TourView(3, 0, TourStates.SCHEDULED, Accepts.NONE, start_time=800.0,
                      end_time=1000.0)
    facts = ResourceFacts(0, current_tour=running)
    assert next_tour_start(700.0, facts, PICKER, [running, first, second]) == 1260.0
    # A break the picker asked for comes between its current tour and the kept ones.
    on_break = ResourceFacts(0, current_tour=running, requested_breaks=(1800.0,))
    assert next_tour_start(700.0, on_break, PICKER, [running, first, second]) == 3060.0


def test_a_pick_in_progress_counts_until_its_end():
    # The pick at (1, 1) ends at 720 and is not among the remaining picks; then
    # 5 s of walk and the 10 s pick at (2, 2).
    view = _started(end_time=0.0, distance=10.0, here=(1, 1), picking_until=720.0,
                    picks=[_pick((2, 2), 3)])
    assert tour_end(view, PICKER, 700.0) == 735.0


def test_a_pending_tour_ends_after_the_rest_of_its_setup_and_its_route():
    batch = BatchObject(1, [])
    view = TourView(1, 0, TourStates.PENDING, Accepts.NONE, start_time=650.0,
                    end_time=0.0, batch=batch, route=Route(distance=60.0, batch=batch))
    # Setup from 650 to 750, then 30 s of walk; the batch has no picks.
    assert tour_end(view, PICKER, 700.0) == 780.0


def test_breaks_follow_the_tour_and_an_absent_resource_returns():
    view = _started(end_time=0.0, distance=0.0, picks=[])
    assert next_tour_start(700.0, ResourceFacts(0, current_tour=view,
                                                requested_breaks=(1800.0,)), PICKER) == 2500.0
    assert next_tour_start(700.0, ResourceFacts(0, present=False, return_at=900.0),
                           PICKER) == 900.0
    # Away without a known return: no time is known.
    assert next_tour_start(700.0, ResourceFacts(0, present=False), PICKER) == 700.0
    # Leaving until the next shift (casim C25): free when its tour ends, 30 s of
    # walk from now, not now, whatever it asked for before leaving.
    walking = _started(end_time=0.0, distance=60.0, picks=[])
    for breaks in ((None,), (1800.0, None)):
        assert next_tour_start(700.0, ResourceFacts(0, current_tour=walking,
                                                    requested_breaks=breaks), PICKER) == 730.0


def test_missing_facts_are_an_error_not_a_planned_end():
    # A started tour without progress, a pending tour without its dispatch time,
    # a tour that cannot be current, and a kept tour without planned times.
    started = TourView(1, 0, TourStates.STARTED, Accepts.NONE, end_time=800.0)
    pending = TourView(1, 0, TourStates.PENDING, Accepts.NONE, end_time=800.0)
    scheduled = TourView(1, 0, TourStates.SCHEDULED, Accepts.NONE, start_time=0.0,
                         end_time=800.0)
    for view in (started, pending, scheduled):
        with pytest.raises(ValueError):
            tour_end(view, PICKER, 700.0)
    unplanned = TourView(2, 0, TourStates.SCHEDULED, Accepts.NONE)
    with pytest.raises(ValueError):
        next_tour_start(700.0, ResourceFacts(0), PICKER, [unplanned])
