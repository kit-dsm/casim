"""TruthRedraw: a setup under way gets a new end drawn from the belief's setups
longer than it has lasted; the first setup of a shift and other tours keep theirs."""

from types import SimpleNamespace

from casim.planning.lifecycle import TourStates

from casim.domain_objects.process_truth import ProcessTruth
from casim.events.operational_events import TourStart, TruthRedraw


def tour(tour_id, status, dispatched_at=None, first_setup=False):
    return SimpleNamespace(tour_id=tour_id, status=status, dispatched_at=dispatched_at,
                           first_setup=first_setup, setup_version=0, route_version=0)


def state_with(*tours):
    by_id = {t.tour_id: t for t in tours}
    manager = SimpleNamespace(get_all_tours=lambda: tuple(by_id.values()),
                              get_tour=by_id.__getitem__)
    return SimpleNamespace(truth=ProcessTruth(), tour_manager=manager)


def test_setup_under_way_is_redrawn_given_its_elapsed_time():
    setups = [10.0, 50.0, 300.0, 900.0]
    under_way = tour(1, TourStates.PENDING, dispatched_at=1000.0)        # lasted 100 s
    first = tour(2, TourStates.PENDING, dispatched_at=1000.0, first_setup=True)
    started = tour(3, TourStates.STARTED, dispatched_at=900.0)
    old_start = TourStart(1500.0, 1, setup_version=0)
    state = state_with(under_way, first, started)
    ends = set()
    for seed in range(20):
        under_way.setup_version = 0
        events = TruthRedraw(1100.0, ProcessTruth(), setups=setups, seed=seed).handle(state)
        assert [e.tour_id for e in events] == [1]
        assert under_way.setup_version == 1 and first.setup_version == 0
        assert old_start.is_stale(state) and not events[0].is_stale(state)
        ends.add(events[0].time)
    # Only the setups longer than the 100 s it has lasted: 300 or 900 s from its start.
    assert ends == {1300.0, 1900.0}


def test_setup_longer_than_every_observed_one_ends_now():
    state = state_with(tour(1, TourStates.PENDING, dispatched_at=0.0))
    events = TruthRedraw(5000.0, ProcessTruth(), setups=[10.0, 20.0]).handle(state)
    assert [e.time for e in events] == [5000.0]


def test_without_setups_nothing_under_way_changes():
    state = state_with(tour(1, TourStates.PENDING, dispatched_at=0.0))
    assert TruthRedraw(10.0, ProcessTruth()).handle(state) == []
    assert not TourStart(20.0, 1, setup_version=0).is_stale(state)
    assert not TourStart(20.0, 1).is_stale(state)


def test_next_setup_first():
    truth = ProcessTruth(setup_s={7: (215.0, 60.0, 80.0)}, first_setup_s=215.0,
                         first_setup_per_shift=True)
    assert truth.next_setup_first(7)
    assert truth.setup(7) == 215.0
    assert not truth.next_setup_first(7)
    truth.end_shift(7)
    assert truth.next_setup_first(7)
    assert truth.setup(7) == 215.0
    assert not truth.next_setup_first(7)
