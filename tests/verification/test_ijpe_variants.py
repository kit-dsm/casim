"""The disruption scenarios of the IJPE case (scenarios/ijpe/variants, plan P2.1).

The variants select whole stores from the lists that scripts/ijpe/data.py
writes into the confidential canonical tables, so the tests need the IJPE data.
"""

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from casim.events.operational_events import OrderArrival, OrderStreamClosed, TruckDisruption
from casim.run import compose_scenario
from casim.sources.base import build_source
from scripts.ijpe.data import LEVELS, S3, STORE_SCENARIOS, slot_hour, te_m3

ROOT = Path(__file__).resolve().parents[2]
WEEK = ROOT / "scenarios" / "ijpe"
TABLES = ROOT / "scenarios" / "ijpe" / "data" / "canonical"
pytestmark = pytest.mark.skipif(
    not (TABLES / "templates" / "S3_realistic.csv").exists(),
    reason="confidential IJPE data with the P2.1 selections (python -m scripts.ijpe.data)")
H, DAY = 3600.0, 86400.0
MONDAY, WEDNESDAY, THURSDAY = 2 * DAY, 4 * DAY, 5 * DAY     # epoch Saturday 2026-04-11


def _week(variant=None):
    cfg = compose_scenario(WEEK, [f"variants={variant}"] if variant else [])
    source = build_source(OmegaConf.to_container(cfg.source, resolve=True), WEEK)
    source.initial_state()
    return source, list(source.events())


def _arrivals(events):
    return {e.order.order_id: e for e in events if isinstance(e, OrderArrival)}


def _orders():
    return pd.read_csv(TABLES / "orders.csv")


def _listed(name):
    lists = pd.read_csv(TABLES / "lists.csv")
    return set(lists.loc[lists["list"] == name, "order_id"].astype(int))


@pytest.fixture(scope="module")
def plain():
    return _week()


def _whole_stores_of_the_slot(ids, scenario):
    """The orders are every order of their stores on the day, from the scenario's slot."""
    day, hour, _ = STORE_SCENARIOS[scenario]
    orders = _orders()
    today = orders[orders["day"] == day]
    stores = set(today.loc[today["order_id"].isin(ids), "customer"])
    assert set(today.loc[today["customer"].isin(stores), "order_id"]) == set(ids)
    assert set(slot_hour(pd.Series(sorted(stores)))) == {hour}


@pytest.mark.parametrize("variant, scenario, at, due", [
    ("scenario1", "S1", MONDAY + 7.5 * H, MONDAY + 9.5 * H),
    ("scenario2", "S2", THURSDAY + 9.5 * H, THURSDAY + 10.5 * H),
    ("scenario2_short", "S2", THURSDAY + 10.5 * H, THURSDAY + 10.5 * H),
])
def test_an_advanced_departure_moves_the_deadline_of_whole_stores(plain, variant, scenario, at,
                                                                  due):
    source, events = _week(variant)
    [truck] = [e for e in events if isinstance(e, TruckDisruption)]
    assert (truck.time, truck.due_date) == (at, due)
    assert set(truck.order_ids) == set(source.affected_order_ids) == _listed(f"{scenario}_realistic")
    before = {i: e.order.due_date for i, e in _arrivals(plain[1]).items()}
    # The 14:00 slot is due at 13:30, so the new deadline advances every selected order.
    assert {before[i] for i in truck.order_ids} == {(at // DAY) * DAY + 13.5 * H}
    _whole_stores_of_the_slot(truck.order_ids, scenario)


def test_a_new_store_order_of_the_target_volume_arrives_on_wednesday(plain):
    source, events = _week("scenario3")
    added = set(_arrivals(events)) - set(_arrivals(plain[1]))
    assert added == set(source.affected_order_ids) == {2604159001}
    [order] = [_arrivals(events)[i] for i in added]
    assert (order.time, order.order.due_date) == (WEDNESDAY + 8.5 * H, WEDNESDAY + 9.5 * H)
    template = pd.read_csv(TABLES / "templates" / "S3_realistic.csv")
    assert len(order.order.order_positions) == len(template)
    target = S3[1] * LEVELS["realistic"] * te_m3(pd.read_csv(TABLES / "lines.csv"))
    assert abs(template["volume"].sum() / target - 1) <= 0.15
    assert [e.time for e in events if isinstance(e, OrderStreamClosed)] == [
        e.time for e in plain[1] if isinstance(e, OrderStreamClosed)]


def test_thursday_stores_of_the_ten_oclock_slot_move_to_wednesday(plain):
    source, events = _week("scenario4")
    moved = set(source.affected_order_ids)
    assert moved == _listed("S4_realistic")
    before, after = _arrivals(plain[1]), _arrivals(events)
    assert all(THURSDAY <= before[i].time < THURSDAY + DAY for i in moved)
    assert {(after[i].time, after[i].order.due_date) for i in moved} == {
        (WEDNESDAY + 6.5 * H, WEDNESDAY + 9.5 * H)}
    assert set(after) == set(before)
    _whole_stores_of_the_slot(moved, "S4")


@pytest.mark.parametrize("variant, default", [
    ("scenario4_shift_end", "scenario4"), ("scenario4_shift_end_full", "scenario4_full"),
    ("scenario2_and_4_shift_end", "scenario2_and_4"),
    ("scenario2_and_4_shift_end_full", "scenario2_and_4_full")])
def test_moved_orders_due_at_the_shift_end_differ_only_in_their_deadline(variant, default):
    source, events = _week(variant)
    reference, reference_events = _week(default)
    moved, _ = _week(default.replace("2_and_4", "4"))
    assert set(source.affected_order_ids) == set(reference.affected_order_ids)
    after, before = _arrivals(events), _arrivals(reference_events)
    ids = set(moved.affected_order_ids)
    assert {after[i].order.due_date for i in ids} == {WEDNESDAY + 14.5 * H}
    assert {before[i].order.due_date for i in ids} == {WEDNESDAY + 9.5 * H}
    assert all(after[i].time == before[i].time for i in after)
    assert all(after[i].order.due_date == before[i].order.due_date
               for i in after if i not in ids)
    assert [(e.time, e.order_ids, e.due_date) for e in events
            if isinstance(e, TruckDisruption)] == [
        (e.time, e.order_ids, e.due_date) for e in reference_events
        if isinstance(e, TruckDisruption)]


@pytest.mark.parametrize("variant, list_", [
    ("scenario1_full", "S1_full"), ("scenario2_full", "S2_full"),
    ("scenario4_full", "S4_full")])
def test_a_full_variant_selects_the_full_warehouse_volume(variant, list_):
    source, _ = _week(variant)
    assert set(source.affected_order_ids) <= _listed(list_)
    assert len(source.affected_order_ids) > len(_week(variant.removesuffix("_full"))[0]
                                                .affected_order_ids)


def test_scenarios_two_and_four_combine_without_a_shared_order():
    source, events = _week("scenario2_and_4")
    [truck] = [e for e in events if isinstance(e, TruckDisruption)]
    moved, _ = _week("scenario4")
    assert not set(moved.affected_order_ids) & set(truck.order_ids)
    assert set(source.affected_order_ids) == set(moved.affected_order_ids) | set(truck.order_ids)


@pytest.mark.parametrize("scenario", sorted(STORE_SCENARIOS))
def test_both_volumes_are_filled_to_the_target_or_take_the_whole_slot(scenario):
    """Both levels (0.32 of the mail's TE and all of it) lie within 25 % of the
    target, in TE of the mean area order over 2.6; a slot that holds less than the
    target is taken whole (S4, full)."""
    day, _, mail = STORE_SCENARIOS[scenario]
    lists = pd.read_csv(TABLES / "lists.csv")
    lines = pd.read_csv(TABLES / "lines.csv")
    volume = lines.groupby("order_id")["volume"].sum() / te_m3(lines)
    assert volume.mean() == pytest.approx(2.6)
    for level, share in LEVELS.items():
        ids = lists.loc[lists["list"] == f"{scenario}_{level}", "order_id"]
        te, target = volume[ids].sum(), share * mail
        if te < target:
            _whole_stores_of_the_slot(ids, scenario)
            orders = _orders()
            today = orders[orders["day"] == day]
            slot = today[slot_hour(today["customer"]) == STORE_SCENARIOS[scenario][1]]
            assert set(ids) == set(slot["order_id"])
        assert abs(te / target - 1) <= 0.25, (scenario, level)
