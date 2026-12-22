"""The S4 intervention moves release time and preserves Thursday service."""

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from casim.events.operational_events import OrderArrival, TruckDisruption
from casim.run import compose_scenario
from casim.sources.base import build_source
from scripts.ijpe.departure_readiness import case_definitions, group_results
from scripts.ijpe.final_s4_service import metrics


SCENARIO = Path(__file__).resolve().parents[1] / "scenarios/ijpe"
pytestmark = pytest.mark.skipif(
    not (SCENARIO / "data/canonical/orders.csv").exists(),
    reason="the confidential IJPE data must be present",
)


def load(variant: str, old_departure: bool = False):
    overrides = [f"variants={variant}"] if variant else []
    cfg = compose_scenario(SCENARIO, overrides)
    if old_departure:
        OmegaConf.update(cfg, "source.disruptions.scenario4.departure",
                         "2026-04-15 10:00")
    source = build_source(OmegaConf.to_container(cfg.source, resolve=True), SCENARIO)
    domain = source.initial_state()
    arrivals = [event for event in source.events() if isinstance(event, OrderArrival)]
    orders = {event.order.order_id: event for event in arrivals}
    assert len(orders) == len(arrivals)
    return source, domain, orders


@pytest.mark.parametrize("variant,count,s2_count", [
    ("S4_due_thursday", 14, 0), ("S4_due_thursday_full", 72, 0),
    ("S2_S4_due_thursday", 14, 7), ("S2_S4_due_thursday_full", 72, 39),
])
def test_s4_is_release_only(variant, count, s2_count):
    current, domain, orders = load(variant)
    previous, _, old_orders = load(variant, old_departure=True)
    base, _, base_orders = load("")
    lists = pd.read_csv(SCENARIO / "data/canonical/lists.csv")
    label = "S4_full" if count == 72 else "S4_realistic"
    chosen = set(lists.loc[lists["list"] == label, "order_id"].astype(int))
    assert len(chosen) == count
    assert chosen <= set(orders)
    assert chosen == set(current.affected_order_ids) - (
        set(lists.loc[lists["list"] == (
            "S2_full" if s2_count == 39 else "S2_realistic"), "order_id"].astype(int))
        if s2_count else set())
    assert set(previous.affected_order_ids) == set(current.affected_order_ids)

    release = current.at("2026-04-15 06:30")
    due = current.at("2026-04-16 09:30")
    assert all(orders[i].time == old_orders[i].time == release for i in chosen)
    assert all(orders[i].order.due_date == base_orders[i].order.due_date == due
               for i in chosen)
    assert all(old_orders[i].order.due_date == current.at("2026-04-15 09:30")
               for i in chosen)
    assert all(orders[i].time == base_orders[i].time
               and orders[i].order.due_date == base_orders[i].order.due_date
               for i in set(base_orders) - chosen)
    assert all(orders[i].order.order_positions == old_orders[i].order.order_positions
               and current.order_attributes[i] == previous.order_attributes[i]
               for i in chosen)
    tours = domain.information.processes["recorded_plan"].tours
    membership = Counter(line.order_id for tour in tours for line in tour.lines)
    assert all(membership[i] == len(orders[i].order.order_positions) for i in chosen)

    disruptions = [e for e in current.events() if isinstance(e, TruckDisruption)]
    assert len(disruptions) == int(bool(s2_count))
    if s2_count:
        s2_label = "S2_full" if s2_count == 39 else "S2_realistic"
        selected_s2 = set(lists.loc[lists["list"] == s2_label, "order_id"].astype(int))
        assert len(selected_s2) == s2_count
        assert not chosen & selected_s2
        assert set(disruptions[0].order_ids) == selected_s2
        assert disruptions[0].time == current.at("2026-04-16 09:30")
        assert disruptions[0].due_date == current.at("2026-04-16 10:30")
        assert all(orders[i].order.due_date == base_orders[i].order.due_date
                   for i in selected_s2)


def test_target_readiness_uses_thursday_groups_and_shift_bound():
    outputs = SCENARIO / "outputs"
    if not (outputs / "final_rq1/scenario=S24_full,decisions=edd_pull,seed=0/service.json").exists():
        pytest.skip("final smoke runs have not completed")
    cases, staging, shift_end, _ = case_definitions(SCENARIO)
    groups = {}
    for case in ("S4_full", "S24_full"):
        run = {"run_dir": f"final_rq1/scenario={case},decisions=edd_pull,seed=0",
               "scenario": case, "volume": "full", "policy": "EDD", "seed": "0"}
        groups[case] = group_results(run, "rq1", outputs, cases[case],
                                     staging, shift_end)
    s4 = [row for row in groups["S4_full"] if row["event"] == "scenario4"]
    assert len(s4) == 1
    target = s4[0]
    assert target["departure_s"] == 5 * 86400 + 10 * 3600
    assert target["readiness_cutoff_s"] == 5 * 86400 + 9 * 3600 + 30 * 60
    assert target["disruption_selected_orders"] == 72
    assert target["required_orders"] >= 72
    assert target["readiness_eligible"] == 1
    assert target["bounded_readiness_delay_min"] == max(
        0, (min(target["latest_sim_completion_s"], target["shift_end_s"])
            - target["readiness_cutoff_s"]) / 60)
    combined = [row for row in groups["S24_full"] if row["group_type"] == "affected"]
    assert {row["event"]: row["departure_s"] for row in combined} == {
        "scenario4": 5 * 86400 + 10 * 3600,
        "scenario2": 5 * 86400 + 11 * 3600,
    }
    chosen = next(rule["ids"] for rule in cases["S4_full"]
                  if rule["name"] == "scenario4")
    current = metrics(outputs / "final_rq1/scenario=S4_full,decisions=edd_pull,seed=0",
                      chosen)
    baseline = metrics(outputs / "final_rq1/scenario=base,decisions=edd_pull,seed=0",
                       chosen)
    assert current["s4_completed_wednesday"] > 0
    assert current["s4_not_completed_wednesday"] > 0
    assert current["s4_completed_wednesday"] + current[
        "s4_not_completed_wednesday"] == 72
    assert baseline["s4_completed_wednesday"] == 0
    assert current["s4_late_thursday"] <= 72


def test_readiness_caps_unfinished_group_and_excludes_late_shift(tmp_path):
    facts = tmp_path / "sample/facts"
    facts.mkdir(parents=True)
    due_day = 5 * 86400
    pd.DataFrame([
        {"order_id": 1, "affected": False, "due_date": due_day + 9.5 * 3600,
         "completion": due_day + 9 * 3600},
        {"order_id": 2, "affected": False, "due_date": due_day + 9.5 * 3600,
         "completion": due_day + 86400 + 7 * 3600},
        {"order_id": 3, "affected": False, "due_date": due_day + 15.5 * 3600,
         "completion": None},
    ]).to_csv(facts / "orders.csv", index=False)
    run = {"run_dir": "sample", "scenario": "base", "volume": "",
           "policy": "EDD", "seed": "0"}
    groups = group_results(run, "rq1", tmp_path, [], 1800, 14 * 3600 + 1800)
    morning = next(row for row in groups if row["departure_s"] == due_day + 10 * 3600)
    late_shift = next(row for row in groups if row["departure_s"] == due_day + 16 * 3600)
    assert morning["on_time"] == 0
    assert morning["bounded_readiness_delay_min"] == 300
    assert pd.isna(morning["exact_same_day_delay_min"])
    assert morning["next_day_completion_orders"] == 1
    assert late_shift["readiness_eligible"] == 0
    assert pd.isna(late_shift["bounded_readiness_delay_min"])
