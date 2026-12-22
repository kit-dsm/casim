"""Integration checks for named decisions and strict live application."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from casim.planning.commands import CommitTour

from casim.config.schema import DecisionDefinitions
from casim.decision_engine.decision_engine import DecisionResult
from casim.domain_objects.sim_domain import ReconsiderReason
from casim.events.operational_events import Reconsider
from casim.config.setup import resolve
from casim.state.apply import CommandViolation
from casim.config.data_card import load_and_flatten_data_card
from casim.run import prepare
from tests.scenario_configs import minimal_config


def _config(tmp_path):
    return minimal_config(tmp_path)


def _first_decision(tmp_path):
    cfg = _config(tmp_path)
    prepared = prepare(cfg)
    sim, engine = prepared.sim, prepared.engine
    prepared.reset()
    for _ in range(100):
        done, snapshot = sim.run()
        assert not done
        result = engine.on_trigger(snapshot)
        if result.commands:
            return sim, engine, snapshot, result
        sim.step(result, snapshot)
    raise AssertionError("No decision with commands")


def test_committed_schema_matches_config_model():
    root = Path(__file__).resolve().parents[1]
    expected = DecisionDefinitions.model_json_schema()
    actual = json.loads((root / "schemas" / "decision.schema.json").read_text())
    assert actual == expected


def test_rank_objective_changes_only_the_named_decision_ranker():
    from casim.run import compose_scenario

    scenario = Path(__file__).resolve().parents[1] / "scenarios" / "ijpe"
    base = compose_scenario(scenario, ["decisions=algo_selection",
                                       "data_card.objective=tardiness"])
    late = compose_scenario(scenario, ["decisions=select_F0_late",
                                       "data_card.objective=tardiness"])
    base_setups = resolve(base, load_and_flatten_data_card(base.data_card))
    late_setups = resolve(late, load_and_flatten_data_card(late.data_card))
    assert late_setups["replan"].ranker.objective == "late_orders_then_tardiness"
    for decision in ("batch", "shift_start"):
        assert late_setups[decision].ranker.objective == "tardiness"
    for decision in base_setups:
        before = base_setups[decision].solver.components()
        after = late_setups[decision].solver.components()
        assert before == after


def test_problem_class_is_declared_independently_of_decision_name(tmp_path):
    cfg = _config(tmp_path)
    OmegaConf.set_struct(cfg.decisions, False)
    config = cfg.decisions.pop("OBRSP")
    cfg.decisions["planning"] = config
    setups = resolve(cfg, load_and_flatten_data_card(cfg.data_card))
    assert setups["planning"].problem_class == "OBRSP"
    assert setups["planning"].name == "planning"


def test_overlapping_decisions_require_distinct_precedence(tmp_path):
    cfg = minimal_config(tmp_path)
    OmegaConf.set_struct(cfg.decisions, False)
    cfg.decisions["second"] = OmegaConf.create(OmegaConf.to_container(cfg.decisions.OBRSP))
    cfg.decisions.OBRSP.precedence = cfg.decisions.second.precedence = 0
    with pytest.raises(ValueError, match="both write.*orders"):
        resolve(cfg, load_and_flatten_data_card(cfg.data_card))


def test_periodic_reconsider_uses_current_decision_version(tmp_path):
    # A second order keeps the stream open past the first decision.
    cfg = minimal_config(tmp_path, orders=[
        {"arrival_s": 0.0, "due_s": 400.0, "picks": [[2, 3]]},
        {"arrival_s": 50.0, "due_s": 400.0, "picks": [[4, 5]]}])
    cfg.decisions.OBRSP.triggers.append({"every_s": 5})
    prepared = prepare(cfg)
    sim, engine = prepared.sim, prepared.engine
    prepared.reset()
    original = next(event for event in sim.events
                    if isinstance(event, Reconsider)
                    and event.reason is ReconsiderReason.PERIODIC)
    done, snapshot = sim.run()
    assert not done
    sim.step(engine.on_trigger(snapshot), snapshot)
    assert original.is_stale(sim.state)
    assert any(isinstance(event, Reconsider)
               and event.version == sim.state.decision_versions["OBRSP"]
               and event.time == snapshot.dynamic_warehouse_info.plan.time + 5
               for event in sim.events)


def test_invalid_live_reference_leaves_state_and_events_untouched(tmp_path):
    sim, _, snapshot, result = _first_decision(tmp_path)
    before = deepcopy(sim.state.tour_manager.all_tours)
    events_before = tuple(sim.events)
    version = sim.state.decision_versions.get("OBRSP", 0)
    with pytest.raises(CommandViolation):
        sim.step(DecisionResult((*result.commands, CommitTour(tour_id=999))), snapshot)
    assert sim.state.decision_versions.get("OBRSP", 0) == version
    assert sim.state.tour_manager.all_tours == before
    assert tuple(sim.events) == events_before
