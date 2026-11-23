"""Planner information crosses the decision boundary without future events."""

from dataclasses import dataclass
from copy import copy
from typing import ClassVar

import pytest

from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.domain_algo_mapper.domain_algo_mapper import DomainAlgorithmMapper
from ware_ops_algos.domain_models import (
    BaseDomainObject, ExponentialSingleLineUniformLocationOrderStream,
    InformationType, PlannerInformation,
)
from ware_ops_algos.domain_models.datacards import load_and_flatten_data_card as load_card_path

from casim.config.data_card import load_and_flatten_data_card
from casim.run import prepare
from casim.config.setup import resolve
from tests.scenario_configs import ANALYTIC_WAITING, analytic_config


CONFIG_DIR = ANALYTIC_WAITING


def configured_study(tmp_path):
    return analytic_config(tmp_path)


def test_waiting_information_crosses_decision_boundary_without_future_orders(tmp_path):
    cfg = configured_study(tmp_path)
    card = load_and_flatten_data_card(cfg.data_card)
    assert card.information["features"] == {
        "incoming_orders.type": ExponentialSingleLineUniformLocationOrderStream.representation,
        "incoming_orders.mean_interarrival_time_s": 28.8,
    }
    assert load_card_path(CONFIG_DIR / "data_card" / "stochastic_waiting.yaml").information == card.information
    prepared = prepare(cfg)
    sim = prepared.sim
    prepared.reset()
    done, snapshot = sim.run()
    assert not done
    # Immutable, so shared with the state rather than copied.
    assert snapshot.information is sim.state.information
    assert isinstance(snapshot.information.processes, tuple)
    assert isinstance(snapshot.information, BaseDomainObject)
    assert snapshot.information.get_type_value() == card.information["type"]
    assert snapshot.information.require(
        "incoming_orders", ExponentialSingleLineUniformLocationOrderStream
    ).mean_interarrival_time_s == 28.8
    assert all(order.order_date <= snapshot.dynamic_warehouse_info.plan.time
               for order in snapshot.orders.orders)
    assert not hasattr(snapshot.information, "arrival_times_s")

    algorithm = next(c for c in load_packaged_algo_cards()
                     if c.algo_name == "AnalyticStochasticWaiting")
    mapper = DomainAlgorithmMapper({"OBRSP": {"variables": ["waiting"]}})
    assert mapper.filter([algorithm], card) == [algorithm]
    invalid_algorithm = copy(algorithm)
    invalid_algorithm.requirements = {"misspelled_information": {"type": ["process_information"]}}
    assert mapper.filter([invalid_algorithm], card) == []


@pytest.mark.parametrize("feature_name, value, message", [
    ("type", "unknown", "Unsupported"),
    ("mean_interarrival_time_s", 0, "finite positive"),
])
def test_invalid_forecast_rejected_during_resolution(tmp_path, feature_name, value, message):
    cfg = configured_study(tmp_path)
    feature = next(feature for feature in cfg.data_card.information.objects[0].features
                   if feature.name == feature_name)
    feature.value = value
    load_and_flatten_data_card(cfg.data_card)
    with pytest.raises(ValueError, match="configured cards excluded"):
        prepare(cfg)


def test_duplicate_process_ids_fail_when_card_loads(tmp_path):
    cfg = configured_study(tmp_path)
    cfg.data_card.information.objects = list(cfg.data_card.information.objects) * 2
    with pytest.raises(ValueError, match="Duplicate"):
        load_and_flatten_data_card(cfg.data_card)


def test_mapper_excludes_missing_or_incompatible_information_before_simulation(tmp_path):
    cfg = configured_study(tmp_path)
    card = load_and_flatten_data_card(cfg.data_card)
    algorithm = next(c for c in load_packaged_algo_cards()
                     if c.algo_name == "AnalyticStochasticWaiting")
    mapper = DomainAlgorithmMapper({"OBRSP": {"variables": ["waiting"]}})
    card.information = {"type": None, "features": {}}
    assert mapper.filter([algorithm], card) == []
    with pytest.raises(ValueError, match="configured cards excluded"):
        resolve(cfg, card)

    card.information = {"type": "process_information", "features": {
        "incoming_orders.type": "different_order_process",
    }}
    assert mapper.filter([algorithm], card) == []
    with pytest.raises(ValueError, match="configured cards excluded"):
        resolve(cfg, card)


@dataclass(frozen=True)
class ExampleAttendanceInformation:
    """Contract check only; no attendance policy or realization is introduced."""

    representation: ClassVar[str] = "example_attendance_probability"
    probability: float


def test_second_process_fits_same_snapshot_boundary(tmp_path):
    cfg = configured_study(tmp_path)
    prepared = prepare(cfg)
    sim = prepared.sim
    prepared.reset()
    original = sim.state.information.require("incoming_orders", ExponentialSingleLineUniformLocationOrderStream)
    sim.state.information = PlannerInformation(InformationType.PROCESS_INFORMATION, {
        "incoming_orders": original,
        "picker_attendance": ExampleAttendanceInformation(probability=0.9),
    })
    projection = sim.state_adapters["OBRSP"].transform_state(sim.state, "OBRSP", "OBRSP")
    assert projection.information.require("picker_attendance", ExampleAttendanceInformation).probability == 0.9
    assert projection.information.get_features() == {
        "incoming_orders.type": ExponentialSingleLineUniformLocationOrderStream.representation,
        "incoming_orders.mean_interarrival_time_s": 28.8,
        "picker_attendance.type": ExampleAttendanceInformation.representation,
        "picker_attendance.probability": 0.9,
    }
