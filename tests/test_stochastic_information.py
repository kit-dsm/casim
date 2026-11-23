"""Process models, realizations and beliefs across the decision boundary.

The generating model's realization (``ProcessTruth``) reaches execution only;
the predictive model reaches decisions through ``PlannerInformation``, which a
``PlannerInformationUpdate`` replaces during a run.
"""

import importlib
from bisect import bisect_left
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from ware_ops_algos.domain_models import (
    EmpiricalProcessingTimes, ExponentialSingleLineUniformLocationOrderStream,
    InformationType, PlannerInformation, RandomStreams, StreamPurpose, pick_time,
)

from casim.domain_objects.process_truth import ProcessTruth, drawn
from casim.domain_objects.sim_domain import SimWarehouseDomain
from casim.events.operational_events import PlannerInformationUpdate
from casim.run import prepare
from casim.simulation_engine.conditions import NewInformationCondition
from scenarios.ijpe.source import apply_fitted_times
from tests.scenario_configs import analytic_config

FIT = {"quantity_bounds": [6, 12, 24],
       "line_s": [[float(s) for s in range(1, 300)], [55.0, 60.0], [90.0, 91.0, 99.0], [150.0]],
       "setup_s": [float(s) for s in range(0, 1000, 7)], "order_sd": 0.36}


def _order(order_id, lines):
    return SimpleNamespace(order_id=order_id, order_positions=[
        SimpleNamespace(article_id=a, amount=q) for a, q in lines])


ORDERS = [_order(10, [(1, 6), (2, 6), (1, 6), (3, 30)]), _order(11, [(1, 30)]),
          _order(12, [(4, 7), (5, 13), (4, 7)])]


def legacy_drawn(fit, seed, key, orders, pickers, first_setup_s, line_scale=1.0):
    """The IJPE realization as drawn before the process model: process_truth.drawn
    of casim a911d56, followed by the week source's ``line_scale``."""
    bounds, pools = fit["quantity_bounds"], fit["line_s"]
    sigma = float(np.sqrt(np.log1p(float(fit.get("order_sd", 0.0)) ** 2)))
    line_s = {}
    for order in orders:
        uniforms = np.random.default_rng([seed, key, 1, int(order.order_id)]).random(
            len(order.order_positions))
        factor = 1.0 if sigma == 0.0 else float(np.exp(
            np.random.default_rng([seed, key, 3, int(order.order_id)]).normal(
                -sigma ** 2 / 2, sigma)))
        for position, u in zip(order.order_positions, uniforms):
            pool = pools[bisect_left(bounds, position.amount)]
            line = (int(order.order_id), int(position.article_id), int(position.amount))
            line_s[line] = (*line_s.get(line, ()), factor * float(pool[int(u * len(pool))]))
    setups = fit["setup_s"]
    setup_s = {picker: (float(first_setup_s), *(
        float(setups[int(u * len(setups))])
        for u in np.random.default_rng([seed, key, 2, int(picker)]).random(len(orders))))
        for picker in pickers}
    if line_scale != 1.0:
        line_s = {k: tuple(line_scale * s for s in v) for k, v in line_s.items()}
    return line_s, setup_s


@pytest.mark.parametrize("line_scale", [1.0, 1.1, 0.9])
def test_the_realization_reproduces_the_ijpe_draws(line_scale):
    model = replace(EmpiricalProcessingTimes.from_fit(FIT), line_scale=line_scale)
    truth = drawn(model, RandomStreams(3, 20260413), ORDERS, [0, 1, 7], 215.0)
    assert (truth.line_s, truth.setup_s) == legacy_drawn(
        FIT, 3, 20260413, ORDERS, [0, 1, 7], 215.0, line_scale)
    # Lines of one order are slow or fast together.
    without_factor = drawn(replace(model, order_sd=0.0), RandomStreams(3, 20260413),
                           ORDERS, [0], 215.0)
    ratios = {round(truth.line_s[k][i] / without_factor.line_s[k][i], 12)
              for k in truth.line_s if k[0] == 10 for i in range(len(truth.line_s[k]))}
    assert len(ratios) == 1


def test_a_prediction_cannot_yield_the_truth():
    model = EmpiricalProcessingTimes.from_fit(FIT)
    with pytest.raises(AssertionError):
        drawn(model, RandomStreams(3, 20260413, StreamPurpose.PREDICTION), ORDERS, [0], 215.0)
    with pytest.raises(TypeError, match="frozen model"):
        PlannerInformation(InformationType.PROCESS_INFORMATION,
                           {"processing_times": drawn(model, RandomStreams(3), ORDERS, [0], 0)})


def _fitted_domain(line_scale=1.0):
    picker = SimpleNamespace(id=0, speed=1.0, time_per_pick=16.26, tour_setup_time=215.0,
                             pick_time_model=None)
    domain = SimpleNamespace(resources=SimpleNamespace(resources=[picker]), information=None,
                             truth=None)
    apply_fitted_times(domain, FIT, 3, 20260413, ORDERS, [0], 215.0, line_scale=line_scale)
    return domain, picker


def test_schedulers_plan_with_the_beliefs_expectations():
    domain, picker = _fitted_domain(line_scale=1.1)
    belief = domain.information.require("processing_times", EmpiricalProcessingTimes)
    # The planner believes the unscaled fit; only the realization is scaled.
    assert belief == EmpiricalProcessingTimes.from_fit(FIT)
    assert domain.truth.line_s == legacy_drawn(FIT, 3, 20260413, ORDERS, [0], 215.0, 1.1)[0]
    assert picker.time_per_pick is None
    assert picker.tour_setup_time == float(np.mean(FIT["setup_s"]))
    means = [float(np.mean(pool)) for pool in FIT["line_s"]]
    amounts = [1, 6, 7, 12, 13, 24, 25]
    assert [pick_time(picker, q) for q in amounts] == [means[bisect_left([6, 12, 24], q)]
                                                       for q in amounts]
    scheduling = importlib.import_module("ware_ops_algos.algorithms.scheduling.scheduling")
    route = SimpleNamespace(distance=120.0, item_sequence=[None] * len(amounts),
                            batch=SimpleNamespace(pick_positions=[
                                SimpleNamespace(amount=q) for q in amounts]))
    assert scheduling._processing_time(route, picker) == pytest.approx(
        120.0 + sum(means[bisect_left([6, 12, 24], q)] for q in amounts))


def _first_snapshot(tmp_path):
    prepared = prepare(analytic_config(tmp_path))
    prepared.reset()
    done, snapshot = prepared.sim.run()
    assert not done
    return prepared.sim, snapshot


def test_decisions_never_see_the_realization(tmp_path):
    sim, _ = _first_snapshot(tmp_path)
    sim.state.truth = drawn(EmpiricalProcessingTimes.from_fit(FIT), RandomStreams(3),
                            ORDERS, [0], 0.0)
    snapshot = sim.state_adapters["OBRSP"].transform_state(sim.state, "OBRSP", "OBRSP")
    assert isinstance(snapshot, SimWarehouseDomain) and snapshot.truth is None
    assert not any(isinstance(value, ProcessTruth) for value in vars(snapshot).values())
    assert all(not isinstance(model, ProcessTruth)
               for _, model in snapshot.information.processes)


def test_a_new_forecast_reaches_the_next_decision(tmp_path):
    sim, first = _first_snapshot(tmp_path)
    adapter = sim.state_adapters["OBRSP"]
    before = adapter.transform_state(sim.state, "OBRSP", "OBRSP")
    sim.state.last_solved_information_version["OBRSP"] = sim.state.information_version
    assert not NewInformationCondition().get_decision(
        adapter.transform_state(sim.state, "OBRSP", "OBRSP"), None)

    old = sim.state.information
    forecast = old.with_process("incoming_orders",
                                ExponentialSingleLineUniformLocationOrderStream(10.0))
    assert PlannerInformationUpdate(sim.state.current_time, forecast).handle(sim.state) == []
    after = adapter.transform_state(sim.state, "OBRSP", "OBRSP")
    assert after.information is forecast
    assert after.information.require(
        "incoming_orders", ExponentialSingleLineUniformLocationOrderStream
    ).mean_interarrival_time_s == 10.0
    # Earlier snapshots keep the belief they were made with.
    assert before.information is old and first.information is old
    assert old.require("incoming_orders", ExponentialSingleLineUniformLocationOrderStream
                       ).mean_interarrival_time_s == 28.8
    assert NewInformationCondition().get_decision(after, None)


def test_an_update_may_not_change_the_processing_time_belief(tmp_path):
    sim, _ = _first_snapshot(tmp_path)
    belief = EmpiricalProcessingTimes.from_fit(FIT)
    # Set up as a source would: the belief installed before the run.
    sim.state.information = sim.state.information.with_process("processing_times", belief)
    arrivals = sim.state.information.with_process(
        "incoming_orders", ExponentialSingleLineUniformLocationOrderStream(10.0))
    version = sim.state.information_version
    PlannerInformationUpdate(1.0, arrivals).handle(sim.state)   # same belief: accepted
    assert sim.state.information is arrivals and sim.state.information_version == version + 1
    for changed in (arrivals.with_process("processing_times", replace(belief, order_sd=0.1)),
                    PlannerInformation(InformationType.PROCESS_INFORMATION, {
                        "incoming_orders": ExponentialSingleLineUniformLocationOrderStream(10.0)})):
        with pytest.raises(ValueError, match="processing-time belief"):
            PlannerInformationUpdate(2.0, changed).handle(sim.state)
        assert sim.state.information is arrivals
        assert sim.state.information_version == version + 1
