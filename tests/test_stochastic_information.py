"""The processing-time model: planning reads its expected values, execution its
realization (``ProcessTruth``), which no decision snapshot contains."""

from bisect import bisect_left
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ware_ops_algos.domain_models import pick_time

from casim.domain_objects.process_truth import EmpiricalProcessingTimes, drawn
from casim.run import prepare
from scenarios.ijpe.source import apply_fitted_times
from tests.scenario_configs import analytic_config

FIT = {"quantity_bounds": [6, 12, 24],
       "line_s": [[float(s) for s in range(1, 300)], [55.0, 60.0], [90.0, 91.0, 99.0], [150.0]],
       "setup_s": [float(s) for s in range(0, 1000, 7)], "order_sd": 0.36}
ORDERS = [SimpleNamespace(order_id=i, order_positions=[
    SimpleNamespace(article_id=a, amount=q) for a, q in lines])
    for i, lines in ((10, [(1, 6), (2, 6), (1, 6), (3, 30)]), (11, [(1, 30)]),
                     (12, [(4, 7), (5, 13), (4, 7)]))]


def legacy_drawn(fit, seed, key, orders, pickers, first_setup_s):
    """process_truth.drawn of casim a911d56, before the model."""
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
    return line_s, {picker: (float(first_setup_s), *(
        float(setups[int(u * len(setups))])
        for u in np.random.default_rng([seed, key, 2, int(picker)]).random(len(orders))))
        for picker in pickers}


def test_the_realization_reproduces_the_ijpe_draws():
    model = EmpiricalProcessingTimes.from_fit(FIT)
    truth = drawn(model, 3, 20260413, ORDERS, [0, 1, 7], 215.0)
    assert (truth.line_s, truth.setup_s) == legacy_drawn(
        FIT, 3, 20260413, ORDERS, [0, 1, 7], 215.0)
    # The lines of one order share its factor.
    flat = drawn(replace(model, order_sd=0.0), 3, 20260413, ORDERS, [0], 215.0)
    assert len({round(truth.line_s[k][i] / flat.line_s[k][i], 12)
                for k in truth.line_s if k[0] == 10
                for i in range(len(truth.line_s[k]))}) == 1


def test_setups_drawn_per_order_follow_the_tour_not_the_picker():
    model = EmpiricalProcessingTimes.from_fit(FIT)
    legacy = drawn(model, 3, 20260413, ORDERS, [0, 1], 215.0)
    by_order = drawn(model, 3, 20260413, ORDERS, [0, 1], 215.0, setup_by="order")
    # The line times and the picker sequences are those of the default draw.
    assert (by_order.line_s, by_order.setup_s) == (legacy.line_s, legacy.setup_s)
    assert legacy.order_setup_s == {} and set(by_order.order_setup_s) == {10, 11, 12}
    # A picker's first setup is the first setup; after it a tour takes its order's setup,
    # whichever picker starts it and after however many setups.
    assert by_order.setup(0, [12]) == by_order.setup(1, [11]) == 215.0
    assert by_order.setup(0, [10]) == by_order.order_setup_s[10]
    assert by_order.setup(1, [12, 10]) == by_order.order_setup_s[10]
    assert by_order.setup(0, [11]) == by_order.order_setup_s[11]
    # A new shift still begins with the first setup.
    by_order.first_setup_per_shift = True
    by_order.end_shift(0)
    assert by_order.setup(0, [12]) == 215.0 and by_order.setup(0, [12]) == by_order.order_setup_s[12]
    # A tour whose order has no order setup is an error, not the picker's next setup.
    with pytest.raises(ValueError, match="no order setup"):
        by_order.setup(1, [99])
    with pytest.raises(ValueError, match="setup_by"):
        drawn(model, 3, 20260413, ORDERS, [0], 215.0, setup_by="tour")


def test_planning_uses_the_models_expected_values():
    picker = SimpleNamespace(time_per_pick=16.26, tour_setup_time=215.0, pick_time_model=None)
    domain = SimpleNamespace(resources=SimpleNamespace(resources=[picker]), truth=None)
    apply_fitted_times(domain, FIT, 3, 20260413, ORDERS, [0], 215.0)
    means = [float(np.mean(pool)) for pool in FIT["line_s"]]
    assert [pick_time(picker, q) for q in (1, 6, 7, 12, 13, 24, 25)] == [
        means[bisect_left(FIT["quantity_bounds"], q)] for q in (1, 6, 7, 12, 13, 24, 25)]
    assert picker.tour_setup_time == float(np.mean(FIT["setup_s"]))
    assert picker.time_per_pick is None


def test_expected_process_draws_no_truth():
    # process: expected, the exact-forecast reference: the same belief, no realization, so
    # execution uses the planning model
    picker = SimpleNamespace(time_per_pick=16.26, tour_setup_time=215.0, pick_time_model=None)
    domain = SimpleNamespace(resources=SimpleNamespace(resources=[picker]), truth="old")
    apply_fitted_times(domain, FIT, 3, 20260413, ORDERS, [0], 215.0, process="expected")
    assert domain.truth is None
    assert picker.tour_setup_time == float(np.mean(FIT["setup_s"]))
    assert picker.pick_time_model == EmpiricalProcessingTimes.from_fit(FIT).expected_pick_time()
    with pytest.raises(ValueError, match="times.process"):
        apply_fitted_times(domain, FIT, 3, 20260413, ORDERS, [0], 215.0, process="mean")


def test_decisions_never_see_the_realization(tmp_path):
    prepared = prepare(analytic_config(tmp_path))
    prepared.reset()
    sim = prepared.sim
    sim.run()
    sim.state.truth = drawn(EmpiricalProcessingTimes.from_fit(FIT), 3, 0, ORDERS, [0], 0.0)
    snapshot = sim.state_adapters["OBRSP"].transform_state(sim.state, "OBRSP", "OBRSP")
    assert snapshot.truth is None
