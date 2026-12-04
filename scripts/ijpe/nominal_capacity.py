"""Prospective S2 capacity check from the existing 09:30 EDD state.

Replays each saved stochastic seed only to the notification event. No future
realized duration enters the calculation. The saved continuation supplies the
observed readiness label after the estimate has been made.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from tqdm import tqdm
from ware_ops_algos.domain_models.resources.models import pick_time
from ware_ops_algos.planning import ResourceFacts, TourStates
from ware_ops_algos.planning.availability import next_tour_start, tour_end

from casim.events.operational_events import (
    BreakEnd, OrderArrival, PickerArrival, PickerDeparture, TruckDisruption,
)
from casim.run import apply_decision, compose_scenario, prepare
from casim.simulation_engine.event_logger import EventLogger
from scripts.ijpe import OUTPUTS, SCENARIO
from scripts.ijpe import report as R


PAPER = OUTPUTS / "report" / "paper"
CANDIDATES = ("11:00", "11:15", "11:30")


class AtNotification(Exception):
    pass


class Notification(EventLogger):
    def __init__(self):
        self.event = None

    def on_event(self, event, sim):
        if isinstance(event, TruckDisruption) and event.time == R.REQUEST:
            self.event = event
            raise AtNotification


def replay(seed: int):
    """Existing CASIM event and decision loop up to the saved notification."""
    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="capacity_replay_", dir=OUTPUTS) as tmp:
        cfg = compose_scenario(SCENARIO, ["decisions=edd", "variants=scenario2",
            f"source.times.seed={seed}"], Path(tmp))
        prepared = prepare(cfg)
        prepared.sim._pbar = tqdm(disable=True)
        listener = Notification()
        prepared.sim.event_loggers.append(listener)
        prepared.reset()
        try:
            while True:
                done, snapshot = prepared.sim.run()
                if done:
                    raise ValueError(f"seed {seed}: notification event absent")
                apply_decision(prepared.sim, prepared.engine,
                               prepared.engine.on_trigger(snapshot), snapshot)
        except AtNotification:
            replay_s = perf_counter() - started
            rows = estimate(prepared, listener.event, seed)
            for row in rows:
                row["state_replay_s"] = replay_s
            return rows


def check_prefix(prepared, saved):
    """The replayed observable prefix must equal the stored run's facts."""
    all_saved = pd.read_csv(saved / "facts" / "tours.csv").set_index("tour_id")
    past = all_saved[all_saved.setup_end.le(R.REQUEST)]
    observed = prepared.facts.tours
    assert set(past.index) == set(observed)
    for tour_id, fact in observed.items():
        row = past.loc[tour_id]
        assert np.isclose(fact["start"], row.start)
        assert np.isclose(fact["setup_end"], row.setup_end)
        if fact["end"] is not None:
            assert np.isclose(fact["end"], row.end)
        else:
            assert row.end > R.REQUEST
    picks = pd.read_csv(saved / "facts" / "picks.csv",
                        usecols=["tour_id", "order_id", "pick_end"])
    picks = picks[picks.pick_end.le(R.REQUEST)]
    assert len(picks) == len(prepared.facts.picks)
    for stored, actual in zip(picks.itertuples(), prepared.facts.picks):
        assert stored.tour_id == actual["tour_id"]
        assert stored.order_id == actual["order_id"]
        assert np.isclose(stored.pick_end, actual["pick_end"])
    pending = [t for t in prepared.sim.state.tour_manager.get_all_tours()
               if t.status is TourStates.PENDING]
    for tour in pending:
        row = all_saved.loc[tour.tour_id]
        assert row.start <= R.REQUEST < row.setup_end
        assert np.isclose(row.start, tour.dispatched_at)


def estimate(prepared, event, seed: int):
    started = perf_counter()
    saved = OUTPUTS / "departure" / f"case=realistic,seed={seed}"
    check_prefix(prepared, saved)
    validation_s = perf_counter() - started
    calculation_started = perf_counter()
    state = prepared.sim.state
    now = state.current_time
    assert now == R.REQUEST
    assert event.due_date == R.THU + 10.5 * 3600
    assert not any(e.time == now for e in prepared.sim.events)
    future_resource = [(type(e).__name__, e.time) for e in prepared.sim.events
                       if isinstance(e, (PickerArrival, PickerDeparture))
                       and not isinstance(e, BreakEnd)
                       and e.time <= R.THU + 11*3600]
    assert not future_resource, future_resource
    tours = state.tour_manager.get_all_tours()
    resources = state.resource_manager.get_resources().resources
    adapter = prepared.sim.state_adapters["OBRSP"]
    affected = set(event.order_ids)
    assert len(affected) == 7
    work_active = 0.0
    active_by_resource = {}
    active_count = in_progress_picks = pending_count = 0
    for tour in tours:
        if tour.status not in (TourStates.STARTED, TourStates.PENDING):
            continue
        active_count += 1
        picker = state.resource_manager.get_resource(tour.assigned_resource)
        view = adapter._tour_view(state, tour)
        if view.status is TourStates.STARTED and view.progress.picking_until is not None:
            # The activity is observable, but its drawn completion time is not.
            current_pick = tour.pick_at(tour.current_node().position)
            assert current_pick is not None
            progress = replace(view.progress,
                picking_until=now + pick_time(picker, current_pick.amount))
            view = replace(view, progress=progress)
            in_progress_picks += 1
        if view.status is TourStates.PENDING:
            # Setup is underway. Use a fresh expected setup from now; elapsed
            # time is not a conditional residual estimate of a drawn setup.
            view = replace(view, start_time=now)
            pending_count += 1
        remaining_s = max(0.0, tour_end(view, picker, now) - now)
        work_active += remaining_s
        active_by_resource[picker.id] = (view, remaining_s)
    planned = [tour for tour in tours if tour.status is TourStates.PLANNED]
    workforce = []
    for picker in resources:
        present, return_at, _ = state.resource_manager.presence(picker.id)
        if present or (return_at is not None and return_at <= R.THU + 11*3600):
            workforce.append(picker)
    assert len(workforce) == 15, (len(workforce), len(resources))
    unplanned = [o for o in state.order_manager.get_order_buffer()]
    assert not unplanned
    assert not state.order_manager.get_pick_list_buffer()
    for tour in planned:
        assert tour.processing_time is not None
        assert len(tour.order_numbers) == 1
    digest = hashlib.sha256("\n".join(map(str, sorted(affected))).encode()).hexdigest()
    rows = []
    for departure in CANDIDATES:
        hour, minute = map(int, departure.split(":"))
        deadline = R.THU + hour * 3600 + minute * 60 - R.STAGING
        future = [e for e in prepared.sim.events if isinstance(e, OrderArrival)
                  and e.time <= deadline and e.order.due_date <= deadline]
        competing = [t for t in planned if not affected.intersection(t.order_numbers)
                     and t.batch.earliest_due_date <= deadline]
        eligible = not (future or competing)
        relevant = [t for t in planned if affected.intersection(t.order_numbers)
                    or t.batch.earliest_due_date <= deadline]
        work_planned = sum(t.processing_time +
            state.resource_manager.get_resource(t.assigned_resource).tour_setup_time
            for t in relevant)
        capacity = 0.0
        for picker in workforce:
            present, return_at, breaks = state.resource_manager.presence(picker.id)
            current, active_s = active_by_resource.get(picker.id, (None, 0.0))
            facts = ResourceFacts(resource_id=picker.id, current_tour=current,
                present=present, return_at=return_at, requested_breaks=breaks)
            free = next_tour_start(now, facts, picker)
            capacity += min(deadline-now, active_s) + max(0.0, deadline-max(now, free))
        work = work_active + work_planned
        rows.append(dict(setting="Request 09:30", volume="nominal (17%)", seed=seed,
            request_time="09:30", candidate_departure=departure,
            deadline_h=(deadline-R.THU)/3600, affected_count=len(affected),
            affected_set_hash=digest, priority_eligible=eligible,
            active_tours=active_count, active_picks=in_progress_picks,
            pending_setups=pending_count, capacity_active_work_h=work_active/3600,
            capacity_planned_work_h=work_planned/3600, capacity_work_h=work/3600,
            capacity_time_h=capacity/3600, capacity_slack_h=(capacity-work)/3600,
            capacity_feasible=bool(work <= capacity)))
    calculation_s = perf_counter() - calculation_started
    for row in rows:
        row["state_validation_s"] = validation_s
        row["capacity_calculation_s"] = calculation_s
    return rows


def summarize(seed_rows):
    rows = []
    for departure, cell in seed_rows.groupby("candidate_departure"):
        cell = cell[cell.priority_eligible]
        n = len(cell)
        ready = cell.stochastic_ready
        feasible = cell.capacity_feasible
        tp = int((feasible & ready).sum())
        fp = int((feasible & ~ready).sum())
        fn = int((~feasible & ready).sum())
        tn = int((~feasible & ~ready).sum())
        rows.append(dict(setting="Request 09:30", volume="nominal (17%)",
            candidate_departure=departure, N=n, observed_ready=int(ready.sum()),
            capacity_feasible=int(feasible.sum()), TP=tp, FP=fp, FN=fn, TN=tn,
            false_acceptance_count=fp, accepted_denominator=tp+fp,
            false_acceptance_rate=fp/(tp+fp) if tp+fp else np.nan,
            capacity_work_mean_h=cell.capacity_work_h.mean(),
            capacity_slack_mean_h=cell.capacity_slack_h.mean()))
    return pd.DataFrame(rows)


def main():
    seeds = list(range(50))
    rows = []
    for seed in seeds:
        started = perf_counter()
        sample = replay(seed)
        elapsed = perf_counter() - started
        saved = OUTPUTS / "departure" / f"case=realistic,seed={seed}"
        observed = pd.read_csv(saved / "facts" / "orders.csv")
        realized = observed.loc[observed.affected, "completion"].fillna(np.inf).max()
        for row in sample:
            row["end_to_end_s"] = elapsed
            row["stochastic_ready_h"] = (realized-R.THU)/3600
            row["stochastic_ready"] = realized <= R.THU + row["deadline_h"]*3600
        rows.extend(sample)
        print(f"seed {seed}: replay {elapsed:.1f} s", flush=True)
    seed_rows = pd.DataFrame(rows)
    assert seed_rows.groupby("candidate_departure").seed.nunique().eq(50).all()
    assert seed_rows.groupby("seed").affected_set_hash.nunique().eq(1).all()
    PAPER.mkdir(parents=True, exist_ok=True)
    seed_rows.to_csv(PAPER / "paper_departure_capacity_seed.csv", index=False,
                     float_format="%.15g")
    summarize(seed_rows).to_csv(PAPER / "paper_departure_capacity.csv",
                                index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
