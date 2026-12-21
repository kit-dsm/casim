"""A candidate schedule's objective in expectation over the planner's belief.

The ranker scores a schedule with the times it was planned with, the belief's
means. Here it scores the schedule's priority order instead: the jobs, in the
order the scheduler listed them, go to the earliest free resource, as the
scheduler assigned them, but with line and setup times drawn from the belief
the decision holds (``PlannerInformation`` process ``process_times``), never
from the truth. Every candidate of a decision meets the same draws (common
random numbers), drawn afresh at each decision. With the draws at their means
the schedule's own end times come back.

What this does not draw: the rest of a busy resource's current tour and its
kept tours; a resource is free at the expected time the snapshot gives
(``PlanView.available_from``). If the planner holds the roster (planner
information ``roster``, ``RosterCalendar``), the dispatch keeps it as the
simulator does: a resource that becomes free at or after a rostered departure
leaves then, for the break's duration or until its next arrival; otherwise
breaks and shift ends are not in the dispatch, as in the schedulers.

``mean=True`` puts every draw at the belief's mean (the class mean of each
line, the mean setup, factor 1): the dispatch, with the roster if known,
without sampling.
"""

from __future__ import annotations

from bisect import bisect_left

import numpy as np

from casim.domain_objects.process_truth import EmpiricalProcessingTimes

BELIEF = "process_times"
ROSTER = "roster"
# Lexicographic: late orders first, then tardiness. Tardiness in seconds stays
# far below 1e10 for any warehouse day, so it only breaks ties in the count.
TARDINESS_WEIGHT = 1e-10


def belief_of(snapshot) -> EmpiricalProcessingTimes:
    information = getattr(snapshot, "information", None)
    if information is None or BELIEF not in information.processes:
        raise ValueError(f"sampled ranking needs planner information {BELIEF!r}")
    return information.require(BELIEF, EmpiricalProcessingTimes)


class BeliefDraws:
    """Draws of each tour's processing time, the same for every candidate of a
    decision: keyed by the decision time and the tour's orders."""

    def __init__(self, belief: EmpiricalProcessingTimes, samples: int, seed: int,
                 mean: bool = False):
        self.belief = belief
        self.samples = samples
        self.seed = seed
        self.mean = mean
        self._time: float | None = None
        self._cache: dict[frozenset, np.ndarray] = {}
        self._sigma = float(np.sqrt(np.log1p(belief.order_sd ** 2)))
        self._pools = tuple(np.asarray(pool, dtype=float) for pool in belief.line_s)
        self._setups = np.asarray(belief.setup_s, dtype=float)

    def _rng(self, stream: int, key: int):
        return np.random.default_rng([self.seed, int(self._time), stream, key])

    def _order_seconds(self, order_id: int, amounts) -> np.ndarray:
        if self.mean:
            return np.full(self.samples, sum(
                float(self._pools[bisect_left(self.belief.quantity_bounds, a)].mean())
                for a in amounts))
        total = np.zeros(self.samples)
        for position, amount in enumerate(amounts):
            pool = self._pools[bisect_left(self.belief.quantity_bounds, amount)]
            index = (self._rng(0, order_id * 1000 + position).random(self.samples)
                     * len(pool)).astype(int)
            total += pool[index]
        if self._sigma > 0.0:
            total *= np.exp(self._rng(1, order_id).normal(
                -self._sigma ** 2 / 2, self._sigma, self.samples))
        return total

    def calendar(self, roster, resources, now: float) -> _Calendar:
        """The roster's departures after ``now`` of these resources, once per decision."""
        key = (now, tuple(r.id for r in resources))
        if getattr(self, "_calendar_key", None) != key:
            self._calendar_key, self._calendar = key, _Calendar(roster, resources, now)
        return self._calendar

    def seconds(self, now: float, scheduled, speed: float) -> np.ndarray:
        """Samples of a scheduled job's setup, walk and line seconds."""
        if now != self._time:
            self._time, self._cache = now, {}
        job = scheduled.job
        route = job.route
        batch = None if route is None else getattr(route, "batch", None)
        if batch is None:
            # Nothing to draw: the planned time (setup included) in every sample.
            return np.full(self.samples, scheduled.end_time - scheduled.start_time)
        key = frozenset(job.order_numbers)
        if key not in self._cache:
            by_order: dict[int, list] = {}
            for position in batch.pick_positions:
                by_order.setdefault(int(position.order_number), []).append(position.amount)
            lines = sum((self._order_seconds(order, amounts)
                         for order, amounts in sorted(by_order.items())),
                        np.zeros(self.samples))
            setup = (np.full(self.samples, float(self._setups.mean())) if self.mean else
                     self._setups[(self._rng(2, min(key)).random(self.samples)
                                   * len(self._setups)).astype(int)])
            self._cache[key] = route.distance / speed + lines + setup
        return self._cache[key]


class _Calendar:
    """Rostered departures per resource, padded to one array (``RosterCalendar``)."""

    def __init__(self, roster, resources, now: float):
        lists = [roster.absences(r.id, now) for r in resources]
        width = max((len(a) for a in lists), default=0) + 1
        self.time = np.full((len(resources), width), np.inf)
        self.duration = np.full((len(resources), width), np.nan)
        self.back = np.full((len(resources), width), np.inf)
        for i, absences in enumerate(lists):
            for k, (time, duration, back) in enumerate(absences):
                self.time[i, k] = time
                self.duration[i, k] = np.nan if duration is None else duration
                self.back[i, k] = back

    def apply(self, free: np.ndarray, picker: np.ndarray, taken: np.ndarray,
              rows: np.ndarray) -> np.ndarray:
        """Free times after every departure due by then: a break adds its
        duration, a shift end gives the next arrival."""
        while True:
            k = taken[rows, picker]
            due = self.time[picker, k]
            hit = free >= due
            if not hit.any():
                return free
            duration = self.duration[picker, k]
            back = np.where(np.isnan(duration), self.back[picker, k],
                            free + np.nan_to_num(duration))
            free = np.where(hit, back, free)
            taken[rows, picker] += hit


def sampled_ends(solution, snapshot, draws: BeliefDraws) -> np.ndarray:
    """End times (samples x jobs) of the solution's jobs, dispatched in their
    listed order to the earliest free resource (ties: the lower index)."""
    plan = snapshot.dynamic_warehouse_info.plan
    resources = list(snapshot.resources.resources)
    free = np.tile(np.array([plan.available_from.get(r.id, 0.0) for r in resources],
                            dtype=float), (draws.samples, 1))
    rows = np.arange(draws.samples)
    information = getattr(snapshot, "information", None)
    calendar = None
    if information is not None and ROSTER in information.processes:
        calendar = draws.calendar(information.processes[ROSTER], resources, plan.time)
        taken = np.zeros(free.shape, dtype=int)
        for column in range(len(resources)):
            picker = np.full(draws.samples, column)
            free[:, column] = calendar.apply(free[:, column], picker, taken, rows)
    speeds = {r.id: r.speed for r in resources}
    ends = np.empty((draws.samples, len(solution.jobs)))
    for column, scheduled in enumerate(solution.jobs):
        picker = np.argmin(free, axis=1)
        start = np.maximum(scheduled.job.release_time, free[rows, picker])
        end = start + draws.seconds(plan.time, scheduled, speeds[scheduled.picker_id])
        ends[:, column] = end
        free[rows, picker] = (end if calendar is None
                              else calendar.apply(end, picker, taken, rows))
    return ends


def expected_objective(solution, ends: np.ndarray, objective: str) -> float:
    jobs = solution.jobs
    due = np.array([job.job.due_date for job in jobs], dtype=float)
    tardiness = np.maximum(ends - due, 0.0).sum(axis=1)
    if objective == "tardiness":
        return float(tardiness.mean())
    late = np.zeros(ends.shape[0])
    for column, scheduled in enumerate(jobs):
        route = scheduled.job.route
        batch = None if route is None else getattr(route, "batch", None)
        if batch is None or not batch.orders:
            late += ends[:, column] > scheduled.job.due_date
            continue
        for order in batch.orders:
            if order.due_date is not None:
                late += ends[:, column] > order.due_date
    if objective == "late_orders":
        return float(late.mean())
    if objective == "late_orders_then_tardiness":
        return float(late.mean() + TARDINESS_WEIGHT * tardiness.mean())
    raise ValueError(f"No sampled {objective} objective")
