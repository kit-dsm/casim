# Measures, objectives and ranking

Design proposal for CASIM, written against `codex/revision-scopes` at `9cc43e4`. It replaces the separate definitions of the decision ranker, the run KPIs, the scenario metrics and the KPI recomputation with one vocabulary. Nothing here is implemented.

## What the numbers are needed for

CASIM uses performance numbers in more places than the run summary, and the design has to serve all of them with the same definitions.

1. A decision chooses among candidate plans. The candidates differ in what they will cause, so the number is a projection of the plan, not a record of the past.
2. A trigger or condition decides whether to replan: when a projected lateness appears, when a backlog exceeds a threshold, when the plan deviates from what happened.
3. A learning agent needs a reward and observations. The reward has to be the same objective that the rule-based ranker optimises, or the two approaches are not comparable.
4. CASOP ranks pipelines across instances (VBS, SBS, regret). Its objective has to mean the same as CASIM's, including how infeasible solutions count.
5. In shadow operation against a real WMS, the same numbers are computed on real events, compared with what the plan projected, and used to recalibrate times and speeds.
6. Verification recomputes numbers from facts independently of the code that produced them, and compares projected with realised values where the run is deterministic.
7. Experiments compare runs, replications and published values.

Today these uses have separate definitions. The ranker's `mean_order_completion_time` is the mean absolute end time of a candidate's jobs; the KPI of the same name is the mean of completion minus release. The ranker's `tardiness` is job tardiness; `total_delayed` counts late completed orders, and orders never completed are counted nowhere. The Kris data card declares `distance` as objective, while the instance set defines total picking time under hard due dates. The algorithm cards use `Distance` (29 cards), `makespan` (2) and `mean_order_completion_time` (3). The learning environment's reward is a constant. The KPI recomputation in `tests/verification` re-implements the tracker's definitions.

## Facts

Every number is computed from two tables with one row per object.

The order table holds per order: identifier, release time, due date, number of lines, tour, start of the tour, completion time or empty.

The tour table holds per tour: identifier, picker, commit time, start, end of setup, end, distance, number of lines, its orders.

A resource interval table (picker, state, from, to) completes the facts for utilisation; its states come from the single resource-state derivation of Task 4.14.

The tables exist in three versions with the same schema. The realised version is built from the event trace up to time t. The projected version is built from the plan P: each planned tour with its planned start and end, each order with the planned end of its tour. The outlook at time t is the realised version for everything completed by t and the projected version for everything else. A run writes the realised tables at its end (`orders.csv`, `tours.csv`, `resources.csv`). Every other output is derived from them.

The projector that builds the projected tables uses the same time model as execution (end = start + setup + distance / speed + picks × pick time). This gives an invariant for every deterministic scenario: the outlook at the moment a tour is committed equals its realisation. A violation is a defect in the plan's timing or in the projector, which is the class of error behind Task 4.14.

## Measures

A measure is a named pure function of the tables, a time window and a population of orders. It declares its unit, whether smaller is better, and how unfinished orders enter. The same measure is evaluated on realised tables (results, shadow monitoring), on projected tables (plan diagnostics), and on the outlook (ranking, triggers, rewards). There is one registry of measures in `src/casim`. A scenario may register further measures from its `metrics.py`; Henn's arrival-based turnover is an example. Scenario measures use the same tables and the same registry.

The default library is small.

| Group | Measures |
|---|---|
| Service | late orders, on-time rate, total tardiness, maximum lateness, open orders, flow time (mean and quantile) |
| Effort | total distance, total travel time, total picking time, makespan |
| Resources | utilisation and idle time per picker |
| Throughput | completed orders and lines per hour |
| Plan | changed tours (per decision), deviation of realised from projected end (per tour) |

Unfinished orders are explicit. An order whose due date lies inside the window and that is not completed by the window's end counts as late. Flow-time measures cover completed orders and report the number of unfinished orders alongside. Total picking time includes setup, travel and picking; the duration without setup is a separate measure, which removes the present duplicate of `total_tour_times` and `total_processing_time`. The window excludes a warm-up period when the scenario declares one; this matters for the online scenarios and their statistical comparisons.

Counts that conditions use today (open orders, batches, idle pickers) are measures evaluated on the realised tables at time t. A condition can then be stated as a bound on a measure, and the specialised condition classes become instances of one condition. Whether to make this step now is open; it is not required for the rest.

## Objectives

An objective is an ordered list of criteria. A criterion either requires a measure to stay within a bound or minimises a weighted sum of measures. Candidates are compared lexicographically: first by the violation of each requirement in order, then by each minimised term in order, then by name for determinism. A single measure name stays the short form.

```yaml
objective: total_distance                     # short form

objective:                                    # Kris as published: hard due dates
  - require: {late_orders: 0}
  - minimize: total_picking_time

objective:                                    # service-level setting
  - require: {on_time_rate: ">= 0.98"}
  - minimize: {total_distance: 1, changed_tours: 500}
```

The edit cost of the present `change_penalty` becomes the measure `changed_tours` inside a weighted term, so plan stability is priced in the same unit as the rest of the objective and needs no separate field.

The data card declares the warehouse's objective. A decision may declare its own objective, for example distance for a batching decision that serves a service-level objective. In that case the decision's objective is a surrogate, and every run reports the warehouse objective as well, so that a surrogate's effect on the real goal is visible.

## Ranking

The ranker evaluates each feasible candidate on the outlook after applying its commands to a copy of P, not on the candidate's own jobs. The copy is the same one the two-phase `apply` checks. Committed tours and already completed orders therefore enter makespan, completion time and lateness. Today's ranking of makespan and completion time over a candidate's jobs alone is myopic whenever tours are committed; whether the present code includes committed tours has not been checked.

A candidate that violates a requirement stays rankable. Rejecting it would leave a decision without a plan in situations where no candidate meets the requirement, which is the case for 23 Kris instances under all CASOP pipelines. The requirement orders such candidates by how much they violate it.

## Uses

With these pieces each use from the first section is a short adapter.

1. The ranker evaluates the objective on the outlook of each candidate.
2. A trigger or condition evaluates a bound on a measure of the outlook or of the realised tables.
3. The learning environment's reward is the decrease of the scalarised objective of the outlook between two decisions, and at the end of the run the objective of the realised tables. Observations can draw on the same measures.
4. CASOP ranks pipelines with the same objective. Its Kris comparison (feasible pipelines only against the BKS, soft due dates for the SBS analysis) becomes two declared objectives instead of an evaluation script.
5. In shadow operation the realised tables come from the WMS events. The plan measures (deviation of realised from projected end) measure forecast quality and drive recalibration.
6. Verification checks the tables against the trace (each order completes once, tours of a picker do not overlap, distances equal the route legs) and checks the projection invariant above. Measures need no second implementation, so `tests/verification/kpi_recomputation.py` is replaced by these table checks.
7. `kpis.json` is the evaluation of the configured measures on the realised tables. `reference.csv` names measures. A sweep over seeds reports per measure the mean and a confidence interval, and the comparison kind `statistical` uses that interval.

## Vocabulary across repositories

The objective of a data card, the objective of an algorithm card and CASIM's measures use one set of names. The algorithm card's objective then states what the algorithm optimises (most cards: total distance), and a mismatch with the warehouse objective is information for selection, not a reason to exclude the card. The names belong in ware_ops_algos, which both CASOP and CASIM depend on. ware_ops_pipes follows when the user moves it to the new names.

## Open points

- Default window and warm-up per scenario kind.
- Whether flow-time quantiles should treat unfinished orders as censored at the window's end instead of reporting them separately.
- Whether conditions become bounds on measures now or later.
- The format of the facts tables (CSV keeps the dependency set small; Parquet is faster for large runs).
- The renaming of the objectives on the 35 algorithm cards and the seven CASOP data cards, which touches CASOP's published configuration.
