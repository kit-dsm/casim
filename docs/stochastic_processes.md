# Models and realizations

Uncertainty enters casim in two forms.

- A **model** describes uncertain behaviour and gives expected values or samples. It is a frozen
  dataclass. The planner sees only what a model predicts, through the decision snapshot.
- A **realization** is the outcome execution actually uses: the process times in `ProcessTruth`
  (`casim.domain_objects.process_truth`) and the exogenous events of the source. No decision
  snapshot contains it (`StateAdapter` builds the snapshot without `truth`).

## IJPE processing times

`EmpiricalProcessingTimes` (in `process_truth.py`) is the model of the fitted line and setup
times (`scripts/ijpe/fit_non_picking.py`): the observed line seconds per quantity class (upper
bounds 6, 12 and 24 packages), the observed setup seconds, and the spread of an order factor,
lognormal with mean 1, that makes the lines of an order slow or fast together.

- Realization: `drawn(model, seed, key, ...)` fixes the `ProcessTruth` before the first decision,
  from streams keyed by seed, day or week, and order or picker, so every policy of a replication
  meets the same times. `line_scale` of the week scales the realized line times only.
- Prediction: `apply_fitted_times` (`scenarios/ijpe/source.py`) sets each picker's
  `pick_time_model` to the class means (`expected_pick_time`, a `ClassPickTime`) and
  `tour_setup_time` to the mean setup. Because the factor has mean 1, the class mean is the
  expected line time. Every scheduler reads these through `pick_time`.

The week source used to set each picker's `time_per_pick` to the unweighted mean of the class
means, a second line time that differs from the expected time of an actual line mix. A probe of
the week and of Scenario 2 under the rolling policy found it read only by the scheduler's check
that a time model exists: all 335,466 (34,072) duration estimates used the class model. It is now
`None` wherever the model is installed. Algorithms that read `time_per_pick` directly (Henn's
waiting rule, SAV, the analytical waiting geometry, `ExactTSPRoutingTime`) are not configured in
an IJPE scenario and would fail if they were.

## Analytical stochastic waiting

`ExponentialSingleLineUniformLocationOrderStream` (ware_ops_algos) is the model of the arrival
process: the planner reads its mean interarrival time from `PlannerInformation`. The realization
is the list of arrival times in `scenario.yaml`, turned into events by the source.

## Verified

Against casim `a911d56`: the recorded baselines of the IJPE replay (six days), the IJPE week
(default, Scenario 2) and the analytical waiting example (three rules) are equal; Scenario 2 with
`line_scale` 1.1 and the fitted day replays of 15 and 17 April give identical traces.
`tests/test_stochastic_information.py` compares `drawn` with the previous implementation.

## Methodology text for the IJPE manuscript

Line and setup times are stochastic. Their model resamples the times observed in the WMS record:
a line's time is drawn from the observed times of its quantity class (up to 6, 12, 24 and more
than 24 packages) and multiplied by an order-level factor, lognormal with mean one, so that the
lines of one order are jointly slow or fast; setup times are drawn from the observed setups.
Before each run, the simulator draws the complete realization from random streams seeded by
replication, order and picker, so every policy compared within a replication meets identical
times (common random numbers). Decisions never observe the realization: the planning algorithms
use the expected durations of the same model, the mean observed time per quantity class and the
mean setup time. In the sensitivity analysis the realized line times are scaled by plus or minus
10 % while the planner's estimates are kept.
