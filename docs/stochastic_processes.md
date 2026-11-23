# Stochastic processes, realizations and beliefs

This document describes how casim and ware_ops_algos represent uncertainty: what a stochastic
process model is, how the emulator realizes it, how a decision learns about it, and what the
two current applications (the IJPE processing times and the analytical waiting example) use.
It separates what is implemented from what the design only makes possible. The broader
proposal for forecasting is in `Forecasting and uncertainty in CASIM.md`.

## Three roles

| Role | What it is | Type | Where it lives | Who sees it |
| --- | --- | --- | --- | --- |
| Process model | Distributions, dependencies between related observations, and how to draw | a frozen dataclass with a `representation`, for example `EmpiricalProcessingTimes`, `ExponentialSingleLineUniformLocationOrderStream` | `ware_ops_algos.domain_models.planner_information` | built by the source |
| Realization | The outcomes the emulated warehouse meets in one run | `ProcessTruth` (process times), exogenous events (arrivals, breaks) | the warehouse W_0 (`State.truth`) and the event stream | execution only |
| Belief | The predictive information available at a decision | `PlannerInformation`, a named set of process models | the belief B (`State.information`), shared into every snapshot | every decision |

A process model in its generating role yields the realization; a process model in its predictive
role is part of the belief. Both roles use the same types, but the two objects are separate and
need not be equal: the IJPE sensitivity on line times uses a generating model whose line times
are 10 % longer than those of the planner's model.

## The contract

A process model is a frozen dataclass. Its `representation` names its type on the data card,
and its scalar and tuple fields are its card features, so the algorithm-domain mapper checks
applicability against it like against any other domain object. It offers expectations for
deterministic planning and sampling methods for drawing. Every draw goes through
`RandomStreams(seed, key, purpose)`, which hands out one independent generator per stream and
entity: a stream is one source of randomness of a model (its `*_STREAM` constants), an entity is
what is drawn for (an order, a picker). Because the generator of (stream, entity) depends on
nothing else, an entity meets the same draws whatever else is drawn and in which order, and every
policy of a replication meets the same realization (common random numbers). The purpose is
`REALIZATION` for the emulator and `PREDICTION` for a planner; prediction streams extend the
seed sequence by a tag, so a planner that samples with the realization's own seed and key still
draws independently of it. There is no abstract base class; the contract is these conventions,
and `PlannerInformation` checks the part that guards the boundary.

## The information boundary

- Decisions never see a realization. `StateAdapter` builds the snapshot without `truth`, and the
  exogenous events reach a decision only once they have happened.
- `PlannerInformation` holds predictive models only. Every entry must be a frozen dataclass with
  a `representation`; a `ProcessTruth` or a plain dictionary is rejected when the object is built.
- The belief is deeply immutable. `processes` is kept as a tuple of (name, model) pairs; when the
  object is built, every model is checked to hold only numbers, strings, enums, tuples and frozen
  dataclasses, down to the observed samples (`EmpiricalProcessingTimes` turns given sequences into
  tuples); afterwards the object refuses attribute assignment. The snapshot therefore shares the
  state's object instead of copying it, and nothing is cached. Before, the adapter kept a copy as
  long as the state held the same object, which would have served a stale copy had the
  information been changed in place.
- A forecast is replaced by the exogenous event `PlannerInformationUpdate`, which sets a new
  `PlannerInformation` (built with `with_process`) and increments the information version. The
  next snapshot holds the new belief, earlier snapshots keep theirs, and a decision that solves
  only on new information (`NewInformationCondition`) solves again. The event changes the belief
  only, never the warehouse, the plan or the truth. It refuses, with an error, an update that adds,
  removes or changes an `EmpiricalProcessingTimes`: the resources' expected times are derived from
  that belief at setup, and replacing the belief alone would leave the planners on the old times.
- `process_truth.drawn` accepts only realization streams, so a prediction can never be stored as
  the truth, and a prediction cannot repeat the truth's draws by sharing its seed.

## IJPE processing times

The fitted processing-time model of the IJPE case is one object, `EmpiricalProcessingTimes`,
built from the fit of `scripts/ijpe/fit_non_picking.py` with `from_fit`. It holds the observed
line seconds per quantity class (upper bounds 6, 12 and 24 packages), the observed setup seconds,
the standard deviation of the order factor, and a line scale.

- Dependencies: a line's time is drawn from its quantity class and multiplied by its order's
  factor, lognormal with mean 1, so the lines of an order are slow or fast together. The factor
  has its own stream, so the line draws do not change with its spread.
- Realization: `apply_fitted_times` (`scenarios/ijpe/source.py`) draws the `ProcessTruth` with
  `RandomStreams(seed, key)`, where the key is the day (replay) or the week's epoch (week). The
  stream identities are those of the code before this change: line draws `[seed, key, 1, order]`,
  setups `[seed, key, 2, picker]`, order factor `[seed, key, 3, order]`. `ProcessTruth` itself is
  unchanged and remains the pre-sampled realization that execution reads.
- Belief: the same model, unscaled, becomes planner information `processing_times`, and the data
  card of `ijpe_week` declares it.
- Expectations: the resources plan with the belief's expectations, the class means as
  `ClassPickTime` and the mean setup as `tour_setup_time`. Since the order factor has mean 1, the
  class mean is the expected line time.
- Sensitivity: `source.times.line_scale` of the week sets the generating model's line scale; the
  belief keeps 1. Before, the week source multiplied the drawn truth afterwards; the realized
  times are identical.

**The `time_per_pick` fallback.** The week source also set every picker's `time_per_pick` to the
unweighted mean of the four class means, a second line time that differs from the expected time
of an actual line mix. Before changing it, both the default week and Scenario 2 under the rolling
policy were run with a probe on every duration estimate and every read of `time_per_pick`. All
335,466 estimates of the week (34,072 of Scenario 2) used the class model; `time_per_pick` was read
only by the check in `scheduling._processing_time` that a resource has some time model. It had no
effect on any result. It is now cleared (`None`) wherever the fitted model is installed. The
algorithms that read it directly were made consistent where the model applies and fail with a
clear error where it does not; none of them is configured in an IJPE scenario, and without a line
model each computes exactly what it computed before:

- Henn's waiting rule and SAV compute single-order service times with `order_pick_time`: the sum
  of `pick_time` over the order's lines under a line model, as the schedulers compute tours, and
  `time_per_pick` per resolved pick otherwise.
- The analytical waiting rule takes `t_p` as `pick_time` of a one-unit line, the only line its card
  admits; this is `time_per_pick` without a line model.
- The schedulers' estimate for a route without its batch, and `ExactTSPRoutingTime`, which needs a
  constant time per unit, raise a `ValueError` when a picker has only a line model.

## Stochastic waiting

`ExponentialSingleLineUniformLocationOrderStream` is a process model under the same contract:
exponential interarrival times with the mean `mean_interarrival_time_s`, one line per order, and
uniformly distributed pick locations. Its name, representation and fields are unchanged, so the
card of `AnalyticStochasticWaiting` (type, a positive mean, one line per order) and the
algorithm's `require("incoming_orders", ...)` work as before. It gained `sample`, which draws the
arrivals and locations of a window from `RandomStreams` (arrival stream 4, location stream 5). The
analytical waiting scenario still realizes a fixed list of arrival times from `scenario.yaml`, as
before; `sample` is the generating role, available to a source that wants sampled arrivals, and
the predictive role for a planner that samples.

The two applications use the same contract without process-specific machinery in the core:
arrivals become events, service times become `ProcessTruth`, and both models enter decisions
only through `PlannerInformation` and, for deterministic planning, through expectations.

## How deterministic planners obtain forecasts

A deterministic scheduler reads expectations, never a distribution: `pick_time(resource,
amount)` gives the expected line time from the resource's `pick_time_model`, and
`tour_setup_time` the expected setup. A source derives both from the belief
(`expected_pick_time`, `expected_setup_s`), so one model fixes every duration estimate a
scheduler makes. The analytical waiting policy reads its parameter directly from the belief.

## How stochastic optimization could obtain scenarios

Not implemented. A planner that optimizes over scenarios would take the predictive model from the
snapshot's `PlannerInformation` and draw N samples with `RandomStreams(seed=i,
purpose=PREDICTION)`: arrivals with `sample`, service times with `line_times` and
`setup_times`. Every candidate of one decision would use the same N stream sets (common random
numbers within the decision), and none of the draws can coincide with the realization. A
forecasting stage would produce a new `PlannerInformation` and hand it to the run as a
`PlannerInformationUpdate`.

## Implemented and enabled

| Capability | Status |
| --- | --- |
| One typed model of the IJPE processing times, used for truth, belief and expectations | implemented |
| The IJPE realization with the previous random-stream identities and order correlation | implemented, tested against the previous algorithm |
| A generating model that differs from the belief (`line_scale`) | implemented |
| The arrival model under the same contract, with sampling | implemented; the scenario still uses fixed arrivals |
| Deeply immutable belief, shared into snapshots; rejection of realizations | implemented |
| Replacing a forecast during a run, with a version increment | implemented (`PlannerInformationUpdate`); no scenario emits it yet |
| Prediction streams independent of the realization | implemented |
| Sampling planners, scenario sets, risk measures, forecast estimation, learning | enabled only |
| Replacing the processing-time belief during a run | rejected with an error: the resources' expectations are set once, at setup |

## Verification

Verified on 23 November against casim `a911d56` and ware_ops_algos `315f78f`:

- The recorded baselines of the IJPE replay (six days), the IJPE week (default and Scenario 2)
  and the analytical waiting example (three waiting rules) are equal before and after.
- Runs that no baseline covers give identical trace digests and output tables before and after:
  Scenario 2 with `line_scale` 1.1, and the fitted day replay for 15 and 17 April.
- `tests/test_stochastic_information.py` compares the realization with the previous algorithm,
  with and without line scale, and checks the boundary; `tests/test_process_models.py` in
  ware_ops_algos checks the stream identities, the order correlation, the expectations and the
  independence of prediction streams.
- A week run takes the same time (35 s against 36 s), although the belief now carries the
  observed times into every snapshot: the object is shared, not copied.

- All recorded scenario baselines that run in this checkout are equal (21 of 29), among them
  Henn's waiting rule on the analytical example (`stochastic__henn_waiting`); the fast tier's L2
  cases, one of them with SAV, are equal.

Not verified here: the seven Henn scenario cases, `walk__radar_wait_1`, and the benchmark tiers L1
and L3, which do not run in this checkout because instance files are missing locally; they do not
run on the unchanged code either. Henn's waiting rule and SAV with a line model installed are
checked by unit tests only, since no scenario configures them so.

## Methodology text for the IJPE manuscript

Line and setup times are modelled as stochastic and separated into a generating process, its
realization and the planner's belief. The generating process resamples the times observed in the
WMS record: a line's time is drawn from the observed times of its quantity class (up to 6, 12,
24 and more than 24 packages) and multiplied by an order-level factor, lognormal with mean one,
so that the lines of one order are jointly slow or fast; setup times are drawn from the observed
setups. Before each run, the simulator draws the complete realization from seeded random streams
that are indexed by replication, order and picker. Every policy compared within a replication
therefore meets identical times (common random numbers), and the realization does not depend on
the order in which the policies' decisions request work. Decisions never observe the realization.
The planning algorithms use the expected durations of the same model, the mean observed time per
quantity class and the mean setup time, so the deterministic schedules are built on unbiased
duration estimates while execution follows the stochastic realization. In the sensitivity
analysis, the realized line times are scaled by plus or minus 10 % while the planner's estimates
are kept, which represents a planner whose time model is misspecified.
