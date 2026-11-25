# Scenario 2: earliest reliable departure for an early request

## Question and framing

At 09:30 on Thursday the stores of Scenario 2 ask for their goods at 11:00
instead of the planned 14:00. What is the earliest departure the modelled
picking area can meet reliably, and what does it cost the other orders?

The partner's material does not document that the warehouse can negotiate a
departure (`docs/ijpe/scenarios.md`: the request time and the waiting of a
truck are discussed, a counter-offer is not; open question 9 asks when the
warehouse learns of a request). The result is therefore a conditional
feasibility assessment: if a later departure could be proposed, which one would
the area meet with a given reliability. A later departure is equivalent to the
truck waiting for the goods (section G of `scenarios.md`), so the same numbers
give the distribution of that wait. No other action is evaluated.

## Setup

- `scenarios/ijpe_week`, `variants=scenario2`, the EDD pull of `decisions/edd`
  (one order per tour, U-shape routes computed once, every idle picker takes
  the open tour due first; ties in pick-list order, deterministic). Nothing
  else changes between candidates.
- Candidates: departures 11:00, 11:15, 11:30, 12:00, 12:30 and the original
  14:00 as reference. The affected orders' picking deadline is the departure
  minus 30 minutes of staging (10:30 to 12:00; reference 13:30). The new
  deadline enters the simulation only through the `TruckDisruption` at 09:30;
  the reference uses the same event with the original deadline, so the same
  orders are marked affected.
- Volumes: realistic (`S2_v1_fixed`, 5 affected orders of the 14:00 slot) and
  severe (`S2_v5_fixed`, 34 orders).
- Replications: 40 process-time seeds per candidate and volume, the same seeds
  for all candidates (480 runs). Line times are drawn per order and position
  (`process_truth.drawn`), so every candidate of a seed meets the same line
  times; setup times are drawn per picker in sequence and attach to different
  tours once dispatching diverges.
- Readiness: completion of the last affected order. On time: readiness at or
  before the candidate's deadline. Unaffected impact: Thursday's unaffected
  orders, paired with the reference run of the same seed.
- Run: `python -m scripts.ijpe.departure_feasibility run --seeds 0-39 --workers 8`;
  outputs in `scenarios/ijpe_week/outputs/departure/` (ignored).

**Checks.** For every seed and volume, all candidates commit the same tours
to the same pickers at the same times before 09:30 (asserted by the script).
For seed 0 the reference run's tours and completions are identical to the
undisturbed week: the request changes nothing until it is made. Decisions see
due dates as known at the decision and plan with mean times; realized times
are not visible to them (C8).

## Results

On-time probability with 95 % Clopper-Pearson interval over 40 replications.
Unaffected impact: unaffected Thursday orders with deadlines up to 12:00 (the
validated envelope) made late compared with the reference, mean per
replication, share of replications with any, and the added tardiness.

**Realistic volume (5 affected orders)**

| Departure | On time | 95 % interval | Mean / max wait (min) | Unaffected made late (mean; share of runs) | Added tardiness (min, mean / max) | Feasible at 90 % (assumed) |
|---|---|---|---|---|---|---|
| 11:00 | 25/40 = 0.63 | 0.46 to 0.77 | 4.1 / 42 | 0.03; 2.5 % | 0.1 / 3.1 | No |
| 11:15 | 36/40 = 0.90 | 0.76 to 0.97 | 1.5 / 27 | 0.03; 2.5 % | 0.1 / 3.1 | Point estimate yes, not demonstrated |
| 11:30 | 38/40 = 0.95 | 0.83 to 0.99 | 0.5 / 12 | 0.03; 2.5 % | 0.1 / 3.1 | Yes (point estimate) |
| 12:00 | 39/40 = 0.98 | 0.87 to 1.00 | 0.1 / 3.7 | 0 | 0 | Yes |
| 12:30 | 40/40 = 1.00 | 0.91 to 1.00 | 0 | 0 | 0 | Yes, also by the lower bound |
| 14:00 | 40/40 | 0.91 to 1.00 | 0 | reference | reference | |

**Severe volume (34 affected orders)**

| Departure | On time | 95 % interval | Mean / max wait (min) | Unaffected made late (mean; share of runs) | Added tardiness (min, mean / max) | Feasible at 90 % (assumed) |
|---|---|---|---|---|---|---|
| 11:00 | 0/40 | 0 to 0.09 | 65 / 96 | 0.73; 33 % (max 7) | 7.4 / 70 | No |
| 11:15 | 0/40 | 0 to 0.09 | 50 / 81 | 0.73; 33 % | 7.4 / 70 | No |
| 11:30 | 0/40 | 0 to 0.09 | 35 / 66 | 0.73; 33 % | 7.4 / 70 | No |
| 12:00 | 9/40 = 0.23 | 0.11 to 0.39 | 13 / 43 | 0 | 0 | No |
| 12:30 | 35/40 = 0.88 | 0.73 to 0.96 | 1.1 / 13 | 0 | 0 | No (close) |
| 14:00 | 40/40 | 0.91 to 1.00 | 0 | reference | reference | |

Mean readiness of the affected group: realistic 10:27 (departures up to
11:30) and 10:36 (12:00, 12:30), reference 11:57; severe 11:35 and 11:42,
reference 12:25.

**Recommendation at several assumed reliability levels** (earliest candidate
whose point estimate meets it; in brackets the earliest whose lower 95 % bound
does):

| Assumed reliability | Realistic volume | Severe volume |
|---|---|---|
| 60 % | 11:00 (11:15) | 12:30 (12:30) |
| 80 % | 11:15 (11:30) | 12:30 (none up to 12:30) |
| 90 % | 11:15 (12:30) | none up to 12:30 (none) |
| 95 % | 11:30 (none) | none up to 12:30 (none) |

At the realistic volume the request for 11:00 cannot be met reliably (63 %),
but 15 minutes later can be by point estimate; 40 replications cannot prove a
90 % guarantee short of 12:30. At the severe volume nothing earlier than 12:30
meets the requirement, and 12:30 falls just short (88 %, interval 73 to 96 %);
the request cannot be reliably accommodated under the modelled assumptions.

## What the simulation adds, and what it does not

**Dispatching changes only at a slot boundary.** Among the five candidates,
each seed produces at most two distinct schedules: the runs for 11:00, 11:15
and 11:30 are tour for tour identical in all 80 seed and volume pairs, and so
are the runs for 12:00 and 12:30; the two regimes differ in 42 of the 80. As long as the new deadline lies before the 11:30 deadline of the
regular 12:00 slot (departures up to 11:30), EDD picks the affected orders
first, and the schedule is the same whether they are due at 10:30, 10:45 or
11:00. From the 12:00 departure on, the affected orders tie with or follow the
12:00 slot and are ready 9 (realistic) and 7 (severe) minutes later on
average; in the seeds where the schedules differ, by about 20 minutes (at most
78 and 46). Within each
regime, the on-time probability is the readiness distribution read at
different deadlines. Most of the table is therefore the trivial effect of a
later deadline, read off a distribution; the simulation was needed to establish
that dispatching does not change within a regime and where it does.

**What is not trivial.** (1) The readiness distribution itself: its spread
(affected first: realistic 10:05 to 11:12, severe 11:05 to 12:06 over the
seeds) comes from
the stochastic process times and the state at 09:30, and decides between
"meet the request" and "propose 15 minutes later". (2) The spillover: pulling
34 orders ahead of the 12:00 slot makes regular orders of that slot late in a
third of the replications, by 7 minutes on average and up to 70; at 12:00 or
later there is none. At the realistic volume the spillover is negligible.
(3) The cost of the regime change at 12:00 for the affected group is small on
average (7 to 9 minutes), so the frontier is shaped by the process-time spread,
not by the scheduling.

## Limitations

- Departures are synthetic (`departure_fallback.md`), truck assignments are
  unknown, and the area is one of several feeding a truck. The probabilities
  are modelled picking-area readiness, not validated probabilities of real
  departures.
- The negotiation of a departure is not documented by the partner (see
  framing). The 90 % requirement is an assumed managerial risk tolerance, not a
  partner figure.
- Validity envelope (P1.7): up to 12:00 the envelope covers differences
  between policies under common random numbers, not the absolute level of a
  day; on Wednesday and Thursday the validation model completed fewer orders by
  12:00 than the WMS (Thursday 38 fewer in configuration C). The on-time
  probabilities are absolute levels on a Thursday and therefore conditional on
  the model; if Thursday's shortfall carries over to this configuration, they
  are conservative, which is not verified. The paired measures (unaffected
  impact against the reference, differences between candidates) are inside
  the envelope as comparisons. The realistic readiness (around 10:30) lies
  before 12:00. The severe results
  near the 12:00 and 12:30 departures depend on throughput up to about 12:15
  (latest readiness of a candidate) and are at the edge of the envelope; the unaffected 13:30 and 15:30
  deadlines are outside it. Those afternoon orders are excluded from the
  impact columns: their lateness is dominated by orders of the 16:00 slot
  (deadline 15:30, after the 14:30 shift end) carried into the next morning,
  which varies by a few orders between runs for reasons unrelated to the
  request (mean change against the reference -0.1 to +0.8 orders).
- Setup times are not common random numbers across diverging schedules.
- One request time (09:30), one scheduling rule (EDD pull), recorded staffing.

## Assessment for the IJPE paper

The experiment demonstrates a practical use of the model: given the state at
the moment of a request, it gives a manager the probability of meeting each
possible departure and the spillover on other stores, with honest uncertainty.
Its probabilities are model-conditional levels (the envelope covers
comparisons, not a day's level), its spillover measures are paired
comparisons inside the envelope, and together they make a concrete point (realistic request: 15 minutes later would do; severe
request: not before 12:30, at a cost to the 12:00 slot if forced earlier).

It is not an optimization contribution. The "optimum" is the first deadline
past a readiness quantile, and the candidates collapse into two dispatching
regimes; presenting the sweep as optimization would overstate it. Presented
as decision support, a readiness distribution with a spillover measure at the
time of a request, it is a modest but defensible third part. It is also the
same quantity as the truck wait of section G, so it can carry the financial
discussion without invented penalties. Expanding it (more request times, more
candidates) adds little; the informative extensions would be a second request
time and the area's share in the truck's readiness, which needs partner data.
