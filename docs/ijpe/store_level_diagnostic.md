# Store-level diagnostic: is there a store-coordination decision for CASIM?

Analysis only; no change to CASIM or ware_ops_algos. Script:
`python -m scripts.ijpe.store_level` (aggregates only; reads the confidential
canonical tables, the WMS cache and the ignored Part II runs). Status: partial
(23 November); sections marked *open* were not done.

## 1. Facts and assumptions

Observed (`data_audit.md`, splitting and carrier sections):
- A store-day's demand is split into one order per zone (area 1, 7, 10); in
  the model cohort 958 store-days, 517 with one order, 431 with two, 10 with
  three or more.
- Pickers mostly stay in one area per day (83 of 106 picker-days); this is
  observed, not shown to be enforced.
- Carriers per order are measurable from PALNR (count) and LHM_TYP (type).

Inferred: the zone orders of a store-day are one shipment. Cross-day picking
cannot be checked: the export has no delivery date, and the manuscript says
early windows are picked the day before.

Assumed in the model: the synthetic dispatch plan gives every zone order of a
store the same deadline (`departure_fallback.md`); verified in the runs (100 %
of store-days). No truck assignment, staging capacity or zone restriction is
known, and none is assumed here.

## 2. Recorded against simulated store performance

Store-days with two or more zone orders. Spread = last minus first order
completion. Carrier-hours = carriers of each order times its wait for the
store's last order. Simulated: EDD pull, undisturbed week, ten seeds (mean,
range). The carrier-hours are not staging occupancy or truck waiting.

| Measure | WMS record | CASIM EDD pull |
|---|---:|---:|
| Spread, median | 51 min | 12 min (10–13) |
| Spread, 75th percentile | 127 min | 23 min (21–26) |
| Spread, 90th percentile | 172 min | 40 min (37–43) |
| Carrier-hours waiting per day | 190 | 42 (39–46) |
| Stores ready after their deadline (model-conditional) | – | 0.4 % (0–1.6 %) |
| Orders after their deadline (model-conditional) | – | 0.4 % |

The recorded spread is four times the simulated one. The likely cause is the
model's missing zone binding: any picker takes any order, so a store's two
orders run in parallel on two pickers. Whether the record's spread comes from
the zone binding, from picking ahead or from the WMS sequence is *open*.

## 3. Sequencing opportunity under EDD pull

EDD sorts by deadline and breaks ties in pick-list order (stable sort,
`PriorityScheduling`). A store's zone orders share a deadline and have
consecutive order numbers, so they sit next to each other in that order. In
the runs, the zone orders of a store-day are started directly one after the
other (start-rank gap equal to the number of orders minus one) in **96.4 %**
of store-days in every seed; the median rank gap is 1.

So EDD pull already makes the decision a store-completion rule would make: it
finishes a store's orders together. Store lateness equals order lateness
(0.4 %). With a 0.4 % late rate inside the envelope, neither capacity nor
sequencing limits the undisturbed week; under disruptions Part II found all
present pickers busy for two hours after a request (capacity).

Not done (*open*): counting competing eligible orders per decision from the
decision logs, and the disrupted runs.

## 4. The one candidate policy

Store-completion priority would need, at each pull: the store and day of every
eligible order, which siblings are done or running, and a shared deadline.
All are available in the model. It would differ from EDD only on the 3.6 % of
store-days whose orders are not already adjacent, and only where deadlines
tie. Different rankings alone are not an improvement, and the room is small.

## 5. Implications for the paper

- Part I: the store-day and its zone orders are the correct unit, and the
  credibility profile should state that the model reproduces order-level, not
  store-level, timing (spread 12 against 51 min). Answers Rev2's comment on
  zones and the unit of analysis as a stated simplification.
- Part II: no change; store lateness equals order lateness in the baseline.
- Part III: readiness of a store is the readiness of its last order; with
  siblings adjacent this is close to the order-level result already reported.
- Ostermeier et al. (2022) optimise zone picking, vehicle routing and
  restricted intermediate storage jointly; CASIM simulates and evaluates a
  sequential WMS-like policy. Without zone binding, truck routes and staging
  capacity, the model cannot reproduce the coupling their model exploits. The
  paper was not available locally; this comparison is from its title and
  abstract only.

## 6. Recommendation: NO-GO

The WMS structure does create store-level coupling in the record, but the
current model's EDD pull already sequences a store's orders together (96 % of
store-days), and store lateness is no higher than order lateness. A store-aware
rule has almost no executable decisions left to change. Recommendation: finish
Parts II and III without further policy development, and state the
store-level simplification in Part I. If the zone binding of pickers were
modelled (from the recorded picker-day areas), the spread would widen and the
question would reopen; that is a model change, not part of this task.
