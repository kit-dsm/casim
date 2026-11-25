# IJPE revision: final experimental results

Status: experiments closed on 23 November 2026. This is the single reference
for the experimental sections of the revised manuscript and the response
letter. Detailed reports remain `part2_final_results.md` (Part II at both
volumes), `departure_feasibility.md` (Part III), `credibility.md` (Part I)
and `store_level_diagnostic.md`.

Framing decided for the revision: the **area-scaled (nominal) volume** is the
only experimental case. It is a nominal scenario built from an estimated area
share of 0.20, not a verified historical disruption volume. The volume is a
fixed, stated assumption, not an experimental dimension: the main conclusions
do not depend on it, a volume sweep would need new selection lists and
would quantify an unknown share rather than a decision, and the capacity
uncertainty that matters is covered by the processing-time and staffing
sensitivities.

The **full volume** of the submission (the warehouse's TE counted entirely as
area TE, about five times the nominal volume) is not a plausible operating
condition of this area. It is kept only in the appendix sections marked
"full volume", because the reviewers question the submitted results (S2:
30 % on time, 94.5 minutes of waiting) and the response must say where they
came from. It is not shown in the figures.

## 1. Experimental structure

### 1.1 Main and supplementary experiments

| Block | Content | Runs | Manuscript |
|---|---|---:|---|
| Part II main | S1, S2, S3, S4, S2+S4 at nominal volume; EDD pull, re-plan unstarted, rolling n = 1, append only, no reaction; 10 seeds; each paired with the undisturbed week of the same policy and seed | 300 | Section 5 (results) |
| Appendix: full volume | the same scenarios at the submission's full volume; the four original policies, rolling n = 1 on S2 only | 210 | Response letter only (reconciles the submitted results) |
| Sensitivities (Rev2) | S2 at both volumes and the baseline; EDD pull and re-plan; line time ±10 %, walk speed ±10 %, two pickers fewer per day, no staging; 10 seeds | 360 | Section 5, one figure |
| Part III main | S2 at nominal volume; departures 11:00, 11:15, 11:30, 12:00, 12:30 and the 14:00 reference; EDD pull; 40 paired seeds | 240 | Section 5 or 6 (decision support) |
| Appendix: Part III full volume | the same at full volume | 240 | Response letter, one sentence at most |
| Capacity check | deterministic workload against capacity at the request, computed from the recorded Part III runs | 0 | with Part III |

Baselines are shared between blocks and counted once. In total 1,350 runs
(870 in `outputs/part2`, 480 in `outputs/departure`).

### 1.2 Runs added in this update and why

Before running anything, the recorded outputs were checked. P4.5 was executed
in full (all four reviewer sensitivities plus the deadline rule, both
policies, ten seeds), but only on S2 at full volume. Rolling commitment with
n = 1 had run at one seed before the C14 fix only. Two minimal additions were
made, both with existing configurations (`decisions/rolling.yaml`, the
existing sensitivity overrides), no new scenario, policy or dimension:

| Added | Runs | Justification |
|---|---:|---|
| Rolling n = 1 on the baseline and the five nominal scenarios, plus S2 at full volume | 70 | Rev2 names rolling commitment with n = 1 explicitly; one pre-fix seed is not evidence, and equivalence with EDD pull must not be asserted without it |
| P4.5 sensitivities on S2 at nominal volume, EDD pull and re-plan | 120 | The main case moved to the nominal volume; Rev2's sensitivities (processing time, travel speed, picker availability) and the deadline rule must hold for the main case. The baselines of every setting already existed |

All 520 earlier paired rows were recomputed after the additions and are
unchanged.

### 1.3 Configuration and assumptions

| Category | Content |
|---|---|
| **Observed in the WMS** | Six days (Sat 11 Apr, Mon 13 to Fri 17 Apr 2026); 1,414 zone orders in the week model (1,419 after exclusions); one picker per zone order in 99.5 % of orders; picker presence; recorded tour composition; line times; store-day completion spread (median 51 min). No departure, truck or staging data. |
| **Assumed** | Synthetic dispatch plan: slots 10:00, 12:00, 14:00, 16:00, picking deadline 30 minutes earlier (`departure_fallback.md`); roster from recorded presence (12, 13, 14, 16, 13, 4 pickers, 05:30 to 14:30), staffing level not identified; every order released at 05:30 on its own day; nominal volume = 0.20 × the partner's TE; one order per tour; U-shape routing; any picker eligible for any order; ±10 % for line time and speed. |
| **Simulated** | Every on-time share, tardiness, readiness and spillover below. Line and setup times are drawn per seed and shared by all policies of a seed (common random numbers); planners use mean times. |
| **Supported by comparison** | Differences between policies or candidates under common random numbers, deadlines up to 12:00 (validity envelope, `credibility.md`). Absolute levels on a single day are model-conditional. |

Scenarios (all affected deadlines inside the envelope):

| Scenario | Event | Affected orders, nominal (full volume, appendix) | Affected deadline |
|---|---|---|---|
| S1 | earlier departure requested Mon 07:30 | 6 / 45 | Mon 09:30 |
| S2 | earlier departure requested Thu 09:30 | 5 / 34 | Thu 10:30 |
| S3 | urgent order injected Wed 08:30 | 1 / 1 (larger) | Wed 09:30 |
| S4 | Thursday volume moved to Wednesday, 06:30 | 12 / 72 | Wed 09:30 |
| S2+S4 | both | 17 / 106 | as above |

Policies (`scenarios/ijpe_week/decisions/`):

| Policy | File | Decision behaviour |
|---|---|---|
| EDD pull | `edd` | Tours are planned (one per order, U-shape) but not committed; each picker who becomes free takes the open tour due first. About 1,400 decisions per week. |
| Re-plan unstarted | `submitted` | Push plan at shift start, all tours committed; at a disruption every unstarted tour is rescheduled by EDD and committed again; running tours kept. 18 to 21 decisions per week. |
| Rolling n = 1 | `rolling` | Replans every unstarted tour by EDD at each picker arrival, idle picker and disruption, but commits only the next tour of each picker. About 190 decisions per week. |
| Append only | `append_only` | Push plan; new work committed behind the queues; nothing revised (full commitment). |
| No reaction | `no_reaction` | Push plan; nothing until the next shift-start plan. |

### 1.4 Traceability

Every number below comes from one script and one set of run folders.

| Result | Script | Run folder pattern | Table written |
|---|---|---|---|
| Part II, sensitivities | `python -m scripts.ijpe.part2 run --grid main / sensitivity / rolling / nominal`, then `analyze` | `scenarios/ijpe_week/outputs/part2/{setting}__{policy}__{scenario}{volume}__s{seed}` | `paired.csv`, `absolute.csv`, `baselines.csv`, `summary.csv` there |
| Part III | `python -m scripts.ijpe.departure_feasibility run --seeds 0-39` | `outputs/departure/{volume}__{HHMM}__s{seed}` | `runs.csv`, `summary.csv` there |
| Tables 1 to 6, figures `final_*` | `python -m scripts.ijpe.final_results` | reads both | `outputs/final/part2_cells.csv`, `part2_effects.csv`, `sensitivity.csv`, `part3_summary.csv`, `part3_readiness.csv`, `part3_benchmark_runs.csv` |

The configuration overrides of a run are given by `scripts.ijpe.part2.overrides`
(policy file, variant, volume list `S*_v5_fixed` for the full volume,
sensitivity override, `source.times.seed`). Volume V1 is nominal, V5 the
full volume. Every run folder holds `decisions.json` (the decision log),
`facts/orders.csv` and `facts/tours.csv`.

Reproducibility checks: three recorded runs rerun at commit `5ab810f` give
identical `orders.csv`; Part II S2 under EDD pull and Part III's 11:00
candidate are the same configuration and agree order for order for seeds 0 to
9. The analysis scripts and this document are not yet committed (section 9).

## 2. Part II: disruption response at nominal volume

![Affected orders on time by policy](figures/final_part2.png)

### 2.1 Operational consequences (Table 1)

Mean over ten seeds (standard deviation); affected tardiness summed in
minutes; unaffected = additional late unaffected orders due by 12:00 against
the same policy's undisturbed week and seed.

| Scenario | Affected | EDD pull on time | Rolling on time | Re-plan on time | No reaction on time | EDD / rolling / re-plan / no-reaction tardiness | Unaffected extra late: EDD / rolling / re-plan |
|---|---:|---|---|---|---|---|---|
| S1 | 6 | 98 % (5) | 98 % (5) | 97 % (11) | 13 % (13) | 0.4 / 0.1 / 6 / 266 | 0.0 / 0.0 / 1.8 |
| S2 | 5 | 94 % (10) | 92 % (14) | 74 % (19) | 22 % (15) | 3 / 5 / 27 / 274 | 0.0 / 0.1 / −1.7 |
| S3 | 1 | 100 % | 100 % | 80 % (42) | 0 % | 0 / 0 / 2 / 1,217 | 0.0 / 0.0 / −0.6 |
| S4 | 12 | 100 % | 100 % | 100 % | 0 % | 0 / 0 / 0 / 14,863 | 0.1 / 0.1 / −1.2 |
| S2+S4 | 17 | 99 % (2) | 95 % (6) | 98 % (4) | 6 % (5) | 0.2 / 9 / 11 / 15,165 | 0.1 / 0.1 / −1.8 |

Append only equals no reaction under the due-date changes S1 and S2. Where
new orders enter (S3, S4, S2+S4) it also leaves 0 to 6 % on time, with
445, 9,922 and 10,149 minutes of tardiness: the new orders are committed
behind about 272 tours. The very large S4 values of the counterfactuals are
moved orders picked the next day.

Undisturbed week, for reference: EDD pull and rolling leave no order due by
12:00 late (5.7 and 5.1 late orders over the whole week, all afternoon). The
push policies, identical without a disruption, leave 3.9 (sd 4.5) orders late
before 12:00 with 90 minutes of tardiness, because the 05:30 plan commits a
whole day with mean times.

### 2.2 Value of reacting, replanning and rolling (Table 2)

Paired differences over ten seeds, mean [95 % t-interval]. J_in is the total
tardiness of all orders due by 12:00 in the run (minutes per week).

| Scenario | Reacting (EDD − no reaction): on time, pp | Reacting: J_in | Replanning (re-plan − EDD): on time, pp | Replanning: J_in | Rolling (rolling − EDD): on time, pp | Rolling: J_in | Rolling − re-plan: J_in |
|---|---|---|---|---|---|---|---|
| S1 | +85 [75, 95] | −355 [−470, −240] | −2 [−5, 2] | +154 [54, 254] | 0 | 0 [−1, 0] | −154 [−254, −54] |
| S2 | +72 [60, 84] | −360 [−478, −243] | −20 [−30, −10] | +71 [29, 114] | −2 [−7, 3] | +4 [−8, 16] | −67 [−111, −23] |
| S3 | +100 | −1,324 [−1,429, −1,219] | −20 [−50, 10] | +54 [19, 89] | 0 | 0 | −54 [−89, −19] |
| S4 | +100 | −14,938 [−15,043, −14,833] | 0 | +44 [−1, 90] | 0 | −1 [−6, 4] | −45 [−94, 3] |
| S2+S4 | +94 [90, 97] | −15,239 [−15,391, −15,087] | −2 [−5, 2] | +57 [−4, 118] | −5 [−9, 0] | +8 [−4, 19] | −49 [−111, 12] |

**Variation across replications.** Under EDD pull the seed-to-seed standard
deviation of the affected on-time share is at most 10 points and of J_in at
most 8 minutes in the nominal cells. Under re-plan it is up to 19 points (S2)
and 42 points (the single S3 order), and its disruption-induced ΔJ_in varies
by 105 to 151 minutes (sd). Rolling lies between: up to 14 points and
15 minutes.

### 2.3 Findings at nominal volume

1. **Consequences.** Nominal disruptions are absorbed by any policy that
   reacts at every tour: under EDD pull at least 94 % of affected orders are
   on time and at most 3.4 minutes of tardiness are added per week. Other
   orders are not delayed (at most 0.1 additional late order).
2. **Value of reacting.** It is the dominant effect. Against no reaction, EDD
   pull raises the affected on-time share by 72 to 100 points and removes
   355 to 15,239 minutes of tardiness per week; every interval excludes zero.
3. **Replanning against EDD pull.** Negative or zero. Re-plan unstarted adds
   44 to 154 minutes of in-envelope tardiness per week (interval excludes zero
   in S1, S2, S3) and puts 20 points fewer S2 orders on time [10, 30]. It is
   never better.
4. **Rolling n = 1.** Indistinguishable from EDD pull on every measure except
   the affected share of S2+S4 (−5 points [−9, 0]); better than re-plan on
   J_in in S1, S2 and S3, and on S2 affected orders by 18 points [10, 26]. It
   also has no late order before 12:00 in the undisturbed week.
5. **Unaffected orders.** Reacting policies that commit one tour at a time
   (EDD pull, rolling) delay at most 0.1 unaffected order. Re-plan's negative
   values (down to −1.8) are not an effect of the disruption: its replan
   corrects late orders the stale push plan would have produced in its own
   baseline.

### 2.4 Why replanning does not outperform EDD pull

The three replanning policies differ in one property: how much of the plan
they commit. The decision logs show the rest is the same.

- **Fixed tours.** Every tour holds one order with a fixed U-shape route.
  No policy can batch, split or reroute. At the S2 disruption, re-plan
  changed 152 unstarted tours and rolling 140; neither cancelled or created a
  tour (only new orders create tours, in S3 and S4).
- **Same sequence rule.** Re-plan, rolling and EDD pull all order work by
  deadline. After a replan, re-plan and EDD pull start the remaining Thursday
  orders in nearly the same order (rank correlation 0.94; 0.86 in the
  undisturbed week).
- **Commitment of started and planned work.** About 13 running tours are kept
  at every disruption under every policy. The difference is what happens next:
  re-plan commits the whole rebuilt queue of every picker using mean times;
  rolling commits one tour per picker (13 commits at the S2 disruption); EDD
  pull commits nothing ahead. When realized times differ from the means, a
  committed queue cannot move a tour to the picker who is free first.
- **Evidence.** Rolling replans exactly like re-plan unstarted but commits
  like EDD pull, and its results equal EDD pull's, not re-plan's. The deficit
  of re-plan unstarted is therefore caused by its commitment depth, not by
  when or how often it replans.
- **No capacity is created.** All present pickers are busy throughout the two
  hours after every request, in every run, because the whole day is released
  at 05:30. A policy only decides which orders wait; what limits the outcome
  is the work due before a deadline against the picker-hours until it
  (section 3.3).

### 2.5 Appendix: full volume of the submission (Table 3)

Reference only, to reconcile the submitted results; not an operating
condition of the area and not part of the main argument.

| Scenario | Affected | EDD on time | Re-plan on time | No reaction on time | Replanning (re-plan − EDD): J_in | Unaffected extra late: EDD / re-plan |
|---|---:|---|---|---|---|---|
| S1 | 45 | 91 % (6) | 83 % (6) | 11 % (4) | +314 [188, 439] | 0.2 / 4.2 |
| S2 | 34 | 46 % (7) | 46 % (7) | 16 % (8) | +326 [161, 491] | 1.4 / 4.8 |
| S3 | 1 | 90 % | 30 % | 0 % | +68 [12, 124] | 0.0 / −0.3 |
| S4 | 72 | 99 % (1) | 93 % (4) | 0 % | +511 [255, 768] | 4.0 / 11.0 |
| S2+S4 | 106 | 87 % (6) | 83 % (5) | 5 % (3) | +639 [400, 878] | 5.4 / 13.6 |

At full volume S2 exceeds what the area can absorb: the work due by 10:30 is
19.1 picker-hours against 13 available, and every reacting policy leaves
about half of the 34 orders late. Rolling n = 1 gives the same 46 %
(J_in +59 [−54, 171] against EDD). The ranking of the nominal case holds in
every full-volume cell; re-plan delays 3.4 to 8.2 more unaffected orders than EDD
pull in S2, S4 and S2+S4. Combined S2+S4 relieves Thursday at the expense of
Wednesday with no net weekly change inside the envelope (−72 minutes
[−248, 103] under EDD; `part2_final_results.md`, section 7). At nominal volume
S2 causes almost no lateness, so the combination has nothing to relieve.

## 3. Part III: departure feasibility

![Feasibility](figures/final_part3.png)

S2, request Thursday 09:30: the five affected orders of the 14:00 departure
ask to leave earlier. Each candidate is a separate run from the identical
state at 09:30 (asserted for all 480 runs) under EDD pull, 40 paired seeds.
Readiness is the completion of the last affected order.

### 3.1 Nominal request (Table 4)

| Departure | Whole group ready [95 % CI] | Affected orders on time, mean (worst run) | Capacity check: feasible | Spillover on unaffected orders due by 12:00 |
|---|---|---|---|---|
| 11:00 | 0.63 [0.46, 0.77] | 92 % (60 %) | 40 of 40 | 1 order in 1 of 40 runs, 3 min |
| 11:15 | 0.90 [0.76, 0.97] | 98 % (80 %) | 40 of 40 | as 11:00 |
| 11:30 | 0.95 [0.83, 0.99] | 99 % (80 %) | 40 of 40 | as 11:00 |
| 12:00 | 0.98 [0.87, 1.00] | 99.5 % (80 %) | 40 of 40 | none |
| 12:30 | 1.00 [0.91, 1.00] | 100 % | 40 of 40 | none |

Readiness distribution of the group (clock time, 95 % interval of the
quantile from order statistics):

| Dispatching regime | Earliest | Median | 90th percentile | Latest | Capacity estimate |
|---|---|---|---|---|---|
| Departures up to 11:30 (group ahead of the 12:00 slot) | 10:05 | 10:26 [10:21, 10:31] | 10:39 [10:34, 11:12] | 11:12 | 09:57 |
| Departures 12:00, 12:30 (group ties with the 12:00 slot) | 10:11 | 10:32 [10:26, 10:36] | 11:07 [10:46, 11:34] | 11:34 | 10:05 |

**Individual orders against the complete request.** For the 11:00 departure,
92 % of the affected orders are on time on average, but the whole group is
ready in only 63 % of the runs: in more than a third of the runs one or two
orders miss the deadline. An order-level on-time rate therefore overstates
whether a request can be granted. The departure decision needs the group's
readiness, which is a maximum over orders and has a long right tail (median
10:26, latest 11:12).

**Dispatching regimes.** Runs for 11:00, 11:15 and 11:30 are identical tour
for tour, as are those for 12:00 and 12:30. Within a regime the candidates
differ only in the deadline read against one readiness distribution.

### 3.2 Appendix: full volume (34 orders)

Reference only; it marks where the request becomes infeasible.

The whole group is never ready for departures up to 11:30 (0 of 40, upper
bound 0.09), in 23 % of runs for 12:00 [0.11, 0.38] and in 88 % for 12:30
[0.73, 0.96]; no candidate up to 12:30 reaches 90 %. Order-level on-time
rates are 46, 66, 83, 96 and 99.5 %: at 11:30, 83 % of orders are on time
while no run has the whole group ready. Pulling 34 orders ahead of the
regular 12:00 departure (any departure up to 11:30) makes orders of that
departure late in 33 % of the runs (mean 0.73 orders, added tardiness 7.4
minutes on average, at most 70).

### 3.3 Capacity check against CASIM

**The check.** At 09:30, with the state the WMS knows, add the expected work
EDD must finish before the group is complete (expected remainder of running
tours, unstarted orders due no later than the new deadline, the affected
orders), divide by the 13 pickers present and compare with the deadline.
Expected durations are each order's mean tour duration over the 40 reference
runs, so the check uses the model's own time model. It is evaluated on the
state of each run. A second check asks whether the regular 12:00 departure
(due 11:30) is still covered when the group goes first.

| Departure | Nominal: work / capacity (picker-h) | Nominal: check / CASIM | Full volume: work / capacity | Full volume: check / CASIM |
|---|---|---|---|---|
| 11:00 | 5.9 / 13.0 | 1.00 / 0.63 | 19.1 / 13.0 | 0.00 / 0.00 |
| 11:15 | 5.9 / 16.3 | 1.00 / 0.90 | 19.1 / 16.3 | 0.00 / 0.00 |
| 11:30 | 5.9 / 19.5 | 1.00 / 0.95 | 19.1 / 19.5 | 0.58 / 0.00 |
| 12:00 | 7.5 / 26.0 | 1.00 / 0.98 | 20.6 / 26.0 | 0.98 / 0.23 |
| 12:30 | 7.5 / 32.5 | 1.00 / 1.00 | 20.6 / 32.5 | 1.00 / 0.88 |
| 12:00 slot covered when forced up to 11:30 | | 1.00 / spillover in 3 % of runs | | 0.98 / spillover in 33 % |

**Where they agree.** Far from the boundary: the nominal request from 12:00
(check feasible, CASIM 98 to 100 %), and the full-volume request for 11:00 and
11:15 (both infeasible). The check is never pessimistic: in no run did it call
a candidate infeasible that CASIM met.

**Where the check misleads.** Near the nominal feasibility boundary. For the
requested 11:00 departure the check finds the work fits with more than half
the capacity spare (5.9 of 13.0 picker-hours) and says yes in every state;
CASIM has the whole group ready in 63 % of runs. Its estimated readiness
(09:57) lies before the earliest simulated readiness of any run (10:05). On
average it is 30 minutes early at nominal volume (32 minutes for the second
regime; 90th percentile of the error 46 and 60 minutes) and 37 minutes in the
full volume. At full volume it accepts the 12:00 departure in 39 of 40
states, which CASIM meets in 9, and it sees no spillover where CASIM finds one
in a third of the runs.

**Why.** The check treats work as divisible across pickers. The group is
ready only when its last whole order is finished; running tours end at
different times; orders tied at the 11:30 deadline are taken in list order;
and realized times spread.

**What the simulation adds.** A probability where the answer is uncertain
(nominal 11:00 to 11:30), the size of the fluid bias, the distinction between
order-level and request-level readiness, and the cost to other departures.
A planner could add a buffer to the check, but sizing it needs a readiness
distribution, from simulation or from recorded data. Both assessments rest
on the same time model and synthetic deadlines; the comparison shows what the
simulation adds inside the model, not that either is accurate for the real
area.

## 4. Reviewer sensitivities

![Sensitivity](figures/final_sensitivity.png)

S2, EDD pull and re-plan unstarted, ten seeds, each run paired with the
undisturbed week of its own setting (Table 5). Line-time changes act on the
realized times only; planners keep the fitted means. Two pickers fewer applies
to every day. No staging sets deadlines at the slot hour (S2: 11:00).

| Setting | Nominal: EDD on time / group ready | Nominal: re-plan on time | Nominal: re-plan − EDD affected tardiness (min) | Undisturbed week, late before 12:00: EDD / re-plan | Full volume: EDD on time | Full volume: re-plan on time | Full volume: re-plan − EDD affected tardiness |
|---|---|---|---|---|---|---|---|
| Main | 94 % / 7 of 10 | 74 % | +24 [10, 38] | 0.0 / 3.9 | 46 % | 46 % | +76 [−51, 203] |
| Line time −10 % | 98 % / 9 | 88 % | +13 [−1, 27] | 0.0 / 0.8 | 58 % | 63 % | +31 [−40, 103] |
| Line time +10 % | 84 % / 4 | 70 % | +18 [−0, 37] | 19.0 / 50.1 | 43 % | 35 % | +265 [51, 480] |
| Walk speed −10 % | 98 % / 9 | 78 % | +17 [2, 32] | 0.5 / 13.6 | 48 % | 41 % | +160 [94, 226] |
| Walk speed +10 % | 96 % / 8 | 86 % | +9 [−4, 22] | 0.0 / 2.7 | 51 % | 54 % | +44 [−67, 155] |
| Two pickers fewer | 16 % / 0 | 6 % | +118 [42, 193] | 125.1 / 157.7 | 7 % | 3 % | +872 [473, 1,271] |
| No staging | 100 % / 10 | 92 % | +4 [−0, 9] | 0.0 / 1.2 | 81 % | 81 % | +64 [−23, 151] |

**Policy ranking.** Re-plan is never better than EDD pull on affected
tardiness in any of the 14 cells; the interval excludes zero in six (nominal
main, walk speed −10 %, two pickers fewer; full volume: line time +10 %, walk speed
−10 %, two pickers fewer).

**Processing times.** Line time is the most influential process parameter.
+10 % leaves 19 orders late before 12:00 in the undisturbed week under EDD
pull (none in the main case), and the nominal S2 group is ready in 4 of 10
runs instead of 7. The undisturbed week has little slack against slower
picking.

**Travel speed.** ±10 % moves the nominal S2 on-time share by at most
4 points, which is within the seed noise of ten seeds for a five-order group.

**Picker availability.** Two pickers fewer per day dominate every other
setting: the undisturbed week itself has 125 late orders before 12:00 under
EDD pull, and S2's affected orders are on time 16 % (nominal) and 7 %
(full volume). The disruption effect cannot be separated from the baseline
overload, so this setting shows that absorption depends on the staffing
assumption, not how a policy would cope with a disruption.

**Deadline rule.** Without staging every nominal S2 order is on time under
EDD pull; at full volume the share rises from 46 to 81 %. The synthetic
deadline rule moves the levels more than any policy.

Rev2's request is answered: processing time, travel speed and picker
availability are each varied on the main case (and, for reference, the full volume), with
computation times reported (re-plan decision 0.2 s, pull decision 0.02 s).
Bounds of ±10 % are an assumption, since no interval estimate of P1 exists.

## 5. Interpretation

**Supported.**
1. Reacting is essential: full commitment of a day's queue or waiting for the
   next plan turns a nominal disruption into widespread lateness.
2. Commitment depth, not replanning, determines how well the area reacts:
   policies that commit one tour at a time (EDD pull, rolling n = 1) perform
   alike; a policy that replans the same way but commits whole queues is
   worse.
3. Nominal disruptions are absorbed; the submission's full volume exceeds the
   capacity available before the deadline, and no reacting policy recovers
   more than about half of S2.
4. Absorption is sensitive to the processing-time and staffing assumptions,
   much more than to the policy.
5. For a departure request, the complete group's readiness distribution with
   its spillover is the decision-relevant output; order-level on-time rates
   and a capacity check overstate feasibility near the boundary.

**Not supported (negative findings to keep).**
1. Replanning a push plan improves on the area's EDD pull. It does not, in
   any scenario, volume or sensitivity setting.
2. A flexible commitment policy of the submitted kind (CommitAll with
   trigger-based replanning) handles disruptions better than current
   practice. It is better than full commitment and no reaction, worse than or
   equal to EDD pull.
3. S4 resolves the S2 bottleneck. It relieves Thursday at the expense of
   Wednesday, with no net weekly gain.

## 6. What the experiments demonstrate about CASIM

1. **Credibility and limits of a WMS-derived model.** Order service times and
   six-day throughput up to 12:00 are reproduced on held-out days; the day
   pattern, end of day, picker-level measures and staffing level are not
   (`credibility.md`). The experiments therefore report comparisons under
   common random numbers up to 12:00.
2. **Configurable event-triggered decisions, revision scopes and
   commitments.** Five policies are variants of the same model, differing only
   in triggers, revision scope and commitment; the decision logs show each
   doing what it is configured to do (tours kept, changed, cancelled,
   created, committed per decision).
3. **Operational consequences of disruptions and responses.** Replicated,
   paired comparisons with affected and unaffected orders reported separately,
   including counterfactuals the warehouse cannot test on the floor, and an
   explanation of a negative result from the decision behaviour.
4. **Model-conditional departure feasibility under stochastic execution.** A
   readiness distribution and spillover for a concrete request, from the
   state at the moment of the request.
5. **Information beyond a capacity calculation.** The probability near the
   boundary, a 30 to 40 minute fluid bias, the gap between order-level and
   request-level readiness, and spillover.

CASIM does not discover superior algorithms in this study, and replanning
is not shown to be beneficial.

**Against Ostermeier et al. (2022).** They optimise zone picking, vehicle
routing and restricted intermediate (staging) storage jointly, so that
picking follows truck departures and staging limits. This study does not
optimise. It reconstructs one area from WMS traces and evaluates sequential,
WMS-like dispatching and its reactions under stochastic execution. The model
does not represent the dependencies their approach exploits: zones binding
pickers, the parallel picking of a store's zone orders, truck routes and
loading sequences, and staging capacity. Departure assignments are synthetic.
The consequence is visible: a store's zone orders finish a median 12 minutes
apart in the model against 51 minutes in the record
(`store_level_diagnostic.md`). The approaches are complementary: an
integrated optimisation proposes a plan; a simulation of this kind tests how
a plan or dispatching rule copes with disruptions and uncertain processing
times. (Check this summary against the full text of Ostermeier et al.)

## 7. Limitations and validity boundaries

- **Synthetic departures.** No truck, departure or staging data exist. All
  deadlines come from an assumed four-slot plan; results are modelled
  picking-area readiness, not departure performance. Probabilities are not
  calibrated real-world probabilities.
- **Unmodelled zone binding and staging.** Any picker takes any order; no
  staging capacity or truck loading is represented. The recorded store-level
  completion spread is four times the simulated one, so store readiness may
  be optimistic.
- **Inferred staffing.** The roster is the recorded presence; the level is
  not identified, and two pickers fewer overload the week.
- **Throughput levels.** Six-day throughput is 4 to 7 % low at 10:00 and 12:00;
  the day pattern is reproduced on 2 of 6 days; Thursday (S2, Part III) runs
  behind the record.
- **Release at 05:30.** Picking ahead of the delivery day is not represented.
- **Nominal volume.** The 0.20 area share is an estimate and fixed; the submission's full
  volume is reported only as a reference.
- **Envelope.** Deadlines after 12:00, carry-over and Wednesday effects of S4
  are exploratory; the 15:30 slot lies after the 14:30 shift end.
- **Replications.** Ten seeds (Part II), 40 (Part III). Where an interval
  touches zero, the text must say "not distinguishable".
- **Analysis detail.** An order never completed is given the run's last
  completion as its end, understating the counterfactuals' tardiness in S3
  and S4.

## 8. Reviewer requirements

| Comment | Evidence | State |
|---|---|---|
| Rev2: counterfactual policies (fixed schedule, rolling n = 1, full commitment) | Tables 1 to 3: no reaction, rolling n = 1, append only, plus EDD pull | Complete |
| Rev2: 48 % utilisation, results may reflect spare capacity | Nominal volume absorbed, full volume not (appendix); section 3.3 work against capacity; busy share 62 to 70 % (P0) | Complete |
| Rev2: replications, sensitivity (travel speed, pick time, picker availability), computation times | Table 5; 10 and 40 seeds; run times | Complete (±10 % assumed) |
| Rev2: full KPIs per scenario, unaffected orders, Figure 11 | Tables 1 to 3 | Complete; Figure 11 to be redrawn (P5) |
| Rev2: combined S2 and S4 | section 2.5 | Complete |
| Rev2: due times feasible by construction | synthetic plan, no-staging sensitivity | Complete (text) |
| Rev2: validation, system level, 47.75 % | `credibility.md` | Complete (text) |
| Rev2: Table 6, Scenario 2 stores and TU ratios | P2.2, P0, `scenarios.md` | Complete (text) |
| Rev2: zones, order splitting, unit of analysis | section 7, store-level diagnostic | Complete as limitation |
| Rev2: selected pipelines, adaptive strategies, tour to tour | one candidate per decision (P4.3) | Claim must be narrowed (author decision) |
| Rev2: financial analysis | operational KPIs only; see section 9 | Coauthor's section, not touched |
| Rev1: benchmarks against existing methods | capacity check (section 3.3); EDD pull as practical reference; P4.6 paragraph | P4.6 text open |
| Rev1: novelty, literature, mechanics, figures, language | section 6 | Text open (P5) |

## 9. Recommended changes to the manuscript

**Section 4.2 (scenarios) and Figure 6.** Describe each scenario at the
nominal volume as the main case (orders, not 120, 100 or 200 TU of the whole
warehouse) with its construction rule; mention the submission's full volume
only to explain the submitted results.
Scenario 2 is 5 orders (34 at the submission's full volume), not "two stores, 50 orders".
State that S4 assumes orders are released on their own day.

**Section 4.3 and Figure 7 (due times).** Replace the hourly-bucket due times
by the synthetic departure plan with 30 minutes of staging; keep the bucket
only as a reference, and state that it made the schedule feasible by
construction.

**Section 5.1 (measures).** Add: affected and unaffected orders separately,
paired differences with intervals, readiness of a whole request, the 12:00
envelope. Drop makespan, picker utilization and whole-day measures as
results (outside the envelope).

**Sections 5.2 and 5.3 (validation, baseline).** Replace Figure 8 and
Table 4 by the credibility profile; the 100 % on-time baseline and 47.75 %
utilisation are no longer results. Baseline per policy: EDD pull and rolling
0 late before 12:00, push plan 3.9.

**Section 5.4 (scenario results).** Replace Table 5 by decision counts per
policy (EDD pull about 1,400 per week, rolling about 190, push policies 18 to
21), Figures 11 to 14 and Table 6 by Table 1, Table 2 with
`final_part2`, and Table 5 with
`final_sensitivity`. Remove "Scenario 2: 30 % affected on time, 94.5 minutes
maximum wait" and "Scenario 4 also remains feasible"; at nominal volume S2 is
absorbed (94 % on time under EDD pull), at full volume 46 %.

**New subsection (Part III).** Table 4 and `final_part3`, the
order-level against request-level comparison, the capacity check
(section 3.3).

**Section 5.5 (financial analysis).** Not revised here; it belongs to a
coauthor. Claims in it that the revised experiments no longer support:
- "50 orders are affected" and "1.82 minutes average waiting per affected
  order" (Scenario 2): the revised S2 has 5 orders (34 at full volume);
  waits come from the synthetic departure plan.
- "truck waiting times of up to 94.5 minutes": not reproduced by the revised
  model and its deadlines.
- "the cross-day redistribution in Scenario 4 as a feasible mitigation":
  S4 moves lateness to Wednesday, no net weekly gain.
- savings from "avoiding truck driver waiting time" through the framework:
  against EDD pull, the area's practice, replanning avoids no waiting; the
  operational difference is zero or negative.
- annualisation of Scenario 2 "per day": a nominal disruption is absorbed;
  the full volume is not an operating condition.
The operational KPIs available to the coauthor are those of Tables 1 to 5.

**Section 6.1 to 6.3 (discussion).** Replace "Scenarios 1, 3 and 4 are
absorbed ... a flexible commitment policy enables effective order handling"
by the findings of section 5. Replace "the re-planning adapter extends
interventionist policies" by the commitment-depth result (rolling against
re-plan). Replace "Scenario 4 eliminates the bottleneck". Keep "judge
feasibility on time-window capacity, not daily totals" (Rev2 found it
useful), qualified by section 3.3: a time-window capacity check is right far
from the boundary and optimistic near it.

**Section 6.4 (limitations).** "The travel-time model is deterministic" now
needs qualifying: line and setup times are drawn per replication, while the
walking speed stays constant. Add synthetic departures,
zone binding and staging, store-level spread, inferred staffing, envelope.

**Title, abstract, contributions.** Drop "adaptive", "picking a strategy",
"the results demonstrate the advantages", "flexible commitment ... enables
effective order handling" and "continuously revising decisions from tour to
tour" for the submitted policy. Every configured decision has one candidate
pipeline; no strategy selection happens.

## 10. Figures and tables: recommended placement

| Item | Content | Placement |
|---|---|---|
| Table 1 with `final_part2` | Nominal consequences by scenario and policy (affected orders on time, 95 % CI) | Section 5, main |
| Table 2 | Value of reacting, replanning and rolling, paired | Section 5, main (central Part II result) |
| Table 4 with `final_part3` | Readiness probability, order against request level, capacity check | Part III subsection, main |
| Capacity-check table (section 3.3) | Check against CASIM, nominal volume (full-volume columns for the response letter) | Part III subsection, main or compact |
| Table 5 with `final_sensitivity` | Reviewer sensitivities | Section 5, robustness |
| Table 3 | Full volume of the submission | Response letter only |
| Readiness quantile table (section 3.1) | Readiness distribution | Text or appendix |
| `part2_combined` | S2+S4 by day, full volume | Response letter only |

## 11. Remaining work and closure

**Outstanding items, none of them experiments.**
1. Commit `scripts/ijpe/part2.py`, `departure_feasibility.py`,
   `final_results.py`, `store_level.py`, the reports and figures, and record
   the commit hash in the data and code statement.
2. Title, abstract and contribution claims (section 9), the main author's
   decision.
3. P4.6 benchmarks paragraph for Rev1 from `docs/validation.md`.
4. The release promised in the abstract (public order stream and package).
5. Check the Ostermeier et al. (2022) positioning against the full paper.
6. Financial section: the coauthor, with the claims flagged in section 9.

**Closure.** The experiments are closed. Every reviewer comment that needs
evidence is answered by recorded runs traceable to configuration and seed;
the two gaps found in this review (rolling n = 1, sensitivities on the main
case) were closed with 190 runs of existing configurations. The next step is
the manuscript and the response letter, not further simulation.
