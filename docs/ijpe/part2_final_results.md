# Part II: what-if analysis, final results (P4.1, P4.2, P4.4, P4.5)

Status: evidence frozen on 23 November 2026. This report covers the full Part II
experiment of the plan (`docs/ijpe/plan.md`, positioning part 2). It adds no
policy, scenario or algorithm. Part III (decision support) is closed and not
reopened here.

## 1. Question and answer in brief

The question: when something unexpected happens during the shift, how much
lateness does it cause, and does the choice of policy change that materially?

The answer, inside the validity envelope (deadlines up to 12:00):

1. Whether the area reacts at all matters most. Policies that leave committed
   queues as they are (append only, no reaction) leave most affected orders
   late, in Scenario 4 every one of them. Both reacting policies recover most of
   them.
2. Between the two reacting policies, the size of the disruption decides the
   outcome, not the policy. At realistic volume nearly every affected order is
   on time under either. At severe volume Scenario 2 leaves about half of its
   orders late under both (46 % on time each). Within two hours of the request
   every present picker is busy, so there is no spare capacity to absorb it.
3. Re-planning unstarted tours gives no advantage over the EDD pull rule. EDD
   pull is as good or better on every measure in every cell. After the
   disruption both execute almost the same order sequence.
4. Scenario 4 (moving Thursday volume to Wednesday before the shift) mitigates
   Scenario 2 on Thursday at severe volume, but it moves lateness to Wednesday.
   Over the week, the net effect inside the envelope cannot be distinguished
   from zero.

## 2. Design

**Model.** `scenarios/ijpe_week` is the recorded week with the fitted time
model, the recorded roster (12, 13, 14, 16, 13 and 4 pickers, 05:30 to 14:30),
one order per tour, U-shape routing and the synthetic dispatch plan for
deadlines. Realized line and setup times are drawn per seed. The planners use
mean times.

**Scenarios.** All variants exist in `scenarios/ijpe_week/variants/`. Every
affected deadline lies inside the envelope.

| Scenario | What happens | Affected orders, realistic / severe | Affected deadline |
|---|---|---|---|
| S1 | Earlier departure requested Mon 07:30 | 6 / 45 | Mon 09:30 |
| S2 | Earlier departure requested Thu 09:30 | 5 / 34 | Thu 10:30 |
| S3 | Urgent order injected Wed 08:30 | 1 / 1 (larger order) | Wed 09:30 |
| S4 | Thursday volume picked on Wednesday, arriving 06:30 | 12 / 72 | Wed 09:30 |
| S2+S4 | Both: S4 is planned ahead, not a reaction to S2 | 17 / 106 | as above |

**Policies.** These are the four policies of P4.1.

| Policy | Short | Behaviour at a disruption | Role |
|---|---|---|---|
| EDD pull | EDD | No queues; each free picker takes the unstarted order with the earliest deadline (about 1,400 decisions per week) | Practical reference |
| Re-plan unstarted | SUB | Push plan at shift start; at the disruption, all unstarted tours are rescheduled by EDD, running tours kept | Replanning policy |
| Append only | APP | Push plan; new orders are committed at the end of the queues; no tour is revised | Counterfactual (full commitment) |
| No reaction | NOR | Push plan; nothing happens until the next shift-start plan | Counterfactual |

**Replications and pairing.** There are ten process-time seeds (0 to 9). Each
disrupted run is paired with the undisturbed week of the same policy and seed,
so ΔJ = J(policy, scenario) − J(policy, baseline). In total 440 main runs and
240 sensitivity runs were made, all plain `casim run`s
(`scripts/ijpe/part2.py`). Ninety-five per cent intervals are t-intervals over
the ten paired differences.

**Measures.**
- Affected orders: share on time, total tardiness and maximum tardiness.
- Unaffected orders: additional late orders and additional tardiness against
  the paired baseline, inside and outside the envelope.
- ΔJ inside: change in total tardiness of all orders whose deadline lies at or
  before 12:00 (injected orders have baseline tardiness 0).
- Absolute J inside: total tardiness of those orders in the run itself.
- Diagnostics:
  - tours kept, changed, cancelled and created at the disruption decision, from
    the decision log (C3);
  - idle share of present pickers in the two hours after the request;
  - rank correlation of executed tour starts between policies on the event day.
- Runtimes, from the decision log.

**Envelope.**
- Inside: deadlines up to 12:00. Results there are differences between policies
  under common random numbers (`docs/ijpe/credibility.md`).
- Exploratory: afternoon deadlines and carry-over. The 15:30 slot lies after
  the 14:30 shift end, so it is an end-of-shift artefact.
- Absolute levels on a single day are model-conditional. On Thursday the model
  ran behind the record.

## 3. Policy behaviour verified

The decision logs confirm that each policy does what it is meant to do.

| Policy | At the disruption decision | Order arrival (S3, S4) |
|---|---|---|
| EDD | No push decision; the next free pickers pull by the new deadlines | New order enters the pool at once |
| SUB | One replan: about 13 tours kept (running), 138 to 333 unstarted tours rescheduled, none cancelled | Same, plus a commit of the new draft |
| APP | One decision: 150 to 630 tours kept, none changed | Draft committed behind the existing queues (S4: behind 272 tours) |
| NOR | No decision | Draft waits until the next shift-start plan |

Further checks:
- Without a disruption, SUB, APP and NOR give identical runs, as designed.
- Under a due-date change (S1, S2), APP and NOR give identical runs, because
  append only revises nothing.
- `tests/test_replanning_policies.py` and
  `tests/verification/test_ijpe_week_variants.py` pass.

## 4. Baseline

| Undisturbed week | Late orders, all | Late inside envelope | Tardiness inside (min) | Carried over a day |
|---|---|---|---|---|
| EDD pull | 5.7 (sd 8.9) | 0.0 | 0 | 5.5 |
| Push policies (identical) | 42.7 (sd 21.6) | 3.9 (sd 4.5) | 90 (sd 128) | 31.8 |

The push plan is made at 05:30 with mean times and is not revised. In the
undisturbed week it already leaves orders late that EDD pull completes on time.
Paired ΔJ removes this baseline gap. It also means that SUB's replan at a
disruption corrects some baseline drift as a side effect, which is why its ΔJ
inside is negative in several realistic cells. A negative ΔJ is not evidence
that a disruption helps.

## 5. Main results

### 5.1 Affected orders

Mean over ten seeds, with the standard deviation in parentheses. Tardiness is
summed over the affected orders, in minutes.

| Cell | EDD on time | SUB on time | APP on time | NOR on time | EDD tardiness | SUB tardiness | APP tardiness | NOR tardiness |
|---|---|---|---|---|---|---|---|---|
| S1 realistic | 98 % (5) | 97 % (11) | 13 % (13) | 13 % (13) | 0.4 | 6 | 266 | 266 |
| S1 severe | 91 % (6) | 83 % (6) | 11 % (4) | 11 % (4) | 47 | 183 | 2,963 | 2,963 |
| S2 realistic | 94 % (10) | 74 % (19) | 22 % (15) | 22 % (15) | 3 | 27 | 274 | 274 |
| S2 severe | 46 % (7) | 46 % (7) | 16 % (8) | 16 % (8) | 451 | 527 | 2,182 | 2,182 |
| S3 realistic | 100 % | 80 % | 0 % | 0 % | 0 | 2 | 445 | 1,217 |
| S3 severe | 90 % | 30 % | 0 % | 0 % | 3 | 13 | 471 | 1,243 |
| S4 realistic | 100 % | 100 % | 0 % | 0 % | 0 | 0 | 9,922 | 14,863 |
| S4 severe | 99 % (1) | 93 % (4) | 0 % | 0 % | 9 | 123 | 79,102 | 92,803 |
| S2+S4 realistic | 99 % (2) | 98 % (4) | 6 % (5) | 6 % (5) | 0.2 | 11 | 10,149 | 15,165 |
| S2+S4 severe | 87 % (6) | 83 % (5) | 10 % (6) | 5 % (3) | 301 | 491 | 80,634 | 94,994 |

S3 is a single order, so its shares move in steps of ten percentage points
across seeds.

### 5.2 Unaffected orders and total disruption-induced tardiness

Additional late unaffected orders inside the envelope, paired with the same
policy's baseline (standard deviation in parentheses), and ΔJ inside in
minutes.

| Cell | EDD extra late | SUB extra late | EDD ΔJ inside | SUB ΔJ inside | APP ΔJ inside | NOR ΔJ inside |
|---|---|---|---|---|---|---|
| S1 realistic | 0.0 | 1.8 (5.0) | 0 | 64 | 266 | 266 |
| S1 severe | 0.2 (0.4) | 4.2 (6.0) | 54 | 269 | 2,955 | 2,955 |
| S2 realistic | 0.0 | −1.7 (3.8) | 3 | −21 | 268 | 268 |
| S2 severe | 1.4 (2.5) | 4.8 (4.6) | 466 | 570 | 2,050 | 2,050 |
| S3 realistic | 0.0 | −0.6 (4.4) | 0 | −36 | 448 | 1,234 |
| S3 severe | 0.0 | −0.3 (3.9) | 3 | −19 | 474 | 1,262 |
| S4 realistic | 0.1 (0.3) | −1.2 (3.9) | 2 | −43 | 9,894 | 14,850 |
| S4 severe | 4.0 (2.9) | 11.0 (8.5) | 79 | 500 | 79,033 | 92,799 |
| S2+S4 realistic | 0.1 (0.3) | −1.8 (3.7) | 2 | −37 | 10,115 | 15,146 |
| S2+S4 severe | 5.4 (5.0) | 13.6 (9.3) | 393 | 810 | 80,432 | 94,858 |

Seed-to-seed spread is large for SUB: the standard deviation of its ΔJ inside
is 100 to 530 minutes. For EDD it is up to 250 minutes, and in realistic cells
below 10 minutes.

### 5.3 EDD pull against re-planning, paired

Differences EDD minus SUB over the same seeds (negative favours EDD), with 95 %
intervals.

| Cell | Absolute J inside (min) | Late inside (orders) | Affected tardiness (min) | Affected on time (pp) |
|---|---|---|---|---|
| Baseline | −90 [−181, 2] | −3.9 [−7.1, −0.7] | | |
| S1 realistic | −154 [−254, −54] | −5.8 [−9.3, −2.3] | −6 [−19, 7] | +1.7 [−2.1, 5.4] |
| S1 severe | −314 [−439, −188] | −11.4 [−14.4, −8.4] | −135 [−177, −94] | +7.8 [4.2, 11.3] |
| S2 realistic | −71 [−114, −29] | −3.2 [−5.0, −1.4] | −24 [−38, −10] | +20 [10.5, 29.5] |
| S2 severe | −326 [−491, −161] | −7.1 [−11.9, −2.3] | −76 [−203, 51] | −0.6 [−8.1, 6.9] |
| S3 realistic | −54 [−89, −20] | −3.5 [−5.5, −1.5] | −2 [−5, 1] | +20 [−10, 50] |
| S3 severe | −68 [−124, −12] | −4.2 [−7.2, −1.2] | −10 [−19, −2] | +60 [23, 97] |
| S4 realistic | −45 [−90, 1] | −2.2 [−3.9, −0.5] | 0 | 0 |
| S4 severe | −511 [−768, −255] | −14.6 [−21.4, −7.8] | −114 [−171, −57] | +6.1 [3.5, 8.8] |
| S2+S4 realistic | −57 [−118, 4] | −1.9 [−3.3, −0.5] | −11 [−25, 3] | +1.8 [−1.7, 5.2] |
| S2+S4 severe | −639 [−878, −400] | −15.4 [−22.1, −8.7] | −190 [−316, −64] | +3.8 [0.7, 6.8] |

On absolute in-envelope tardiness, the interval excludes zero in eight of ten
cells and touches it in the other two and in the baseline. On affected
tardiness EDD is never worse, and better with an interval excluding zero in
five cells. The paired ΔJ difference is not significant in most cells, because
it nets out SUB's worse baseline.

### 5.4 Severity versus policy

Change in the affected on-time share from realistic to severe volume, in
percentage points with 95 % intervals:

| Scenario | EDD | SUB |
|---|---|---|
| S1 | −7 [−11, −4] | −13 [−19, −8] |
| S2 | −48 [−55, −41] | −28 [−42, −13] |
| S3 | −10 [−33, 13] | −50 [−88, −12] |
| S4 | −1 [−2, 0] | −7 [−10, −4] |
| S2+S4 | −12 [−17, −8] | −14 [−21, −8] |

**Between EDD and SUB, severity dominates.**
- The S2 drop of 48 points under EDD compares with an EDD minus SUB gap of
  −0.6 points at severe volume.
- The exceptions are S2 at realistic volume (20 points for EDD) and S3, the
  single injected order (60 points at severe volume).

**Against the counterfactuals, the policy dominates.** At severe volume, S2 is
46 % on time under a reacting policy and 16 % without reaction; S4 is 93 to
99 % against 0 %.

## 6. Why the policies differ

**Executed sequences.** Orders started after the request on the event day are
compared across policies (rank correlation of their tour starts, mean over ten
seeds).

| Cell | EDD vs SUB | SUB vs APP | SUB vs NOR |
|---|---|---|---|
| S1 severe | 0.94 | 0.59 | 0.59 |
| S2 realistic | 0.94 | 0.81 | 0.81 |
| S2 severe | 0.94 | 0.70 | 0.70 |
| S3 severe | 0.94 | 0.85 | 0.87 |
| S4 severe | 0.97 | 0.64 | 0.91 |
| S2+S4 severe | 0.93 | 0.72 | 0.70 |

In the undisturbed Thursday the EDD and SUB sequences correlate at 0.86. After
the replan they correlate at 0.93 to 0.97. Re-planning thus rebuilds the
deadline order that EDD pull follows continuously. The orders go to different
pickers: only 6 to 10 % are on the same picker under EDD and SUB. The remaining
gap comes from execution. A push queue fixes each picker's next tours by mean
times, while pull assigns the next order to whichever picker becomes free
under the realized times.

**Revisions at the disruption.** SUB changes 138 to 333 unstarted tours per
disruption. It cancels and creates none, apart from the tours of new orders.
APP and NOR change nothing. The large APP and NOR losses therefore come from
commitment, not from sequencing quality.
- APP puts the 72 moved S4 orders behind about 272 committed Wednesday tours,
  so they finish in the afternoon or the next day.
- NOR waits for the next morning's plan.

**Capacity.** In every disrupted run, all present pickers are busy for the full
two hours after the request (idle share 0). No policy can create capacity. It
can only choose which orders wait. This is why S2 at severe volume (34 orders
moved to 10:30) leaves about half late under both reacting policies.

## 7. Scenario 2 and Scenario 4 combined (P4.4)

S4 moves whole Thursday stores of the 10:00 slot to Wednesday before the
shift. It is planned ahead and does not react to S2. The S2 orders are not S4
orders.

At severe volume, means over ten seeds; tardiness in minutes, deadlines up to
12:00:

| Policy | Run | S2 orders on time | S2 tardiness | Wed tardiness inside | Thu tardiness inside | Wed late after 12:00 |
|---|---|---|---|---|---|---|
| EDD | Baseline | | | 0 | 0 | 4.7 |
| EDD | S2 | 46 % | 451 | 0 | 466 | 4.7 |
| EDD | S4 | | | 79 | 0 | 73.7 |
| EDD | S2+S4 | 61 % | 292 | 79 | 315 | 73.7 |
| SUB | Baseline | | | 1 | 49 | 15.8 |
| SUB | S2 | 46 % | 527 | 1 | 756 | 15.8 |
| SUB | S4 | | | 545 | 7 | 79.7 |
| SUB | S2+S4 | 62 % | 368 | 545 | 471 | 79.7 |

Paired differences S2+S4 minus S2, with 95 % intervals:

| Measure | EDD | SUB |
|---|---|---|
| S2 orders on time (pp) | +15 [1, 29] | +16 [7, 25] |
| Thursday tardiness inside (min) | −151 [−296, −6] | −285 [−429, −140] |
| Wednesday tardiness inside (min) | +79 [37, 120] | +544 [303, 785] |
| Week tardiness inside (min) | −72 [−248, 103] | +240 [−59, 540] |

Interaction ΔJ(S2+S4) − ΔJ(S2) − ΔJ(S4) on in-envelope tardiness:

| Policy | Severe | Realistic |
|---|---|---|
| EDD | −151 [−296, −6] | −3 [−9, 2] |
| SUB | −260 [−468, −52] | 28 [−54, 109] |

**At severe volume the shift mitigates S2 on Thursday.** The lighter 10:00
slot frees pickers for the S2 orders.

**It costs Wednesday.**
- Inside the envelope Wednesday loses less than Thursday gains under EDD.
- After 12:00, under EDD about 69 more unaffected Wednesday orders are late.
  50 of them fall in the 15:30 slot after the shift end (the artefact), 20 in
  the 13:30 slot, and most are carried overnight.

Over the week inside the envelope, the net effect is not distinguishable from
zero under either policy. At realistic volume S2 causes almost no lateness, so
there is nothing to mitigate.

The counterfactuals add nothing here: APP and NOR leave all S4 orders late.

## 8. Sensitivity (P4.5)

Scenario 2 at severe volume, EDD and SUB, ten seeds each, each paired with its
own sensitivity baseline. Line time and walk speed vary by ±10 %. No interval
estimate from P1 is documented, so ±10 % is an assumption, not the "bounds of
the P1 estimates" named in the plan. Line-time changes act on the realized
times only; the planners keep the fitted means. Two pickers fewer applies to
every day. "No staging" sets deadlines at the slot hour, and S2's deadline at
the departure (11:00).

| Setting | EDD on time | SUB on time | EDD minus SUB affected tardiness (min) | EDD baseline late inside |
|---|---|---|---|---|
| Main | 46 % | 46 % | −76 [−203, 51] | 0.0 |
| Line time −10 % | 58 % | 63 % | −31 [−103, 40] | 0.0 |
| Line time +10 % | 43 % | 35 % | −265 [−480, −51] | 19.0 |
| Walk speed −10 % | 48 % | 41 % | −160 [−226, −94] | 0.5 |
| Walk speed +10 % | 51 % | 54 % | −44 [−155, 67] | 0.0 |
| Two pickers fewer | 7 % | 3 % | −872 [−1,271, −473] | 125 |
| No staging | 81 % | 81 % | −64 [−151, 23] | 0.0 |

**The ranking holds.** EDD is never worse than SUB on affected tardiness, and
the gap widens when the area is slower than planned (line time +10 %, walk
speed −10 %).

**The levels move.**
- Line time ±10 % moves the S2 on-time share by about 10 points.
- Walk speed ±10 % moves it by less than 5 points.
- The deadline rule (30 minutes later) moves it by 35 points.

**Staffing dominates everything.** With two pickers fewer per day, the
undisturbed week itself is overloaded: 125 orders late inside the envelope
under EDD. ΔJ is then not interpretable, because the baseline carries large
backlogs.

## 9. Runtimes

| Policy | Decisions per week | Solver time per decision | Solver time per week | Wall time per week run |
|---|---|---|---|---|
| EDD pull | about 1,405 | 0.02 s | 18 to 27 s | 57 to 93 s (mean 78) |
| Re-plan unstarted | 18 to 21 | 0.17 to 0.26 s | 3 to 5 s | 44 to 72 s (mean 59) |
| Append only | 18 to 21 | 0.2 to 0.3 s | 3 to 5 s | 41 to 71 s (mean 56) |
| No reaction | 12 to 13 | 0.35 to 0.46 s | 4 to 6 s | 27 to 53 s (mean 44) |

The 680 runs took 11.8 hours of single-core time, about 1.5 hours on eight
workers. A replanning decision of the whole area takes a quarter of a second,
far below any operational limit.

## 10. Limits

- Absolute on-time levels are conditional on the model. The validation found
  the model behind the record on Thursday, where S2 sits. Differences between
  policies under common random numbers are the claim; the levels are
  illustrations.
- Afternoon and carry-over results, including Wednesday under S4, are
  exploratory. The 15:30 slot lies after the 14:30 shift end.
- The severe volume is the paper's full volume. The realistic volume is about a
  fifth of it, an assumption (P2.1).
- The dispatch plan and its deadlines are synthetic. Staging is 30 minutes
  except in the sensitivity run.
- The S3 single-order outcomes move in steps of one order and have wide
  intervals.
- SUB's ΔJ includes a side benefit of re-synchronising a stale push plan. This
  is not a disruption response.
- APP and NOR are counterfactuals, not benchmarks. Full commitment of a whole
  day's queue is not observed practice.
- Ten seeds give the intervals shown. Where an interval touches zero, the
  paper should say "not distinguishable", not "equal".

## 11. Final assessment

**Q1. Are consequences driven more by severity than by policy?**
- Yes between the two reacting policies. Volume changes the affected on-time
  share by up to 48 points, while EDD and SUB differ by less than 8 points in
  most cells.
- No against the counterfactuals: whether the area reacts at all changes
  outcomes by 30 to 100 points.
- The honest summary: severity sets the level, and the only policy choice that
  matters at that level is whether committed work can be re-sequenced.

**Q2. Does replanning give an advantage over EDD pull?** No.
- EDD pull is better on in-envelope tardiness in every cell (interval excludes
  zero in eight of ten), never worse on affected orders, and delays fewer
  unaffected orders.
- Replanning reproduces EDD's sequence (rank correlation about 0.94), but not
  its use of realized times.
- This holds in every sensitivity setting.

**Q3. Does S4 mitigate S2+S4?**
- On Thursday at severe volume, yes: the S2 orders gain 15 to 16 points on
  time and Thursday loses 151 to 285 fewer minutes; the interaction is
  negative.
- Over the week, not demonstrably: Wednesday absorbs the shifted load, and the
  net in-envelope change is not distinguishable from zero.
- At realistic volume there is nothing to mitigate.

**Q4. Strongest findings.**
1. Commitment, not sequencing, determines whether a disruption is absorbed.
   Full commitment (append only) or no reaction leaves 0 to 22 % of affected
   orders on time, against 46 to 100 % under the reacting policies.
2. A simple EDD pull rule is at least as good as replanning the push plan, in
   every scenario, volume and sensitivity setting. Replanning rebuilds its
   sequence.
3. At severe volume the area has no spare capacity in the hours after a
   request (every picker busy). S2 then leaves about half of its orders late
   whatever the reacting policy does.

**Q5. Claims to remove or narrow.**
- Any claim that the planning framework's replanning improves on-time
  performance over current practice. Narrow it to: replanning is necessary
  compared with full commitment, and equivalent at best to the pull rule.
- "Spare capacity absorbs disruptions": only at realistic volume, and only for
  reacting policies. Within two hours of a request no picker is idle.
- Negative paired ΔJ for re-planning is a by-product of re-synchronising a
  stale push plan. It must not be presented as a benefit.
- S4 as a mitigation of S2: narrow it to "it relieves Thursday at the expense
  of Wednesday"; there is no net weekly gain.
- Absolute on-time percentages are model-conditional levels, not forecasts.
  The afternoon and carry-over numbers (Wednesday under S4) are exploratory and
  should not carry a claim.
- P4.7 (financial). The planned saving per event was "submitted against no
  reaction". That compares the replanning policy with a counterfactual. Against
  the practical reference (EDD pull) the avoided waiting is zero or negative.
  Any break-even must say so.
- "Revising decisions from tour to tour" and pipeline selection (P4.3) stay
  narrowed: every decision has one candidate.

**Q6. Mandatory reviewer concerns still open.**
- P4.3 (Rev2, selected pipelines): narrowed, not answered. The main author
  decides whether title and abstract change.
- P4.7 and P5 (Rev2, financial analysis and the Scenario 3 valuation): open.
  The Part II result above constrains it.
- P4.6 (Rev1, benchmarks paragraph): open.
- P5 items: novelty and literature, algorithmic mechanics, Gantt notation,
  Figure 3, ROI equation, language, day labels.
- The absolute-level limitation of the validation remains and must be stated.
  It is not fixed by Part II.

Answered by this work, subject to the manuscript text:
- counterfactual policies and spare capacity (Rev2);
- the combined scenario (P4.4);
- replications, sensitivity and computation times (P4.5);
- KPIs for unaffected orders per scenario.

**Recommended narrative for Part II.**

> "When a disruption is announced, the area's ability to stay on time is set by
> its size relative to the capacity of the next hours. Reacting is essential:
> keeping committed queues turns small disruptions into widespread lateness. How
> one reacts matters little: the area's EDD pull rule already re-sequences at
> every tour, and a replanning layer reproduces its sequence without improving
> on it. Planning volume ahead relieves the day of the request, but moves the
> load rather than removing it. The simulation's value is therefore to quantify,
> before accepting a request, how much the area can absorb and at what cost to
> other orders (Part III), not to prescribe a superior sequencing policy."

## 12. Reproduction

All runs are configuration only. The CASIM core is unchanged.
`scenarios/ijpe_week/source.py` gained one option, `times.line_scale` (default
1, realized line times only). Compare-fast confirms the default runs are
unchanged.

The steps:
1. Run the grids with `python -m scripts.ijpe.part2 run --workers 8`, then
   `run --grid sensitivity`.
2. Run `analyze`.
3. Run `figures`.

Outputs are ignored files under `scenarios/ijpe_week/outputs/part2/`. Figures
(aggregates only) are `docs/ijpe/figures/part2_policies`, `part2_combined` and
`part2_sensitivity`, each as PDF and PNG.
