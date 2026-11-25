# Part III of the IJPE revision: decision support, and what the paper may claim

Decided 22 November: the experimental scope of Part III is closed. Part III
is the departure-feasibility study (`docs/ijpe/departure_feasibility.md`). No
notification-time experiment, volume grid, adaptive scheduling or policy
optimization is added. This document says how the study enters the paper,
which claims elsewhere must narrow, and which reviewer comments remain open.

Sources read: `plan.md`, `status.md`, `credibility.md`, `validation.md`,
`scenarios.md`, `departure_fallback.md`, `departure_feasibility.md`, the
study's outputs (`scenarios/ijpe_week/outputs/departure/`, 480 runs), and the
reviews (`PROECO-D-26-03325-reviews.pdf`). The manuscript itself is not in the
local folders; its claims are taken from Reviewer 2's summary and from the
submitted results reproduced on `main` (plan, P2.2). Claims marked "per Rev2"
should be checked against the manuscript text.

## 1. Structure and argument of Part III

**Question.** Given an earlier departure request, how likely is it that the
picking area provides the goods in time, and what does meeting it cost the
other orders?

**Argument in four steps.**

1. *The request.* Scenario 2: at 09:30 on Thursday the stores of the 14:00
   departure ask to leave at 11:00 (picking deadline 10:30). The operator can
   accept or, if the customer allows it, name a later time. The partner's
   material does not document such a counter-offer; the assessment is
   conditional, and a later departure is equivalent to the truck waiting.
2. *What the simulation has to capture.* Whether the goods are ready depends
   on the state at 09:30 (work in progress, queue, pickers present), on the
   process-time spread of the remaining work, and on how the new deadline
   changes priorities in the competition for pickers. A capacity count cannot
   give a probability or the effect on other stores; replaying one run against
   several deadlines would ignore that the deadline changes the dispatching.
3. *How CASIM answers it.* Each candidate departure is a separate simulation
   from the same state: identical history until 09:30, the new deadline
   visible only at the request, the EDD pull dispatching the remaining work,
   40 replications with the same process-time draws for every candidate.
   Readiness is the completion of the last affected order; spillover is paired
   with the run that keeps the original departure.
4. *What the operator learns.* A readiness distribution, the on-time
   probability per candidate with its uncertainty, and the delay imposed on
   other orders, all without touching the live WMS.

**Three quantities kept apart.**

- *Readiness distribution:* when the affected group is complete, per
  dispatching regime.
- *On-time probability per candidate:* that distribution read at the
  candidate's deadline. Within a regime, candidates differ only in the
  deadline.
- *Changes in scheduling:* only two regimes occur. Departures up to 11:30 put
  the affected orders ahead of the regular 12:00 slot (deadline 11:30); from
  12:00 on they tie with or follow it. Runs within a regime are tour for tour
  identical (240 of 240 pairs); the regimes differ in 42 of 80 seed-volume
  pairs.

**Claim.** Modest and stated as such: CASIM turns a disruption request into a
quantified feasibility assessment under uncertainty, with its consequences for
other orders. It is not an optimization of warehouse policies or of transport;
the "earliest reliable departure" is a quantile of the readiness distribution.

**How it complements Part II.** Part II asks how the area copes with a
disruption under different reaction policies (counterfactual comparison).
Part III fixes the policy and asks a decision question a dispatcher faces at
the moment of the request. It reuses the Scenario 2 event and adds no new
disruption type; it should cite Part II for the policy choice (see 4).

## 2. Results and figures to retain

Verified against `runs.csv` and `summary.csv` (40 replications per candidate,
95 % Clopper-Pearson intervals; impact = unaffected Thursday orders due by
12:00 made late against the same seed's reference run).

| Departure | Realistic (5 orders): on time | Realistic: impact | Severe (34 orders): on time | Severe: impact |
|---|---|---|---|---|
| 11:00 | 0.63 (0.46 to 0.77) | 0.03 orders, 2.5 % of runs | 0.00 (0 to 0.09) | 0.73 orders, 33 % of runs, mean 7.4 min, max 70 |
| 11:15 | 0.90 (0.76 to 0.97) | as 11:00 | 0.00 | as 11:00 |
| 11:30 | 0.95 (0.83 to 0.99) | as 11:00 | 0.00 | as 11:00 |
| 12:00 | 0.98 (0.87 to 1.00) | none | 0.23 (0.11 to 0.39) | none |
| 12:30 | 1.00 (0.91 to 1.00) | none | 0.88 (0.73 to 0.96) | none |

The four statements of the brief hold:

1. Realistic: 11:15 meets an assumed 90 % requirement by point estimate
   (36 of 40); the interval (0.76 to 0.97) does not establish it. 12:30 is the
   first candidate whose lower bound reaches 0.90.
2. Severe: no tested departure reaches 90 % (12:30: 0.88).
3. Prioritizing the 34 severe orders ahead of the 12:00 slot delays regular
   orders of that slot in a third of the runs; at the realistic volume the
   effect is negligible (one order in one run, 3 minutes).
4. Most of the curve is deadline relaxation: three of the five candidates are
   one schedule, and two are another.

**Retain in the paper.**

- *Table P3-1* (the table above), both volumes, with intervals.
- *Figure P3-1:* on-time probability against departure with 95 % intervals,
  one line per volume, the assumed 90 % line dashed, and the regime boundary
  (11:30/12:00) marked. To be drawn from `summary.csv` by the plotting script
  of P5; no new runs.
- *Figure P3-2 (optional):* readiness ECDF of the affected group per regime
  and volume, with the candidate deadlines as vertical lines. It shows
  directly that the probabilities are one distribution read at several
  deadlines.
- *One sentence on checks:* identical history before 09:30 in all runs; the
  14:00 reference reproduces the undisturbed week.

**Do not retain.** Unaffected effects after 12:00 (16:00-slot carry-over past
the 14:30 shift end; outside the envelope and unrelated to the request), the
recommendation table for 60 % and 95 % (one sentence suffices), and any
monetary figure.

## 3. Suggested manuscript wording (subsection of Part III)

> **6.x Feasibility of an earlier departure request**
>
> One disruption the partner names is a request that a store's goods leave
> earlier than planned. We take Scenario 2: at 09:30 the stores of the 14:00
> departure ask to leave at 11:00. Whether the picking area can comply depends
> on the work in progress at that moment, on the variability of the remaining
> picking times and on how the new deadline reorders the work of all pickers.
> We therefore assess the request by simulation. For each candidate departure
> (11:00, 11:15, 11:30, 12:00, 12:30, and the original 14:00 as reference) the
> affected orders receive the corresponding picking deadline, 30 minutes before
> departure, at 09:30. Every candidate starts from the identical simulated
> state at 09:30 and is executed with the earliest-due-date pull of Section 5
> over 40 replications that share the same process-time draws. The goods are
> ready when the last affected order is picked; the effect on other stores is
> measured against the reference run of the same replication.
>
> Table X and Figure Y show the result for the realistic and the severe
> volume. At the realistic volume (5 orders) the requested 11:00 departure is
> met in 63 % of the replications; 11:15 is met in 90 % (95 % interval 76 to
> 97 %), and no other order is delayed. At the severe volume (34 orders) no
> candidate up to 12:30 reaches 90 % (12:30: 88 %, interval 73 to 96 %), and
> pulling the affected orders ahead of the regular 12:00 departure delays
> orders of that departure in a third of the replications, by up to 70 minutes.
>
> The probabilities change with the candidate mainly because the deadline
> moves, not because the warehouse works differently: the schedules for
> departures up to 11:30 are identical, as are those for 12:00 and 12:30. What
> the simulation contributes is the readiness distribution at the moment of
> the request, which a capacity count cannot give, and the measured cost to
> other stores of meeting the request. An operator can thus answer a request
> with a probability rather than a guess, and see when accepting it would
> delay other departures, without intervening in the live WMS.
>
> The departure plan and the staging time are assumptions, since the export
> contains no truck assignments; the results are modelled picking-area
> readiness, not probabilities of actual truck departures. The model is
> validated for comparisons up to midday (Section 4.x); absolute probabilities
> on a given day are conditional on it. The 90 % threshold is an illustration
> of a managerial risk tolerance, not a partner requirement.

## 4. Claims elsewhere in the paper that must change

| Where (per Rev2) | Current claim | Change |
|---|---|---|
| Title, abstract | CASIM adapts algorithmic strategies; decisions revised from tour to tour | Drop "adapting algorithmic strategies". The configured decisions hold one scheduler and one router each; no pipeline selection happens (the decision log of the week runs shows one candidate per decision). Describe instead configurable decision pipelines with triggers, scope and commitment. "Tour to tour" only for the pull/rolling policies, which do commit tour by tour (about 1,400 decisions a week). |
| Abstract, conclusion | A flexible commitment policy supports effective disruption handling | Replace with what P4.2 shows once run. P4.1 (seed 0) already shows the shift-start timetable leaving 32 orders late in the undisturbed week where rolling and the pull leave none; the claim must rest on the replicated paired comparison, not on Scenario 2 alone. |
| Contribution list | Re-planning adapter as a contribution; investment appraisal | Novelty table (P5): the revision scope is core CASIM (cite 2026a/b) unless the authors decide to claim it; the contributions become the credibility profile, the counterfactual scenario analysis and the decision-support assessment. |
| Section 4.1, due times | Hourly buckets; staging and delivery windows | The synthetic four-slot plan with 30 minutes of staging (P3), stated as an assumption; the hourly rule only as a reference. |
| Results, Scenario 2 | 30 % affected on time, 94.5-minute truck wait (submitted) | Replace by the replicated P4.2 numbers; Part III gives the request-time view. Truck wait only for 10:00 and 12:00 groups (envelope). |
| Financial section | NPV of about 3 kEUR on 50 kEUR; daily annualization; top-40 % factor; unsimulated mitigation | Conditional break-even (below), or shorten to a paragraph. No savings claimed. |
| Conclusion | Feasibility on time-window capacity, not daily totals | Keep (Rev2 calls it useful); support it with Part II and the readiness spread of Part III. |

**Financial section as a conditional break-even.** State the formula and its
inputs, all as assumptions: the framework pays back if
`N ≥ C_year / (Δw × c_w)` events per year, where `C_year` is the annualized
implementation and operating cost, `Δw` the truck waiting avoided per event,
`c_w` the waiting cost per hour (40 EUR, the partner's figure in the submitted
paper). `Δw` must be the paired difference between two simulated reactions to
the same event (P4.2), not a wait from Part III, and is reported only for
deadlines up to 12:00. N is shown over ranges of `C_year` and `Δw`; no annual
frequency is asserted, and no saving is claimed for the synthetic plan. If the
simulated `Δw` is small (Part III's waits at the realistic volume are minutes),
the section should say that a monetary case cannot be made from these data and
shrink to this paragraph.

## 5. Outstanding mandatory reviewer issues

Not addressed by Part III; marked must in the plan unless noted.

| Comment | State (from `status.md`) | Needed |
|---|---|---|
| Rev2: counterfactual policies, spare capacity | P4.1 policies built, one seed only | P4.2: S1 to S4 and S2+S4 at both volumes, ten seeds, the four push policies and the EDD pull (Part III's policy, so its choice is grounded), each paired with its own baseline |
| Rev2: combined S2 and S4 | variant exists, not run with replications | P4.4, inside P4.2 |
| Rev2: replications, sensitivity, computation times | not run | P4.5 (walk speed, pick time, two pickers fewer, due-date rule) and run times from the decision log |
| Rev2: selected pipelines | decision log exists (C3) | P4.3 reduced to a statement: one candidate per decision, so no selection; claim narrowed (section 4) |
| Rev2: full KPIs, unaffected orders, Table 6, Figure 11 | outputs exist (C2, C4); submitted results explained on `main` (P2.2) | tables from P4.2 per scenario, affected and unaffected; response text from P2.2 |
| Rev2: due times feasible by construction | P3 done | text: synthetic plan, sensitivity (loose, central, bucket) |
| Rev2: validation | P1.7 done | text and figures; state that day-level throughput is not reproduced, so Parts II and III report comparisons, and Part III's levels are model-conditional |
| Rev2: novelty vs 2026a/b; cancellation core vs contribution | open (user decision) | novelty table, scope decision (P5) |
| Rev2: financial analysis, Scenario 3 valuation | open | conditional break-even (section 4); Scenario 3 stated as not valued |
| Rev2: zones, order splitting, unit of analysis | P0 evidence | text: zone order of a store-day, one picker; limitations |
| Rev2 minor items | open | P5 text fixes |
| Rev1: novelty, literature, research gaps, CASIM mechanics | open | P5 (user): literature on digital twins with optimization or learning; Section 3 from the code |
| Rev1: benchmarks | P4.6 should | one paragraph and table from `docs/validation.md` (L1 to L3); no new runs |
| Rev1: data period, Gantt notation, Figure 2, language | open | P5 |
| Release (manuscript promises a public framework) | planned (P5) | package, rename, `uv sync --locked` |

Optional, not needed for the response: a second request time for Part III,
more candidates, the staffing sensitivity beyond P4.5, the order generator
beyond the S3 draw.

## 6. Assessment

**Is the three-part study strong enough for IJPE?** It can be, as a
practitioner-oriented case paper, if Part II is completed. The three parts
form a coherent path: what the model can be trusted for (Part I, honest about
what it does not reproduce), what disruptions do under alternative reactions
(Part II, the counterfactual comparison both reviewers ask for in substance),
and what an operator can learn at the moment of a request (Part III). Part III
on its own is a modest contribution: a quantified, uncertainty-aware
feasibility check whose departure-time curve is largely mechanical. Its value
is that it shows the model used for a concrete question with stated
uncertainty and side effects, inside its validity limits; it should be
presented at that size.

**Risks to acceptance.**

1. *Part II is not yet run.* Rev2's central objection (no counterfactual
   comparison) is answered only by P4.2. Without it, the revision repeats the
   original weakness. This is the largest risk and the main remaining work.
2. *Novelty.* Rev1 and Rev2 both question it. With adaptive selection and the
   commitment claim narrowed, the novelty rests on the case method (credible
   model, counterfactual scenarios, decision support) and the public package.
   The novelty table and literature section must carry this.
3. *Validation levels.* Day-level throughput is not reproduced; Thursday in
   particular. Reviewers may read Part III's probabilities as predictions.
   The text must keep them conditional and lean on the paired measures.
4. *Synthetic departures.* Every deadline result rests on an assumed plan.
   Stated openly, with the sensitivity of P3, this is acceptable; hidden, it
   repeats the "feasible by construction" objection in another form.
5. *Financial section.* Any claimed saving would invite the same objection as
   before. A conditional break-even, or removal, is safer.
6. *Benchmarks (Rev1).* Answered only by reference to L1 to L3; a reviewer
   expecting "outperforms existing methods" may remain unsatisfied. The
   response should explain that the contribution is not a faster algorithm.

**Recommendation.** Keep Part III as specified here, finish P4.2 to P4.5
within the existing plan, narrow the title, abstract and contribution claims
as in section 4, and reduce the financial section to a conditional break-even.
Do not add experiments to Part III.
