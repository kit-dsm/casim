# Study design: optimizing the area's response to an early truck (proposal, 21 November 2026)

This proposal replaces the four-policy comparison of P4.1 and the experiment of
P4.2 in `docs/ijpe/plan.md` if the user agrees. It rests on an MVP of 84 week
runs (three departure plans, two seeds, aggregates only). Every number below
is from that MVP and is not yet a result.

## 1. Why the first comparison does not work

The first comparison (status, 21 November, P4.1) set four push policies
against each other. All four plan the whole day at 05:30 and commit it, which
nobody does and which leaves 27 to 32 orders late on an undisturbed week. The
submitted policy's gain was partly the repair of that stale plan, append only
equals no reaction for every due-date scenario by construction, and the
comparison asks only which of four hand-picked policies is best. It answers
Reviewer 2's objection with four strawmen.

Two facts constrain any better design:

1. **The warehouse's picking rule is unknown.** The recorded start order of the
   orders is unrelated to the WMS order number (rank correlation 0.10 to 0.31 per
   day), to the store (−0.22 to 0.24) and to order size. FIFO by order number,
   the rule of the validation runs, is therefore not the observed practice.
2. **The departure plan is synthetic.** Every due date comes from a hash of the
   store number (`docs/ijpe/departure_fallback.md`). A policy that sorts by these
   due dates and is scored on them is scored on its own assumption, and today's
   real sequence cannot be priced against them at all: scored against the
   synthetic plans it shows 400 to 500 EUR of truck waiting per day, because it
   follows the real plan, not ours.

## 2. The question

When a store's goods must leave earlier than planned (Scenario 2, the partner's
early delivery request; Scenarios 1 and 3 are the same question with other
timing), how should the area's planning be organised? The organisation is what
CASIM configures and a floor simulation does not: whether the area reacts,
how much work it hands to pickers ahead of time, and whether handed-out work
may be taken back. The answer is not a single policy but the set of efficient
policies between two objectives the partner names:

- **Truck waiting**, at the partner's 40 EUR per hour (submitted Section 5.5).
- **Predictability**: how early, and how accurately, the area can tell a driver
  when a truck's goods will be ready. This is the partner's own request
  ("Scenario 2b": two trucks arrive while 80 TE are not picked, the framework is
  to say how long picking takes; `docs/ijpe/scenarios.md`, G).

The two conflict. A pull (one list at a time) reacts at once and is cheapest,
but a store's ready time is fixed only when its last list is started. Handing
out work ahead fixes ready times earlier and costs reaction speed. Neither
objective needs an invented price; the price of predictability is the
partner's choice of a point on the curve.

## 3. The model of the problem

### Decision variables (all existing CASIM settings)

| Variable | Levels | Decisions file and key |
|---|---|---|
| Reaction to the request | ignore, react | `decisions=edd` without or with the request's due-date change |
| Work handed out ahead | pull, 30 min, 60 min, whole shift | `decisions=horizon`, `decisions.replan.commitment_policy.within_s` |
| Recall of handed-out, unstarted lists at the request | no, yes | `decisions=horizon_recall` |

Every policy picks by departure order (EDD): it is the only rule that can react
to a changed departure, and the area must sort by its plan in some way to make
any deadline. All keep what the warehouse fixes (recorded pick lists, one order
per tour, U-shape routes, the recorded roster).

### Uncertain inputs (optimized over, not guessed)

| Input | Treatment |
|---|---|
| Pick, walk and setup times | the fitted distributions of the validated model, ten seeds (two in the MVP) |
| Departure plan | drawn: `source.due_dates.salt` re-hashes the store numbers, so the stores fall into other slots of the same four-slot plan; results hold over plausible plans instead of one invented plan |
| Size of the request | 5 orders (realistic volume) and 34 orders (the paper's full volume) |
| Request time | 09:30 with the deadline 10:30 (main); other request times as a sensitivity |

### Objectives

- **Cost**: truck waiting per dispatch group (the group's last order against its
  deadline, the early truck as its own group) times 40 EUR per hour, summed over
  the trucks due by 11:30. Later trucks lie outside the validity envelope of
  P1.7 and are reported only as a check.
- **Promise lead**: per truck, the time from the moment its last order is handed
  to a picker until its goods are ready.
- **Promise error**: per truck, actual ready time minus the ready time promised
  at that moment. The promise is CASIM's own queue projection with mean
  durations (the picker finishes the running tour, then the tours queued before
  this one, then this one). The MVP rebuilds it from `facts/tours.csv`; the full
  study should write the planned times at commitment, which the tracker already
  keeps (`Tracker.committed_times`), into the outputs.

### Method

The policy space is small (eight policies here), so it is searched completely
with common random numbers; each policy is evaluated on the same seeds and the
same drawn plans. The result is the efficient set (no other policy is both
cheaper and more predictable) with paired intervals, and a ranking-and-selection
step if two neighbours on the curve cannot be told apart. A continuous search
over the horizon is added only if the curve has a gap worth filling.

## 4. MVP results (84 runs, three plans, two seeds)

Scenario 2, request at 09:30, trucks due by 11:30. Cost per event is the mean
over plans and seeds; standard deviations of the cost are 5 to 35 EUR except
for the whole shift without recall (208 EUR).

| Policy | Cost, 5 orders | Cost, 34 orders | Early truck waits, 34 orders | Promise lead | Promise error |
|---|---:|---:|---:|---:|---:|
| Ignore the request | 81 EUR | 142 EUR | 213 min | | |
| Pull | 3 EUR | 30 EUR | 46 min | 58 min | 27 min |
| 30 min handed out | 20 EUR | 53 EUR | 79 min | 100 min | 30 min |
| 60 min handed out | 46 EUR | 66 EUR | 99 min | 123 min | 25 min |
| 60 min handed out, recall | 11 EUR | 55 EUR | 76 min | 128 min | 36 min |
| Whole shift | 87 EUR | 280 EUR | 414 min | 348 min | 40 min |
| Whole shift, recall | 30 EUR | 96 EUR | 113 min | 326 min | 34 min |

Promise lead and error are for 34 orders; for 5 orders they are similar (pull
58 and 33 min, whole shift with recall 287 and 33 min).

What the MVP suggests:

1. **Reacting is worth 80 to 110 EUR per event** (pull against ignoring the
   request), and the early truck's wait falls from about 3.5 h to under 1 h at
   full volume.
2. **The efficient curve is pull, 60 min with recall, whole shift with recall.**
   Moving from the pull to 60 min with recall buys 50 to 70 minutes of promise
   lead for 8 EUR (5 orders) to 25 EUR (34 orders) per event; the whole shift
   with recall buys about 4 to 4.5 hours of lead for 27 to 66 EUR.
3. **Handing out work without recall is not efficient.** The whole shift
   without recall costs about three times as much as with recall and promises
   no earlier.
4. **The promise error stays at 25 to 40 minutes on every policy.** Committing
   earlier gives an earlier promise, not a more accurate one; the error comes
   from the variation of pick times, about 13 minutes per tour.
5. **The value of flexibility** (Reviewer 2's claim) is the cost gap at equal
   predictability, not the gap to a strawman: about 57 to 184 EUR per event
   between the whole shift without and with recall, and the curve as a whole.

## 5. The full study

| Part | Configurations | Policies | Runs |
|---|---|---:|---:|
| Main | S2 at 5 and 34 orders, 5 drawn plans, 10 seeds, plus undisturbed runs | 8 | about 900 |
| Other events | S1 and S3 (same question, other timing), 34 orders, same plans and seeds | 8 | about 800 |
| Sensitivity | request at 08:30 and 10:30, the central slot profile | 8 | about 600 |

About 2,300 runs, three to four hours with 12 in parallel on a free laptop
(about 6 s per run, status of 20 November). One-day runs of the disrupted day
would cut this by about five; they need a day filter in the week source.

## 6. Where it goes in the paper and what it answers

It is the decision-support part of the paper (positioning, part 3), and it
replaces the policy comparison and the cost section.

| Reviewer comment | Answer |
|---|---|
| Rev2: all scenarios used one policy; counterfactual policies missing | The policy space is searched completely; every point is a counterfactual, and the efficient ones are reported |
| Rev2: flexible commitment helps, not shown | The cost of committing work ahead at equal predictability, as a curve, with recall as the remedy |
| Rev2: financial analysis | Saving per event of an efficient policy over ignoring the request, with its spread, as the input of the break-even in events per year (P5); the partner's choice on the curve fixes which policy |
| Rev2: one scheduling rule, pipeline selection | The rule is fixed to departure order for a stated reason; the levers are the planning system's properties, which is CASIM's contribution |
| Rev1: novelty, digital-twin maturity | From what-if analysis to prescriptive decision support: simulation-based policy search over the planning system (Powell's policy search with the simulator as the transition function) under uncertain inputs |

## 7. What it needs

1. **Stranded lists at shift end.** The horizon policies hand a list to a picker
   who leaves before it is done; one or two orders per run stay open (outside
   the scored window, but visible in carry-over). The fix is a recall at the
   shift end or not handing out what cannot finish before it; to be decided.
2. **Core limit for recall.** A decision that may rebuild handed-out tours counts
   their old planned ends in the pickers' availability
   (`StateAdapter.available_from`), which biases the recall policies' picker
   choice. Fixing it is a small core change and needs the user's approval.
3. **Promise output.** Write `Tracker.committed_times` into the outputs (small
   change in `src/casim/outputs`, core), or keep the rebuilt promise and state it.
4. **From the partner.** The departure plan of one day (then today's practice
   can be priced, and the drawn plans checked against it); how often an early
   request occurs per year (break-even); what an earlier promise to a driver is
   worth, if they can say (otherwise the curve is the result).
5. **Code in this checkout, uncommitted.** `scenarios/ijpe_week/source.py`
   (`due_dates.salt`), `scenarios/ijpe_week/decisions/horizon.yaml` and
   `horizon_recall.yaml`. The MVP's scripts and outputs are in a scratch folder
   outside the repository.
