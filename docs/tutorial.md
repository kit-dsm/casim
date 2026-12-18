# Tutorial: build a study

A study in casim is a scenario package: a folder that describes a warehouse, the orders it
receives and the decisions that plan its work. This tutorial builds one. The study asks how much
of a plan a decision should fix while orders are still arriving. The finished package is
`scenarios/tutorial`.

## 1. Start from the minimal package

`scenarios/minimal` is the smallest complete package. A new study starts as a copy of it:

```bash
cp -r scenarios/minimal scenarios/my_study
rm -r scenarios/my_study/reference.csv scenarios/my_study/outputs
```

The copy contains five parts:

| File | What it describes |
|---|---|
| `scenario.yaml` | the warehouse, the orders, and the files below that a run uses |
| `source.py` | how the orders and the picker enter the simulation |
| `data_card/minimal.yaml` | what the data provides; this decides which algorithms apply |
| `decisions/obrsp.yaml` | the decision that plans the work |
| `cosy_repo/fifo_sshape.yaml` | the algorithms that the decision combines into a plan |

## 2. Describe the warehouse and the orders

The warehouse has 8 aisles with 16 locations each, one picker, and a cart for two orders. Three
orders wait when the shift starts, and a fourth order arrives 20 s later. In `scenario.yaml`,
set the name, the cart capacity and the orders:

```yaml
name: my_study
source:
  name: local
  shift_start_s: 0.0
  capacity_orders: 2
  n_aisles: 8
  n_pick_locations: 16
  depot_aisle: 1
  walking_speed: 1.0
  pick_time_s: 1.0
  orders:
    - {arrival_s: 0.0, due_s: 400.0, picks: [[2, 6]]}
    - {arrival_s: 0.0, due_s: 400.0, picks: [[3, 4]]}
    - {arrival_s: 0.0, due_s: 400.0, picks: [[6, 10]]}
    - {arrival_s: 20.0, due_s: 400.0, picks: [[6, 12]]}
```

A pick `[a, y]` is location `y` in aisle `a`. The due dates play no role in this study, so they
are set late enough never to bind. `source: {name: local}` tells casim to read the orders with the
package's own `source.py`. A study with other data replaces this file.

## 3. Write the decisions

A decision states when it runs, what it sees, what it may change, how it plans, and what it
fixes. Rename `decisions/obrsp.yaml` to `decisions/commit_all.yaml`:

```yaml
OBRSP:
  problem_class: OBRSP
  # When the decision runs: on these events, if every condition holds.
  triggers:
  - OrderArrival
  - OrderStreamClosed
  - PickerIdle
  conditions:
  - _target_: casim.simulation_engine.conditions.NbrPickersCondition
    threshold: 1
  - _target_: casim.simulation_engine.conditions.NewInformationCondition
  # What it sees: the open orders, the tours not yet started and the free pickers.
  state_information:
    orders: true
    pick_lists: false
    tours:
    - planned
    resources:
    - idle
    - reserved
  # What it may change: tours that have not started.
  scope:
    freeze_from: pending
    frozen_accepts: none
  # How it plans: CoSy builds candidate plans from the algorithms in cosy_repo.
  solver:
    _target_: casim.pipelines.pipeline_runner.CoSySolver
    repo: ${cosy_repo}
  # What it fixes: every tour of the plan.
  commitment_policy:
    _target_: casim.decision_engine.commitment_policies.CommitAllPolicy
```

This decision runs when an order arrives, when the last order has arrived, and when the picker
becomes idle. It plans only if a picker is free and something has changed since the last plan.
The plan comes from the algorithms in `cosy_repo/fifo_sshape.yaml`: orders are batched first come
first served, each tour is routed S-shape, and tours are scheduled first in first out. The
commitment policy fixes every tour of the plan, and a fixed tour is never planned again.

The second decision differs in one place. Copy the file to `decisions/commit_next.yaml` and
replace the commitment policy:

```yaml
  # What it fixes: the next tour only; the others are planned again.
  commitment_policy:
    _target_: casim.decision_engine.commitment_policies.SchedulingCommitmentPolicy
    n_jobs: 1
```

This policy fixes only the tour that the picker starts next. The other tours stay planned, and the
next decision may change them. `scenarios/henn2012` uses the same policy to reproduce the online
order batching results of Henn (2012).

## 4. Run both decisions as a sweep

A sweep runs every combination of the values it lists. In `scenario.yaml`, point the defaults at
the new decision and allow a sweep:

```yaml
defaults:
  - _self_
  - data_card: minimal
  - decisions: commit_all
  - cosy_repo: fifo_sshape
  - optional sweep: null
```

Then create `sweep/release.yaml` with one axis, the decision file:

```yaml
decisions: [commit_all, commit_next]
```

```bash
uv run python -m casim run scenarios/my_study sweep=release
```

Each run writes its own folder, `outputs/release/decisions=commit_all/` and
`outputs/release/decisions=commit_next/`.

## 5. Compare the results

`kpis.json` of each run holds the totals:

| Decision | Tours | Distance | Makespan | Mean time from arrival to completion |
|---|---:|---:|---:|---:|
| `commit_all` | 3 | 108 | 112 s | 62.75 s |
| `commit_next` | 2 | 76 | 80 s | 56.00 s |

Fixing only the next tour saves one tour, 32 length units of walking and 32 s of makespan.
`facts/tours.csv` shows where the difference comes from. Its column `commit_time` gives the time
at which each tour was fixed:

| Decision | Tour | Orders | Fixed at | Start | End |
|---|---|---|---:|---:|---:|
| `commit_all` | 1 | 0, 1 | 0 s | 0 s | 42 s |
| | 2 | 2 | 0 s | 42 s | 75 s |
| | 3 | 3 | 75 s | 75 s | 112 s |
| `commit_next` | 1 | 0, 1 | 0 s | 0 s | 42 s |
| | 2 | 2, 3 | 42 s | 42 s | 80 s |

At 0 s, both decisions plan the same two tours: orders 0 and 1 together, and order 2 alone.
`commit_all` fixes both tours at once. When order 3 arrives at 20 s, its only option is a third
tour. `commit_next` fixes only the first tour and keeps the second one open. When the picker
returns at 42 s, that decision adds order 3 to the second tour, which still has room on the cart.

`decisions.json` records every decision in `decision_log`. The entry of `commit_next` at 42 s
lists the commands `ReplaceSuffix`, `Reschedule` and `CommitTour`: the planned tour is extended,
rescheduled and then fixed. The entry at 20 s lists no commands, because the picker was busy and
the condition `NbrPickersCondition` did not hold.

## Next steps

- **Change when a decision runs.** Triggers and conditions are lists in the decision file.
  `uv run python -m casim schema` prints every field that a decision accepts.
- **Let the decision choose.** With several algorithms in `cosy_repo`, CoSy builds one candidate
  plan per combination. The decision scores each candidate by the objective in the data card and
  commits the best one; `decisions.json` lists every candidate with its score.
  `uv run python -m casim catalog` lists the algorithms and the lifecycle states of orders, tours
  and pickers.
- **Add a disruption.** A file in `variants/` is a named set of overrides. In
  `scenarios/ijpe/variants`, for example, a variant brings the due dates of some orders forward
  during the shift.
- **Study a larger case.** `scenarios/henn2012` generates Henn's instances and checks the results
  against his published values. `scenarios/ijpe` is a full study of a recorded week.
