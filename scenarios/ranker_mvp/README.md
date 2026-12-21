# Scheduler selection against the exact optimum

## Question

How close do fixed schedulers, a per-decision selection among them, and rolling replanning come
to the optimal schedule, as planned and in expectation over variable line times? The instance is
small enough to compute the optimum exactly, both as a fixed priority order and as an adaptive
policy.

## Data source

None. The scenario's own `source.py` builds the case from `scenario.yaml`: a conventional
warehouse with 8 aisles of 16 locations, the depot in front of aisle 1, walking speed 0.5 units
per second, 30 s per pick, two pickers. Eight orders of one line each, four due at 120 s and four
at 300 s; a tour walks to the location and back. The realized line time is the planned one times
a factor of 0.6 or 2.6 (probability 0.2, mean 1), drawn independently per order. `source.outcome`
selects one of the 2^8 = 256 realizations; `null` keeps the planned times.

## Decisions

- `push_*`: one decision at time zero schedules all orders with one scheduler (EDD, EDD then
  SPT, SPT, LPT, FIFO) and commits the schedule.
- `pull_*`: each time a picker is free, the scheduler assigns its next tour. `pull_give_up` uses
  EDD that gives up on tours it cannot finish on time (Moore and Hodgson).
- `*_select`: the ranker chooses among the schedulers' candidates at each decision.
- `rolling_mean`, `rolling_select`: each time a picker becomes idle, the planned and scheduled
  tours are replanned (`freeze_from: pending`) and ranked on the planned (mean) times.

`data_card.objective` sets the ranker's objective: `tardiness`, `late_orders` or
`late_orders_then_tardiness`.

The sampled ranking (`ranking.samples`, `casim.decision_engine.sampled_ranking`) scores a
candidate in expectation over draws of the planner's belief of process times. It is covered by
`tests/test_sampled_ranking.py`; the sweeps below do not evaluate it.

## How to run

```bash
uv run python -m casim run scenarios/ranker_mvp sweep=deterministic
uv run python -m casim run scenarios/ranker_mvp sweep=expectation
uv run python -m casim run scenarios/ranker_mvp sweep=deterministic_late
uv run python -m casim run scenarios/ranker_mvp sweep=expectation_late
uv run python -m casim run scenarios/ranker_mvp sweep=give_up_expectation
uv run python -m casim run scenarios/ranker_mvp sweep=selection_deterministic
uv run python -m casim run scenarios/ranker_mvp sweep=selection_expectation
uv run python -m scripts.ranker_mvp
```

`scripts/ranker_mvp.py` runs no simulation. It reads the run folders, computes the optimum (the
best list schedule over every priority order; in expectation also the best fixed priority order
and the optimal adaptive policy by dynamic programming over open orders and running tours) and
prints both tables. A sweep skips runs whose folder exists; delete `outputs/` before rerunning on
changed code.

## Results

Total tardiness in seconds and late orders. As planned:

| Policy | Tardiness | Late |
|---|---:|---:|
| `pull_edd`, `pull_fifo`, `push_edd`, `push_select`, `rolling_select` | 72 | 3 |
| `pull_select` | 88 | 3 |
| `pull_give_up` | 204 | 2 |
| `rolling_mean` [`late_orders_then_tardiness`] | 222 | 1 |
| Optimum (best list schedule) | 72 | 1 |

In expectation over the 256 realizations, weighted by their probability:

| Policy | Tardiness | Late |
|---|---:|---:|
| `pull_edd`, `pull_fifo` | 101.5 | 3.11 |
| `pull_edd_spt` | 109.9 | 2.28 |
| `pull_select` | 109.9 | 2.81 |
| `rolling_select` | 128.4 | 3.17 |
| `push_edd`, `push_select` | 158.1 | 4.20 |
| `pull_give_up` | 234.2 | 1.96 |
| `rolling_mean` [`late_orders_then_tardiness`] | 255.8 | 1.87 |
| Best fixed priority order | 95.5 | 1.50 |
| Optimal adaptive policy | 94.0 | 1.44 |

As planned, EDD reaches the least tardiness but not the fewest late orders; only rolling
replanning with the late-order objective reaches one late order, at three times the tardiness.
With variable line times, assigning tours when pickers become free (`pull_*`) beats committing
the schedule at time zero (`push_*`) for every scheduler. The best policy, `pull_edd`, is 8 %
above the optimal adaptive policy in tardiness; no selection policy improves on it. Ranking on
planned times does not close the gap to the optimum in late orders (1.87 against 1.44).
