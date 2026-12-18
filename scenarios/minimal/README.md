# Minimal scenario

## Question

Does CASIM give the values derived by hand for the smallest possible case? This scenario is also
the template for new scenarios (`docs/tutorial.md`).

## Data source

None. The scenario's own `source.py` (`source: {name: local}`) builds the case from the values in
`scenario.yaml`: a conventional warehouse with 8 aisles of 16 pick locations, the depot in front
of aisle 1, walking speed 1 length unit per second, 1 s per pick, no setup. One order arrives at
t = 0 with one pick at aisle 2, location 3. The picker arrives at t = 0.

## Decisions

One decision (`decisions/obrsp.yaml`) batches first come first served, routes S-shape, schedules
first in first out, never waits (`cosy_repo/fifo_sshape.yaml`) and commits the tour at once
(`CommitAllPolicy`).

## How to run

```bash
python -m casim run scenarios/minimal
python -m casim run scenarios/minimal --audit
```

The run writes `scenarios/minimal/outputs/run/` (`kpis.json`, `trace.json`, `facts/`,
`comparison.csv` and more; `audit.json` with `--audit`). It has 31 events and one tour.

## Reference result

The tour leaves the depot node (-1, -1) for the front cross aisle at (1, 0) and moves to aisle 2
at (2, 0). Aisle 2 is the only aisle with a pick, so S-shape enters it, walks to the pick at
(2, 3), and leaves it at the end it entered: back to (2, 0), over (1, 0) to the end node (-2, -1).
Every edge has length 1: 1 + 1 + 3 + 3 + 1 + 1 = 10 edges, so 10 s of walking, plus one pick of
1 s.

| KPI | Value | Derivation | Kind |
|---|---:|---|---|
| `total_distance` | 10 | 10 unit edges | exact |
| `makespan` | 11 | start 0, 10 s walking, 1 s picking | exact |
| `mean_order_completion_time` | 11 | completion 11 minus arrival 0 | exact |

`reference.csv` holds these values; the run reproduces them (`comparison.csv`).
