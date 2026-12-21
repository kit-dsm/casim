# Kris published-plan replay

## Question

Does the time saved by integrated batching, routing and sequencing survive variable process
times, and how much of a published plan's due-date risk comes from integration rather than from
how its tours are assigned to pickers?

## Data source

The corrected Kris small instances and the published solution archive are public. The source
reads the instances through the existing `casim.sources.casop` loader and converts a published
solution to `RecordedPickingPlan`. It checks the archive checksum, the raw shortest paths
against the loaded geometry, and the published plan's order coverage, route distances, batch
completion times, and due dates before running. Instances with the known `ware_ops_pipes`
geometry defect are rejected. The public data is restored as described in `data/SOURCE.md`.

The deterministic case uses the paper's fixed travel, setup, and line times. Three lognormal
factors with mean 1 vary the realized times; the planner never sees them:

- `pick_cv`: each line has its own factor, drawn for its seed, order and article.
- `setup_cv`: each setup has its own factor, drawn for the smallest order of the tour, so a
  policy that forms the same tour meets the same setup. A picker's first setup gets only the
  day factor, because the process truth gives first setups per picker.
- `day_cv`: one factor per seed scales every line and setup, a slow or fast day.

Every policy of a seed meets the same draws. Travel is not varied, because the process truth
has no travel times; varying it needs an extension of the core.

## Decisions

`published` commits the complete published batch, route, picker, and sequence plan at time
zero. `source.assignment=max_slack` keeps the published routes but redistributes them over the
pickers offline: it enumerates every assignment and keeps the one with the largest smallest
deadline slack, each picker taking its tours in order of their deadlines. The paper minimises
the sum of route times with hard deadlines, so every feasible assignment is equally optimal and
the published one is the solver's tie-break; the redistribution changes no route and no total
time. `pull_published` retains the published batches and routes, but assigns one tour to each
idle picker by earliest due date. `pull_simple` first forms due-date batches and nearest-neighbor
routes, then assigns one tour to each idle picker by earliest due date. The middle policy isolates
the effect of advance picker assignment from the published batching and routing decisions.

## How to run

```bash
python scripts/fetch_data.py casop_instances
python scripts/fetch_data.py kris_solutions
python -m casim run scenarios/kris_replay --audit
python -m casim run scenarios/kris_replay source.instance=instances_138_1 source.pick_cv=0.5 source.seed=11 --audit
python -m casim run scenarios/kris_replay source.instance=instances_138_1 source.pick_cv=0.5 source.seed=11 decisions=pull_published cosy_repo=published_pull --audit
python -m casim run scenarios/kris_replay source.instance=instances_138_1 source.pick_cv=0.5 source.seed=11 decisions=pull_simple cosy_repo=simple --audit
python -m casim run scenarios/kris_replay source.instance=instances_30_1 source.assignment=max_slack --audit
python -m casim run scenarios/kris_replay sweep=replay_all --workers 14
python -m casim run scenarios/kris_replay sweep=noise_all --workers 14
```

## Expected outputs

The run writes `kpis.json`, `service.json`, `decisions.json`, `trace.json`, and the order, tour,
and pick facts under `outputs/`. With `--audit`, it also writes `audit.json`. All output paths
are ignored by git.

## Reference result

For `instances_100_1` with exact times, the three published tours end at 22,272, 49,152, and
28,476 seconds on their respective pickers. Their total distance is 16,976, and every order is
on time. CASIM reproduces every tour end exactly. For `instances_30_1`, it reproduces all ten
published tour ends and the published total duration of 118,860 seconds. These are replay checks,
not evidence that the stochastic comparison favors one policy.

## Results

`sweep=replay_all` runs every instance that passes the replay checks (77 of 242; all have two
pickers, and the geometry defect rejects the instances with more storage locations) with exact
times. CASIM reproduces the published completion time of every order of all 77 published
plans. Means over the 77 instances:

| Policy | Total route time (s) | Distance | Makespan (s) | Instances with a late order |
|---|---:|---:|---:|---:|
| `published` | 76,278 | 13,590 | 61,309 | 0 |
| `max_slack` | 76,278 | 13,590 | 42,631 | 0 |
| `pull_published` | 76,278 | 13,590 | 42,763 | 2 |
| `pull_simple` | 90,392 | 17,172 | 49,388 | 1 |

The published plans load one picker with 84 % of the route time (median); in 31 instances the
second picker has no tour. The objective does not reward balance, and the deadlines are loose:
the median published makespan is 43 % of the last deadline. The max-slack assignment raises the
median smallest slack by 6,450 s.

`sweep=noise_all` runs the same instances and policies with five paired seeds under four kinds
of variation: `line` (`pick_cv=0.5`), `setup` (`setup_cv=0.2`), `day` (`day_cv=0.1`) and
`combined` (all three). Share of runs with a late order:

| Policy | line | setup | day | combined |
|---|---:|---:|---:|---:|
| `published` | 3.6 % | 4.7 % | 6.5 % | 8.8 % |
| `max_slack` | 0.3 % | 0.8 % | 0.5 % | 1.0 % |
| `pull_published` | 2.9 % | 2.6 % | 2.9 % | 2.6 % |
| `pull_simple` | 1.3 % | 1.3 % | 1.6 % | 1.6 % |

The published plan's lateness comes from its assignment: the max-slack assignment of the same
routes has fewer late orders in every kind of variation (paired Wilcoxon p below 0.001), and
the published plan is late even on instances with more than three hours of slack. With the
max-slack assignment, the integrated routes match the simple pull policy's service (combined
variation: equal mean late orders, p = 1) with 16 % less route time and 21 % less distance. On
these instances the time saved by integration survives the variation. Lateness concentrates in
the three instances whose max-slack plan has less than one hour of slack, where every policy has
0.3 to 0.7 late orders per run (combined variation).

Limits: 77 small instances with two pickers and at most 18 orders, loose deadlines (69 of the
77 max-slack plans keep more than three hours of slack), no travel variation, five seeds. A
tighter regime needs scaled deadlines, which the published routes may not meet, so it needs a
planner rather than a replay.

The earlier `pilot` sweep (two instances, line variation only) is superseded by these sweeps.
