# Working on casim

For every contributor, human or agent. `README.md` explains what casim is; this file says how
to change it without breaking it.

## Map

```text
src/casim/
  run.py, cli.py         compose a scenario, run it, sweeps
  checkpoint.py          save a run (checkpoint.at) and continue it (start_from, until)
  config/                decision schema, data card, the check of a scenario
  sources/               what the world does: library sources and their events
  simulation_engine/     the event loop, triggers, conditions, state snapshots
  decision_engine/       candidates from CoSy, the ranker, commitment policies
  planning/              plan views, commands, revision scope, validation of a plan
  state/, events/        warehouse state and the events that change it
  domain_objects/        tours, the process-time truth and its draws
  pipelines/             the CoSy components: one per subproblem stage
  outputs/               kpis, facts, decision log, trace digest, audit
  viz/                   optional replay app and Gantt chart (extra viz)
scenarios/               one folder per case (README.md explains each)
scripts/ijpe/            data, fit and reports of the IJPE case; they never simulate
scripts/baseline.py      recorded traces of chosen runs, and their comparison
tests/                   pytest; tests/scenario_configs.py composes the test warehouse
```

Algorithms live in `ware_ops_algos` (a separate repository, pinned in `pyproject.toml`); casim
holds everything about time, state and plans.

## Commands

```bash
uv run pytest                                   # about 4 minutes
uv run python -m casim check --all              # every scenario composes and resolves
uv run python scripts/baseline.py compare-fast  # recorded traces of a fixed set of runs
uv run python -m casim run scenarios/<name> [key=value ...] [sweep=<name> --workers N]
```

## Rules

1. Data is never committed. `scripts/fetch_data.py` restores the public benchmarks; the IJPE
   data is placed by the user. IJPE data at order, line or picker level never enters a
   committed file, a commit message or a log that is committed; committed text holds
   aggregates only.
2. A study is a scenario package (source options, decisions, variants, sweeps) run by
   `casim run`, and its numbers are read from the run outputs. A forecast or a lookahead is
   a casim run too (`checkpoint`, `start_from`, `until`), never a separate model in a script.
3. New behaviour extends what exists: a candidate in a `cosy_repo`, an objective of the
   ranker, a field of the decision log, an event of a source. No parallel mechanism.
4. A change that should not change results leaves every trace digest equal
   (`compare-fast`; at the end the full `compare` and
   `compare-benchmark --benchmark casop_static`, `henn2012` and `oobp`).
   A change that should change results names the changed digests in its commit and
   re-records them in a separate commit "Baseline: re-record ...".
5. Results in documents are computed from current outputs, not copied from older documents.
6. A new scenario starts as a copy of `scenarios/minimal`. A new data format becomes a
   library source in `casim.sources` (registered in `casim.sources.base.LIBRARY`).
7. The IJPE case uses fixed tours and U-shape routing; it does not compare batching or
   routing algorithms.

## Pitfalls

- An override value with `,` or `=` must be quoted for Hydra:
  `"start_from='outputs/x/case=a,seed=1/checkpoint.pkl'"`.
- `${...}` inside a sweep value is resolved when the sweep is read; write `\${...}` to
  resolve it in each run (for example `\${scenario_dir}`).
- A sweep run's folder is named by its axes with more than one value, each by the last part
  of its key (`seed=3`), or the full key where two last parts are equal.
- A single-axis sweep has no folder part for a fixed value: a report that needs that value
  reads it from the sweep file, not from the folder name.
- The trace digest covers event type, time, tour and picker. A new field on an event does
  not change it; a changed time does.
- Times enter the digest at full precision, so Windows and Linux can give different digests
  for one run (the last bit of a drawn time differs; tours, pickers and KPIs are the same).
  Compare digests on one platform; the recorded baselines are from Windows.
- On Windows, `PYTHONPATH` separates entries with `;` (`src;.`).
- `pyproject.toml` takes `ware_ops_algos` from a pinned commit; to change both repositories
  together, point it at a local checkout (`path = "../ware_ops_algos", editable = true`)
  and pin the new commit before releasing.

## Code

- Less code with the same behaviour. Inline a private function with one caller; reduce
  nesting with early returns; no getters, setters or one-implementation base classes.
- Inside `state/`, `simulation_engine/`, `decision_engine/` and `events/`, a check against a
  casim bug is an `assert`. A check on user input (scenario files, data) is a clear error.
- Lines at most 100 characters. Indent 4 spaces; continuation lines 4 more, not aligned.
- Tables and arrays are built once at setup, not per event.
- Tests may be long; source code gets no structure only for testing.

## Writing

Plain full sentences, no em dashes, at most 100 characters per line. Separate what was
verified from what is assumed. Documents describe the current state; history is in git.
