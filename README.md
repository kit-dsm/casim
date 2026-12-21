# casim

casim simulates manual order picking in a warehouse, event by event. The planning of the
warehouse is part of the configuration. Each decision states when it runs, what it sees, which
parts of earlier plans it may still change, and which algorithms build its plans. A study changes
these settings and compares the results, without changing code.

The algorithms come from [`ware_ops_algos`](https://github.com/kit-dsm/ware_ops_algos), which
provides algorithms for item assignment, batching, routing and scheduling. For each decision,
CoSy ([cosy-luigi](https://github.com/cls-python/cosy-luigi)) combines these algorithms into
candidate plans. casim scores the candidates by the objective of the study and executes the chosen
plan in the simulation.

## Installation

Python 3.13 and [uv](https://docs.astral.sh/uv/) are required; uv installs Python.

```bash
git clone https://github.com/kit-dsm/casim.git
cd casim
uv sync --locked --extra dev
```

## First run

`scenarios/minimal` simulates one picker who picks one order:

```bash
uv run python -m casim run scenarios/minimal
```

The run writes its results to `scenarios/minimal/outputs/run/`:

| File | Content |
|---|---|
| `kpis.json`, `service.json` | totals: distance, makespan, late orders, tardiness, picker time |
| `facts/orders.csv`, `tours.csv`, `picks.csv` | one row per order, tour and pick |
| `decisions.json` | every decision: its trigger, candidates, scores and commands |

## Building a study

A study is a scenario package, a folder under `scenarios/`:

```text
scenarios/<name>/
  scenario.yaml   the warehouse and the orders, and the files below that a run uses
  source.py       how orders, pickers and disruptions enter the simulation
  data_card/      what the data provides; this decides which algorithms apply
  decisions/      the decisions: when they run, what they see, what they may change and fix
  cosy_repo/      the algorithms that a decision combines into candidate plans
  variants/       named sets of overrides, for example a disruption
  sweep/          grids of runs; each list is an axis
```

[`docs/tutorial.md`](docs/tutorial.md) builds a study step by step. Orders arrive while the
picker works, and two decisions differ only in how much of their plan they fix.

Any value can be overridden on the command line, and a sweep runs every combination:

```bash
uv run python -m casim run scenarios/tutorial source.capacity_orders=3
uv run python -m casim run scenarios/tutorial sweep=release
```

## Included studies

| Study | Content |
|---|---|
| `scenarios/tutorial` | the study of the tutorial |
| `scenarios/minimal`, `scenarios/recorded_replay` | small cases with results derived by hand |
| `scenarios/henn2012` | online order batching after Henn (2012), compared with his results |
| `scenarios/casop_static`, `scenarios/oobp` | static batching and routing benchmarks |
| `scenarios/ranker_mvp` | eight orders, two pickers: selecting a scheduler per decision, compared with the exact optimum |
| `scenarios/ijpe` | the study of the IJPE paper on replanning in a grocery warehouse |

Each study's README states its question and how to run it. The benchmark instances are
downloaded with `uv run python scripts/fetch_data.py all`.

## Tests

```bash
uv run pytest
uv run python -m casim check --all
```

## License and citation

The source code is licensed under the BSD 3-Clause License. If you use casim, please cite the
paper given in [`CITATION.cff`](CITATION.cff).
