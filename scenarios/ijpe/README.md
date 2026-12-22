# IJPE: the recorded picking week of a grocery retailer's warehouse

## Question

The six study days of the warehouse's WMS export (Saturday 11 and Monday 13 to Friday 17 April
2026) as one order stream, with a time model fitted on the same export. Does the model predict
the recorded execution times out of sample and each day's throughput? How do disruptions and
the reactions to them play out (what-if)? Does choosing the scheduling rule by state help
(adaptive selection)? How early can a requested departure be served (decision support)?

## Public data: the generated week

The recorded week is confidential. A generated week with the same structure, the fitted time
models and the per-run results of the paper are published as a data set: [DOI to be added].
Without the recorded data, put the generated week where the recorded tables would be (from
the checkout root, with the data set's `generated_week/` folder at `../generated_week`):

```bash
mkdir -p scenarios/ijpe/data/canonical scenarios/ijpe/data/non_picking
cp -r ../generated_week/*.csv ../generated_week/templates scenarios/ijpe/data/canonical/
cp ../generated_week/times.json scenarios/ijpe/data/non_picking/week.json
cp ../generated_week/times_without_long_gaps.json scenarios/ijpe/data/non_picking/week_without_long_gaps.json
```

Every run, sweep and evaluation script below then works on it unchanged (both folders are
ignored by git). Results on the generated week differ from those in the paper, which come from
the recorded week; the data set's `results/` folder holds the paper's own per-run results. The
validation runs (`holdout`) need the per-day fits of the recorded week and do not run on it.

## Data

Confidential. The user places the export in `data/` (`data/SOURCE.md`); nothing at order, line
or picker level is ever committed. Without the data (or the generated week above) the scenario
composes and checks but does not run. Two scripts build what the scenario reads:

```bash
uv run --with openpyxl python -m scripts.ijpe.data   # canonical tables, disruption selections
uv run python -m scripts.ijpe.fit                    # the time model; also --without-long-gaps
```

`data/canonical/` then holds the orders, lines, disruption lists and the layout;
`data/non_picking/` the fits: `<day>.json` fitted on the other five days, `week.json` on all
six, `week_without_long_gaps.json` without the silent spells of 10 minutes or more.

## What the world does (`source.py`)

Each order is released at 05:30 of its day; an order still open at a shift's end is picked in
the next. `source.py` adds, from `source` in `scenario.yaml`:

- `days`: all six by default; one day (`source.days=2026-04-14`) runs alone;
- `roster`: 05:30 to 14:30, with 21, 17, 16, 19, 15 and 7 pickers (the logins with work in
  aisles 1 to 8), two 30-minute breaks at 08:30 and 11:30, a first setup of 215 s per
  picker-day;
- `due_dates`: a synthetic dispatch plan: a store's slot at 10, 12, 14 or 16 h, minus 30
  minutes of staging;
- `times`: every line and setup time drawn from the fit with `seed`; the pickers plan with
  the means. `belief` names the fit the planner holds, and `redraw` redraws the future from it
  (the readiness forecast);
- `disruptions`: what the variants add.

## Variants

Whole stores of the original departure, in a neutral order, until their orders reach the
transport units the partner names, times the area's share (realistic), or all of it in the
area (`*_full`, a stress test). Every deadline is the departure minus 30 minutes of staging.

| Variant | Rule |
|---|---|
| `scenario1` | Monday 07:30: stores of the 14:00 slot, 8 orders, now leaving at 10:00 |
| `scenario2` | Thursday 09:30: stores of the 14:00 slot, 7 orders, now leaving at 11:00 |
| `scenario2_short` | the same, requested at 10:30 |
| `scenario3` | Wednesday 08:30: one new store order from the generator, leaving at 10:00 |
| `scenario4` | Thursday's stores of the 10:00 slot, 14 orders, picked on Wednesday from 06:30 |
| `scenario2_and_4` | both; the two selections share no order |
| `*_shift_end` | Scenario 4 with the moved orders due at the end of Wednesday's shift |

Every variant except `scenario2_short` also exists at full volume (`_full`).

## Decisions

| Decision | Policy |
|---|---|
| `edd` (default) | EDD pull: each idle picker takes the open tour due first |
| `edd_spt` | EDD pull, shortest tour first among tours due at the same time |
| `edd_F0` | EDD pull as a rolling schedule with a frozen interval of 0 (one candidate) |
| `select_F0_mean` | as `edd_F0`, choosing between EDD, EDD-SPT and give-up by the ranker |
| `submitted` | push: plan at shift start, re-plan every unstarted tour at a disruption |
| `append_only`, `no_reaction` | push without revising committed tours |
| `rolling` | push, each decision commits the next tour of every picker |
| `rebalance` | push without reaction; an idle picker takes tours waiting elsewhere |
| `submitted_rebalance` | `submitted` and `rebalance` together |
| `rolling_F10`, `_F30`, `_F60` | rolling schedule with a frozen interval of F minutes |

Tours are fixed pick lists of one order, routed once with U-shape.

## The paper's names

| Paper | Configuration |
|---|---|
| No reaction, Replan, Replan + rebalance, EDD pull | `decisions=no_reaction`, `submitted`, `submitted_rebalance`, `edd` |
| Append only; frozen interval F = 10, 30, 60 min | `append_only`; `rolling_F10`, `rolling_F30`, `rolling_F60` |
| EDD, EDD-SPT, Give-up, Selection (Appendix D) | `edd_F0`, `edd_spt_F0`, `giveup_F0`, `select_F0_mean` |
| S1, S2, S3 at realistic and full volume | `variants=scenario1`, `scenario1_full`, ... `scenario3_full` |
| S4 and S2+S4 (deadline Wednesday 14:30) | `scenario4_shift_end`, `scenario2_and_4_shift_end` and their `_full` |
| Without long intervals | `source.times.fit=non_picking/week_without_long_gaps.json` |

The paper's numbers come from the sweeps `sweep/final_*.yaml` and the scripts in
`scripts/ijpe/section5/`, run from the checkout root: `section5.py` (late store deliveries and
truck waiting time per run), `rq2_eval.py` (notice time, volume and staffing),
`summarize_raw.py` (scheduling decisions, carry-over, separate days) and `frozen_eval.py`
(frozen interval, with `PYTHONPATH=scripts/ijpe/section5`).

The validation (Figures 3, 5 and 6) comes from the sweeps `holdout` and `throughput` and
`scripts/ijpe/generate_ijpe_figures.py` (`scripts/ijpe/README_figures.md`); it needs the
recorded data.

## Earlier analyses

Before the final runs, the study was analysed with the sweeps and reports below. They use
earlier names (for example `Replanning`, `nominal` and `overload` for Replan, realistic and
full volume), and apart from the validation their numbers are not those of the paper, which
come from the final sweeps (see above). `report validation` summarizes the validation runs. Each result is one or more sweeps (`sweep/<name>.yaml`) and a
report that reads their outputs. Reports never simulate. The count of runs is in each sweep
file.

- Baseline week: `baseline`; `paper_exports`.
- What-if, disruptions and reactions: `part2`, `sensitivity`, `exact`; `report part2`,
  `report exact`, `report tradeoff`.
- What-if, deadline reading: `part2_shift_end`;
  `report tradeoff:part2_shift_end tradeoff_deadline`.
- What-if, frozen interval: `rolling_F`, `rolling_F_exact`, `rolling_F_shift_end`,
  `rolling_f0_check`; `report rolling`, `report rolling_f0_check`.
- What-if, push variants: `replan_rebalance`, `push_sensitivity`; `report push`,
  `report push_sensitivity`.
- Adaptive selection: `within_slot`, `select_wide`, and `select_nogaps` with the gap-free
  fit; `ranker_selection` (`ranker_selection select_nogaps` for the latter).
- Readiness of an early departure: `departure`; `report departure`, `nominal_capacity`.
- Readiness forecast: `forecast_request`, then `forecast_rollouts`; `readiness_forecast`.

A report is `uv run python -m scripts.ijpe.<name>`, and `report <part>` is
`uv run python -m scripts.ijpe.report <part>`. A sweep is

```bash
uv run python -m casim run scenarios/ijpe sweep=part2 --workers 8 [--resume]
```

Runs go to `outputs/<sweep>/<run>/`, named by the sweep's axes; `--resume` skips finished runs.
Reports write aggregate tables to `outputs/report/` and figures to `outputs/report/figures/`.
`paper_exports` collects the tables of these analyses in `outputs/report/paper/`, and
`paper_notebook` builds a notebook from them. All of `outputs/` is ignored by git.

A single run:

```bash
uv run python -m casim run scenarios/ijpe decisions=submitted variants=scenario4 source.times.seed=7
```

Times in the outputs are seconds from midnight of the first simulated day (Saturday 00:00);
`facts/orders.csv` marks the orders a disruption affected.
