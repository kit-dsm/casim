# IJPE: the recorded picking week of a grocery retailer's warehouse

## Question

The case of the IJPE revision (`docs/ijpe/plan.md`): the six study days of the warehouse's
WMS export (Saturday 11 and Monday 13 to Friday 17 April 2026) as one order stream, with a
fitted time model. Does the model predict the recorded execution times out of sample and
the recorded throughput of each day (`docs/ijpe/validation_section.md`)? How do disruptions
and the reactions to them play out (Part II), and how early can a requested departure be
served (Part III)?

## Data source

Confidential: the user places the WMS export and the article master data in `data/`
(`data/SOURCE.md`); nothing at order, line or picker level is ever committed. Without the
data the scenario composes and checks but does not run. Three scripts build what it reads:

```bash
uv run --with openpyxl python -m scripts.ijpe.data   # canonical tables and disruption selections
python -m scripts.ijpe.fit                           # the fits (also --without-first-lines)
```

`data/canonical/` holds `orders.csv` (order, day, release at 05:30, store), `lines.csv`
(order lines at their pick nodes, with the recorded login and times), `lists.csv` (the
warehouse's disruption lists and the selections), `templates/` and the layout;
`data/non_picking/` the fits: `<day>.json` on the other five days, `week.json` on all six.

## What the world does (`source.py`)

The library source `order_stream` releases each order at 05:30 of its day; an order still
open at the end of a shift is picked in the next. `source.py` adds, from `source` in
`scenario.yaml`:

- `days`: the simulated days, all six by default; one day (`source.days=2026-04-14`) runs
  alone from an empty warehouse;
- `roster`: every day 05:30 to 14:30, 21, 17, 16, 19, 15 and 7 pickers (the logins with
  work in aisles 1 to 8, staffing L of the validation), two 30-minute breaks at 08:30 and
  11:30 (assumed times); every picker-day begins with the first setup of 215 s. The
  partner's login-days (25, 17, 19, 20, 18, 7) are staffing P. `arrivals: first_activity`
  (a sensitivity, staffing LG) lets each zone login arrive at its first recorded
  confirmation less the first setup, rounded down to the quarter hour;
- `due_dates`: the synthetic dispatch plan (`docs/ijpe/departure_fallback.md`): a store's
  slot at 10, 12, 14 or 16 h minus 30 minutes of staging;
- `times`: each line's and setup's time drawn from the fit with `seed`; the pickers plan
  with the means. `fit: non_picking` takes the simulated day's held-out fit;
  `non_picking/week_without_long_gaps.json` is the fit without the silent spells of at
  least 10 minutes (a lower-workload bound, `python -m scripts.ijpe.fit --without-long-gaps`);
- `disruptions`: what the variants add.

## Variants

The disruptions of plan P2.1 (`docs/ijpe/scenarios.md`): whole stores of the original
departure in a neutral order (by store hash), until their orders reach the target: the TE
the partner's mail names times 0.17, the area's share of TE per store and day (realistic), or all of
it in the area (`*_full`, a stress test), over 2.6 TE per order, the partner's planning
convention. Scenario 3 adds one generated order of a new store (three at the full volume). Every deadline is the departure minus 30 minutes of
staging.

| Variant | Rule |
|---|---|
| `scenario1` | Monday 07:30: stores of the 14:00 slot ("13:00"), 38.4 TE (9 orders), now leaving at 10:00 |
| `scenario2` | Thursday 09:30: stores of the 14:00 slot, 32 TE (7 orders), now leaving at 11:00 |
| `scenario2_short` | the same requested at 10:30, when the goods are due (the submitted timing) |
| `scenario3` | Wednesday 08:30: one new store order of 1.92 TE from the generator, leaving at 10:00 |
| `scenario4` | Thursday's stores of the 10:00 slot, 64 TE (17 orders), picked on Wednesday from 06:30, leaving at 10:00; next-day picking ahead is not in the export |
| `scenario2_and_4` | both (P4.4); the two selections share no order |
| `scenario4_shift_end`, `scenario2_and_4_shift_end` | the same, but the moved orders are due at the end of Wednesday's shift (14:30) instead of 09:30: a reading, not a truck (`due` instead of `departure`) |

Every variant except `scenario2_short` also exists at the full warehouse volume (`_full`).

## Decisions

`edd` (default): pick lists of one order, routed once with U-shape; each idle picker takes
the open tour due first. The reaction policies of P4.1: `submitted` (push plan at the shift
start, re-plan every unstarted tour at a disruption), `append_only`, `no_reaction` and
`rolling` (each decision commits the next tour of every picker, so commitments accumulate;
committed tours stay revisable), and `rebalance` (no reaction, but
an idle picker takes over tours waiting in other queues: the committed tours are re-sorted by
EDD whenever a picker becomes idle while work is left).

`rolling_F10`, `rolling_F30`, `rolling_F60`: the rolling schedule with a frozen interval of
F minutes. At every event and when the next planned tour comes within F, it schedules the
uncommitted tours by EDD and commits, and freezes, every tour planned to start within F of
now; a shift-start decision gives the committed tours of a picker who left to the present
pickers. F = 0 is EDD pull (sweep `rolling_f0_check`).

## Sweeps and reports

Every result of the revision is a sweep of this scenario and one report. The paper's data
section, validation and baseline week (Sections 4.3, 5.2 and 5.3: EDD pull, no disruption)
come from the sweeps `holdout`, `throughput` and `baseline` and are assembled, with their
interpretation, by the notebook `data/notebooks/paper_results.ipynb` (ignored, like the data;
it reuses the functions of `scripts/ijpe/report.py`).

```bash
python -m casim run scenarios/ijpe sweep=holdout --workers 8      # 720 runs
python -m casim run scenarios/ijpe sweep=throughput --workers 8   # 180 runs (L, P, LG)
python -m scripts.ijpe.report validation                          # Tables 1, S1, 2, 3, Figures X, S1, Y
python -m casim run scenarios/ijpe sweep=baseline --workers 8     # 120 week runs, EDD pull
python -m casim run scenarios/ijpe sweep=part2 --workers 8        # 660 runs
python -m casim run scenarios/ijpe sweep=sensitivity --workers 8  # 440 runs
python -m scripts.ijpe.report part2
python -m scripts.ijpe.report tradeoff                            # unaffected orders made late
python -m casim run scenarios/ijpe sweep=part2_shift_end --workers 8  # 1200 runs, S4 due 14:30
python -m scripts.ijpe.report tradeoff:part2_shift_end tradeoff_deadline
python -m casim run scenarios/ijpe sweep=exact --workers 8        # 132 runs, exact forecasts
python -m scripts.ijpe.report exact
python -m casim run scenarios/ijpe sweep=rolling_f0_check --workers 8  # 110 runs, F = 0 is EDD pull
python -m scripts.ijpe.report rolling_f0_check
python -m casim run scenarios/ijpe sweep=rolling_F --workers 8    # 1650 runs, F = 10, 30, 60
python -m casim run scenarios/ijpe sweep=rolling_F_exact --workers 8      # 33 runs
python -m casim run scenarios/ijpe sweep=rolling_F_shift_end --workers 8  # 600 runs
python -m scripts.ijpe.report rolling tradeoff:part2+rolling_F tradeoff:part2_shift_end+rolling_F_shift_end
python -m scripts.ijpe.report tradeoff_deadline:part2+rolling_F,part2_shift_end+rolling_F_shift_end
python -m casim run scenarios/ijpe sweep=departure --workers 8    # 500 runs
python -m scripts.ijpe.report departure
```

Runs go to `outputs/<sweep>/<run>/`; `--resume` skips the finished ones. A single run:
`python -m casim run scenarios/ijpe decisions=submitted variants=scenario4 source.times.seed=7`.

## Expected outputs

CASIM's outputs per run; `facts/orders.csv` marks the affected orders. Times are seconds
from midnight of the first simulated day. The report writes aggregate tables to
`outputs/report/` and figures to `docs/ijpe/figures/`. Reference results:
`docs/ijpe/validation_section.md`.
