# IJPE week: one order stream and the world around it

The six study days of the IJPE case (11 and 13 to 17 April 2026) as one
simulation: the orders of a day are released at 05:30 of that day, and an
order still open at the end of a shift is picked in the next one. This is
the base of the disruption and policy experiments (`docs/ijpe/plan.md`, P2
and P4). The single-day replay and its validation stay in `scenarios/ijpe`.

## Data

The canonical tables of the IJPE case (`scenarios/ijpe/data/canonical/`,
confidential, ignored by git), written once from the WMS export by
`python -m scripts.ijpe.canonical`: `orders.csv` (order, day, release, store),
`lines.csv` (order lines at their pick nodes, with the recorded login and
times the replay uses), `lists.csv` (the warehouse's disruption lists),
`templates/S3.csv` and the layout. The library source `order_stream` reads
them (`source.tables`), wrapped by this scenario's `source.py`; the line and setup times come from
`scenarios/ijpe/data/non_picking/week.json` (`scripts/ijpe/fit_non_picking.py`).
Only the conversion script reads the workbook.

## What the world does (`source.py`)

Parameters under `source` in `scenario.yaml`, produced by `source.py`:

- `roster`: every day 05:30 to 14:30, 21, 17, 16, 19, 15 and 7 pickers (the logins
  with work in aisles 1 to 8, staffing L of the validation), two 30-minute breaks at
  08:30 and 11:30 (assumed times); every picker-day begins with the first setup of
  215 s. The partner's login-days (25, 17, 19, 20, 18, 7) are the staffing
  sensitivity P (`source.roster.pickers=[...]`);
- `due_dates`: the synthetic dispatch plan (`docs/ijpe/departure_fallback.md`):
  a store's slot at 10, 12, 14 or 16 h minus 30 minutes of staging;
- `times`: each order line's and setup's time drawn from the fit with
  `seed`; the pickers plan with the means.

Variants add the disruptions of plan P2.1 (`docs/ijpe/scenarios.md`) under
`source.disruptions`, each with a `type` (`due_change`, `order_move`,
`order_injection`; `source.py` describes them). Each
moves or adds a volume at two points: the TE the partner's mail names times
0.20, an assumed share of the area in the warehouse's volume (`*_v1_fixed`,
realistic), and the mail's full TE all in the area (`*_v5_fixed`, worst case),
in TE of 0.445 m³ of goods (`volume` of the canonical lines).
`python -m scripts.ijpe.disruptions` writes the selections into the canonical
folder: whole stores of the original departure's slot, largest first; a slot
holding less than the target is taken whole (Scenario 4 at full volume).
Scenario 3's order comes from the order generator G3. Every
scenario deadline is the departure minus the 30 minutes of staging.

| Variant | Rule |
|---|---|
| `scenario1` | Monday 07:30: stores of the 14:00 slot ("13:00"), 24 TE, due 09:30 (10:00 departure; `due_change`) |
| `scenario2` | Thursday 09:30: stores of the 14:00 slot, 20 TE, due 10:30 (11:00 departure) |
| `scenario2_short` | the same requested at 10:30, when the goods are due (the submitted timing) |
| `scenario3` | Wednesday 08:30: one new store order of 1.2 TE from G3, due 09:30 (`order_injection`) |
| `scenario4` | Thursday's stores of the 10:00 slot, 40 TE, arrive on Wednesday 06:30, due 09:30 (`order_move`); next-day picking ahead is not in the export |
| `scenario2_4` | both (P4.4); the two selections share no order |

The full volume overrides the selection:
`source.disruptions.scenario2.orders.list=S2_v5_fixed`,
`source.disruptions.scenario3.template=S3_v5_fixed`. The selections are targets; the
achieved TE of each list is printed by the script (whole stores overshoot
small targets, for example +21 % for Scenario 2 at V = 1; Scenario 4 at full
volume is the whole 10:00 slot, 24 % short).

## Decisions

`edd` (default): the pull of `scenarios/ijpe` (pick lists of one order, routed once
with U-shape; each idle picker takes the open tour due first, every idle picker at
once, `per_resource`). The reaction policies of P4.1: `submitted` (push plan at the
shift start, re-plan every unstarted tour at a disruption), `append_only`,
`no_reaction` and `rolling` (one tour per picker at a time).

## How to run

```bash
uv run --with openpyxl python -m scripts.ijpe.canonical   # once: the canonical tables
python -m scripts.ijpe.disruptions          # once: the P2.1 selections
python -m scripts.ijpe.fit_non_picking      # once: the fit, also week.json
python -m casim run scenarios/ijpe_week
python -m casim run scenarios/ijpe_week variants=scenario1 source.times.seed=7
python -m casim run scenarios/ijpe_week decisions=submitted variants=scenario4
```

## Expected outputs

CASIM's outputs; `facts/orders.csv` marks the affected orders. Times are
seconds from midnight of 11 April; day `d` starts at `(d - 11 April) * 86400`.
The validated configuration is the default; `scripts/ijpe/throughput_check.py` runs
each day of it on its own (`docs/ijpe/validation_section.md`, Section 2).
