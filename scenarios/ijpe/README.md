# IJPE: one historic picking day with the fitted time model

## Question

How well does CASIM's time model predict the recorded picking days of the warehouse's WMS
export (Saturday 11 April and Monday 13 to Friday 17 April 2026) out of sample? This
scenario is the held-out execution-time validation of `docs/ijpe/validation_section.md`,
Section 1. The disruption and policy experiments run on the week (`scenarios/ijpe_week`).

## Data source

The data is confidential. The user places the WMS export, the article master data and
`layout.csv` in `data/` (`data/SOURCE.md`); nothing at order, line or picker level is ever
committed. Without the data the scenario composes and checks but does not run.

`source.py` reads the canonical tables (`data/canonical/`, written by
`python -m scripts.ijpe.canonical`), builds the warehouse graph with
`casim.sources.grid_layout` and the state, the recorded tours and the presence with
`casim.sources.recorded`. Days are assigned by timestamp. Lines without a pick node (aisle 10,
one location in aisle 7) and orders picked by two pickers are left out and counted.

## Decisions

`decisions/pull.yaml` with `cosy_repo/recorded_tours_edd_ushape.yaml`: when the orders are
in, OBRSP makes each recorded order a pick list at its recorded pick locations
(`RecordedIA`, `RecordedTours`), routes it with U-shape and commits nothing; ORSP gives each
picker that becomes free the open tour due first (EDD pull). Each order is due at its store's
slot of the synthetic dispatch plan minus 30 minutes (`docs/ijpe/departure_fallback.md`).

## What the source emits

- one picker per recorded login; presence `recorded` (arrive at the setup start of the first
  recorded tour, leave after the last line) or `arrival` (arrive the same way, never leave;
  the validation uses it so that every order is executed);
- the day's fit on the other five days (`data/non_picking/<day>.json`, or `source.fit`):
  breaks as timed departures drawn per picker and window, and the realized time of every line
  and setup fixed in the process truth with `source.seed`; the pickers plan with the means.

## How to run

```bash
uv run --with openpyxl python -m scripts.ijpe.convert   # once: cache the export
python -m scripts.ijpe.canonical                        # once: the canonical tables
python -m scripts.ijpe.fit_non_picking                  # once: the fits
python -m casim run scenarios/ijpe source.day=2026-04-14 source.seed=3
python -m scripts.ijpe.order_holdout --run              # Table 1, Table S1, Figures X and S1
```

## Expected outputs

CASIM's outputs per run; `scripts/ijpe/order_holdout.py` compares the within-order
confirmation intervals of 686 orders with the WMS over 40 seeds per day. Reference result:
`docs/ijpe/validation_section.md`, Table 1 (pooled MAE 6.5 min, 90 % coverage 84 %).
