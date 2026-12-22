# Data: the WMS export of the IJPE case

One workbook, `wms_export_kw16.xlsx`: the order-picking export of the
retailer's warehouse for 11 and 13 to 17 April 2026, with the warehouse's own
pivot of transport units per day and its lists of disruption orders. It is
confidential: it is never committed,
pushed or quoted at order, line or picker level. The user places it here
under this name; `SHA256SUMS.txt` lists its checksum. There is no public
source and `scripts/fetch_data.py` cannot restore it. A generated week that runs in its place is
published separately (`../README.md`).

`scripts.ijpe.wms_export` reads it; `scripts/ijpe/data.py` caches the sheets as parquet in
`cache/` (also ignored) and writes the canonical tables and the disruption selections:

```bash
uv run --with openpyxl python -m scripts.ijpe.data
```

`python -m scripts.ijpe.audit` describes the workbook's content in aggregates.

`canonical/` holds the export as canonical tables, the only form the
simulation, the fit and the report read (`casim.sources.order_stream`,
`scenarios/ijpe/source.py`, `scripts.ijpe.fit.day_lines`): `orders.csv`, `lines.csv` (the
replayed cohort with the recorded login, start, end and sheet row),
`records.csv` (every record of the export), `excluded.csv`, `lists.csv`,
`templates/` and `layout.csv`. They hold order-, line- and login-level
data, so they are confidential and ignored like the export;
`python -m scripts.ijpe.data` writes them from the cache. Only that
script and the data audit (`scripts/ijpe/audit.py`) read the workbook.

`layout.csv` is the warehouse's grid layout, a copy of the submitted model's
`scenarios/scenario_ijpe/data/layout.csv` at the tag `ijpe-2026`, read by `casim.sources.grid_layout`.

`non_picking/<day>.json` holds the fit of breaks, tour setup and line time for
each study day on the other five days, written by
`python -m scripts.ijpe.fit` from the canonical tables, and `week.json` the fit
on all six days (`week_without_long_gaps.json`: the same without intervals of
10 minutes or more, `--without-long-gaps`; `non_picking_without_first_lines/`: the same
without an order's first-line samples, `--without-first-lines`). It holds samples
taken from the export at picker-day and line level, so it is confidential and
ignored like the export; rerun the script to restore it.

`lbh_kw16.xlsx` is the article master data supplied by the partner: length,
width and height in mm and weight in kg of one package for each article of the
export (1,260 rows). It is confidential like the export, placed here by the user
under this name, and listed in `SHA256SUMS.txt`.

`Kapazität_Volumen.xlsx` is the partner's workbook of the warehouse's capacity and
volume per day (confidential, listed in `SHA256SUMS.txt`).
