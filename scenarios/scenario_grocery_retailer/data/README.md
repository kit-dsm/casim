# Data of the grocery retailer experiment

The experiment of the WinterSim 2026 paper uses an order-picking export from an
industrial partner's warehouse. The data is available from the authors on
request; reproducing Table 2 of the paper requires it. The recorded results of
the paper are in `../outputs/multirun/paper_results/`.

## Files

`reproduce_paper.py --real` reads both files from this folder.
`reproduce_paper.py` without `--real` reads them from `anonymized/`.

- `layout.csv`: the warehouse grid layout (in `anonymized/`).
- `orders.csv`: the order lines, one row per picked line, described below.

## `orders.csv`

The file is semicolon-separated with a header row. Decimal numbers use a decimal
comma. The loader (`grocery_retailer_loader.py`) reads these columns:

| column | content | format |
|---|---|---|
| `NEU_DATUM` | date of the line; only lines of 30.08.2024 are used | `dd.mm.yyyy` |
| `AUFTRAGSNR` | order number; all lines of an order belong to one customer | integer |
| `ARTIKELNR` | article number; the loader drops its last four digits, which in the export are a suffix | integer |
| `BEGINN_ZEIT`, `ENDE_ZEIT` | recorded start and end of the pick | `HH:MM:SS` |
| `PERS_NR` | picker of the line (used for recorded replay) | integer |
| `KUNDENNR` | customer (store); its latest `ENDE_ZEIT` of the day plus 15 minutes is the due date of its orders | integer |
| `MENGE_IST` | picked quantity | number |
| `GEWICHT_SOLL`, `VOLUMEN_KOLLI` | weight and volume of the line | decimal comma |
| `aisle`, `house`, `picklocation` | storage location of the article in the layout | integer |

The export also has `AUFTRAGSPOS`, `LHM_TYP`, `PALNR`, `warehouse`, `area` and
`place`; the loader does not read them.

`scripts/anonymize_data.py` turns an export in this format into a pseudonymised
copy in `anonymized/`. It replaces `ARTIKELNR`, `KUNDENNR`, `PERS_NR` and
`AUFTRAGSNR` with sequential integers. Such a copy runs, but its sequential article
numbers lose their identity when the loader drops the last four digits, so its
results do not reproduce the paper.
