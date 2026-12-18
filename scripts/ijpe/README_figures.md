# IJPE figures

From the repository root:

```powershell
uv run --extra viz python -m scripts.ijpe.generate_ijpe_figures --output-dir `
    scenarios/ijpe/outputs/report/figures
```

This writes `fig_graph.pdf`, `execution_time_heldout.pdf`, `system_level.pdf` and
`figure_manifest.json`. Inputs are `scenarios/ijpe/data/canonical/{layout,lines,orders}.csv`,
the WMS cache `scenarios/ijpe/data/cache/OP_Daten_KW16_2026.parquet`, the
`holdout` and `throughput` runs in `scenarios/ijpe/outputs/` and
`scenarios/ijpe/outputs/report/throughput.csv`. Held-out orders, prediction
intervals, staffing and WMS completion times come from `scripts/ijpe/report.py`,
the style from `scripts/ijpe/ijpe_figure_style.py`.

Figure 3 shows the first tour (by ID) of the Saturday L throughput run, seed 0,
with 8 to 20 picks in exactly two aisles, routed with the U-shape on the layout
graph; its distance equals the recorded tour distance. Figure 5 uses the 40
replications per day of the held-out fit, Figure 6 ten replications per day and
staffing level; its L band spans minimum to maximum over 05:30 to 20:00.

Figures 1, 2 and 4 come from `scripts/ijpe/generate_ijpe_diagrams.py`.
