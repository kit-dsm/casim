"""The IJPE case (scenarios/ijpe/README.md): data, fit, generator, report and the data audit.

- ``data``: the WMS export as canonical tables and the disruption selections;
- ``fit``: the fitted time model (breaks, tour setup, line time);
- ``generator``: the order generator (and Scenario 3's new store order);
- ``report``: every table and figure from the outputs of ``scenarios/ijpe``'s sweeps;
- ``audit``: the data audit, what the export contains;
- ``wms_export``: the reader of the workbook, used by the others.

They read the confidential data and write aggregates only: tables to
``scenarios/ijpe/outputs/`` (ignored by git), figures to its ``report/figures/``.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = ROOT / "scenarios" / "ijpe"
DATA = SCENARIO / "data"
EXPORT = DATA / "wms_export_kw16.xlsx"
CACHE = DATA / "cache"
CANONICAL = DATA / "canonical"
OUTPUTS = SCENARIO / "outputs"
FIGURES = OUTPUTS / "report" / "figures"
STUDY_DAYS = ("2026-04-11", "2026-04-13", "2026-04-14", "2026-04-15",
              "2026-04-16", "2026-04-17")
