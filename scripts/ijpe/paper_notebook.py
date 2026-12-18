"""Build the reporting-only IJPE notebook from saved paper exports.

Run nominal_capacity and paper_exports first. This script does not invoke a
simulation or report.
"""

import json
import shutil
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from scripts.ijpe import DATA


NOTEBOOK = DATA / "notebooks" / "paper_results.ipynb"
DIAGNOSTICS = DATA / "notebooks" / "paper_diagnostics.ipynb"


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    if NOTEBOOK.exists() and not DIAGNOSTICS.exists():
        shutil.copyfile(NOTEBOOK, DIAGNOSTICS)
    cells = [
        cell("markdown", "# IJPE paper results\n\n"
             "Saved runs only. Run `python -m scripts.ijpe.nominal_capacity`, then "
             "`python -m scripts.ijpe.paper_exports` to refresh the CSV and vector PDF "
             "exports. The notebook reads them without running a sweep. "
             "`paper_diagnostics.ipynb` retains the earlier detailed checks locally.\n"),
        cell("code", "from pathlib import Path\n"
             "import pandas as pd\n"
             "from IPython.display import display\n"
             "from scripts.ijpe import OUTPUTS\n"
             "PAPER = OUTPUTS / 'report' / 'paper'\n"
             "REPORT = OUTPUTS / 'report'\n"
             "def show(name):\n"
             "    frame = pd.read_csv(PAPER / name)\n"
             "    display(frame)\n"
             "    return frame\n"
             "index = pd.read_csv(PAPER / 'paper_index.csv')\n"
             "display(index[['artifact', 'evidence_csv', 'filters', 'source', 'seed_ids', 'unit']])\n"),
        cell("markdown", "## Input construction\n\n"
             "The source and configuration hashes are in `provenance.json`. "
             "The current selection uses a 17% nominal allocation and a full-volume stress case.\n"),
        cell("code", "import json\n"
             "provenance = json.loads((PAPER / 'provenance.json').read_text())\n"
             "display({key: provenance[key] for key in "
             "('source_revision', 'source_file_sha256', 'seed_ids')})\n"),
        cell("markdown", "## Processing-time and throughput validation\n\n"
             "Held-out intervals run from first to last pick confirmation. They exclude "
             "the rest of the tour. There are 40 replications per held-out day.\n"),
        cell("code", "cohort = show('paper_holdout_cohort.csv')\n"
             "assert cohort.loc[cohort.day.eq('all'), 'eligible'].item() == 686\n"
             "show('paper_holdout_gap_strata.csv')\n"
             "show('paper_throughput.csv')\n"),
        cell("markdown", "Held-out pooled distribution: "
             "[vector PDF](../../outputs/report/figures/execution_time_heldout.pdf). "
             "Six-panel throughput figure: "
             "[vector PDF](../../outputs/report/figures/system_level.pdf).\n"),
        cell("markdown", "## Baseline and policy comparison\n\n"
             "`handed_over` means open at the end of the due day with a deadline "
             "after the modeled shift. It is not a simulated late-shift completion or "
             "next-day carryover. Tardiness is capped at the shift end. "
             "Nominal S1–S4 policy figure: "
             "[vector PDF](../../outputs/report/paper/policy_nominal.pdf).\n"),
        cell("code", "show('paper_baseline.csv')\n"
             "show('paper_policy_summary.csv')\n"
             "show('paper_policy_collateral_summary.csv')\n"
             "show('paper_s4_collateral_contrast_summary.csv')\n"
             "show('paper_policy_contrasts.csv')\n"
             "show('paper_s2_sensitivity.csv')\n"
             "show('paper_s2_combined_paired_summary.csv')\n"),
        cell("markdown", "Full-shift collateral lateness includes deadlines through 14:30. "
             "The 15:30 group appears in handover, not lateness. Gross made-late and "
             "made-on-time counts are available for the main cells. Seed-level exports "
             "retain each policy's matched undisrupted comparison and the direct S2 pair.\n"),
        cell("markdown", "## Mechanisms: paired S3 and deterministic/frozen controls\n\n"
             "S3 paired completion figure: "
             "[vector PDF](../../outputs/report/paper/paper_s3_completion.pdf). "
             "Deterministic controls represent one run per cell.\n"),
        cell("code", "s3 = show('paper_s3_trace.csv')\n"
             "assert len(s3) == 50 and set(s3.seed) == set(range(50))\n"
             "assert ((s3.EDD_pull_duration_min - "
             "s3.Replanning_duration_min).abs() < 1 / 60).all()\n"
             "show('paper_frozen_main.csv')\n"
             "show('paper_frozen_appendix.csv')\n"),
        cell("markdown", "## Departure assessment\n\n"
             "The 90% requirement is illustrative. Candidate readiness uses the same saved "
             "stochastic trace only within the priority-equivalent domain. "
             "[Vector PDF](../../outputs/report/paper/paper_departure_readiness.pdf).\n"),
        cell("code", "show('paper_departure_summary.csv')\n"
             "show('paper_departure_capacity.csv')\n"
             "print('Seed-level nominal 09:30 capacity and readiness:')\n"
             "print(PAPER / 'paper_departure_capacity_seed.csv')\n"),
        cell("markdown", "## Appendix and diagnostics\n\n"
             "The deterministic EDD completion benchmark is not implemented. "
             "`benchmark_status.md` explains the replay-state and validation limit. "
             "The nominal capacity check uses fitted planning means and a coarse "
             "active-activity residual. Historical capacity values using later realized "
             "durations are retained under `legacy` filenames for audit only.\n"),
        cell("code", "f0 = pd.read_csv(REPORT / 'rolling_f0_check.csv')\n"
             "assert f0.orders_identical.all() and f0.tours_identical.all()\n"
             "sensitivity = pd.read_csv(PAPER / 'paper_s2_sensitivity_seed.csv')\n"
             "assert sensitivity.groupby(['setting', 'volume', 'seed'])"
             ".affected_set_hash.nunique().eq(1).all()\n"
             "display(index[['artifact', 'evidence_csv', 'columns', 'filters', 'source', 'unit']])\n"),
    ]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"},
                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")


def execute():
    """Execute reporting cells against saved CSVs and retain readable text output."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    count = 0
    for entry in notebook["cells"]:
        if entry["cell_type"] != "code":
            continue
        count += 1
        output = StringIO()
        with redirect_stdout(output):
            exec("".join(entry["source"]), namespace)
        entry["execution_count"] = count
        entry["outputs"] = [{"output_type": "stream", "name": "stdout",
                             "text": output.getvalue().splitlines(True)}]
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    build()
    execute()
