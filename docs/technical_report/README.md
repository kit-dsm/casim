# CASIM stochastic information and active-tour report

**Current draft:** `casim_stochastic_extension.tex` and `casim_stochastic_extension_report.pdf`.

The report studies how CASIM was extended, rather than making a waiting-policy paper the organizing subject. It follows the presentation pattern of the local CROSSStacks paper: explain the existing simulator and event loop, describe each modification and its purpose, specify the study inputs, report measured outcomes, and discuss what those outcomes do not establish. Its introduction, methods, results, and discussion were revised against [MIT's *A Guide to Scientific Writing*](https://ocw.mit.edu/courses/20-109-laboratory-fundamentals-in-biological-engineering-fall-2007/001eb8f8328b250cf037dce1af6c2c0d_sci_writing_guid.pdf): state the contribution early, align methods with results, and separate observations from interpretation.

## Sources

`extract_sources.py` creates page-separated, searchable Markdown in `source_text/` from the five PDFs below. `source_text/colleague_notes.md` copies the local notes. Use the PDFs for equations and figures because automated text extraction does not preserve their layout.

| Searchable text | Original |
| --- | --- |
| `source_text/casim_paper.md` | `../research/casim_paper/wsc26_triggers_and_conditions_publication-5.pdf` |
| `source_text/casop.md` | `../research/casop/CASOP_Paper.pdf` |
| `source_text/crossstacks.md` | `../research/crossstacks/CROSSStacks_A_Dataset_and_a_Simulative_Study_of_Storage_Allocation_Strategies_for_Cross-Docking_Block-Stacking_Warehouses.pdf` |
| `source_text/walk_or_wait.md` | `../research/walk_or_wait/Walk_or_Wait_orig_with_els_tex.pdf` |
| `source_text/stochastic_waiting_notes.md` | `../research/stochastic_waiting/Stochastic_Dynamic_Routing_Heuristic.pdf` |
| `source_text/colleague_notes.md` | `../research/collegue_notes/notes.md` |

Regenerate text with the bundled or any other Python environment containing `pypdf`: `python extract_sources.py`. Build the report with `tectonic casim_stochastic_extension.tex`. The current PDF was rendered and each page inspected.

## Evidence and scope

The [experiment record](experiments/RESULTS.md) gives the exact Hydra commands, instance parameters, measured values, and locations of run outputs. The studies keep the existing CASIM scenario configuration and build–reset–run–decide–step–report loop. Seven existing contract checks were also run. No stochastic numerical validation was repeated.

The report supports an architectural claim: planner-known forecast data can be separated from realized arrivals, waiting is selected as a configured stage, and proposed active-tour changes can be checked against operational state before CASIM commits them. It does **not** establish numerical parity with *Walking vs. Waiting*, validate the analytical optimum, or implement the unpublished method's online second-phase completion-time comparison. Those are explicit future studies.

The earlier `waiting_and_intervention.tex` and `waiting_and_intervention_report.pdf` drafts have been removed. Two older PDFs, `waiting_and_intervention.pdf` and `casim_stochastic_extension.pdf`, remain open in another process and cannot currently be removed or replaced. Both are obsolete; use `casim_stochastic_extension_report.pdf`.
