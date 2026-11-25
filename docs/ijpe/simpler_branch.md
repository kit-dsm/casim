# A simpler IJPE branch: what it must contain

This replaces the first review (`port_to_submitted.md`, removed). That review made two errors.
It dismissed the fitted time model. It also treated the CASIM features developed since July
as architecture that the submitted model could do without. In fact those features fix most
of the submitted model's defects, and the validation in `docs/ijpe/validation_section.md`
cannot run without them. A port onto the submitted tag `ijpe-2026` would therefore have to
bring the new core with it, and the grocery scenario of that tag was deleted from the core in
S.4. The simpler branch should start from the frozen core `core-ijpe-base` and add a curated
set of the revision's changes, the time model and the validation pipeline. `main` stays the
record of the submission.

Read from the code, the git history and the working tree on 25 November 2026. Nothing was
rerun except the test suite (Section 2).

## 1. Recommendation

1. Secure what exists. Most of what produced the validation section is not in git (Section 2).
   Commit it, push the casim and ware_ops_algos branches, and tag the commit as the reference
   for the new branch.
2. Build the new branch from `core-ijpe-base` in both repositories. Port the core changes of
   Section 4 as about seven thematic commits, then the data pipeline, two scenarios reduced to
   the settings the paper uses, and the scripts of Section 3.
3. Acceptance: the fits, Table 1, Table S1 and Tables 2 and 3 of the validation section come out
   identical with the same seeds. All other baselines stay equal.
4. Then rerun Part II on the configuration the validation uses. The reported Part II and III
   runs used a different model (Section 2.3), so their numbers will change.

## 2. Where reproducibility stands now

### 2.1 The validation section is not in git

- `scripts/ijpe/order_holdout.py` (Table 1, Table S1, Figures X and S1) and
  `scripts/ijpe/throughput_check.py` (Tables 2 and 3, Figure Y) are untracked. So are
  `part2.py`, `departure_feasibility.py`, `final_results.py`, `historical_replay.py` and
  seven other scripts.
- Both depend on uncommitted changes:
  - in the core, `ProcessTruth.first_setup_per_shift` and `end_shift`, and the call from
    `Dispatch` at a shift end;
  - in the week source, `times.first_setup_per`, `roster.presence` and the break modes;
  - in the day source, `source.fit`;
  - in `fit_non_picking.py`, `--without-first-lines`, which writes the fits of the
    corrected variant.
- The last seven casim commits (C14 to C16 and the P4.1 policies) are not pushed.

### 2.2 A fresh clone cannot import the time model

The venv loads ware_ops_algos from `../ware_ops_algos-ijpe` (branch `codex/ijpe-revision`).
`pyproject.toml` names `../ware_ops_algos`, which is checked out on `codex/revision-scopes`.
`ClassPickTime` (`315f78f`), which `process_truth.py` imports, exists only locally. The README's
setup (clone `codex/ijpe-revision` of both repositories, `uv sync --locked`) therefore ends in
an import error.

### 2.3 Part II and III do not run on the validated model

| Setting | Validation section | Reported Part II and III runs |
|---|---|---|
| Roster | L: 21, 17, 16, 19, 15, 7 logins, 05:30 to 14:30 | 12, 13, 14, 16, 13, 4 pickers, which `scenario.yaml` itself calls "not time-consistent" |
| Breaks | two of 30 min (08:30, 11:30) | none |
| First setup | 215 s per picker-day (`first_setup_per: shift`) | once per resource per week, a verified bug (status, 24 November) |
| Fit | `non_picking/week.json` | the same |

Under L the validation shows CASIM finishing 22 to 286 minutes ahead of the record. Rerun at
L, Part II will show more spare capacity than reported. Reviewer 2's "spare capacity" question
then has to be answered from the new numbers, not from the frozen ones.

### 2.4 Smaller inconsistencies

- `throughput_check.py` calls P the primary roster in its docstring and L in `paper()`. The
  validation section uses L.
- `docs/ijpe` holds about 8,000 lines in 23 documents. Several describe superseded states,
  for example `current_state.md` (the anchored and chained replay of 18 November) and
  `credibility.md` (the P1.7 envelope that the validation section replaces).

### 2.5 Tests

`python -m pytest -q` on the current working tree: 211 passed, 18 failed, 4 skipped. The IJPE
tests all pass, including those that exercise the uncommitted changes. None of the 18 failures
says anything about the IJPE code:

- 13 component smoke tests fail because the CASOP instance data is not fetched here.
- 5 fail in `tests/test_cli_explanations.py`, an untracked test whose code is on the branch
  `wip/save-revision-scopes-cli`, not on this branch.

## 3. What the validation section needs

The chain from raw export to every table, with the change each step rests on.

| Step | Code | Where | Revision source |
|---|---|---|---|
| Raw export to cache | `scripts/ijpe/wms_export.py`, `convert.py` | script | P0 |
| Canonical tables (orders, lines, records, lists, layout) | `scripts/ijpe/canonical.py`, `casim.sources.grid_layout` | script, core | C10 |
| A recorded day as state, recorded tours, roster | `casim.sources.recorded.RecordedReplay` | core | P1.1 |
| Recorded pick locations, recorded tours as pick lists | `RecordedIA`, `RecordedTours`; recorded picking plan | casim components, ware_ops_algos R1.3 | P1.4 |
| Fit: line time per quantity class, order factor, setup, breaks; per held-out day and the week | `scripts/ijpe/fit_non_picking.py` | script | P1.5 |
| Realized times, the same for every policy of a seed; planners use the means | `ProcessTruth`, `EmpiricalProcessingTimes`, `drawn`; `ClassPickTime` | core, ware_ops_algos | C8, C16 |
| First setup on every picker-day | `first_setup_per_shift`, `Dispatch` | core | uncommitted |
| Breaks as absences between tours, in request order | `PickerDeparture(duration)`, `ResourceManager` | core | 4.14, C7 |
| Plan once, then each free picker takes the open tour due first | `PlanOnlyPolicy`, `PlannedRoutes`, `SchedulingCommitmentPolicy(per_resource)` | core | C9, C11 |
| One order stream for a day or the week, roster, due plan, times | `casim.sources.order_stream`, `scenarios/ijpe_week/source.py` | core, scenario | C10, C13 |
| Run outputs: picks, orders, service | `casim run`, `outputs/facts.py`, `service.py` | core | S.1, C4 |
| Run time of 720 held-out and 120 throughput runs | `travel: pick` | core | C12 |
| Table 1, S1, Figures X, S1 | `scripts/ijpe/order_holdout.py` | script | untracked |
| Tables 2, 3, Figure Y | `scripts/ijpe/throughput_check.py --paper` | script | untracked |

## 4. New CASIM features and what they are for

### 4.1 The core since the submission (in `core-ijpe-base`)

These are the CASIM paper's model as it now stands (`docs/concepts.md`). All of them belong in
the new branch. Each answers a review comment or fixes a defect of the submitted model.

| Feature | What it does | Fixes in the submitted model | Review comment |
|---|---|---|---|
| Plan as an object in `ware_ops_algos.planning` | Lifecycle, six commands, validation, invariants; the commands of a decision apply together or not at all | `ReORSPAdapter` cancelled tours in `transform_state`, on the live state, before a solution existed | Rev1: algorithmic mechanics |
| Decision properties with revision scope | `state_information`, `scope` (`freeze_from`, `frozen_accepts`), `precedence`, `change_penalty`, `start_times` | Replanning hard-wired into an adapter; no counterfactual policy configurable | Rev2: counterfactual policies, novelty |
| Commitment policies | `CommitAll`, `PlanOnly`, `Scheduling(n_jobs, per_resource)`, `Window` | Only CommitAll was used | Rev2: rolling n = 1, "tour to tour" |
| Derived resource state, presence and one `Dispatch` | `PickerArrival`, `PickerDeparture(duration)`; breaks and shift ends per picker, between tours; `PickerIdle` once (pull) | Global break flag cleared by the first picker; no shift end | Rev2: utilisation, realism |
| Planned and executed times | Queue projection, binding or forecast starts, setup counted once | Setup counted in the planned start and again at dispatch (`docs/validation.md`, defects) | Rev2: utilisation |
| Sources, `casim run`, checks | Source protocol, scenario structure, `casim check`, Hydra variants and sweeps | Hooks and hard-coded parameters in the runner | Reproducibility |
| Outputs | `facts/tours.csv`, `orders.csv`, `picks.csv`, `service.json`, `decisions.json`, trace digest, `--audit` | Makespan over six days, utilisation without setup, no decision log | Rev2: KPIs, selection, computation times |
| Verification and benchmarks | Invariant and resource checks, hand-derived cases, KPI recomputation; L1 CASOP equal on 415 pairs, L2 Henn, L3 OOBP | No benchmark | Rev1: benchmarks |
| Waiting, admission to running tours, positioning | Configured decisions | Not used by IJPE | none; part of the core |

### 4.2 The revision's core changes

| Change | Keep? | Why |
|---|---|---|
| C1 disruptions only change due dates and orders | yes | Part II; Rev2 counterfactuals |
| C2 affected orders, `service.json` per group | yes | Rev2 full KPIs |
| C3 decision log with candidates and solve times | yes | Rev2 selection, computation times |
| C4 `picks.csv`, service measures | yes | The holdout reads `picks.csv` |
| C6 one definition of revisable tours (ware_ops_algos) | yes | The submitted policy is correct only with it |
| C7 departures in request order | yes | Breaks and shift ends requested during a tour |
| C8, C16 process truth and processing-time model, `ClassPickTime` | yes | The time model |
| First setup per shift (uncommitted) | yes, as the default | Fixes the per-week bug; the validation uses it |
| C9 pull that routes once | yes | EDD pull, the validation's policy and Part II's reference |
| C10, C13 `order_stream` with rules in the scenario | yes | The week and the throughput check |
| C11 `per_resource` | yes | Idle pickers at a shift start |
| C12 `travel: pick` | yes, optional | Run time only; identical results |
| C14 availability counts kept tours only | yes | The re-plan-unstarted policy |
| `sources.recorded`, `sources.grid_layout` | yes | Day source and canonical tables |
| C15 committed times in `tours.csv` | already withdrawn | none |
| C5 dock fixes | not done, not needed | Departures computed from completions |

## 5. Defects of the submitted model, and where the new branch fixes them

For the response letter. Detail in the first review's findings, which still hold.

| Submitted defect | Fixed by |
|---|---|
| `TruckDisruption` cancels every unstarted tour due at or after 13:00 until the TE volume is reached (S1: all 72 Monday afternoon orders; S2: 50 orders, "two stores") | C1 and store-based lists (P2.1) |
| S2 configured with 120 TE, not 100 | P2.1 |
| S4 moves only the 20 orders due exactly Thursday 10:00 (about 32 TE), not 200 TU | P2.1 |
| No counterfactual policy configurable | Revision scope, commitment policies, C1, C6, C14 |
| Due dates at the end of the completion hour, feasible by construction | Synthetic dispatch plan (`departure_fallback.md`) |
| Makespan over six calendar days; utilisation without setup and with 106 instead of 95 picker-days | Outputs; validation Table 3 |
| "Average wait per affected order" is an average over due-time groups; the financial section multiplies it by 50 orders and 312 days | Part II measures; break-even per event (P4.7) |
| Global break flag; no shift end | Presence and `Dispatch` |
| Busy pickers planned as free when replanning; setup counted twice | Queue projection, setup once, C14 |
| Figure 8: in sample, without setup, start timestamps that are bookkeeping | Validation section |
| 82-order day called a Saturday (it is Friday 17 April); RORSP solver named wrongly; 70 % speed not applied | Text |

## 6. Not part of the simpler branch

Kept in git history and the reference tag, not carried over:

- **Physical-stream reconstruction:** `physical_streams.py`, `second_streams`, `workers`.
- **Workforce and operational-roster audit:** `workforce_audit.py`, `presence: groups`,
  `breaks: drawn`, `breaks: recorded`, `presence: recorded` in the week. Their conclusion
  enters the paper as a limitation: logins are not people.
- **Recorded-plan replay:** `historical_replay.py`, the chained and anchored diagnostics, and
  their variants (`recorded_presence`, `system_fifo`, `submitted`). The validation section
  states that the replay is not used.
- **Withdrawn or superseded analyses:** the policy search, `part2_corrected*`, `capacity_validation`,
  `credibility.py`, `current_state.py`, `causes.py`, `store_level.py`, `order_validation.py`,
  `order_time_validation.py`, `system_validation.py`, `first_setup_check.py`, `audit.py`.
- **Documents of past states:** reduced to the plan, the validation section and the results.

**Open decisions:**

- The order generator (G3) and the public data package: keep them if the paper still promises
  a release (the partner allows a generated week only).
- The departure-feasibility study (Part III): keep it if it stays in the paper. It needs only
  what Section 3 already brings, plus its script.

## 7. Building it

| Step | Content | Done when |
|---|---|---|
| 0 | Commit the in-flight work on `codex/ijpe-revision`, add the untracked scripts, push casim and ware_ops_algos (`315f78f`), tag `ijpe-validation-reference` | A fresh clone with the README's setup imports and runs the day scenario |
| 1 | Branch `ijpe-simple` from `core-ijpe-base` in both repositories | |
| 2 | Core in thematic commits: (a) C1 to C4; (b) C6, C14; (c) C7 and first setup per shift; (d) C8, C16, `ClassPickTime`; (e) C9, C11; (f) `grid_layout`, `recorded`, `order_stream`; (g) C12 | Each commit has its tests; all non-IJPE baselines equal |
| 3 | Data pipeline (`wms_export`, `convert`, `canonical`) | Canonical tables identical (checksums) |
| 4 | `scenarios/ijpe` reduced to the fitted day (the settings `fit_non_picking` and `order_holdout` use); `scenarios/ijpe_week` reduced to shift presence, a break list, first setup per shift, due plan, times, disruptions; policies `edd`, `submitted`, `append_only`, `no_reaction` (`rolling` optional) | `casim check --all` |
| 5 | `fit_non_picking.py`, `order_holdout.py`, `throughput_check.py`, `part2.py` | Fits byte-identical; Table 1, S1, 2, 3 identical with the same seeds |
| 6 | Rerun Part II (and Part III if kept) on roster L with breaks and first setup per day | New results replace `part2_final_results.md` |

**Decisions for you:**

- **Base.** Rebuild from `core-ijpe-base`, as recommended: a clean history, and the
  novelty table reads directly off the diff. The alternative is to prune the current branch:
  less work, but its history keeps the explorations.
- **Line pools.** Whether the first-line correction enters them (`validation_notes.md`): it
  changes the experiments.
- **Roster.** L as primary and P as sensitivity, as the validation section has it.
