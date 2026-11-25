# First-setup correction and the corrected system-level throughput check (24 November 2026)

Nothing is committed. CASIM's default behaviour and the reported Part II and Part III
results are unchanged; the correction is an explicit option.

## 1. Implementation audit: first setup

| Item | Finding |
|---|---|
| Intended semantics | A picker's first tour of each working day takes the fixed first setup (215 s); later tours take a draw from the setup pool. |
| What happened | `ProcessTruth.setup` serves one sequence per picker identity: the first entry is 215 s, then pool draws. With `roster.picker_ids: per_week` (the default) the same identities work every day, so only the first day's first tour got 215 s. Every later day's first tour took the next pool draw (EDD base, seed 0: 7 % of later picker-days at 215 s, mean 291 s, max 3,637 s). |
| Cause | `scenarios/ijpe_week/source.py` (default `picker_ids: per_week`) together with `src/casim/domain_objects/process_truth.py` (`drawn`: one setup stream per resource). |
| Part II / Part III affected? | **Yes**, both: `part2.py` and `departure_feasibility.py` use the default `per_week` roster. |
| Correction | A shift end (a departure without return, `Dispatch`, `src/casim/events/operational_events.py`) calls `ProcessTruth.end_shift`. With `first_setup_per_shift` the picker's next setup is then `first_setup_s`, and the pool draw it would have taken moves to the next setup, so every other draw is unchanged. Selected per scenario by `source.times.first_setup_per: shift`; the default `identity` reproduces the reported runs. |
| Regression tests | `tests/verification/test_process_truth.py::test_first_setup_per_shift_restarts_after_a_shift_end_and_keeps_the_draws` (unit test: shift ends, draws kept, no shift end before the first setup); `tests/test_ijpe_week_source.py::test_every_picker_day_starts_with_the_first_setup_when_set_per_shift[per_week, per_day]` (a whole two-day run with reused and with per-day identities). All pass. The full suite has 19 failures, all of them `test_component_smoke` instances whose data file `scenarios/casop_static/data/instances/HennWaescherUniform/...` is missing from this checkout, unrelated to the change. |
| Default still reproduces | Rerunning Part II EDD base, seed 0, with the default gives the reported trace digest exactly. |
| Results requiring update | Part II: magnitudes shift slightly, conclusions unchanged (below). Part III: the 11:00 on-time share moves, so the departure threshold should be re-estimated with the correction before it is reported. |

### Paired impact (identical demand, policies, seeds and line draws)

Part II, seeds 0–4, means (original → corrected):

| Cell | Policy | Late orders | Tardiness h | Carried over | Affected on time |
|---|---|---:|---:|---:|---:|
| Base | EDD | 1.2 → 0.6 | 17.2 → 8.7 | 1.2 → 0.6 | |
| Base | SUB | 31.4 → 32.8 | 372 → 411 | 23.6 → 26.2 | |
| S2 V5 | EDD | 21.0 → 20.2 | 25.8 → 16.7 | 1.2 → 0.6 | 0.42 → 0.42 |
| S2 V5 | SUB | 53.4 → 49.6 | 380 → 385 | 23.4 → 24.0 | 0.45 → 0.51 |

SUB − EDD keeps its sign in 5 of 5 seeds for late orders and tardiness, in the base and in S2.
The disruption-level differences (affected on time, ΔJ) are small and of mixed sign under both
versions, as before.

Part III, realistic volume, departure 11:00, seeds 0–9: on time 7/10 → 9/10, mean readiness
10:22 → 10:21. The readiness hardly moves, but at this threshold a few minutes decide; the
reported p = 0.625 (40 seeds) is therefore not robust to the correction.

## 2. Workforce and availability interpretations

| Source | What it is |
|---|---|
| Observed (WMS export) | Per line: login, order, quantity, `ENDE_ZEIT` (completion). `BEGINN_ZEIT` repeats the previous completion. 1,414 orders in aisles 1–8 by 95 login-days. |
| Observed | 11 further login-days with 920 records, all in aisle 10 (record span 10.6 h). |
| Observed | The 95 zone logins also hold 1,386 records outside the modelled orders: 616 aisle-10 lines, orders of several logins and lines without a pick node (record span 18.7 h). |
| Partner information | Login-days per day 25, 17, 19, 20, 18, 7 (106); shift 05:30–14:30; two 30-minute breaks (no clock times given). |
| Inferred from WMS activity | Arrival groups: each login's first line less 215 s, rounded down to the quarter hour (first activity, not arrival). Silence-derived break spells. Which login-days count as zone workers. |
| Not observed | Actual arrival and leaving times, break times, people per login, time spent on aisle 10 or other tasks. |

Rosters used (all with two 30-minute breaks at 08:30 and 11:30; the clock times are an
assumption):

- **P (primary)**: the partner's 25/17/19/20/18/7, all present 05:30–14:30. It treats the 11
  aisle-10 login-days as available for aisles 1–8.
- **L**: the 95 zone login-days, 21/17/16/19/15/7, present 05:30–14:30.
- **LG**: L with the first-activity arrival groups.

In all three, the zone logins' time on records outside the model (aisle 10 and other orders)
is available for aisles 1–8. None of the three is ground truth.

## 3. Corrected throughput check

Each day is simulated on its own from an empty warehouse: that day's recorded orders and
quantities, EDD pull (a stated simulation policy, not the retailer's scheduling), the
corrected first setup, specifications A and B unrefitted, and seeds 0–9 paired. The reference
is each order's last `ENDE_ZEIT`. The figures are `docs/ijpe/figures/throughput_check.png` (P)
and `throughput_check_rosters.png` (P, L, LG). The script is `scripts/ijpe/throughput_check.py`.

Share of the day's orders completed (WMS | P-A | P-B), and the time at which 50 % of orders
are done, minus the WMS (P-A, minutes):

| Day | 10:00 | 12:00 | 14:30 | Unfinished at 14:30, P-A (max) | t50 − WMS, P-A |
|---|---|---|---|---:|---:|
| Sat | 0.51 \| 0.98 \| 1.00 | 0.90 \| 1 \| 1 | 1 \| 1 \| 1 | 0 | −149 |
| Mon | 0.48 \| 0.67 \| 0.80 | 0.72 \| 0.95 \| 1 | 1 \| 1 \| 1 | 0 | −108 |
| Tue | 0.45 \| 0.60 \| 0.69 | 0.70 \| 0.89 \| 1 | 1 \| 1 \| 1 | 0 | −92 |
| Wed | 0.45 \| 0.56 \| 0.61 | 0.73 \| 0.80 \| 0.89 | 1 \| 1.00 \| 1 | 0.7 (2) | −54 |
| Thu | 0.44 \| 0.61 \| 0.70 | 0.70 \| 0.87 \| 1 | 1 \| 1 \| 1 | 0 | −84 |
| Fri | 0.10 \| 0.95 \| 1.00 | 0.44 \| 1 \| 1 | 1 \| 1 \| 1 | 0 | −286 |

Sensitivity (A, unfinished at 14:30, mean over seeds): L leaves 1.5 / 4.1 / 1.7 orders on
Tuesday, Wednesday and Thursday and none on the other days. LG leaves 5.1 / 21.9 / 26.6 on
Tuesday to Thursday and 0–0.1 on the other days. Under B every roster finishes all orders
except LG on Wednesday (0.8).

The mean absolute difference between simulated and recorded completion per order is 110–300
minutes in every configuration. Order-level timing is not reproduced, as expected: EDD is not
the historical sequence.

## 4. Interpretation

- **Observations:** every order of each day was completed by 14:30 (Saturday's last at
  12:23). The WMS completes about 45 % of orders by 10:00 and about 71 % by 12:00 on Monday
  to Thursday, and 10 % and 44 % on Friday.
- **Simulation under partner information (P):** the recorded workload is completed within the
  shift on all six days under both A and B, which agrees with the record. The simulated pace
  is faster than the recorded pace on every day. Half the orders are done 54 to 149 minutes
  earlier on Monday to Thursday and Saturday, and 286 minutes earlier on Friday.
- **What the gap does and does not show:**
  - The pace gap does not identify its cause. Lower effective availability than the partner
    roster implies would produce it: later arrivals, aisle-10 or other work under the same
    logins, longer breaks. A different release or sequencing pattern in reality would too.
    None of these is observed.
  - Adding inferred first-activity arrivals (LG) brings Tuesday to Thursday close to the
    record. But those arrivals are WMS activity, not verified availability, and Saturday,
    Monday and Friday stay ahead.
  - The curves do not show that A is too slow, that B is right, or that the workload lies
    between them. B removes long samples without accounting for that historical time
    elsewhere.

## 5. Implications for the revision

**Supported claims (Reviewer 2, system-level validation):**

1. The model's internal accounting has been verified, and a first-setup error was found and
   corrected with regression tests.
2. Each historical day's recorded workload (orders and quantities unchanged) is completed
   within the 05:30–14:30 shift under the partner-reported staffing and breaks, with both
   execution-time specifications. This agrees with the record.
3. Under that staffing, the simulated system is faster than the recorded pace. The data
   cannot tell whether the cause is unrecorded availability (arrivals, other work, breaks) or
   the execution times, because the export records logins and completions, not people or
   presence.

**Unsupported claims:** reproduction of the WMS trace or of order-level completion times; a
validated arrival profile or break schedule; a validated split of long silent gaps into work
and non-work; any statement that A or B is the correct workload.

**Part II:**
- The first-setup correction changes magnitudes slightly, not the findings.
- Part II's capacity shortage rests on its roster: the record's picker-hours / 9 h (12, 13,
  14, 16, 13, 4 pickers), all present 05:30–14:30, no breaks. Under the partner's staffing,
  every day's work fits comfortably.
- The size of the Part II policy differences, which come mostly from carry-over, is therefore
  conditional on the staffing assumption and must be stated as such.

**Part III:** the departure threshold must be re-estimated with the corrected first setup
before it is reported (the 11:00 cell moves from 7/10 to 9/10 on 10 seeds).
