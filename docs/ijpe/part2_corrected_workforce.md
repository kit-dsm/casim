# Part II under corrected workforce and first-setup assumptions (24 November 2026)

Nothing is committed. The original Part II outputs (`scenarios/ijpe_week/outputs/part2`) and
CASIM's defaults are unchanged. Corrected runs:
`scenarios/ijpe_week/outputs/part2_corrected/{L,P}` (script
`scripts/ijpe/part2_corrected.py`, report `report.txt`, tables `compare_*.csv`).

## A. Configuration audit

| Item | Reported Part II (440 main + 240 sensitivity runs) | Evidence |
|---|---|---|
| Pickers per day | 12, 13, 14, 16, 13, 4 | `scenarios/ijpe_week/scenario.yaml` `source.roster.pickers`, default; `scripts/ijpe/part2.py` sets no roster |
| Origin | The record's picker-hours (first to last line per login) per day divided by the 9-hour shift | yaml comment; `docs/ijpe/status.md` (2026-11-21, "Staffing") |
| Why selected | With every login on the full shift the week ran 259 orders ahead of the WMS by 10:00. The picker-hours roster matched the WMS's lines by 08:00–14:00 (1.06 / 0.99 / 1.06). It was chosen to match recorded throughput, not as an operational roster. | `docs/ijpe/status.md` lines 772–776, `docs/ijpe/departure_fallback.md` |
| Ever justified as the operational roster? | No. The README calls it "not time-consistent" (it turns about 110 h of breaks into work). The workforce audit lists it as configuration A, "historical, not time-consistent". `final_results.md` lists it under "Assumed … staffing level not identified". The Part II report calls it "the recorded roster". | `scenarios/ijpe_week/README.md` l. 26–30; `docs/ijpe/workforce_availability_audit.md` l. 340; `docs/ijpe/final_results.md` l. 63; `docs/ijpe/part2_final_results.md` l. 37 |
| Shift | 05:30–14:30 every day, everyone present the whole shift | yaml `roster.shift`, default `presence: shift` |
| Breaks | None (`roster.breaks: []`). Removed on 21 November because subtracting fixed breaks from picker-hours counted them twice. | yaml; `docs/ijpe/status.md` "The week's roster counted breaks twice" |
| Picker identities | `picker_ids: per_week` (default): the same resources every day | `scenarios/ijpe_week/source.py` |
| First setup | 215 s once per identity over the week; later days' first tours drew from the setup pool | `src/casim/domain_objects/process_truth.py` (`drawn`) |
| Baseline vs disruptions | Identical roster and breaks in every cell | `part2.overrides` adds only the scenario variants |
| Nominal vs stress volume | Same staffing; V5 only adds orders. The staffing sensitivity `staff-2` removes 2 pickers per day. | `part2.SCENARIOS`, `part2.SENSITIVITY` |
| Results that depend on it | All Part II tables and figures (`part2_final_results.md`, `part2_manuscript_section.md`, `final_results.md` Part II, `figures/final_part2*`, `part2_*`, `final_sensitivity*`) and Part III (same scenario) | |

**Corrected configuration (primary, L):**
- Pickers: 21, 17, 16, 19, 15, 7, the 95 login-days observed working in aisles 1–8, the modelled scope.
- Shift: the partner's 05:30–14:30.
- Breaks: the partner's two 30-minute breaks (`source.roster.breaks=[['08:30','09:00'],['11:30','12:00']]`). Their clock times are an assumption; the partner confirmed number and length only.
- First setup: `+source.times.first_setup_per=shift`.
- Unchanged: identities `per_week`, scenarios, volumes, demand, due dates, policies, seeds and process-time draws.

**Availability scenario (P):** as L with 25, 17, 19, 20, 18, 7 login-days.

**First-setup verification (all corrected runs):**
- Picker-days with a tour: 31,350 (L) and 15,900 (P).
- First tours at 215 s: 31,350 and 15,900.
- Setups at 215 s in total: the same counts. 215 s never occurs in the pool, so no break and no later tour resets the first setup.
- Later setups are pool draws, in the original stream order.

**Why L is primary.**
- The model covers aisles 1–8 only.
- The 11 further partner login-days have 920 records, all in aisle 10, and none in aisles 1–8. Counting them as zone capacity (P) contradicts the observation.

**Limits L does not remove.**
- The 95 zone logins also hold 1,386 records outside the modelled orders (616 aisle-10 lines, orders of several logins, lines without a pick node; 18.7 h of record span). L counts that time as available in the zone.
- Logins are not verified persons, and arrival and leaving times are not observed. L therefore assumes the whole shift for each login-day.
- Effective zone capacity is not uniquely identified. L and P are labelled availability assumptions, not bounds on physical capacity.
- Arrival groups and silence-derived breaks are not used.

## B. Corrected main experiment (L, nominal volume V1 and stress volume V5, seeds 0–9)

Policies: EDD pull; re-plan unstarted (SUB, the submitted push policy); no reaction (NOR).
Effects are paired with the undisturbed run of the same policy and seed, as in `part2.py`.
Entries are original → L.

**Undisturbed week:**

| Policy | Orders unfinished at 14:30 of their day (week) | Carried to a later day | Tardiness h (all orders) |
|---|---:|---:|---:|
| EDD | 25.6 → 7.0 | 5.5 → 0.0 | 79.5 → 0.0 |
| SUB / NOR (identical without disruption) | 59.5 → 14.3 | 33.1 → 3.1 | 491 → 45 |

**Affected orders on time, by scenario:**

| Cell | EDD | SUB | NOR |
|---|---|---|---|
| S1 V1 | 0.98 → 0.98 | 0.97 → 0.98 | 0.13 → 0.62 |
| S2 V1 | 0.94 → 0.94 | 0.74 → 0.90 | 0.22 → 0.82 |
| S3 V1 | 1.00 → 0.70 | 0.80 → 0.80 | 0.00 → 0.70 |
| S4 V1 | 1.00 → 1.00 | 1.00 → 1.00 | 0.00 → 0.15 |
| S2+S4 V1 | 0.99 → 0.98 | 0.98 → 0.98 | 0.06 → 0.33 |
| S1 V5 | 0.91 → 0.90 | 0.83 → 0.90 | 0.11 → 0.41 |
| S2 V5 | 0.46 → 0.61 | 0.46 → 0.61 | 0.16 → 0.53 |
| S3 V5 | 0.90 → 0.20 | 0.30 → 0.20 | 0.00 → 0.10 |
| S4 V5 | 0.99 → 1.00 | 0.93 → 0.97 | 0.00 → 0.07 |
| S2+S4 V5 | 0.87 → 0.97 | 0.83 → 0.94 | 0.05 → 0.32 |

S3 is a single urgent order injected on Wednesday at 08:30. Under L it arrives exactly at the
assumed 08:30 break, so its outcome is driven by the assumed break clock time (lateness per
seed, EDD, V5: −2 to +53 min under L; −38 to +29 min originally). It is not evidence about
policies.

**Policy differences (paired by seed, L):**

1. **Reacting vs no reaction (NOR − EDD, affected on time):**
   - Under L the gap shrinks from −0.72 to −0.12 at S2 V1 (NOR worse in 5 of 10 seeds, better in 2) and from −0.30 to −0.08 at S2 V5.
   - It stays large wherever orders are moved or deadlines advance across the morning: S1 (−0.37 V1, −0.49 V5), S4 (−0.85, −0.93) and S2+S4 (−0.65, −0.65). There NOR is worse in 10 of 10 seeds.
   - Tardiness change inside the envelope (ΔJ, NOR − EDD) falls by about 75–95 % but remains positive in every seed for S1, S4 and S2+S4.
2. **Re-plan unstarted vs EDD (SUB − EDD):**
   - Affected on time: −0.04 to +0.10, mixed signs, at nominal volume. At stress volume: −0.03 in S2+S4 and −0.02 in S4, SUB lower in 9 of 10 seeds.
   - ΔJ: SUB ≥ EDD in most cells (S2 V5 +56 min, 8 of 10 seeds; S4 V5 +42 min, 9 of 10; S2+S4 V5 +70 min, 8 of 10).
   - In the undisturbed week the push plan leaves 14 orders unfinished at 14:30 and 3 carried, against 7 and 0 for EDD.
   - SUB never improves on EDD; the original finding holds.
3. **Nominal vs stress volume:**
   - At V1 the corrected roster absorbs S1, S2, S3 and S4 under EDD and SUB (affected on time 0.90–1.00, except S3 above).
   - At V5, S2 still leaves 39 % of its affected orders late under EDD and SUB alike. S4 and S2+S4 at V5 carry about 37 orders to later days under every policy: a capacity effect of the added volume, not of the policy.

## C. Robustness: availability scenario P (25/17/19/20/18/7)

Cells: base, S2 V1, S2 V5, S4 V5, S2+S4 V5. Same seeds.
- **Undisturbed week:** EDD 0.8 orders unfinished at 14:30, no carry-over. SUB/NOR 1.2 unfinished, no carry-over.
- **S2:** the request comes too late for part of the work. At V1, 1.7 of the 5 affected orders, and at V5, 8.4 of the 34, are already complete at 09:30. Affected on time EDD / SUB / NOR: 0.98 / 1.00 / 0.96 at V1, 0.93 / 0.91 / 0.87 at V5.
- **S4 and S2+S4 at V5:** NOR stays far behind, affected on time 0.08 and 0.37 against 0.98–1.00 for EDD and SUB. SUB − EDD in ΔJ is +27 min, 9 of 10 seeds.
- **Conclusion:** the ranking is unchanged. Reacting beats no reaction wherever moved orders or earlier deadlines meet queued work, and SUB is never better than EDD. The size of the S2 effect depends on the availability assumption.

## D. Revision impact

| Item | Status |
|---|---|
| Part II roster description ("recorded roster, 12…4 pickers") | Must be replaced by L, with the partner's shift and breaks; P as an availability scenario. |
| All Part II tables and figures (`part2_final_results.md` §3–5, `final_results.md` Part II, `figures/final_part2*`, `part2_combined*`, `part2_policies*`) | Must be regenerated from L (data in `part2_corrected/L`). APP and the rolling grid were not rerun; APP behaves like NOR without disruption and should be rerun only if it stays in the paper. |
| Sensitivity figure (`final_sensitivity*`, `staff-2`, speed ±10 %, line ±10 %, no staging) | Not rerun; must be redone under L or dropped. `staff-2` (minus 2 pickers) has no operational basis. |
| Claim 1, "whether the area reacts matters most" | Holds for S1, S4, S2+S4 at both volumes (10 of 10 seeds) under L and P. The effect is much smaller than reported. For S2 at nominal volume it is small and not consistent across seeds. |
| Claim 2, "size of the disruption decides, not the policy" | Holds. At V1 the corrected roster absorbs single disruptions. The S2 severe case remains capacity-bound: 0.61 on time under EDD and SUB, not 0.46. |
| Claim 3, "re-planning unstarted gives no advantage over EDD pull" | Holds under L and P (paired, 10 seeds). |
| Claim 4, "S4 mitigates S2 but moves lateness to Wednesday" | Must be recomputed (`part2.combined`) from the L data before reuse. |
| Numbers 46 %, 13 picker-hours, "19.1 picker-hours against 13 available", and similar | Invalid. They are tied to the old roster. |
| S3 | Its result depends on the assumed 08:30 break time. Report it only with that caveat, or drop it. |
| Validation statements | Only the qualified throughput plausibility check (`first_setup_and_throughput.md`) may be cited. No claim of operational validation. |
| Part III | Built on the old roster and first setup. Drop it from the revision; it is optional, and redoing it is not needed for the reviewers. |

### Regenerated tables and figures (roster L; P where its cells exist)

Produced by `scripts/ijpe/part2_corrected_figures.py`, which reuses the analysis code of
`part2.py` and `final_results.py` unchanged. Policies: EDD, SUB and NOR only.

- **Tables** (`scenarios/ijpe_week/outputs/part2_corrected/L/final/`, same columns as
  `outputs/final/`): `part2_cells.csv` and `part2_effects.csv`. The contrasts with 95 %
  intervals are `react_EDD` (EDD − NOR), `react_SUB` (SUB − NOR) and `replan` (SUB − EDD).
- **Supporting files:** `baselines.csv`, `absolute.csv`, `combined.csv` and `sequences.csv`
  in `part2_corrected/L/`. P's own `final/` tables cover its five cells.
- **Figures** (`docs/ijpe/figures/corrected/`):
  - `final_part2_L` replaces `final_part2`: nominal volume, affected orders on time, mean
    and 95 % interval;
  - `part2_policies_L` and `part2_policies_P` replace `part2_policies`;
  - `part2_combined_L` replaces `part2_combined`.
- **Not regenerated** (not rerun): `part2_sensitivity` and `final_sensitivity`. The P4.5
  sensitivities were not run under L.

Key contrasts under L (percentage points of affected orders on time, mean [95 % interval],
10 seeds):

| Cell | EDD − NOR | SUB − EDD |
|---|---|---|
| S1 nominal | +36.7 [+25.7, +47.6] | 0.0 |
| S1 severe | +48.7 [+43.8, +53.5] | −0.4 [−2.5, +1.6] |
| S2 nominal | +12.0 [−6.1, +30.1] | −4.0 [−15.3, +7.3] |
| S2 severe | +8.2 [−0.2, +16.6] | −0.3 [−6.8, +6.2] |
| S4 nominal | +85.0 [+79.5, +90.5] | 0.0 |
| S4 severe | +92.9 [+90.9, +95.0] | −2.5 [−3.7, −1.3] |
| S2+S4 nominal | +65.3 [+58.3, +72.3] | 0.0 [−2.8, +2.8] |
| S2+S4 severe | +65.2 [+62.8, +67.6] | −3.0 [−5.5, −0.6] |

For S2, reacting does not differ significantly from no reaction at either volume.

**Claim 4, recomputed** (`combined.csv`, severe volume; tardiness inside the envelope in h,
EDD / SUB):
- S2 alone: Thursday 4.5 / 5.5.
- S2+S4: Thursday 0.9 / 1.4, at a Wednesday cost of 0.3 / 1.0.
- Under L, moving Thursday volume to Wednesday therefore reduces S2's Thursday tardiness by
  more than it adds on Wednesday. This replaces the earlier finding that the net effect
  cannot be distinguished from zero.

## E. Research assessment

What remains defensible:
1. CASIM can represent the partner's warehouse, its recorded demand and its stated working
   pattern, and it evaluates disruption responses paired on identical demand and process-time
   draws. The model is internally verified: setup accounting was corrected with regression
   tests, and the time of every picker-day is accounted for.
2. Under the stated workforce, the zone has spare capacity on normal days. Single disruptions
   at nominal volume are absorbed by a simple EDD pull rule without replanning. Reacting
   matters when work is moved or deadlines advance while queues are committed (S1, S4,
   S2+S4), and committing work without reaction (NOR) remains clearly worse there.
3. Re-planning unstarted tours does not improve on EDD pull in any tested cell or roster.
   The practical message is that a dynamic pull rule already provides the reaction.
4. Severe-volume results show capacity limits, not policy effects, and must be labelled as
   stress tests.

Not defensible: optimisation superiority over operational practice; historical validation
of the system's timing; any capacity statement that rests on the picker-hours roster; precise
effect sizes that depend on the unobserved break times or arrival pattern.
