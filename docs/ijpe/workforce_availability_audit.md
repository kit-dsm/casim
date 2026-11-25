# Workforce availability in the IJPE week: audit

This audit examines how `scenarios/ijpe_week` represents the pickers available to
the modelled picking area (aisles 1 to 8). It covers three questions: what the
fitted line and setup times already contain, what the partner's staffing
statement implies, and which roster is consistent with both. The fitted line and
setup distributions are not changed anywhere in this document. All record
quantities are computed from the canonical tables (`scripts/ijpe/canonical.py`)
of the partner's cleaned export. All simulation quantities come from the week
with EDD pull and process-time seeds 0 to 9 unless stated otherwise.

## Commands

    python -m scripts.ijpe.fit_non_picking                        # fit, break spells, break draws
    python -m scripts.ijpe.workforce_audit record                 # reconstruction, profiles, WMS references
    python -m scripts.ijpe.workforce_audit inactivity             # the 954 h accounting (Section 2)
    python -m scripts.ijpe.workforce_audit run --configs A,B,F,G,L,P,P0,Q,S,O,OF --seeds 0-9
    python -m scripts.ijpe.workforce_audit reconcile              # model against record time (Section 3)
    python -m scripts.ijpe.workforce_audit availability           # scheduled presence (Section 6)
    python -m scripts.ijpe.workforce_audit summary                # completions, carry-over, tour hours
    python -m scripts.ijpe.workforce_audit run --configs F,G --scenario s2 --seeds 0-9
    python -m scripts.ijpe.workforce_audit run --configs F,G --scenario part3 --seeds 0-39
    python -m scripts.ijpe.workforce_audit impact                 # S2 and Part III by configuration
    python -m scripts.ijpe.workforce_audit late --configs O       # 15-minute late-day states (Section 10)
    python -m scripts.ijpe.workforce_audit balance --configs O    # capacity balance per day (Section 10)
    python -m scripts.ijpe.historical_replay run --seeds 0-9      # historical replay (Section 13)
    python -m scripts.ijpe.physical_streams reconstruct           # streams and assignment (Section 14)
    python -m scripts.ijpe.physical_streams fit                   # corrected leave-one-day-out fits
    python -m scripts.ijpe.physical_streams run --seeds 0-9       # R0 to R2 and the bound

Outputs, all aggregates, are in `scenarios/ijpe_week/outputs/workforce/`.
`reconcile` reads the A runs. `impact` reads configuration A's S2 and Part III
runs from `outputs/part2` and `outputs/departure`, which have the same setup.

## Summary

> **Methodological correction (Section 13).** Every workforce configuration of
> Sections 6 to 12 ran under EDD pull: tours went to whichever picker was free
> and were routed with U-shape. They are counterfactual simulations on
> historical demand, not replications of the WMS's decisions. The historical
> replay (recorded logins, recorded tour order, recorded line sequence)
> reproduces per-order execution. With one picker per login it leaves 237.9
> orders unfinished at 14:30, 207.6 of them on logins whose record shows
> overlapping orders. Statements below that call O a failed historical
> validation are rescoped in Section 13.F.
>
> **Physical-worker reconstruction (Section 14).** Some extra streams under one
> login can go to colleagues who were present and idle: 65 to 115 of 259
> extra-stream orders, with 95 zone workers, or with up to 10 of the 11
> outside-zone login-days. With these assignments the replay leaves 219.4
> unfinished orders instead of 238.8 (leave one day out). Removing the
> helpers' double-counted inactivity from the fit leaves 205.3, and 153.3
> under every generous assumption. The record holds more concurrent order work
> than there were people present (up to 9 more on Thursday 13:38 to 14:02), so
> the partner's counts cannot execute it in person. Historical replication is
> partially recovered: it passes per order, on Saturday, and almost on Friday,
> and fails on Monday to Thursday.


- **The pools already hold most non-picking time.** The fitted line pool holds
  the gaps inside tours. The setup pool holds the gaps between tours: 102 of its
  859 samples exceed 10 minutes and carry 64 % of its time. The only parts of a
  login's recorded time that the fit excludes are one break spell per break
  window (108.6 h) and work on records outside the zone. These must be
  represented separately, once.
- **Continuous availability causes the excess throughput.** The partner's 106
  pickers present from 05:30 to 14:30 provide 954 h. Of these, 186 h lie before
  the first or after the last line of the zone logins and carry no record at
  all. Another 99 h belong to 11 pickers who did no work in aisles 1 to 8. Keeping
  only the 95 zone pickers and only their recorded activity removes the whole
  excess: 596 orders by 10:00 against 978, with the WMS at 626.
- **Scheduled breaks are synchronised.** On weekdays, almost every present
  login has a break interval that starts between 08:45 and 09:00 (median 25
  minutes) and one that starts between 12:15 and 12:30 (median 42 minutes).
  Saturday has its own pattern. 25.8 h of the excluded spells are other long
  absences, and 10.9 h are gaps longer than the partner's 1.5-hour filter.
- **Overlapping orders cost 53.9 h.** The model makes every recorded order its
  own tour. Orders that overlapped others in the record therefore cost 26.0 h of
  extra setup and depot walking and 27.9 h of order time that ran concurrently in
  the record. This workload is real in the model and is concentrated on Tuesday
  to Thursday.
- **O fails baseline validation.** The operational roster O (the partner's
  zone pickers by planned start, everyone to 14:30, one drawn absence per break
  window) is time-consistent with the pools and close to the WMS at noon over
  the week. But it leaves 105 of the 1,414 recorded orders unfinished at 14:30,
  all from Tuesday on, and the record picked every one of them by 14:30. The
  cause is a per-day capacity deficit on Tuesday to Friday (Section 10). It is
  not scheduling, not break timing, and not processing time per order. The
  deficit equals the model work that the record did in less login time, and it
  occurs only on the days when one login carried several orders at the same
  time.
- **Final investigation (Section 12).** Friday's shortfall is Thursday's
  backlog. The first-setup bug is real but immaterial (1.6 h a week). The whole
  Wednesday and Thursday deficit is the work-content difference on days with
  concurrent login streams. Those streams are most likely retained pickers
  working under a colleague's login. One partner answer decides the remaining
  correction.
- **No configuration is validated.** Within the agreed basis (partner
  staffing, frozen pools, the carry-over rule, no added workers), no roster
  completes Tuesday to Thursday. What remains open is the physical meaning of
  the concurrent records (Section 10).

## 1. Data basis and what the export can show

**Partner statement** (`docs/ijpe/scenarios.md`, claim 5). The analyses use one
shift until 14:30. The export holds only the morning shifts of 11 to 17 April
2026. Pickers with gaps over 1.5 h or less than 4 h between first and last
activity were deleted, which leaves 25, 17, 19, 20, 18 and 7 pickers.

**Verified.**

- The partner's file `OrdPick_REWE051_2026_KW16.xlsx` is byte-identical to
  `wms_export_kw16.xlsx` (same SHA-256).
- The partner's counts are exactly the export's logins per pick date (106
  picker-days).
- The filter is not fully applied. 2 picker-days span less than 4 h (minimum
  3.65 h), and 4 have a gap over 1.5 h (1.8 to 3.7 h).

**What the export can and cannot show.**

- *14:30 is a cut, not a finish.* On Monday to Friday, lines run at full rate
  until 14:29:59: 526 to 573 lines per 5 minutes over the last hour, summed over
  the weekdays. 6 to 14 logins are still scanning in the final 5 minutes, and 53
  orders end after 14:25. That no order is open at 14:30 holds by construction.
  It is not evidence that the day's demand was complete. Work after 14:30
  (afternoon shift) and the work of deleted pickers are not in the export.
- *Carry-over exists.* 64 orders were picked on a later day than their creation
  date (the first six digits of the order number): 18 on Saturday, 27 on Monday,
  10 on Tuesday, 4 on Wednesday and 5 on Friday.
- *Rebooked lines are a booking effect.* The 295 lines booked on the day after
  picking were all picked in the morning (median end 08:25, latest 12:12).
- *Validation consequence.* The modelled cohort consists of orders whose lines
  were all picked by 14:30 on their day; every one of the 1,414 has its last
  line before 14:30. A roster that leaves cohort orders unfinished at 14:30
  therefore fails validation. What the export cannot show is the demand outside
  the cohort (afternoon shift, deleted pickers), so the completeness of the
  cohort says nothing about the warehouse's whole day.

## 2. Time accounting of the partner's roster (954 h)

The table below splits every second of 106 pickers × 05:30 to 14:30 into one
category (`inactivity`; the categories are exclusive and sum to the roster,
which the script asserts). The zone logins are the 95 logins with lines in
aisles 1 to 8. A break spell is the fit's spell (`fit_non_picking.observe`): per
window, 07:00 to 09:30 and 10:30 to 13:30, the longest interval of at least 10
minutes that starts in it, either a gap without any record or a line that long.
The break slots are the day type's clock times (Section 4).

| Category | Sat | Mon | Tue | Wed | Thu | Fri | Week | In the model |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Partner's pickers | 25 | 17 | 19 | 20 | 18 | 7 | 106 | |
| Roster hours | 225.0 | 153.0 | 171.0 | 180.0 | 162.0 | 63.0 | 954.0 | |
| Line pool: inside an order's window, not a spell | 71.6 | 70.9 | 83.5 | 104.5 | 80.7 | 19.2 | 430.4 | line times (one-person samples) |
| Setup pool: between orders, not a spell | 21.3 | 25.5 | 23.6 | 16.8 | 18.9 | 7.7 | 113.7 | setup times |
| First setup (215 s before the first line) | 1.3 | 1.0 | 1.0 | 1.1 | 0.9 | 0.4 | 5.6 | fixed first setup |
| Break spells in the break slots | 8.0 | 16.4 | 13.9 | 15.8 | 12.6 | 5.2 | 72.0 | excluded from the pools |
| Other break spells, up to 90 min | 8.7 | 6.5 | 3.8 | 3.7 | 2.1 | 0.9 | 25.8 | excluded from the pools |
| Break spells over 90 min | 0.0 | 0.0 | 1.9 | 3.4 | 1.8 | 3.7 | 10.9 | excluded from the pools |
| Work on records outside the zone | 0.7 | 2.2 | 2.8 | 2.5 | 0.4 | 1.7 | 10.4 | not available to the zone |
| Unrecorded, before the first line in the zone | 25.2 | 15.7 | 6.9 | 15.7 | 15.5 | 24.1 | 103.1 | no record |
| Unrecorded, after the last line in the zone | 52.2 | 14.7 | 6.6 | 7.4 | 2.0 | 0.1 | 83.0 | no record |
| Logins without zone work: recorded activity | 20.0 | 0.0 | 22.6 | 7.4 | 17.1 | 0.0 | 67.1 | other area or shared orders |
| Logins without zone work: unrecorded | 16.0 | 0.0 | 4.4 | 1.6 | 9.9 | 0.0 | 31.9 | no record |

What each category means:

- **Represented in the pools (544.1 h).** These cover the gaps inside and
  between tours, including waiting, short tasks and pauses that are not a
  window's longest spell. Held-open lines outside the break spells are in the
  line pool. 56 of its 43,954 samples exceed 10 minutes (5.4 % of pool time).
  Long gaps between tours are in the setup pool. Neither pool has a sample over
  90 minutes. **No generic idle time may be added to these pools.**
- **Excluded from the pools, to be represented explicitly (108.7 h).** These
  are the break spells: 72.0 h in the slots, 25.8 h elsewhere and 10.9 h over
  90 minutes. Section 4 explains how each is treated.
- **Not available to the zone (10.4 h).** This is work on records outside
  aisles 1 to 8 inside a zone login's shift.
- **Unrecorded (186.1 h for zone logins, 31.9 h for the others).** The data do
  not say what happens here. The first setup covers 5.6 h of the time before
  the first line. The rest is concentrated in three places: Saturday after the
  work ended at 12:22 (52.2 h), Friday before the late starters (24.1 h; four
  of seven start around 10:00), and about 15 to 30 minutes per login at 05:30 to
  06:00 on the other days.
- **Logins without zone work (99.0 h).** These 11 of the 106 pickers worked
  only on records outside the cohort: aisle 10 and orders of several logins.
  They are on the morning shift but are not available to the modelled picking
  area.

The earlier audit's figures of 110.6 h and 108.6 h are the same spells under
two definitions. 110.6 h also allowed lines that contain another record as
candidates (2 h more). 108.6 h is the fit's definition, and 108.7 h above is the
same with second rounding. The 94 h was the old fitted break model: samples
from only 42 one-person picker-days, drawn for every login present in a window.
It is not used.

## 3. Simulated work against recorded time

Execution time per order does not depend on the roster: routes are fixed, and
line times are drawn per order and position. Setup draws follow each picker's
sequence, so their sum varies slightly with the roster. Tour totals are lower
only when orders stay undone (F leaves 52 orders undone in seed 0). The demand
of configuration A, 608.5 h (mean of 10 seeds), therefore serves as the demand
of every configuration.

Order-level reconciliation (`reconcile`):

| Group | Tours | Model setup h | Model depot walks h | Record h | Model minus record h |
|---|---:|---:|---:|---:|---:|
| Execution, first to last pick | 1,414 | | 457.9 | 458.3 | -0.4 |
| First tour of a login-day | 95 | 7.1 | 2.5 | 0.0 (before the first line) | +9.5 |
| Tour started before the login's previous order ended | 242 | 20.0 | 6.0 | 0.0 | +26.0 |
| Other tours (gap net of spells and outside records) | 1,077 | 86.2 | 28.9 | 113.7 | +1.4 |
| **Total** | | | | **572.0** | **+36.5** |

For execution, the record side is the span net of break spells for one-person
orders and the own line union for orders that overlap another of their login.

From the login time to the model's demand:

| Term | Hours |
|---|---:|
| Login time in the pools (Section 2) | 544.1 |
| Order time that ran concurrently with another order of the login | +27.9 |
| Record time counted per order (table above) | 572.0 |
| Setups and depot walks of tours that started before the previous order ended | +26.0 |
| First tours: model setup and walks (9.5 h) | +9.5 |
| Other tours and execution | +1.0 |
| **Model demand** | **608.5** |

The first tours' fixed 215 s already sits in the presence of a roster that
starts at the setup start. The model draws the pool setup (mean 291 s) for a
picker's first tour on days 2 to 6, because a picker's setup stream runs over
the week. That leaves at most 3.9 h unaccounted. The earlier "32 hours
unexplained" consisted of the 26.0 h and 9.5 h above.

**Additional workload from making recorded overlaps sequential: 53.9 h.** It
splits into 26.0 h of setup and depot walking (20.0 h setup, 6.0 h walking) and
27.9 h of order time that ran concurrently. The 242 tours split by day as
follows: Saturday 3 (0.3 h), Monday 53 (6.0 h), Tuesday 45 (5.1 h), Wednesday 87
(9.0 h), Thursday 53 (5.6 h), Friday 1 (0.1 h). One order per tour is fixed for
the case, so this workload stays in the model. It is the main reason any
time-consistent roster falls behind on Tuesday to Thursday.

## 4. Breaks and other absences

**Long intervals of a login (verified).**

| Kind | Count | Hours | Median min | 90 % min | Max | Clock pattern |
|---|---:|---:|---:|---:|---:|---|
| Gap without any record, 10 min or more | 249 | 143.1 | 28 | 61 | 223 | spread over 06:00 to 13:00 |
| Line held open 10 min or more | 185 | 81.2 | 24 | 42 | 47 | peaks at 08:45 to 09:00 and 12:15 to 12:30 |

**Scheduled breaks (inferred from synchronisation).**

- Weekday morning: 71 intervals of 15 minutes or more (56 lines, 15 gaps)
  start between 08:45 and 09:00, against at most 18 in any other quarter hour.
  Median 25 minutes (IQR 24 to 30), median end 09:22. Almost every present login
  has one on Monday to Thursday.
- Weekday midday: 54 intervals (39 lines, 15 gaps) start between 12:15 and
  12:30. Median 42 minutes (IQR 39 to 44), median end 13:00.
- Saturday: morning breaks of about 32 minutes in two groups (around 08:57 and
  around 09:26), and short breaks of about 15 minutes around 11:00.

Most of these breaks are scanner lines held open through the break. They are
not staggered. Finding 7 of the data audit ("staggered breaks") describes the
long gaps, which are not breaks.

**The other excluded spells (25.8 h up to 90 minutes).** There are 37 such
spells, mostly between 07:00 and 08:15 and between 10:30 and 11:45. On
weekdays there are 26 (17.1 h); the rest are Saturday's spells before 08:00. In
33 of the 37 cases, the same login also has an interval of 10 minutes or more in
the slot of that window (16.8 h). Because the fit excludes only the longest
spell, that scheduled break is in the setup or line pool. So a fixed scheduled
break for everyone plus these absences would count 16.8 h twice. Leaving the
absences out would hand back 25.8 h that the pools do not contain.

**Treatment.** The pools stay frozen, so the consistent representation removes
exactly what the fit excluded: one absence per picker and break window, at the
recorded frequency, with the recorded start and duration. That is the existing
fitted-break mechanism (`draw_breaks`), refitted on every zone login rather
than one-person days only, by day type (`break_draws` in `week.json`):

| Day type | Window | Share of present logins | Samples | Mean min |
|---|---|---:|---:|---:|
| weekday | 07:00 to 09:30 | 0.95 | 60 | 33.9 |
| weekday | 10:30 to 13:30 | 0.92 | 67 | 42.3 |
| Saturday | 07:00 to 09:30 | 1.00 | 21 | 40.6 |
| Saturday | 10:30 to 13:30 | 0.53 | 10 | 15.3 |

About three quarters of the samples start in the scheduled slot (121 of 158). In the rest it
is an other absence, and that picker's scheduled break remains in the pool
allowance. The 4 spells over 90 minutes (10.9 h) are left out of the samples
and their logins out of the window's denominator. Under the partner's
definition these picker-days are not part of the agreed data. This gives the
model 10.9 h that the record did not have (1.8 % of demand), which is stated as
a deviation.

## 5. Concurrent records under one login (diagnostic)

Consecutive confirmations (line ends) of one login, using graph distances
between their pick nodes:

| Transition | n | Median distance | Median time | Median speed | Over 2.3 m/s | Over 4.6 m/s |
|---|---:|---:|---:|---:|---:|---:|
| Same order, no overlap | 21,038 | 11 m | 21 s | 0.64 m/s | 8 % | 4 % |
| Same order, during overlap | 1,989 | 11 m | 17 s | 0.72 m/s | 13 % | 6 % |
| Different orders, during overlap | 4,084 | 40 m | 9 s | 4.33 m/s | 67 % | 48 % |
| Order change, no overlap | 1,249 | 39 m | 254 s | 0.17 m/s | 15 % | 10 % |

During overlaps, consecutive confirmations switch orders on 49 % of
transitions. This is what two independent streams look like, not one person
working in blocks. Only confirmation times enter the test, so the
start-timestamp semantics cannot produce it. The pattern is consistent with two
people under one login, or with a scanner shared between two pickers. It is
inconsistent with one person interleaving. Overlaps in which two orders confirm
lines total 68.7 h (Saturday 1.3, Monday 9.7, Tuesday 10.6, Wednesday 27.0,
Thursday 19.8, Friday 0.2) and peak between 07:00 and 10:30.

Configuration G adds a person for each such stream. G is kept as a diagnostic
bound and is not proposed. The partner's staffing counts logins as pickers,
and no inferred workers are added to the case.

## 6. Model types and configurations

What the data support:

- **A. Trace-driven diagnostic** (supported). Recorded activity windows and
  breaks isolate execution errors. Configurations F, Q and S.
- **B. Schedule-driven operational model** (not supported). No shift plan,
  clock-in times or area assignment exist.
- **C. Assumption-driven scenario model** (supported). An explicit roster
  built from the partner's statement and from the record's regularities, used
  conditionally. Configuration O.

Configurations (overrides to `scenarios/ijpe_week`; `FIXED` is
`source.roster.breaks=[['08:30','09:00'],['11:30','12:00']]`):

| | Overrides | Meaning |
|---|---|---|
| A | none (default) | 12, 13, 14, 16, 13, 4 pickers 05:30 to 14:30, no breaks (span-hours / 9 h): historical, not time-consistent |
| B | `FIXED` | A with fixed breaks |
| F | `+source.roster.presence=recorded source.roster.breaks=recorded` | zone logins within recorded activity, recorded spells (diagnostic) |
| G | F plus `+source.roster.second_streams=true source.pickers.count=60` | F plus a person per concurrent stream (diagnostic bound) |
| P | `source.roster.pickers=[25,17,19,20,18,7]` and `FIXED` | partner's pickers 05:30 to 14:30 |
| P0 | `source.roster.pickers=[25,17,19,20,18,7]` | P without breaks |
| L | `source.roster.pickers=[21,17,16,19,15,7]` and `FIXED` | zone pickers 05:30 to 14:30 |
| Q | `+source.roster.presence=recorded` and `FIXED` | zone logins within recorded activity, fixed breaks (diagnostic) |
| S | `+source.roster.presence=recorded source.roster.breaks=[['08:50','09:15'],['12:15','12:55']]` | Q with breaks at the weekday slots (diagnostic) |
| **O** | `+source.roster.presence=groups source.roster.breaks=drawn source.roster.pickers=[21,17,16,19,15,7]` | **operational roster (Section 7)** |
| OF | O with `source.roster.breaks=[['08:50','09:15'],['12:15','12:55']]` | O with fixed slot breaks (double-counts 16.8 h; diagnostic) |

Scheduled presence (seed 0, before a departure waits for a running tour):

| | Gross h | Breaks h | Net h | Mean pickers 05:30 to 10:00 | Thursday 09:30 to 10:30 |
|---|---:|---:|---:|---:|---:|
| A | 648.0 | 0.0 | 648.0 | 12.0 | 13.0 |
| B | 648.0 | 72.0 | 576.0 | 10.7 | 13.0 |
| F | 665.5 | 108.6 | 556.9 | 10.1 | 13.9 |
| G | 746.4 | 108.6 | 637.8 | 11.8 | 17.3 |
| P | 954.0 | 106.0 | 848.0 | 15.7 | 18.0 |
| L | 855.0 | 95.0 | 760.0 | 14.1 | 15.0 |
| Q | 665.5 | 87.5 | 578.0 | 10.5 | 13.9 |
| S | 665.5 | 86.2 | 579.2 | 10.7 | 13.9 |
| O | 766.0 | 94.6 | 671.4 | 10.9 | 12.0 |
| OF | 766.0 | 99.6 | 666.4 | 11.2 | 14.2 |

Mean pickers present per day and clock hour, against the zone logins within
their recorded activity (gross, before breaks):

| Hour | A | P | L | Q | O | Record, zone logins in span |
|---|---:|---:|---:|---:|---:|---:|
| 05 (from 05:30) | 6.0 | 8.8 | 7.9 | 0.9 | 2.4 | 1.3 |
| 06 | 12.0 | 17.7 | 15.8 | 10.8 | 11.2 | 11.1 |
| 07 | 12.0 | 17.7 | 15.8 | 13.6 | 13.1 | 13.8 |
| 08 | 12.0 | 8.8 | 7.9 | 7.2 | 12.9 | 14.5 |
| 09 | 12.0 | 17.7 | 15.8 | 14.5 | 9.6 | 14.5 |
| 10 | 12.0 | 17.7 | 15.8 | 15.3 | 15.4 | 15.5 |
| 11 | 12.0 | 8.8 | 7.9 | 7.4 | 14.7 | 14.9 |
| 12 | 12.0 | 17.7 | 15.8 | 11.8 | 9.6 | 12.2 |
| 13 | 12.0 | 17.7 | 15.8 | 10.4 | 15.3 | 10.5 |
| 14 (to 14:30) | 6.0 | 8.8 | 7.9 | 4.3 | 7.9 | 4.8 |

The configurations columns are net of their breaks. The record column is not.

## 7. The operational roster O

Built from the partner's statement and the record's regularities, not from each
login's first and last scan:

1. **Staffing.** Per day, the partner's morning-shift pickers (25, 17, 19, 20,
   18, 7) who work in aisles 1 to 8: 21, 17, 16, 19, 15 and 7. The other 11
   worked only in aisle 10 or on orders of several logins.
2. **Planned starts.** Each picker starts at the quarter hour of its first line
   less the first setup. Weekdays have a main start at 05:45, a few starts
   between 06:00 and 07:30, and one or two at about 10:00; Friday's main start is
   10:00 to 10:30. The groups are listed in `scenario.yaml` (`roster.groups`).
3. **Shift end.** Everyone stays to 14:30, the partner's shift end, including
   Saturday and pickers whose last line came earlier.
4. **Absences.** One drawn absence per picker and break window, as in Section 4.
   Scheduled breaks are synchronised at the slots, and other absences occur at
   the recorded frequency.
5. **Processing.** The fitted line and setup times, unchanged.

## 8. Validation

Six days, mean of 10 seeds. "Not done" counts orders not completed by 14:30 of
their day.

| | Orders 08:00 | 10:00 | 12:00 | 14:00 | Lines 08:00 | 10:00 | 12:00 | 14:00 | Not done | Tour h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WMS | 319 | 626 | 1,031 | 1,285 | 15,205 | 30,101 | 48,885 | 59,823 | 0 (censored) | |
| A | 419 | 754 | 1,083 | 1,352 | 17,848 | 32,655 | 47,736 | 60,682 | 26 | 608.5 |
| B | 342 | 584 | 872 | 1,133 | 14,898 | 25,587 | 38,148 | 51,055 | 211 | 588.2 |
| F | 271 | 567 | 919 | 1,110 | 11,708 | 24,994 | 41,134 | 49,969 | 248 | 579.4 |
| G | 408 | 783 | 1,203 | 1,399 | 18,105 | 34,707 | 54,652 | 62,655 | 2 | 608.1 |
| P | 613 | 978 | 1,281 | 1,407 | 27,264 | 43,014 | 56,875 | 62,811 | 1 | 609.0 |
| P0 | 613 | 1,068 | 1,361 | 1,414 | 27,264 | 46,943 | 60,811 | 62,984 | 0 | 609.0 |
| L | 553 | 888 | 1,199 | 1,374 | 24,271 | 38,803 | 52,692 | 61,856 | 7 | 608.8 |
| Q | 303 | 596 | 957 | 1,198 | 13,310 | 26,481 | 42,123 | 53,859 | 163 | 595.3 |
| S | 296 | 612 | 989 | 1,176 | 13,052 | 27,065 | 44,178 | 52,855 | 187 | 591.0 |
| **O** | **352** | **659** | **1,043** | **1,255** | **15,299** | **28,951** | **46,285** | **56,574** | **105** | **603.6** |
| OF | 361 | 680 | 1,077 | 1,275 | 15,982 | 30,036 | 47,939 | 57,500 | 83 | 606.1 |

O by day (orders by 10:00 and 12:00; WMS in brackets):

| Day | O 10:00 | O 12:00 | Not done | Carried into the day |
|---|---|---|---:|---:|
| Sat 11 | 149 (119) | 229 (210) | 0 | |
| Mon 13 | 145 (123) | 222 (187) | 0 | |
| Tue 14 | 129 (118) | 195 (185) | 8 | |
| Wed 15 | 135 (138) | 204 (222) | 31 | |
| Thu 16 | 100 (120) | 167 (191) | 45 | 13 |
| Fri 17 | 1 (8) | 25 (36) | 21 | |

Reading the results:

- **Timing explains the partner roster's excess.** P to L removes the 11
  pickers without zone work: 90 orders fewer by 10:00. L to Q restricts the
  same pickers to their recorded activity: 292 fewer.
- **O follows the record in shape.** Lines are 0.6 % ahead at 08:00 and 4 to
  5 % behind from 10:00 on. Orders are 10, 5 and 1 % ahead at 08:00, 10:00 and
  12:00, so the orders O completes early are smaller than the WMS's. Saturday and Monday run ahead, since all pickers stay
  to 14:30 and Saturday's work had ended at 12:22.
- **O falls behind on Wednesday and Thursday.** These are the days with the
  most overlapping orders (Section 3). Thursday starts with 13 open orders.
  The shortfall is the 53.9 h of sequential overlap work, not missing idle time.
- **The break representation matters little.** OF differs from O by 21 orders
  at 10:00 and 34 at 12:00; OF double-counts 16.8 h.
- **A is not a reference.** It matches daily totals only because it turns
  every break into work. Its morning is 20 % ahead in orders and 8 % in lines.

## 9. Impact on S2 and Part III (existing runs, not O)

Parts II and III are not rerun until the configuration is agreed. The bounded
comparison made earlier shows how sensitive the results are (A from
`outputs/part2` and `outputs/departure`; F and G from this audit; nominal S2 is
5 orders due at 10:30 with the request at 09:30):

| | A | F | G |
|---|---:|---:|---:|
| Baseline: Thursday orders due by 12:00 that are late | 0.0 | 51.8 | 0.0 |
| Baseline: open orders carried into Thursday | 4.5 | 44.5 | 0.0 |
| S2: affected orders late, of 5 | 0.3 | 3.0 | 0.2 |
| S2: the same orders late without the request's reaction | 3.5 | 5.0 | 2.9 |
| S2: unaffected Thursday orders due by 12:00 made late (paired) | 0.0 | 4.5 | 0.0 |
| Part III 11:00, complete request on time (40 seeds) | 25 | 7 | 32 |
| Part III 11:15 | 36 | 12 | 38 |
| Part III 14:00 reference | 40 | 0 | 40 |

In the undisturbed baseline, O has 13.2 orders carried into Thursday and 2.0
Thursday orders due by 12:00 late (OF: 9.6 and 0.8). Its Thursday state lies
between A and Q, so its S2 and Part III results are expected between those of
A and F. The 09:30 to 10:30 hour has 12.0 pickers present in O against 13.0 in
A. The 63 % and 90 % readiness figures and "nominal disruptions are largely
absorbed" are therefore not established until O, or the agreed configuration,
is run.

## 10. Why O falls short under EDD pull (a counterfactual simulation; see Section 13)

**Workload identity (verified).**

- The run has the same 1,414 order IDs as the canonical cohort, released at
  05:30 of their pick day.
- Lines per order and quantities equal the export's.
- Every cohort line lies on its order's pick date.
- The run records 126 fewer pick events than cohort lines. These are the lines
  of 4 Friday orders that O never starts.

**The 11 logins without zone work (verified).** All 920 of their lines are in
aisle 10, so they picked nothing in aisles 1 to 8. The 8 orders that several
logins worked on (321 lines in aisles 1 to 8) are excluded from the cohort.
Their lines were picked by zone logins, and they appear in Section 2 as work
outside the zone.

**Late-day profile** (`late`, means of 10 seeds). For each day and clock time:
orders of the day completed in the WMS and in O, then O's pickers absent, busy
and idle, its open tours, and its remaining tour time in hours.

| Day | Clock | WMS done | O done | Absent | Busy | Idle | Open tours | Remaining h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tue | 12:00 | 185 | 195 | 1.3 | 14.7 | 0.0 | 53.1 | 29.5 |
| Tue | 13:00 | 197 | 220 | 9.5 | 6.5 | 0.0 | 36.7 | 19.5 |
| Tue | 14:00 | 232 | 241 | 1.0 | 13.6 | 1.4 | 8.0 | 7.2 |
| Tue | 14:30 | 263 | 255 | | | | 0.6 | 2.2 |
| Wed | 12:00 | 222 | 204 | 1.2 | 17.8 | 0.0 | 83.8 | 48.5 |
| Wed | 13:00 | 240 | 235 | 12.4 | 6.6 | 0.0 | 64.9 | 35.7 |
| Wed | 14:00 | 279 | 259 | 0.2 | 18.8 | 0.0 | 28.1 | 21.1 |
| Wed | 14:30 | 306 | 275 | | | | 13.2 | 11.3 |
| Thu | 12:00 | 191 | 167 | 1.1 | 13.9 | 0.0 | 91.2 | 45.3 |
| Thu | 13:00 | 202 | 190 | 9.6 | 5.4 | 0.0 | 76.3 | 35.6 |
| Thu | 14:00 | 237 | 213 | 0.8 | 14.2 | 0.0 | 45.0 | 23.5 |
| Thu | 14:30 | 272 | 227 | | | | 29.8 | 16.2 |
| Fri | 12:00 | 36 | 25 | 0.7 | 6.3 | 0.0 | 49.5 | 19.6 |
| Fri | 14:30 | 81 | 60 | | | | 14.6 | 6.1 |

The full 15-minute table for all days is `late_O.csv`.

What the profile shows:

- **The completions in the last half hour are not the cause.** Between 14:00
  and 14:30 the WMS completes 21, 31, 27, 35 and 15 orders (Monday to Friday;
  129 in all) and O completes 54. But O reaches 14:00 already behind, with 21 to
  24 h of tour time left on Wednesday and Thursday. Every present picker who is
  not on a break is busy.
- **The midday break hits both alike.** O has up to 65 % of its pickers absent
  between 12:30 and 13:15. The WMS's completions also stall then (Monday to
  Thursday: +7, +1, +6 and +2 orders between 12:30 and 13:00).
- **Saturday and Monday cannot help.** O finishes those days early and then
  idles, and that capacity cannot move to Wednesday.

**Capacity balance per day** (`balance`). Demand is tour time from A, which
does not depend on the roster. Available hours are presence minus absences, as
the engine applies them.

| Day | Own demand h | Carried in h | Available h | Worked h | Idle with open tours h | Balance h | Not done |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sat | 95.0 | 0.0 | 150.9 | 95.1 | 0.0 | +55.9 | 0 |
| Mon | 102.6 | 0.0 | 121.0 | 102.1 | 0.0 | +18.3 | 0 |
| Tue | 119.6 | 0.0 | 122.8 | 120.0 | 0.0 | +3.2 | 7.6 |
| Wed | 147.8 | 0.2 | 141.6 | 141.5 | 0.0 | -6.4 | 31.3 |
| Thu | 115.9 | 5.7 | 109.0 | 109.0 | 0.0 | -12.5 | 44.8 |
| Fri | 27.7 | 11.9 | 35.1 | 35.1 | 0.0 | -4.5 | 21.1 |

On Wednesday to Friday O works every available hour. Assignment and scheduling
lose no time: there are no idle hours while tours are open. Tuesday's small
surplus comes too late in the day for its last orders.

**Model demand against the record's login time per day.** Record pool time is
the line pool, setup pool and first setup of Section 2: the login time the
pools represent.

| Day | Model demand h | Record pool time h | Difference h | Overlapping order windows h | Sequential setups and walks h |
|---|---:|---:|---:|---:|---:|
| Sat | 95.0 | 94.1 | 0.9 | 1.3 | 0.3 |
| Mon | 102.6 | 97.4 | 5.2 | 10.7 | 6.0 |
| Tue | 119.6 | 108.1 | 11.5 | 10.8 | 5.1 |
| Wed | 147.8 | 122.4 | 25.3 | 27.5 | 9.0 |
| Thu | 115.9 | 100.5 | 15.4 | 19.9 | 5.6 |
| Fri | 27.7 | 27.3 | 0.4 | 0.2 | 0.1 |
| Week | 608.5 | 549.7 | 58.8 | 70.4 | 26.0 |

**Root-cause decomposition.**

- **Processing per order: not the cause.** Execution of one-person orders
  matches the record (321.0 h against 322.9 h), and setups between ordinary
  tours match too (288 s against 283 s net of walking).
- **Break timing and assignment: not the cause.** The breaks fall in the same
  window as the WMS's own stall, and no time is lost while tours are open.
- **Availability: not the cause.** No presence consistent with the partner's
  basis closes the gap. Starting every early starter at 05:30 instead of the
  quarter hour of the first line adds only 3.2 h on Wednesday and 3.0 h on
  Thursday.
- **The cause is overlapping orders.** On the days with overlapping orders,
  the record completed the same work in 58.8 h less login time than the model
  needs. The difference is about zero on Saturday and Friday, which have no
  overlaps. It follows the overlapping order windows day by day. O's deficit on
  Wednesday to Friday is this difference less O's extra presence (staying to
  14:30, rounding), plus the backlog it carries from day to day.

**Elapsed time against work (revisiting Section 3).** The 58.8 h splits into
four parts:

- 27.9 h of order time that ran at the same time as another order of the
  login;
- 26.0 h of setup and depot walking on the 242 tours that started before their
  login's previous order ended;
- 3.9 h of first-tour setup and walking beyond the fixed 215 s;
- 1.0 h on other tours and in execution.

The 70.4 h of overlapping order windows is pure elapsed-time double counting:
the sum of order spans minus the login's union of them. It is not model
demand.

The 27.9 h of concurrent order time is extra labour only if each overlapping stream was physical
work by its own person.

- *Evidence that it was:* overlapping orders keep the pace of one-person orders
  (about 2 s more per line at the median, not double). Consecutive
  confirmations of different orders under one login are 40 m and 9 s apart
  (Section 5), too fast for one person.
- *Under one person per login:* the streams cannot both be physical work at the
  recorded times. The timestamps of one stream would then not show when its
  work was done, and the work content of those orders would not be measured by
  their scans.
- *The 26.0 h:* real under two people (the second person fetches a carrier and
  walks to the depot, hidden because both share the login's timeline). Partly
  avoidable under one person carrying two orders. One order per tour is fixed
  for the case, so the model cannot represent the second reading.

**Remaining uncertainty.** The baseline cannot be validated on Tuesday to
Thursday until it is known what the concurrent records are. With a second
person per stream (diagnostic G, 68.7 h of stream time), the week completes
(2 orders left over) but runs 12 to 15 % ahead in lines. With one person per
login, the recorded work content of about 70 h of overlapping order time is
not identified, and no roster within the agreed basis completes the cohort.
The partner has said that a login cannot pick two orders at once, so the
records contradict the system rule. Only the partner can say whether logins
were shared or the timestamps of those days are not physical.

## 11. Configuration status and recommendation

- **A** stays the reproducible historical default. It is not time-consistent
  and is not described as validated.
- **O** is the most defensible operational roster. Each component is either
  empirical or operationally specified (below), but O has **not passed**
  baseline validation: 105 cohort orders are unfinished at 14:30, Wednesday to
  Friday. Parts II and III are not rerun on it.
- No smallest correction exists within the constraints. Every remaining lever
  is excluded by them: adding people, changing the setup rule for tours
  started before the previous order ended, changing the pools, or changing
  the carry-over rule.

O's components:

- **Empirically supported:**
  - one shift ending at 14:30 (partner);
  - 106 pickers on the morning shift, of whom 95 work in aisles 1 to 8;
  - the start groups;
  - the break slots, their frequency and durations, and the other absences;
  - the line and setup pools.
- **Operationally specified:**
  - everyone stays to 14:30;
  - starts are rounded to the quarter hour;
  - the 11 aisle-10 pickers stay out of the zone;
  - spells over 90 minutes are left out (+10.9 h of capacity);
  - open orders wait for the next morning.

**Questions for the partner** (the smallest set, in order of importance):

1. Did two people work under one login, or can a login confirm lines of two
   orders at the same time? On Monday to Thursday, consecutive confirmations of
   different orders under one login are often 40 m apart within 9 s.
2. The shift start and end per picker group, in particular Saturday's end and
   Friday's late start.
3. Whether the breaks at about 08:50 (25 minutes) and 12:15 (40 minutes) on
   weekdays, and Saturday's at about 09:00 and 11:00, are the break plan.
4. Whether the 11 aisle-10 pickers are assigned there for the whole shift.

## 12. Final targeted investigation of the remaining gap

    python -m scripts.ijpe.workforce_audit run --configs O1,OFri,OG --seeds 0-9
    python -m scripts.ijpe.workforce_audit daily                  # per-day table below

Variants, all on the unchanged workload, pools and seeds 0 to 9 (overrides in
`CONFIGS` of `scripts/ijpe/workforce_audit.py`):

- **O1:** O with the first setup per picker-day
  (`+source.roster.picker_ids=per_day source.pickers.count=100`).
- **OFri:** O1 with Friday's seven pickers all starting at 05:45. Only
  Friday's start assumption changes.
- **OG:** O1 plus one picker for each concurrent stream of a login
  (`+source.roster.second_streams=true`; shared-login diagnostic).

### 12.1 Per-day results

Means of 10 seeds. "Required" is the tour time of the day's orders and of
orders carried in (roster-free, from A). "Overlap overhead" is the model's
setup and depot walking on tours that the record started before the login's
previous order ended. "Carried" is the orders still open at the next study day.

| Config | Day | By 10:00 (WMS) | By 12:00 (WMS) | By 14:30 | Unfinished | Gross h | Absence h | Net h | Required h | Overlap overhead h | Carried |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| O | Tue | 129 (118) | 195 (185) | 255 | 7.6 | 139.5 | 18.7 | 120.8 | 119.6 | 5.1 | 0.6 |
| O | Wed | 135 (138) | 204 (222) | 275 | 31.3 | 158.0 | 21.9 | 136.1 | 147.9 | 9.0 | 13.2 |
| O | Thu | 100 (120) | 167 (191) | 227 | 44.8 | 122.0 | 17.1 | 104.9 | 121.5 | 5.6 | 29.8 |
| O | Fri | 1 (8) | 25 (36) | 60 | 21.1 | 40.0 | 6.2 | 33.8 | 39.6 | 0.1 | 14.6 |
| O1 | Tue | 129 (118) | 193 (185) | 254 | 9.5 | 139.5 | 18.7 | 120.8 | 119.6 | 5.1 | 1.2 |
| O1 | Wed | 133 (138) | 201 (222) | 272 | 34.0 | 158.0 | 21.9 | 136.1 | 148.3 | 9.0 | 15.5 |
| O1 | Thu | 96 (120) | 164 (191) | 229 | 42.9 | 122.0 | 17.1 | 104.9 | 122.8 | 5.6 | 28.0 |
| O1 | Fri | 2 (8) | 28 (36) | 62 | 18.9 | 40.0 | 6.2 | 33.8 | 38.7 | 0.1 | 12.0 |
| OFri | Fri | 43 (8) | 74 (36) | 81 | 0.0 | 61.2 | 8.4 | 52.8 | 38.7 | 0.1 | 0.0 |
| OG | Mon | 169 (123) | 249 (187) | 259 | 0.0 | 151.7 | 18.8 | 132.9 | 102.6 | 6.0 | 0.0 |
| OG | Tue | 157 (118) | 229 (185) | 263 | 0.1 | 152.3 | 18.7 | 133.6 | 119.6 | 5.1 | 0.0 |
| OG | Wed | 180 (138) | 272 (222) | 306 | 0.0 | 189.7 | 21.9 | 167.7 | 147.8 | 9.0 | 0.0 |
| OG | Thu | 141 (120) | 218 (191) | 272 | 0.2 | 144.8 | 17.1 | 127.7 | 115.9 | 5.6 | 0.0 |
| OG | Fri | 25 (8) | 56 (36) | 81 | 0.5 | 40.3 | 6.2 | 34.1 | 27.7 | 0.1 | 0.0 |

The WMS completes every order of the day by 14:30: 233, 259, 263, 306, 272 and
81 orders. Saturday and Monday are the same in O, O1 and OFri (all orders
done). The full table is `daily.csv`.

### 12.2 First-tour setup (verified bug, not material)

- `ProcessTruth.setup` keeps one counter per resource for the whole run.
- The week reuses resource numbers every day.
- So the fixed first setup (215 s) goes only to a picker's first tour of the
  week. Its first tour on every later day takes a pool draw (mean 291 s).

The day source intends one first setup per picker-day. In O this adds 1.6 h a
week (0.2 to 3.3 h over seeds; 0.35 h on Wednesday and on Thursday).

The fix is in the week source: `roster.picker_ids: per_day` makes every
picker-day its own resource. There is a regression test in
`tests/test_ijpe_week_source.py`. The default stays `per_week`, so A and the
recorded baselines are unchanged. O1 leaves 105.4 orders unfinished against
O's 104.8, the same within seed noise.

### 12.3 Friday

- **Starts.** Friday's groups come from each login's first line less the first
  setup, rounded down to the quarter hour: 06:00, 07:00, 07:45, 09:45 and
  three between 10:15 and 10:30. The four late logins have no record anywhere
  in the export before their first line, in aisle 10 or elsewhere. Their zone
  spans are 3.7 to 4.5 h, so one of them falls just below the partner's 4-hour
  filter. The record agrees: only 8 orders are complete by 10:00.
- **Friday's own work fits.** Friday's orders need 27.7 h of tour time, and O
  has 33.8 h of net presence, a surplus of 6.1 h. But O also brings 11.9 h of
  tour time carried in from Thursday (28 to 30 orders). These are overdue, so
  EDD takes them first. Friday's deficit of 4.5 h to 5.8 h is therefore the
  Thursday backlog, not a Friday shortage.
- **Friday-only timing diagnostic.** OFri moves all seven Friday starts to
  05:45 (+21.2 gross hours). Friday then completes (0 unfinished), but makes 43
  orders by 10:00 against the WMS's 8 and 74 by 12:00 against 36. The extra
  capacity Friday needs is 4.5 to 5.8 h. An earlier start would supply it, but
  it contradicts the record's Friday morning and is not justified.

**Friday conclusion.** An independent Friday shortage is ruled out. The
Thursday carry-over as its cause is verified.

### 12.4 Wednesday and Thursday: where the deficit comes from

Wednesday in O1: required 148.3 h, net 136.1 h, deficit 12.2 h. Thursday:
required 122.8 h, net 104.9 h, deficit 17.9 h. Both close exactly against the
terms below:

| Term | Wed h | Thu h |
|---|---:|---:|
| Model demand minus the record's pool time (Section 10) | 25.3 | 15.4 |
| of which setup and depot walking on overlap tours | 9.0 | 5.6 |
| of which order time concurrent with another order of the login | about 15 | about 9 |
| of which first tours and other terms | about 1 | about 1 |
| Tour time carried in from the previous day (O1) | 0.6 | 6.9 |
| O's presence beyond the record's pool time (to 14:30, rounding) | -13.7 | -4.4 |
| **Deficit** | **12.2** | **17.9** |

Per-order processing is not part of the deficit: one-person orders match the
record (Section 10). The whole deficit is the work-content difference on the
days with overlapping orders, plus the backlog it creates. No other
discrepancy is left on these days.

### 12.5 The concurrent order time (27.9 h) and the overlap overhead (26.0 h)

**What the 27.9 h is.** It is the recorded execution of overlapping orders,
measured on each order's own scans, that ran while another order of the same
login was running.

- *Not double-counted elapsed time.* That is the 70.4 h of overlapping order
  windows, which never enters demand.
- *Genuine extra labour, if each stream was a person.* Three observations point
  that way:
  - overlapping orders keep the per-line pace of one-person orders;
  - consecutive confirmations of different orders are a median 40 m and 9 s
    apart;
  - while a login has two confirming streams it confirms 204 lines an hour,
    against 126 an hour for the same logins outside streams, 1.6 times one
    person's rate.
- *Timestamp error* would have to produce all three at once.
- **Classification:** supported but not uniquely identified.

**The 26.0 h of setup and depot walking** on the 242 overlap tours (20.0 h
setup, 6.0 h walking; Monday 6.0, Tuesday 5.1, Wednesday 9.0, Thursday 5.6 h).

- *Avoidable only if one person carried two orders on one tour.* Then setup
  could be shared and the depot return skipped. The speed test contradicts one
  person: streams are 40 m apart within seconds.
- *Real work if two people picked the orders.* Each fetched a carrier and
  walked to and from the depot. The WMS hides the second setup because it falls
  inside the other stream's time.
- The one-order-per-tour representation therefore does not add work under
  the supported interpretation. A diagnostic that deletes this overhead is
  not run, because it is not demonstrably avoidable.
- **Classification:** requires partner clarification. Under the supported
  interpretation it is real.

### 12.6 Shared logins (diagnostic G, answers only)

1. **Does added concurrent workforce resolve the backlog?** Yes. OG leaves 0.8
   orders unfinished over the week (Wednesday 0, Thursday 0.2).
2. **Extra worker-hours.** 68.7 h of stream time, 80.9 h with each stream's
   setup lead. By day: Saturday 1.3, Monday 9.7, Tuesday 10.6, Wednesday 27.0,
   Thursday 19.8, Friday 0.2 h of stream time.
3. **Simultaneous extra people.** Up to 11 streams at the same time on
   Wednesday and 10 on Thursday, summed over logins. On Thursday 09:30 to 10:30
   there are 3.3 more people on average.
4. **Could they be among the 106?** Largely, yes. 61.0 h of the 68.7 h of
   stream time falls while other zone logins of the same day are on the shift
   but silent:

   | Silent window of another zone login | Hours of stream time it covers |
   |---|---:|
   | Before the colleague's first line | 15.4 |
   | Gaps of 10 minutes or more | 21.6 |
   | Other absences | 4.3 |
   | After the colleague's last line | 7.1 |
   | Gaps under 10 minutes | 9.8 |
   | Break slots | 2.7 |
   | Not covered | 7.7 (3.7 Wed, 3.5 Thu) |

   Counting only plausible windows (the first four), 48.4 h is covered and
   20.3 h is not. The 11 aisle-10 logins are not counted here. They worked
   aisle 10 for 67.1 h, and Wednesday, the day with the most stream time, has
   only one of them.
5. **Would extra people contradict the partner's staffing?** Yes, if added on
   top. If the stream workers are retained pickers using a colleague's login,
   the headcount stays at 106. But then their silent time is not idle, so the
   model counts it twice: as presence or allowance (gaps in the setup pool,
   absences, staying to 14:30) and as stream work. OG adds the streams on top
   of O, and that is why it runs ahead in the morning. Its orders by 10:00 are
   824 against 626 (+32 %).
6. **Shared workers or timestamp errors?** The speed and rate tests favour
   physical parallel work. The coverage test shows that most of it fits inside
   the partner's headcount. Neither test can exclude timestamp errors.
   **Classification:** supported but not uniquely identified.

OG is a reconstruction of historical concurrency, not an exogenous roster. It
needs the record of who scanned when, and it is not used for counterfactual
scenarios.

### 12.7 The modelled workforce population (verified)

- The 11 excluded picker-days have 920 lines, all in aisle 10, and none in
  aisles 1 to 8.
- Aisle 10 has 1,536 lines; zone logins picked the other 616 (outside the
  cohort, counted as work outside the zone).
- The 8 orders of several logins have 321 lines, all in aisles 1 to 8, all by
  zone logins, and are outside the cohort.
- Excluding the 11 picker-days from the zone's workforce is therefore
  justified by the records. The partner's 106 remains the reference for the
  cleaned dataset; 95 of the 106 are available to the zone.

### 12.8 Conclusions

| Question | Answer | Classification |
|---|---|---|
| 1. First-tour setup bug? | Yes: once per resource per week, not per picker-day. 1.6 h a week, no material effect on completion. Fixed as `picker_ids: per_day`, with a regression test. | Verified |
| 2. Why is Friday short? | It is not short on its own work (+6.1 h). The 11.9 h carried in from Thursday cause its unfinished orders. An earlier Friday start contradicts the record. | Independent Friday cause: ruled out. Thursday cascade: verified |
| 3. Share of the Wednesday and Thursday deficit due to work content | All of it. The model needs 25.3 h (Wednesday) and 15.4 h (Thursday) more than the record's pool time: 9.0 h and 5.6 h of overlap setup and walking, about 15 h and 9 h of concurrent order time, and about 1 h each of other terms. O's extra presence and the backlog close the difference to the deficit. | Verified (accounting identity) |
| 4. Share explained by parallel workers under one login | All of it, if each stream is a worker (OG completes). 48 to 61 h of the 68.7 h of stream time fits inside the partner's 106 as colleagues whose own login was silent. | Supported but not uniquely identified |
| 5. Is O salvageable without arbitrary calibration? | Not with the pools as fitted. If streams are retained colleagues, the colleagues' silent time during streams must stop counting as non-picking time. That is a correction of the fit's data (gap samples that coincide with a colleague's stream, at most 31.4 h), and it needs agreement. | Requires partner clarification |
| 6. Smallest defensible change | Below | |

Ruled out as causes:

- break timing (the WMS stalls at the same time);
- assignment and scheduling (no idle time while tours are open);
- per-order processing (one-person orders match);
- workforce population (the 11 aisle-10 logins did no zone work);
- the first-setup bug (not material).

**Smallest defensible change.** No change to O's roster alone can complete the
cohort without contradicting the record's morning, as OFri and OG show. The
remaining gap depends on one fact. If the partner confirms that retained
pickers sometimes worked under a colleague's login, the defensible correction
is a data correction, not calibration. The concurrent streams stay as work
(the model already charges it), and the gap samples of the setup pool that
coincide with a stream worked by that picker are removed, because that time
was not idle. The baseline is then rerun with O1. This changes a fitted
distribution, so it is not done without your agreement. If the partner says
the overlaps are timestamp errors, the work content of the overlapping orders
is not measured, and the case must use O1 with the Wednesday to Friday backlog
stated as a known limitation.

**Question for the partner:**

> When two orders under one login show scans at the same time, as on Tuesday to
> Thursday mornings, did a second picker of the same shift scan with that login
> while their own login was idle, or are those timestamps not when the picks
> were made?

## 13. Historical Replay vs. Counterfactual Simulation — Methodological Audit

**Every workforce configuration of Sections 6 to 12 (A, B, C, D, E, F, G, L,
P, P0, Q, S, O, OF, O1, OFri, OG) ran under EDD pull.** All of them ran on
`scenarios/ijpe_week` with its default `decisions: edd` and
`cosy_repo: recorded_tours_edd_ushape`; no configuration overrode them.

- *Assignment.* EDD pull hands the open tour due first to any picker who
  becomes free. Tours did not go to their recorded logins, and their order was
  not the recorded order.
- *Kept.* Each tour held exactly its recorded order's lines.
- *Re-routed.* Each tour was routed with U-shape, not through its recorded
  sequence.

These runs are counterfactual operational simulations on historical demand. They
are not replications of the WMS's execution, and the earlier sections presented
their failures as if they were. The historical replay below corrects that.

```
python -m scripts.ijpe.historical_replay run --seeds 0-9 --workers 8
python -m scripts.ijpe.historical_replay summary
```

### A. Experiment provenance

| Experiment | Picker assignment | Tour sequence | Pick sequence / routing | Start-time semantics | Availability | Validates what? | Class |
|---|---|---|---|---|---|---|---|
| Order validation (`order_validation.py`; `scenarios/ijpe` defaults, `pause_threshold_s=null`) | recorded login (`RecordedPlan`) | recorded | recorded sequence (`GivenSequence`) | every tour anchored to its recorded start | none (anchored) | per-order time of the submitted and calibrated deterministic time models | HISTORICAL REPLAY |
| `calibrated_recorded` (`variants=calibrated decisions=recorded cosy_repo=recorded_ushape`) | recorded login | recorded | U-shape (re-routed) | first tour anchored, later tours chained | recorded presence; recorded pauses and stops over 5 min as departures | trace-driven time model, 16.26 s per line | HISTORICAL REPLAY (re-routed) |
| `calibrated_fifo` and the system-level FIFO runs (`variants=calibrated`) | pull (`decisions/pull.yaml`, today `EDDScheduler`; documented as FIFO) | policy | U-shape | chained | recorded presence and pauses | diagnostic of pull with recorded pauses | DIAGNOSTIC HYBRID |
| Fitted non-picking validation (`non_picking_validation.py`) | pull (recorded assignment run only as a diagnostic) | policy | U-shape | chained | recorded roster; fitted breaks drawn | fitted breaks, setup and line time at system level | DISTRIBUTION-DRIVEN |
| Capacity validation A to D+k (`capacity_validation.py`, `variants=calibrated source.presence=arrival`) | pull (`EDDScheduler`) | policy | U-shape | chained | recorded arrivals, never leave; fitted or fixed breaks | capacity and staffing under a pull policy | DISTRIBUTION-DRIVEN |
| Week configurations A to OG (Sections 6 to 12) | EDD pull, any picker | policy (EDD) | U-shape | each picker takes the next due tour when free | the configuration's roster | counterfactual operation on historical demand | DISTRIBUTION-DRIVEN |
| **Historical replay, anchored** (this section) | recorded login | recorded | recorded sequence | every tour anchored | none | per-order execution with the fitted times | HISTORICAL REPLAY |
| **Historical replay, constrained** (this section) | recorded login | recorded | recorded sequence | first tour anchored, later tours when the login's picker is free | recorded arrival, never leaves; the login's recorded break spells | system-level reproduction of the recorded plan with one picker per login | HISTORICAL REPLAY |
| Historical replay, constrained, U-shape (this section) | recorded login | recorded | U-shape | as constrained | as constrained | the effect of routing alone | DIAGNOSTIC HYBRID |

### B. Replay implementation and assertions

- **Entry point.** `scenarios/ijpe` with `decisions=recorded` (one push:
  `RecordedPlan` gives each recorded tour to its recorded login, in the order
  of first lines) and `cosy_repo=recorded` (`RecordedIA`, `RecordedTours`
  with one tour per recorded order, `GivenSequence` through the recorded line
  order).
- **Recorded tours.** `recorded_tours` in `casim.sources.recorded` forms
  them, one per (login, order), lines in recorded order.
- **Recorded overlaps.** Overlapping orders of a login are not merged. They
  run one after the other in the order of their first lines.
- **Source changes.** The day source (`scenarios/ijpe/source.py`) now
  accepts fitted times in an anchored run, `breaks: recorded` (the login's
  break spells from `week.json`) and `fit` (choose `non_picking/week.json`,
  the fit O uses). The six `ijpe_replay` baselines compare equal.
- **Assertions per run** (`historical_replay.check`), passed for all 120
  recorded-sequence runs:
  1. every order ran on its recorded login;
  2. every login's tours started in the order of their recorded first lines;
  3. every tour picked its lines in recorded order.

  They also count the tours that overlap an earlier order of their login in
  the record: 3, 53, 45, 87, 53 and 1, Saturday to Friday, 242 in all.
- **Workload.** The same 1,414 orders, lines and quantities as everywhere else
  (Section 10).
- **Regression test.**
  `tests/verification/test_recorded_replay.py::test_the_recorded_plan_keeps_assignment_tour_order_and_line_order`
  covers assignment, tour order and line order on the public synthetic replay.

### C. Anchored replay: execution

Means of 10 seeds. Fitted line and setup times from `week.json`, unchanged.

| Orders | n | Record, net of breaks inside: mean / median / 90th percentile (min) | Model, first to last pick: mean / median / 90th percentile (min) | Bias, min | MAE, min |
|---|---:|---|---|---:|---:|
| One-person | 1,040 | 18.6 / 16.1 / 34.0 | 18.5 / 17.1 / 32.0 | -0.16 | 5.7 |
| Overlapping another order of the login | 374 | 27.9 / 25.9 / 48.7 | 21.7 / 20.0 / 39.3 | -6.1 | 10.2 |

- **One-person orders.** Execution is reproduced: line times, walking
  through the recorded sequence, and in-tour stops.
- **Overlapping orders.** Their recorded spans include time when the login
  was confirming lines of the other order, so they are not one order's
  execution time.
- **Start times and completions are not a capacity measure in this mode.** A
  tour is held to its recorded start, which reproduces the recorded gap before
  it, and then draws a setup from a pool whose samples are those same gaps. The
  gap is counted twice. This is why tours start 39 minutes late on average
  even for one-person orders, and why 179.6 orders are unfinished at 14:30.

### D. Constrained replay: the recorded plan with one picker per login

| Day | Orders | By 10:00 (WMS) | By 12:00 (WMS) | Done by 14:30 | Unfinished at 14:30 | After 15:00 | After 16:00 | Recorded overlap tours | Tour h | Login delay, mean / max min |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| Sat | 233 | 131 (119) | 194 (210) | 232 | 1.3 | 0.2 | 0.0 | 3 | 94.2 | 8 / 139 |
| Mon | 259 | 108 (123) | 164 (187) | 210 | 48.9 | 37.4 | 20.2 | 53 | 101.4 | 7 / 246 |
| Tue | 263 | 105 (118) | 160 (185) | 213 | 50.1 | 39.0 | 21.1 | 45 | 120.1 | 48 / 249 |
| Wed | 306 | 107 (138) | 165 (222) | 232 | 73.6 | 58.8 | 29.4 | 87 | 145.8 | 83 / 311 |
| Thu | 272 | 95 (120) | 161 (191) | 218 | 54.2 | 43.1 | 26.3 | 53 | 114.9 | 72 / 304 |
| Fri | 81 | 16 (8) | 41 (36) | 71 | 9.8 | 4.7 | 0.6 | 1 | 27.8 | -4 / 79 |
| Week | 1,414 | 561 (626) | 885 (1,031) | 1,176 | 237.9 (214 to 263) | 183.2 | 97.6 | 242 | 604.2 | |

Each day is replayed on its own, so no work carries over between days.
"Login delay" is the model's last tour end minus the login's recorded last
line.

| Login-days | Count | Mean delay at the end, h | Unfinished at 14:30 (mean per seed) |
|---|---:|---:|---:|
| With a recorded overlap | 52 | +1.38 | 207.6 |
| Without | 43 | -0.24 | 30.3 |

- **The recorded plan cannot be executed with one picker per login.** 87 %
  of the unfinished orders sit on the 52 login-days whose record shows
  overlapping orders. A login's delay grows by about 0.65 h for each hour of
  recorded overlap (correlation 0.40).
- **Logins without overlaps finish early.** Their 30 unfinished orders are
  end-of-day effects: in the record they were completed in the final minutes
  before the 14:30 cut. About 61 of the 238 unfinished orders are orders the
  record completed only after 14:15.
- **Routing is a small effect.** U-shape instead of the recorded sequence adds
  5.5 h of tour time and 2.6 unfinished orders.

### E. Revised root-cause assessment

| Source | Evidence | Size | Status |
|---|---|---|---|
| Processing-time model (line and setup) | anchored replay, one-person orders | bias -0.16 min per order | ruled out as a cause |
| Routing | constrained replay, U-shape against recorded sequence | +5.5 h, +2.6 unfinished | minor |
| Assignment and sequencing policy | EDD pull (O: 104.8 unfinished, with carry-over) against historical assignment (237.9, without carry-over) | historical assignment is worse | not the cause; EDD **hides** part of the problem by moving work to free pickers |
| Overlapping records under one login | constrained replay: 207.6 of 237.9 unfinished on overlap logins; delay about 0.65 h per overlap hour | 58.8 h of model work beyond recorded login time (Section 10) | verified as the main obstacle |
| End-of-day cut at 14:30 | unfinished orders on logins without overlap; about 61 orders the record completed after 14:15 | about 30 to 60 orders | verified; a measurement effect of the 14:30 count |
| Workforce availability (start groups, Saturday end) | only in the EDD configurations | not tested by the replay, which uses recorded arrivals | out of scope for historical replay |
| Second worker under one login | speed, rate and coverage tests on the WMS records alone (Sections 5 and 12) | 68.7 h of stream time | supported, independent of any policy; not uniquely identified |

### F. Corrections to previous conclusions

| Earlier statement (section) | Experiment, actual policy | Status |
|---|---|---|
| "O fails baseline validation: 105 historically completed orders unfinished" (10, 11) | week, EDD pull | **Rescoped.** It is a counterfactual EDD simulation on historical demand, not a historical replay. With historical assignment the number is 237.9 (without carry-over), and the cause is the same: overlapping records under one login. |
| "Assignment and scheduling lose no time" (10) | EDD pull | **Rescoped to EDD.** It says nothing about the WMS's decisions. Under historical assignment, the work of an overlap login cannot move to free pickers, and that is where the delays sit. |
| "Availability is not the cause; no presence closes the gap" (10, 12) | EDD pull, O variants | **Rescoped.** It holds for O's roster under EDD. The replay uses recorded arrivals and does not test rosters. |
| "Friday's shortfall is Thursday's backlog" (12) | week, EDD pull with carry-over | **Rescoped.** It is true in the week model. In the day replay there is no carry-over, and Friday's 9.8 unfinished orders are end-of-day effects. |
| "The whole Wednesday and Thursday deficit is the work-content difference on days with concurrent streams" (10, 12) | the identity uses record-only quantities and roster-free per-order demand | **Survives**, and the replay confirms it per login. |
| Time accounting, breaks and break slots, the 954 h table, the reconciliation of 608.5 h, the speed, rate and coverage tests (2 to 5, 12) | record only, or per-order demand that does not depend on policy | **Survive.** The recorded-sequence demand is 604.2 h against 608.5 h with U-shape. |
| "CASIM cannot reproduce the historical workload" (summary) | EDD | **Replaced.** CASIM reproduces per-order execution (anchored replay). The recorded plan cannot be executed with one physical picker per login on days with overlapping records. |
| validation.md, capacity and staffing (A to D+k) | pull, which `decisions/pull.yaml` today runs with `EDDScheduler` (the text says FIFO) | **Rescoped.** These are pull-policy capacity results, not historical replay. They are not rerun here. |

### G. Next decision

- **What the corrected replay validates.** It is a credible historical
  validation of execution: per-order times, routing through the recorded
  sequence, setup and line accounting.
- **What it cannot validate yet.** It is not a system-level baseline. The
  recorded plan contains 242 tours on 52 login-days that overlap another order
  of the same login, and one picker per login cannot execute them in the
  recorded time.
- **What remains is one WMS ambiguity.** Either a second person scanned with
  the login, or those timestamps do not show when the picks were made. If a
  second person did, a constrained replay that gives each concurrent stream
  its own resource is the correct historical reconstruction. It would
  reconstruct the record and would not be an exogenous roster. It is not
  implemented yet.

The partner question stays the one in Section 12.8.

## 14. Physical-Worker Reconstruction and Historical Replay Correction

This section tests the shared-login hypothesis on the replay of Section 13. A
WMS login is an observed identifier and is not taken as proof that one person
executed every order recorded under it. Every order keeps its recorded login;
a worker is the person who executes it in a reconstruction. The streams and
the assignment below are inferred from the WMS records alone. No simulation
result enters them. The fitted processing times of Section 13 remain the
reference and are not overwritten. The orders, their recorded logins, the
order of the tours and the line order inside each order are kept throughout.
No EDD, FIFO, replanning or reassignment by a policy is used.

Baseline. The constrained replay of Section 13 (`scripts/ijpe/historical_replay.py`)
was rerun as R0 by `scripts/ijpe/physical_streams.py`. All 180 facts files
(3 tables, 10 seeds, 6 days) are byte-identical to the stored run. All 1,414
orders are present on every run. The plan assertions of Section 13.B hold
(order on its login, tours in recorded order, lines in recorded order), and no
picker runs two tours at once. R0 leaves 237.9 orders unfinished at 14:30
(range 214 to 263 over seeds 0 to 9).

### 14.1 Reconstruction algorithm and timestamp assumptions

Per login-day, the orders are partitioned into streams. Two orders of one
stream must not conflict. The partition is a deterministic greedy colouring
in the order of each order's first line start, so stream 0 holds the login's
first order and is taken to be the login owner's. An order is never split and
its lines are never reordered. Travel uses the warehouse graph of the
replay and the modelled speed of 2.306 m/s. Three readings of the timestamps
give three conflict rules:

| Rule | What is physical | Two orders conflict when |
|---|---|---|
| confirmed | line ends (confirmations) only | a consecutive pair of the login's confirmations, from the two orders, is closer in time than the walk between their pick nodes |
| confirmations | line ends only | the later order's first confirmation comes before the earlier one's last confirmation plus the direct walk |
| strict | line starts and ends | the later order's first line start comes before the earlier one's last line end plus the walk to the depot and out again |

The confirmed rule is a physical impossibility for one person under any
reading of the timestamps. The strict rule is how the simulation executes a
tour (from setup to the last line), so the replay uses it. The difference
between the rules is the part that depends on the timestamp semantics.

Within orders, the same speed test finds impossible transitions as well:
3,565 of 56,300 consecutive confirmations inside one order (6.3%) are closer
than the walk. This is the recording noise that no reconstruction can remove
without splitting orders. Between two different orders of one login the rate
is 2,892 of 6,590 (43.9%), seven times the noise rate.

### 14.2 Minimum streams per login and day

| Day | Login-days | Multi-stream login-days (confirmed / confirmations / strict) | Extra streams (strict) | Extra-stream orders (confirmed / strict) | Extra-stream hours (confirmed / strict) | Max streams of a login | Peak open orders (strict / active) | Workers present (peak) |
|---|---:|---|---:|---|---|---:|---|---:|
| Sat 11 | 21 | 0 / 2 / 7 | 8 | 0 / 16 | 0.0 / 5.4 | 3 | 21 / 20 | 25 |
| Mon 13 | 17 | 11 / 11 / 11 | 14 | 32 / 58 | 10.3 / 15.7 | 3 | 18 / 15 | 17 |
| Tue 14 | 16 | 12 / 12 / 13 | 18 | 31 / 47 | 14.4 / 19.3 | 3 | 19 / 19 | 19 |
| Wed 15 | 19 | 15 / 15 / 17 | 29 | 60 / 81 | 30.5 / 40.0 | 4 | 25 / 23 | 20 |
| Thu 16 | 15 | 12 / 12 / 12 | 21 | 34 / 53 | 16.8 / 23.6 | 4 | 25 / 25 | 18 |
| Fri 17 | 7 | 1 / 1 / 4 | 4 | 1 / 4 | 0.3 / 1.0 | 2 | 8 / 8 | 7 |
| Week | 95 | 51 / 53 / 64 | 94 | 158 / 259 | 72.2 / 105.1 | 4 | | 106 login-days |

Extra-stream hours are the first-to-last-line spans of the orders outside
stream 0. "Active" occupancy drops every line and every in-order gap of at
least 10 minutes (a held-open line or a pause), which is the most lenient
reading of an open order. "Workers present" counts all login-days of the
partner's export inside their recorded presence (first record minus the
215 s first setup, to the last record), including the 11 login-days without
zone lines.

Saturday and Friday need extra streams only under the strict rule. Their
conflicts are line starts that precede the previous order's end, or depot
walks that do not fit. None of them is a confirmed impossibility. On Monday to
Thursday the confirmed rule alone already requires 60 extra streams with 158
orders.

After the strict partition, 3,629 impossible transitions remain inside the
streams, all of them between two lines of one order and none between two
orders. There are more than the 3,565 counted per login, because in a login's
merged sequence other orders' confirmations had separated some pairs of lines
of one order.

### 14.3 Can the existing workforce execute the extra streams?

Each order outside stream 0 is a job. It is offered to the workers already
present that day, one job at a time in order of its first line start. A worker
is a login-day of the partner's export. A worker may take the job only if all
of the following hold:

- the job, with the walk from the depot and back, lies inside the worker's
  recorded presence;
- it touches none of the worker's own records (its stream-0 orders with
  their walks, and its records outside the cohort lines);
- it touches none of the jobs the worker already took;
- it touches none of the worker's break spells (`break_spells` of
  `week.json`).

Absence of scans is not taken as availability outside the recorded presence.
The job's own login is never its helper. Among the admissible workers, the one
that took the previous job of the same stream is kept. Otherwise the one with
the shortest idle gap around the job is chosen, then the lowest number. No
worker is added. Three variants:

- zone: only the 95 zone login-days, strict occupancy;
- cross: also the 11 login-days with records outside the zone only;
- lenient: cross, with active occupancy for both the job and the worker's
  own orders (idle pieces of 10 minutes or more are free).

| Variant | Jobs | Assigned | Left with their login | Job hours assigned | Helpers (outside the zone) |
|---|---:|---:|---:|---:|---:|
| zone | 259 | 65 | 194 | 15.2 of 111.5 | 37 (0) |
| cross | 259 | 107 | 152 | 30.8 of 111.5 | 47 (10) |
| lenient | 259 | 115 | 144 | 36.1 of 111.5 | 51 (10) |

Physical workers used: every variant uses only the partner's login-days (95
zone workers; with cross and lenient, also 10 of the 11 outside login-days).
The number of people never exceeds 25, 17, 19, 20, 18 and 7.

Why the rest cannot be assigned. For each job left, every candidate worker is
blocked. In the zone variant the blocking reasons over candidate workers are
these: own records 2,580; outside presence 392; break spell 91; another job
already taken 50. Only 37 of the 194 jobs have a candidate blocked solely by
another job, so a different matching could gain at most 37 orders. The
dominant constraint is that the other workers were recording their own work at
the same time.

The headcount bound confirms this independently of any matching. Under the
most lenient reading (active occupancy), more orders are being worked at the
same moment than there are people logged in:

| Day | Minutes with active orders above workers present | Max excess | Worker-hours above available (present and not in a break spell) |
|---|---:|---:|---:|
| Sat 11 | 0 | 0 | 0.0 |
| Mon 13 | 15 | 3 | 0.8 |
| Tue 14 | 18 | 2 | 0.5 |
| Wed 15 | 57 | 5 | 4.0 |
| Thu 16 | 47 | 9 | 3.3 |
| Fri 17 | 4 | 1 | 0.1 |

The minimal conflicting intervals (active orders above available workers)
include Wednesday 07:02 to 07:17 (5 too many), 09:33 to 09:53 (4) and 13:33 to
13:53 (6), and Thursday 13:38 to 14:02 (9) and 06:03 to 06:17 (3). In these
intervals no assignment to the people of the partner's count can execute the
recorded picking in person. The constraint that makes them infeasible is the
headcount itself, not travel or breaks. Under the strict reading the excess is
9.4 worker-hours above present (48.2 above available, most of it orders held
open across a break spell).

### 14.4 Inactivity and setup time that may be counted twice

The fit (`scripts/ijpe/fit_non_picking.py`) already gives no sample from an
order that overlaps another order of its login, no setup sample next to such
an order, and no break sample from such a login-day. What it cannot see is
the helper's side: if a worker executed another login's order during a gap of
its own login, that gap enters the worker's setup or line samples as
inactivity although it was work.

The correction uses the fit's own mechanism. Intervals in `foreign` are
records outside the replayed lines, and the fit already treats them as work.
An assigned job is added to its helper's `foreign` intervals, and nothing else
changes. No sample is removed because another login was merely active at the
same time. Only the gaps of a worker who took a job in the reconstruction are
touched.

| Fit variant | Assignment | What counts as work | Setup samples (h) | Line samples (n, h) |
|---|---|---|---:|---|
| r0 (reference) | none | records only | 69.4 | 43,954, 266.0 |
| r2 (central) | zone | the job with its walks | 63.3 | 43,725, 264.3 |
| r2x (upper bound) | lenient | the whole idle gap that holds the job | 56.7 | 43,596, 259.3 |

Sample sums over all six days, net of walks and breaks as in the fit.

- **Verified double counting: none.** No record links a worker to another
  login, so no interval is established as counted twice.
- **Under the zone reconstruction:** 6.1 h of setup and 1.6 h of line time
  (229 line samples become bookkeeping) would be counted twice.
- **Upper bound:** 12.6 h and 6.7 h.

The r0 leave-one-day-out fits rebuilt by the script equal the reference day
fits (`non_picking/<day>.json`, asserted), so the corrected fits differ from
the reference only by the correction. They are written to
`non_picking/streams/{r0,r2,r2x}/<day>.json`. Each holds the fit of the other
five days and the day's own recorded break spells, which are observations of
the day and not fitted quantities. The reference fits are unchanged.

The current fit can be used without modification as the reference. The
potential double counting is at most 19.3 h of pool time (5.8% of setup and
line samples together) and 7.7 h (2.3%) under the zone reconstruction. Section 14.5
tests what it does to the replay.

### 14.5 R0, R1 and R2: the corrected replays

All modes run the constrained replay of Section 13. Each order is a tour in
its recorded line order. Each worker runs its tours in recorded order and
starts each one when free. The first tour waits for its recorded start. The
login's recorded break spells are timed absences. They use the same 1,414
orders and seeds 0 to 9, paired: an order's line times come from a stream of
seed, day and order, so they are equal across modes. The modes differ only in
the worker of the reassigned orders and in the fit file. Every run passed the
assertions of `physical_streams.check`:

- every order is present;
- every order is on its assigned worker, or on its login when unassigned;
- tours are in recorded order;
- lines are in recorded order;
- no worker runs two tours at once.

| Mode | Streams | Fit | Unfinished at 14:30 (mean; range) | By 10:00 (WMS 626) | By 12:00 (WMS 1,031) | By 14:30 (WMS 1,414) |
|---|---|---|---:|---:|---:|---:|
| R0 | one worker per login | week (in-sample) | 237.9 (214 to 263) | 561 | 885 | 1,176 |
| R1 | zone assignment | week | 219.2 (197 to 238) | 575 | 905 | 1,195 |
| R1x | lenient assignment | week | 190.2 (168 to 214) | 615 | 943 | 1,224 |
| R0L | one worker per login | leave one day out, r0 | 238.8 (217 to 259) | 561 | 886 | 1,175 |
| R1L | zone assignment | r0 | 219.4 (198 to 239) | 575 | 905 | 1,195 |
| R2L | zone assignment | r2 (central correction) | 205.3 (186 to 224) | 589 | 921 | 1,209 |
| R1Lx | lenient assignment | r0 | 190.9 (174 to 212) | 616 | 944 | 1,223 |
| R2Lx | lenient assignment | r2x (upper-bound correction) | 153.3 (139 to 173) | 647 | 986 | 1,261 |
| Rstreams (bound, not a workforce model) | a person of its own per stream | week | 81.9 (72 to 102) | 753 | 1,090 | 1,332 |

The leave-one-day-out fit changes R0 by 0.9 orders, so the in-sample fit of
Section 13 does not drive the result. The answer to the main question: of
R0L's 238.8 unfinished orders,

- the workforce-conserving zone reconstruction removes 19.4 (R1L);
- with the central double-counting correction, 33.5 in all (R2L, 205.3 left);
- with every generous choice (outside-zone helpers, idle pieces free, whole
  gaps removed from the fit), 85.5 (R2Lx, 153.3 left).

Unfinished orders by login group (week, mean over seeds). "Confirmed overlap"
covers the 51 login-days with a confirmed impossible transition between two
of their orders (961 orders); the other 44 login-days hold 453 orders.

| Mode | Confirmed-overlap login-days | Other login-days |
|---|---:|---:|
| R0L | 218.2 | 20.6 |
| R1L | 197.1 | 22.3 |
| R2L | 185.2 | 20.1 |
| R2Lx | 138.6 | 14.7 |
| Rstreams | 67.3 | 14.6 |

Unfinished orders by day:

| Mode | Sat | Mon | Tue | Wed | Thu | Fri |
|---|---:|---:|---:|---:|---:|---:|
| R0L | 1.0 | 43.5 | 51.6 | 76.2 | 56.9 | 9.6 |
| R1L | 0.6 | 37.2 | 46.0 | 70.6 | 55.4 | 9.6 |
| R2L | 0.4 | 34.1 | 43.6 | 67.0 | 51.6 | 8.6 |
| R2Lx | 0.1 | 28.9 | 28.1 | 52.5 | 37.1 | 6.6 |
| Rstreams | 0.5 | 17.4 | 20.3 | 13.6 | 21.7 | 8.4 |

Hours over the week (mean over seeds):

| Mode | Physical workers | Worker-hours present to 14:30 | Busy to 14:30 | Utilization | Tour hours | Setup hours | Concurrent hours taken by helpers |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0L | 95 | 682.6 | 514.8 | 0.75 | 604.3 | 113.1 | 0.0 |
| R1L | 95 | 682.6 | 522.8 | 0.77 | 603.8 | 112.5 | 15.2 |
| R2L | 95 | 682.6 | 520.0 | 0.76 | 594.2 | 103.3 | 15.2 |
| R1Lx | 105 | 745.1 | 534.7 | 0.72 | 604.2 | 113.0 | 31.8 |
| R2Lx | 105 | 745.1 | 525.8 | 0.71 | 578.2 | 93.8 | 31.8 |
| Rstreams | 95 + 94 stream persons | (not a roster) | 576.1 | | 602.3 | 111.4 | |

Present hours are the recorded presence of the workers used (first record
minus the first setup, to the last record or 14:30). Busy hours are tour time
before 14:30.

Order durations. Line times depend only on the order, so R0 and R1 have
identical per-order durations. For orders of single-stream login-days, the
mean model span minus the recorded span is −3.5, −14.8, +0.9, −17.9, −5.4 and
−4.1 minutes by day, and the MAE is 7.8 to 22.0 minutes. The recorded spans
include break spells held inside orders. Net of those, the anchored replay of
Section 13.C remains the order-duration validation: 18.5 against 18.6
minutes, MAE 5.7. The corrected fits move the daily mean span error by at
most 0.1 minute (r2) and 0.9 minute (r2x).

### 14.6 Intraday completions

Cumulative completions, week, mean over seeds:

| Time | WMS | R0L | R1L | R2L | R1Lx | R2Lx | Rstreams |
|---|---:|---:|---:|---:|---:|---:|---:|
| 07:00 | 146 | 129 | 134 | 137 | 140 | 148 | 161 |
| 08:00 | 319 | 289 | 296 | 302 | 314 | 332 | 399 |
| 09:00 | 500 | 442 | 452 | 462 | 486 | 515 | 608 |
| 10:00 | 626 | 561 | 575 | 589 | 616 | 646 | 753 |
| 11:00 | 817 | 725 | 741 | 755 | 782 | 816 | 927 |
| 12:00 | 1,031 | 886 | 905 | 921 | 944 | 986 | 1,090 |
| 13:00 | 1,124 | 1,006 | 1,030 | 1,047 | 1,064 | 1,109 | 1,204 |
| 14:00 | 1,285 | 1,111 | 1,135 | 1,148 | 1,166 | 1,204 | 1,292 |
| 14:30 | 1,414 | 1,175 | 1,195 | 1,209 | 1,223 | 1,261 | 1,332 |

- **R2Lx** matches the WMS to 11:00 (816 against 817) and then falls behind,
  by 45 orders at 12:00 and 153 at 14:30. The WMS completes 129 orders between
  14:00 and 14:30; R2Lx completes 57.
- **Rstreams** runs ahead from 08:00, by 127 orders at 10:00 (+20%), and still
  leaves 82 orders. A person per stream does not reproduce the record either:
  it overstates morning throughput and understates the end of the day, the
  same pattern as the EDD diagnostic G of Section 12.
- **None of the workforce-conserving modes** runs ahead of the WMS by more
  than 20 orders at any hour, so no compensating early-throughput error
  appears.

### 14.7 Remaining physical contradictions

1. **More concurrent orders than people.** The recorded concurrency exceeds
   the people logged in (Section 14.3): 6.4 worker-hours above the people
   present, under the most lenient reading, on Monday to Friday. The largest
   intervals are Thursday 13:38 to 14:02 (9 orders more than people) and
   Wednesday 13:33 to 13:53 (6). No assignment within the partner's counts can
   execute these intervals in person.
2. **Extra-stream work no present worker can take.** 144 to 194 of the 259
   extra-stream orders (75 to 96 of 111.5 job hours) have no admissible worker,
   mainly because every candidate was recording its own work at the time. They
   stay sequential on their login. The confirmed-overlap login-days hold 139 to
   185 of the remaining unfinished orders.
3. **Recording noise inside orders.** 3,629 consecutive line confirmations
   inside one order (6.4% of within-order transitions) are faster than walking.
   This is noise the replay cannot reproduce, since it walks every line.
4. **End-of-day surge.** The WMS completes 129 orders in its last 30 minutes.
   Even a replay with a person per stream completes 40 in that half hour and
   leaves 82 orders, 67 of them on confirmed-overlap logins. Unlimited
   concurrency therefore does not close the gap. Part of the residual lies in
   the chained execution itself: every gap between two tours is a setup drawn
   from the pool, rather than the recorded gap.

### 14.8 Implications for the historical WMS replication

Outcome B: concurrency explains part of the discrepancy, not all of it.

- **Represented with the existing workforce,** concurrency removes 19 to 86
  of the 239 unfinished orders, depending on the generosity of the
  assumptions. 153 to 219 remain.
- **The shared-login hypothesis cannot be completed within the partner's
  counts.** The records require more simultaneous order work than there were
  people present, so the extra streams cannot all be colleagues from the same
  shift. Either more people worked than the export lists (people with no login
  of their own in the morning export), or the records of overlapping orders
  are not a physical timeline.
- **Removing a demonstrably double-counted gap** changes the result by 14
  orders (central) to 38 orders (upper bound). The current fit is not the
  cause of the gap.
- **What is validated** is unchanged from Section 13. Per-order execution
  (anchored replay) passes. Daily and intraday completions fail on Monday to
  Thursday. Physical workforce capacity cannot be checked, because the record
  holds more concurrent work than the workforce. Saturday is within 1 order
  and Friday within 6.6 to 9.8 orders in every mode.
- **Remaining uncertainty about identities:** no record links a person to
  another login. Every assignment above is a feasible interpretation, not an
  identification.

### 14.9 Recommendation for the CASIM modelling approach

1. **Keep the reference fit and R0 as the historical replay baseline.** Report
   R1L and R2L as the workforce-conserving reconstruction, and R2Lx and
   Rstreams as bounds. Do not adopt a refit: the correction is small,
   unverified and not needed for the per-order validation.
2. **State historical replication as passed per order and on Saturday.** On
   Monday to Thursday it is not passed at system level; Friday falls short by
   7 to 10 orders. The cause is quantified: concurrent records above the
   people present, and extra-stream work no present worker could take.
3. **Leave the operational scenario model unchanged.** Do not transfer the
   reconstruction to `scenarios/ijpe_week`. The assignment uses each login's
   future recorded gaps, so it cannot be a decision input, and it does not
   reproduce the record. The workforce basis stays the partner's counts.
4. **Ask the partner one question.** Did staff without a login of their own
   in the morning export, such as a later shift, temporary workers or
   supervisors, scan under the logins of Monday to Thursday? Name the
   intervals of Section 14.3, for example Thursday 13:38 to 14:02, as
   examples. A badge or time-clock list per day would settle the headcount;
   scanner device IDs per record would settle the identities. Either one turns
   the reconstruction from a feasibility test into an identification.

## 15. Implementation

- `scenarios/ijpe_week/source.py`, roster options; the default is unchanged
  and both week baselines compare equal:
  - `presence: recorded`, `presence: groups` (with `groups`);
  - `breaks: recorded`, `breaks: fitted`, `breaks: drawn`;
  - `second_streams` (diagnostic);
  - `picker_ids: per_day` (first setup per picker-day; default `per_week`);
- `scenarios/ijpe/source.py`: `fit` (another fit file), `breaks: recorded`, and
  fitted times in an anchored run (the historical replay of Section 13); the six
  `ijpe_replay` baselines compare equal.
- `scripts/ijpe/historical_replay.py`: the anchored and constrained replays and
  their plan assertions.
  - a list of breaks now applies only to the pickers present at its start.
- `scripts/ijpe/fit_non_picking.py` writes `break_spells` and `break_draws`
  into `week.json`. All other keys and the day fits are byte-identical.
- `scripts/ijpe/workforce_audit.py` holds every table of this document.
- `scenario.yaml` keeps A as the default and holds O's start groups. Its
  comment states that A is not time-consistent.
- `scripts/ijpe/physical_streams.py`: the stream reconstruction, the
  assignment to the present workforce, the double-counting correction (through
  the fit's `foreign` intervals), the leave-one-day-out fits and the R0 to R2
  replays with their assertions (Section 14).
- `scenarios/ijpe/source.py`: `workers` (per day order -> worker). The order
  keeps its login in `login_by_order`. A worker past the zone logins is a login
  of the day with records outside the zone only. The default is null, and the
  `ijpe_replay` baselines compare equal.
- Tests: `tests/test_ijpe_week_source.py`, `tests/verification/test_recorded_replay.py`,
  `tests/test_ijpe_physical_streams.py`.
