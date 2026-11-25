# Validation results for the manuscript (replaces Section 5.2 and Figure 8)

Manuscript-ready text. Internal notes, configurations and the first-line sensitivity run are
in `docs/ijpe/validation_notes.md`.

## 1. Execution-time validation (held out)

**Tested quantity.** The within-order confirmation interval: the time from an order's
first to its last pick confirmation, in the WMS (`ENDE_ZEIT`) and in CASIM (`pick_end`).
It contains the walks between lines and the times of the second to last line, and
excludes tour setup, travel to the first line and the first line itself. It is elapsed time
between confirmations: neither a tour duration nor, in the WMS, necessarily uninterrupted
physical picking time. CASIM does not interrupt an order.

**Design.** Leave one day out over the six study days. Line-time distributions,
order-factor spread, setup and break distributions are fitted on five days. The held-out
day contributes only its orders, lines, quantities and recorded pick locations; each order
is one tour routed with U-shape. 40 replications per day. Point prediction: the median of
an order's replications; 90 % predictive interval: their 5–95 % quantiles. Errors and
coverage are counted per order.

**Cohort.** 686 of the 1,414 recorded orders: 61 have fewer than two lines, and 667 have
another record of the same login confirmed inside their interval (an interleaved order, a
line without a pick location, or a record outside the modelled area). WMS intervals are
used as recorded.

**Table 1.** Held-out execution-time validation (minutes).

| Orders | n | Mean, observed | Mean, predicted | MAE | 90 % PI coverage |
|---|---:|---:|---:|---:|---:|
| All eligible | 686 | 19.7 | 19.4 | 6.5 | 84 % |
| Without an observed gap ≥ 10 min | 612 | 16.0 | 18.8 | 3.9 | 91 % |
| With an observed gap ≥ 10 min | 74 | 50.6 | 24.9 | 27.8 | 30 % |

Rows 2 and 3 split the cohort after the fact by whether the WMS record of the order holds
a gap of at least 10 minutes between two consecutive confirmations (the break threshold of
the calibration, fixed beforehand). The split uses observed data and is not available
before execution.

**Results.**

- *Complete cohort.* The held-out predictive distribution reproduces the observed one in
  location (mean 19.4 against 19.7 min, median 16.4 against 15.8 min; Figure X(a)), but its
  upper tail is shorter (90th percentile 36.9 against 41.6 min). At order level the MAE is
  6.5 min (RMSE 11.6 min), and 84 % of orders fall in their 90 % predictive interval, below
  the nominal 90 %. A matching pooled distribution therefore does not imply accurate
  predictions for single orders.
- *Where the errors occur (diagnostic).* The errors concentrate in the 74 orders (10.8 %)
  whose record holds a gap of at least 10 minutes (Figure X(b)). For them the predicted
  intervals are about half the observed ones (24.9 against 50.6 min) and only 30 % fall in
  their 90 % interval. For the other 612 orders the model is slightly long (mean 18.8
  against 16.0 min, mean error of the point prediction +1.2 min), the MAE is 3.9 min and coverage is 91 %. The
  data do not show what happens in these gaps.
- *Typical against exceptional intervals.* The model predicts the elapsed confirmation
  interval of orders without a long gap with nominal coverage; it does not predict long
  gaps inside an order, and their occurrence cannot be identified in advance.
- *Order size and day.* Errors grow with order size (MAE 3.3, 5.8 and 11.8 min for 11–30,
  31–60 and more than 60 lines); orders of 2–10 lines (n = 34) are predicted too short.
  Per-day results are in Table S1 and Figure S1.

**Table S1.** Held-out results per day (minutes).

| Day | n | Mean obs / pred | Median obs / pred | P90 obs / pred | Bias | MAE | RMSE | 80 % PI | 90 % PI |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| Sat 11 Apr | 165 | 21.6 / 20.5 | 17.0 / 18.1 | 45.4 / 37.6 | −2.7 | 7.2 | 12.2 | 0.76 | 0.82 |
| Mon 13 Apr | 121 | 16.5 / 16.0 | 12.7 / 13.4 | 35.1 / 30.7 | −1.7 | 4.9 | 9.3 | 0.75 | 0.85 |
| Tue 14 Apr | 139 | 19.6 / 20.2 | 15.1 / 16.7 | 41.9 / 39.3 | −1.2 | 6.8 | 12.2 | 0.73 | 0.83 |
| Wed 15 Apr | 105 | 23.5 / 21.9 | 19.7 / 17.9 | 50.6 / 43.5 | −3.3 | 8.4 | 14.6 | 0.73 | 0.83 |
| Thu 16 Apr | 109 | 19.5 / 20.5 | 17.6 / 18.1 | 31.4 / 36.3 | −1.0 | 5.9 | 10.0 | 0.78 | 0.88 |
| Fri 17 Apr | 47 | 13.7 / 14.4 | 12.4 / 12.3 | 23.1 / 26.1 | −0.5 | 4.7 | 8.3 | 0.77 | 0.81 |
| Pooled | 686 | 19.7 / 19.4 | 15.8 / 16.4 | 41.6 / 36.9 | −1.9 | 6.5 | 11.6 | 0.75 | 0.84 |

Bias, MAE and RMSE use the per-order point prediction (predicted minus observed); obs and
pred of mean, median and P90 compare the observed orders with all replications.

**Figure X** (`docs/ijpe/figures/execution_time_heldout.png`). *Held-out validation of
within-order confirmation intervals (first to last pick confirmation of an order; 686
orders, six days, each predicted from the other five, 40 replications). (a) Observed WMS
intervals and the pooled held-out predictive distribution (all orders and replications),
2nd to 98th percentile, logarithmic axis. (b) Error of the per-order point prediction
(median of the replications minus observed): boxes 25th to 75th, whiskers 5th to 95th
percentile; n, MAE (min) and 90 % predictive-interval coverage per group. The split by a
gap of at least 10 minutes between two confirmations is read from the WMS record after the
fact and is not a predictor.*

**Figure S1** (`docs/ijpe/figures/execution_time_days_heldout.png`). *As Figure X(a), per
held-out day.*

## 2. System-level throughput plausibility check

**Design.** Each historical day's recorded orders and quantities (all 1,414 orders, the
complete cohort, not the 686 of Section 1) are simulated on their own from an empty
warehouse, without carry-over: all orders released at 05:30, EDD assignment as a pull (a
simulation policy, not the recorded WMS assignment), the execution-time model fitted on all
six days, the
first setup of 215 s at the start of each picker's day, ten seeds. Staffing, primary (L):
the 21, 17, 16, 19, 15 and 7 logins per day with work in aisles 1–8. Sensitivity (P): the
partner's 25, 17, 19, 20, 18 and 7 login-days. Both present 05:30–14:30 with two
30-minute breaks at assumed times (08:30, 11:30).

**Table 2.** Completion profile per day, CASIM mean over ten seeds [min–max].

| Day | Orders | Share done 10:00, WMS / L | Share done 12:00, WMS / L | t50, L − WMS, min | Open at 14:30, L | P: 12:00 / t50 / open |
|---|---:|---|---|---|---|---|
| Sat 11 Apr | 233 | 51 % / 86 % [79–90] | 90 % / 100 % [99.6–100] | −129 [−140, −118] | 0 [0–0] | 100 % / −149 / 0 |
| Mon 13 Apr | 259 | 47 % / 67 % [63–69] | 72 % / 95 % [91–98] | −108 [−122, −87] | 0 [0–0] | as L |
| Tue 14 Apr | 263 | 45 % / 51 % [46–53] | 70 % / 75 % [68–80] | −37 [−48, −14] | 1.5 [0–5] | 89 % / −92 / 0 |
| Wed 15 Apr | 306 | 45 % / 53 % [51–56] | 73 % / 76 % [73–79] | −38 [−65, −26] | 4.1 [0–13] | 80 % / −54 / 0.7 |
| Thu 16 Apr | 272 | 44 % / 51 % [49–53] | 70 % / 75 % [73–77] | −22 [−31, −10] | 1.7 [0–4] | 87 % / −84 / 0 |
| Fri 17 Apr | 81 | 10 % / 95 % [86–99] | 44 % / 100 % [100–100] | −286 [−298, −266] | 0 [0–0] | as L |

t50: time at which 50 % of the day's orders are complete, CASIM minus WMS (negative:
CASIM earlier). On Monday and Friday L and P have the same headcount.

**Figure Y** (`docs/ijpe/figures/system_level.png`). *Share of each day's recorded orders
completed by clock time: WMS (last confirmation of each order) and CASIM with staffing L
(mean and range over ten seeds) and P (mean). Each day simulated independently with all
orders released at 05:30, EDD assignment, two 30-minute breaks at assumed times.*

**Table 3.** Utilisation per day: busy time as a share of the 05:30–14:30 shift per picker
(CASIM: mean over ten seeds [min–max]).

| Day | Logins (L) | WMS, intervals < 10 min | WMS, first to last confirmation | CASIM L | CASIM P |
|---|---:|---:|---:|---|---:|
| Sat 11 Apr | 21 | 38 % | 59 % | 51 % [48–53] | 43 % |
| Mon 13 Apr | 17 | 46 % | 82 % | 67 % [64–70] | as L |
| Tue 14 Apr | 16 | 62 % | 91 % | 84 % [81–88] | 71 % |
| Wed 15 Apr | 19 | 62 % | 89 % | 86 % [83–89] | 81 % |
| Thu 16 Apr | 15 | 66 % | 91 % | 86 % [85–87] | 72 % |
| Fri 17 Apr | 7 | 35 % | 83 % | 45 % [42–50] | as L |
| Week | 95 | 52 % | 81 % | 71 % | 64 % |

WMS: all records of the day's zone logins with a confirmation in the shift (including
work outside the modelled area). The first column counts the intervals between consecutive
confirmations of a login shorter than 10 minutes as busy, the second the whole time from a
login's first to its last confirmation. The export does not show which time between
confirmations is work. CASIM: tour time (setup, travel, picks, return to the depot). On the
submitted definition (busy over available time net of the two breaks, 8 h per picker),
CASIM's utilisation is 80 % under L and 72 % under P for the week.

**Results.**

- Utilisation lies within the WMS range on every day: 71 % of the shift under L for the
  week, against 52 % to 81 % in the WMS, depending on how much of the time between
  confirmations is counted as work. Utilisation is highest on Tuesday to Thursday in both.
- Under L, CASIM completes each day's recorded workload by 14:30 on Saturday, Monday and
  Friday in every seed; on Tuesday to Thursday 1.5, 4.1 and 1.7 orders (at most 5, 13 and
  4) remain open at 14:30. Under P, at most 2 remain open (Wednesday).
- CASIM is faster than the WMS on every day. Half of the orders are complete 22 to 38 min
  earlier on Tuesday to Thursday, 108 and 129 min earlier on Monday and Saturday, and
  286 min earlier on Friday. The intra-day profile resembles the WMS on Tuesday to Thursday
  and does not on Saturday, Monday and Friday.

## 3. Interpretation

- **Supported.** Out of sample, the model reproduces the location of the distribution of
  within-order confirmation intervals, and for orders without a long recorded gap it
  predicts them with an MAE of 3.9 min and nominal coverage. Under the stated staffing
  assumptions, each historical day's workload fits within the shift, at a utilisation
  within the range the WMS confirmations allow (71 % against 52 % to 81 % of the shift).
- **Not reproduced.** The upper tail of the confirmation intervals and the orders with
  long gaps; order-level accuracy for large orders; the historical intra-day completion
  pace, which CASIM exceeds on every day, by 22 to 286 min at the 50 % point. Completing
  nearly all orders by 14:30 is not a replication of the historical day.
- **Not validated.** Tour setup, first-tour preparation, total tour duration, worker
  presence and breaks, other work performed under the same logins, the person behind a
  login, and order release times. These are inputs under stated assumptions.
- **Assumptions of the system-level check.** All orders released at 05:30 (actual release
  times are not recorded); staffing L or P, present 05:30–14:30, two 30-minute breaks at
  assumed times; EDD assignment. L is not established zone capacity; P includes logins that
  worked only in aisle 10; some L logins also performed work outside the model. The export
  ends at 14:30 and may omit work that was not finished by then, so the recorded cohort
  does not establish that the day's physical demand was complete.
- **Consequence for the experiments.** Results are reported as differences between
  policies under common random numbers, and staffing is varied in the sensitivity
  analysis.

## 4. Response to Reviewer 2 (validation)

**Comment.** "The validation only covers order-level processing times. Pick and setup times
seem to be calibrated on the same data. An RMSE of 15.3 minutes and an MAE of 9.3 minutes
are quite high relative to typical order durations. Figure 8 also shows overprediction for
many short orders as well as underprediction for long ones."

**Response.**

1. *Timestamp mismatch.* The submitted comparison measured historic durations from the
   first line's start time to the last line's end time. The WMS start time repeats the
   previous confirmation and is not a physical start, so the historic duration included
   time before the order and, for orders interleaved under the same login, other orders'
   work. The modelled duration contained only travel and a constant handling time
   calibrated on the same days. Figure 8 has been removed.
2. *Corrected measure.* Both sides now measure the interval from an order's first to its
   last pick confirmation, which excludes setup and travel to the first line. Orders with
   another record of the same login inside the interval are excluded (686 of 1,414 orders
   remain).
3. *Held-out test.* All execution-time distributions are fitted leave-one-day-out, and each
   day is predicted from the other five with 40 replications (Section 5.2, Table 1,
   Figure X). The predicted mean is 19.4 min against 19.7 min observed; the order-level MAE
   is 6.5 min and RMSE 11.6 min; 84 % of orders fall in their 90 % predictive interval.
4. *Where the model fails.* Errors concentrate in the 11 % of orders whose recorded interval
   contains a gap of at least 10 minutes between two confirmations (MAE 27.8 min, coverage
   30 %). For the other orders the MAE is 3.9 min and coverage 91 %. This split is made
   after the fact from observed data; the model cannot predict such gaps, and the data do
   not show what they contain. Errors also grow with order size.
5. *Scope.* This validates the within-order confirmation interval only. Setup time,
   first-tour preparation, total tour duration, breaks, worker availability and the person
   behind a login are not observed in the export and are not validated.

**Comment.** "Please add system-level validation, such as daily completion profiles,
makespan and utilisation versus history. Please also comment on whether 47.75 %
utilisation is realistic."

**Response.** We added a daily completion-profile and utilisation check (Section 5.x,
Tables 2 and 3, Figure Y).
Each day's recorded orders are simulated independently with EDD assignment, all orders
released at 05:30 and two staffing assumptions. Under the primary staffing, almost all
orders are completed by 14:30 (at most 13 open in one seed on Wednesday), but CASIM is
faster than the record on every day: half of the orders are complete 22 to 286 min
earlier. We report this discrepancy as found and do not adjust availability to remove it:
the export records logins and confirmations, but not presence, breaks, other work, the
person behind a login or order release, so its cause cannot be determined. The export ends
at 14:30, so the recorded end of the day is not a makespan. The 47.75 % is not realistic:
it was computed with 25 pickers per day present all shift. Utilisation is now reported per
day on the same basis for both sides (Table 3). Under the primary staffing CASIM's pickers
are busy 71 % of the shift over the week (80 % of the available time net of breaks); in the
WMS, the zone logins' confirmations imply 52 % if only intervals under 10 minutes count as
work and 81 % if the whole time from first to last confirmation does. CASIM lies in this
range on every day. The scenarios therefore run at a substantially higher load than the
submitted 47.75 % suggested. An
attempt to replay the recorded login assignments was not physically consistent, because
records of one login overlap in time and the mapping of people to logins is unknown; it is
not used as validation.

**Comment (minor).** "Figure 8 reports n = 1419, while the text reports 1,422."
**Response.** Figure 8 is replaced. The execution-time cohort (686 orders) and the
system-level cohort (1,414 orders) are defined in Section 5.2.
