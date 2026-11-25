# Part I: individual-order time of the final model

This report checks whether the final stochastic processing-time model
predicts the processing time of individual orders, and not only their
distribution. It adds no fitting and no simulation runs to the evidence. All
numbers come from `scripts/ijpe/order_time_validation.py`, which reads
existing outputs and writes order-level rows to
`scenarios/ijpe/outputs/order_time_validation/` (ignored) and aggregates to
the terminal. Each figure in this report is printed by that script.

    python -m scripts.ijpe.order_time_validation

## 1. Provenance

Verified:

- `scripts/ijpe/credibility.py` reads `outputs/capacity_fifo` (configurations
  C and A) and the trace-driven run `outputs/calibrated_recorded`.
- `outputs/capacity_fifo` was written on 19 November between 15:42 and
  16:09 by `capacity_validation.py` at commit 3e81d0a, with FIFO as a pull.
  It holds the complete set: A 1 run, B and C 30 replications each
  (`seed00` to `seed29`), D+2 to D+8 and Dpaper 10 each, all six days.
- `outputs/capacity` is a later, unfinished rerun under EDD (commit 52636c0,
  17:11 to 17:19): A 6 runs and B 143 of 180, with no C. It is not used, and
  it should not be cited.
- The script on disk now writes to `outputs/capacity` under EDD. It no
  longer regenerates `capacity_fifo` by name. This matters for the
  completion curves, which depend on assignment. It does not matter for
  order durations, which do not depend on assignment (next point).
- An order's duration in CASIM depends only on its own line draws (stream
  seeded by seed, day and order, `process_truth.drawn`) and its U-shape
  route. A rerun of C, replication 0, on 11 and 16 April with the current
  code (after C16, EDD) gives every order's duration to within 1e-10 s of
  `capacity_fifo`. The stored durations are therefore those of the final
  time model. B, which has no breaks, gives the same duration as C for all
  1,040 orders, as expected, since breaks fall between tours.
- C uses `source.non_picking=fitted`, which reads `data/non_picking/<day>.json`,
  the fit on the other five days (leave one day out). The fit files were
  rewritten at 21:35 that day, from the canonical tables. The bit-identical
  rerun shows that the refit did not change the line pools.

## 2. Duration definitions

Verified:

- The WMS duration is first line start to last line end over the order's
  located lines. CASIM's duration is `first_pick_start` to `last_pick_end`.
  The walk from the depot, the walk back and the tour setup lie outside the
  duration in both.
- Inside the duration, CASIM walks between lines and spends each line's drawn
  time. The fitted line time is the line's recorded duration plus the time
  without a record before it in the tour, net of that walk. So the gaps
  between lines are on both sides.
- Breaks: CASIM takes breaks between tours, never inside an order. The WMS
  duration is reported as recorded and net of the breaks the fit finds
  inside the order (79 of 1,040 orders, 42.9 h in total).

Remaining mismatches:

- Foreign records. 275 of the 1,040 orders hold time covered by the
  picker's records outside the cohort (aisle 10, shared orders), 6.7 h in
  total. That work is in the WMS duration but not in the model. Excluding
  these orders moves the bias from -0.09 to +0.41 min and the RMSE from 8.72
  to 8.30 min (section 4).
- The first line of an order lasts longer than the others in the WMS
  (median 48 s against 15 s). The line pools hold first lines with the rest,
  so the model spreads this excess over all lines of an order. This is
  assumed to explain part of the error on small orders (section 3); it has
  not been tested.
- The original P1.2 order-span check (`replay.compare_run`) starts the model
  span at the walk to the first line, so it includes the walk from the depot.
  The recorded span does not include it. This affects only the context row
  of section 5.

## 3. Individual-order errors, C against the WMS net of breaks

The sample is the 1,040 one-person orders. Expected duration is the mean of
the 30 replications, and the interval is their 5th to 95th percentile. Bias
is model minus WMS, in minutes.

Completeness: all 1,040 orders have a WMS duration and 30 completed C
replications. None is missing or open. The other 374 of the 1,414 located
orders overlap another order of their login and are excluded by design
(Saturday 5, Monday 83, Tuesday 72, Wednesday 132, Thursday 80, Friday 2).

| Orders | n | Bias | MAE | RMSE | WMS SD | R² | Model SD (rms) | In interval | Below | Above |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1,040 | -0.09 | 5.49 | 8.72 | 13.07 | 0.55 | 8.52 | 88.2 % | 3.0 % | 8.8 % |
| Sat 11 Apr | 228 | -0.69 | 5.82 | 9.65 | 14.50 | 0.56 | 8.03 | 88.2 % | 2.2 % | 9.6 % |
| Mon 13 Apr | 176 | -1.17 | 4.74 | 8.90 | 12.99 | 0.53 | 6.13 | 86.9 % | 4.0 % | 9.1 % |
| Tue 14 Apr | 191 | +1.58 | 5.27 | 7.06 | 12.54 | 0.68 | 9.39 | 90.1 % | 3.1 % | 6.8 % |
| Wed 15 Apr | 174 | -0.34 | 6.32 | 10.04 | 15.46 | 0.58 | 9.95 | 87.9 % | 3.4 % | 8.6 % |
| Thu 16 Apr | 192 | +0.24 | 5.76 | 8.45 | 9.98 | 0.28 | 9.34 | 89.6 % | 2.6 % | 7.8 % |
| Fri 17 Apr | 79 | -0.21 | 4.26 | 6.40 | 8.69 | 0.45 | 6.43 | 83.5 % | 2.5 % | 13.9 % |
| 1–20 lines | 134 | -1.15 | 2.37 | 4.91 | 6.06 | 0.34 | 2.95 | 74.6 % | 6.7 % | 18.7 % |
| 21–40 lines | 345 | -0.71 | 4.27 | 7.58 | 8.61 | 0.22 | 5.80 | 88.7 % | 2.3 % | 9.0 % |
| 41–60 lines | 351 | +0.36 | 5.92 | 8.84 | 9.70 | 0.17 | 8.62 | 90.3 % | 2.8 % | 6.8 % |
| 61–80 lines | 158 | +1.34 | 7.69 | 10.39 | 10.81 | 0.07 | 12.07 | 93.0 % | 1.9 % | 5.1 % |
| Over 80 lines | 52 | -0.65 | 12.07 | 14.96 | 16.25 | 0.14 | 16.14 | 90.4 % | 1.9 % | 7.7 % |

"Model SD (rms)" is the root mean square of each order's standard deviation
over its replications, which is the error a correctly specified model would
show. With 30 replications, an empirical 5th to 95th percentile interval of
a correctly specified model covers a new draw with probability 84.1 %
(7.9 % below, 8.0 % above), not 90 %.

Findings:

- The expected duration is unbiased overall (-0.09 min) and on every day
  (-1.17 to +1.58 min). It is unbiased within 1.4 min in every size class.
- The RMSE of 8.72 min equals the model's own predicted dispersion (8.52 min;
  with the sampling error of a 30-replication mean, 8.66 min). The remaining
  error is the order-to-order variability that the model itself generates,
  not a systematic error.
- Coverage is 88.2 % against 84.1 % expected. The WMS falls below the
  interval less often than expected (3.0 % against 7.9 %) and above it as
  expected (8.8 %). The model's fast tail is somewhat too long.
- Skill comes mainly from order size. The model explains 55 % of the
  variance across all orders, but 7 % to 34 % within a size class. It
  predicts how long an order of a given size takes on average. It does not
  predict which order of that size will be slow.
- Small orders (1 to 20 lines) are too narrow: 74.6 % coverage, 18.7 % above
  the interval, and a model SD of 2.95 min against an RMSE of 4.91. Large
  orders (61 to 80 lines) are slightly too wide (93.0 %, model SD 12.1
  against an RMSE of 10.4).
- One replication on its own has an RMSE of 12.23 min (MAE 7.81). This is
  the expected √2 times larger error of a single draw. Order-level
  comparisons must use the replication mean.
- Against the WMS as recorded (breaks inside left in), the bias is
  -2.56 min, the RMSE 13.16 min and the coverage 82.9 %. This is the
  measurement mismatch of section 2, not a model error.

## 4. Robustness of the reference measure

Break detection is itself an assumption. On the 961 orders without an
inferred break, the recorded and net durations are equal, so no break
correction enters.

| Orders | n | Bias | MAE | RMSE | R² | Model SD (rms) | In interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| One-person, net of breaks | 1,040 | -0.09 | 5.49 | 8.72 | 0.55 | 8.52 | 88.2 % |
| Without an inferred break | 961 | +0.02 | 5.41 | 8.62 | 0.53 | 8.29 | 88.2 % |
| Without a break and without foreign records | 704 | +0.41 | 5.46 | 8.30 | 0.59 | 8.43 | 87.4 % |

On these orders the days range from -0.98 to +1.67 min bias and 6.53 to
9.81 min RMSE, and the size classes from -1.12 to +1.63 min bias, with the
same pattern as in section 3. The result does not depend on the break
correction.

## 5. The original order-span result in context

The submitted Part I reported, for the anchored replay with the
Monday-to-Wednesday fit, a held-out RMSE of 15.13 min (586 orders, bias
-6.77, MAE 8.52), and 16.30 min over the 1,414 orders with the
leave-one-day-out fit. The script reproduces both exactly from the stored
runs. The table shows what changes between that result and the final
validation, one step at a time.

| Model and reference | Orders | Bias | MAE | RMSE |
|---|---:|---:|---:|---:|
| P1.2 Mon–Wed fit, held-out days, all orders, recorded span | 586 | -6.77 | 8.52 | 15.13 |
| P1.2 LODO fit, all orders, recorded span | 1,414 | -7.82 | 9.28 | 16.30 |
| P1.2 Mon–Wed fit, held-out one-person orders, recorded span | 499 | -5.47 | 7.42 | 13.55 |
| P1.2 Mon–Wed fit, held-out one-person orders, net of breaks | 499 | -2.98 | 5.10 | 9.08 |
| P1.2 LODO fit, one-person orders, net of breaks | 1,040 | -3.54 | 5.34 | 9.58 |
| A, submitted deterministic model, one-person, net of breaks | 1,040 | -2.19 | 5.52 | 9.37 |
| C, final model, held-out days of P1.2, one-person, net | 499 | -0.26 | 5.55 | 8.75 |
| C, final model, one-person, net of breaks | 1,040 | -0.09 | 5.49 | 8.72 |
| No model: the six-day mean of the WMS for every order | 1,040 | 0.00 | 9.53 | 13.07 |

- The original model differs from the final model. It is deterministic: a
  fixed pick time of 13.25 to 13.84 s per line plus 0.135 to 0.152 s per
  package, with fixed setup and travel. Each order is held to its recorded
  start. The final model draws each line's time from empirical pools fitted
  on the other days, with an order factor.
- The original reference differs from the final one. The recorded span of
  an order that its login worked on together with another order also holds
  the other order's lines, and a break inside an order stretches the span.
  Restricting to one-person orders and netting out breaks lowers the RMSE of
  the same deterministic replay from 15.13 to 9.08 min. Most of the original
  error therefore comes from the reference measure, not from the time model.
- On the same reference, the final model removes the bias (-0.09 against
  -2.19 to -3.54 min). It lowers the RMSE only modestly (8.72 against 9.08 to
  9.58 min). Order-level skill is about the same for every reasonable time
  model, because the error is dominated by variability between orders of
  the same size.
- The 15.13 min result should stay in the supplementary material as the
  submitted check, with this decomposition. It is not discarded: it shows
  that recorded spans of interleaved orders are not a usable reference for
  order time.

## 6. Credibility assessment

| Claim | Evidence | Verdict |
|---|---|---|
| Distribution of order service time | One-person orders net of breaks: CASIM C 18.5 / 5.4 / 15.7 / 35.2 min against WMS 18.6 / 5.9 / 16.1 / 34.0 (mean, 10th, 50th, 90th percentile), each day fitted on the other five | reproduced |
| Expected time of an individual order | Bias -0.09 min, MAE 5.49, RMSE 8.72 (WMS SD 13.07, R² 0.55); unbiased on every held-out day; RMSE equal to the model's own dispersion; 88 % of orders inside the 90 % interval (84 % expected with 30 replications) | reproduced as an unbiased expectation for an order of given size and lines; not a predictor of which order of a size will be slow (R² 0.07 to 0.34 within size classes); intervals too narrow for orders of up to 20 lines |

The final model supports both claims. The second is supported in the sense
that matters for the experiments: the expected time of an order is right on
average, on each day and for each order size, and the spread around it is
the spread the model generates. The model does not explain individual
deviations beyond order size. The paper should not claim order-level
prediction accuracy beyond that.

## 7. Recommended numbers for Section 5.2

- Sample: 1,040 one-person orders of 1,414 located orders on six days;
  durations from first line start to last line end, net of 79 inferred
  breaks; each day fitted on the other five; 30 replications.
- Distribution: CASIM mean 18.5, 10th percentile 5.4, median 15.7,
  90th percentile 35.2 min; WMS 18.6, 5.9, 16.1, 34.0 min. Submitted model
  90th percentile 27.0 min.
- Individual orders (replication mean against WMS): bias -0.09 min,
  MAE 5.49 min, RMSE 8.72 min, against a WMS standard deviation of 13.07 min
  (R² 0.55). By held-out day, bias -1.17 to +1.58 min and RMSE 6.40 to
  10.04 min. By size class, RMSE 4.91 (1 to 20 lines) to 14.96 min (over 80).
- Interval: 88.2 % of orders inside the 5th to 95th percentile of their
  replications (84.1 % expected for 30 replications); 74.6 % for orders of
  up to 20 lines.
- Robustness: on the 961 orders without an inferred break, bias +0.02 min
  and RMSE 8.62 min.
- Context: the submitted order-span check (RMSE 15.13 min) falls to 9.08 min
  for the same deterministic replay on one-person orders net of breaks.

## 8. Figures

Main manuscript:

- `credibility_service_time`: the ECDF of one-person order durations, the
  distribution claim. It replaces the submitted Figure 8.
- `credibility_completions`: completed orders by clock time against the
  90 % band, the basis of the validity envelope. It depends on assignment.
  It comes from the FIFO runs, so the caption should say FIFO.
- `credibility_profile` as a table in the text rather than a figure. Its
  row "Order span, submitted time model" should be replaced by the
  individual-order result of section 3, and the old row moved to the
  supplement.

Supplementary material:

- `credibility_routing`: routing ratio by order size.
- The P1.2 order-span tables (15.13 and 16.30 min, the size-class RMSEs)
  with the decomposition of section 5.
- The diagnostic system runs and the trace-driven picker-level results of
  `validation.md`.

No existing figure shows the individual-order comparison. Section 3's table
can stand in the text. A figure of expected against observed duration by
size class would need a new plot, which this revision did not make.
