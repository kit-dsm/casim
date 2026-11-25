# Validation: internal notes (not for the manuscript)

Supports `docs/ijpe/validation_section.md`. All runs of 24 November 2026.

## Configurations

| Analysis | Script | Configuration | Outputs (ignored) |
|---|---|---|---|
| Execution-time holdout | `scripts/ijpe/order_holdout.py --run` | `scenarios/ijpe` (its default: the fitted day, EDD pull) with `source.presence=arrival`; fit `non_picking/<day>.json` (held out), `non_picking_without_first_lines/<day>.json` (first-line sensitivity), `non_picking/week.json` (in sample); 40 seeds each | `scenarios/ijpe/outputs/order_holdout/` |
| System-level check | `scripts/ijpe/throughput_check.py`, then `--paper` and `--utilisation` | `scenarios/ijpe_week` (its default: breaks 08:30 and 11:30, first setup per picker-day), `decisions=edd`, one day per run, rosters L and P, seeds 0-9 | `scenarios/ijpe_week/outputs/throughput_check/` |

The data chain is `scripts/ijpe/convert.py` (cache), `scripts/ijpe/canonical.py`
(canonical tables), `scripts/ijpe/disruptions.py` (scenario selections) and
`scripts/ijpe/fit_non_picking.py` (the fits, also with `--without-first-lines`).
Rebuilt on 25 November 2026: the six fits without first-line samples came out byte-identical
to the earlier ones, and Tables 2 and 3 of the validation section were reproduced exactly
from the runs.

## Checks of the execution-time comparison

- No held-out timing enters the tested interval: the fit excludes the day; recorded stops
  are replaced by drawn breaks; breaks and presence act between tours; each tour holds one
  order and is not interrupted.
- U-shape against the recorded completion sequence inside the interval: 429.6 against
  406.5 m per order, +10.0 s mean, +1.1 s median.
- In-sample reference (fit on all six days): pooled MAE 6.48, RMSE 11.60, coverage
  0.75 / 0.84, the same as held out. Not evidence for or against overfitting by itself.

## First-line samples in the line pools (data-quality issue)

An order's first line has a recorded start equal to the previous confirmation, so its
sample holds time before the order. 996 of 43,954 line samples (2.3 %; 9.4 % of pool time;
mean 90.0 s against 20.2 s). They are drawn for every line. Smallest correction tested:
leave these samples out of the pools (`fit_non_picking --without-first-lines`), nothing else
changed; the same held-out experiment repeated once.

| Pooled, held out | Model in use | Without first-line samples |
|---|---:|---:|
| All: mean obs / pred, min | 19.7 / 19.4 | 19.7 / 18.3 |
| All: MAE / RMSE, min | 6.5 / 11.6 | 6.3 / 11.7 |
| All: coverage 80 % / 90 % | 0.75 / 0.84 | 0.71 / 0.81 |
| No gap ≥ 10 min (612): bias / MAE, min | +1.2 / 3.9 | +0.5 / 3.6 |
| No gap ≥ 10 min: coverage 80 % / 90 % | 0.82 / 0.91 | 0.78 / 0.89 |
| Gap ≥ 10 min (74): pred mean / MAE, min | 24.9 / 27.8 | 23.5 / 28.7 |
| Gap ≥ 10 min: coverage 80 % / 90 % | 0.19 / 0.30 | 0.09 / 0.19 |

The correction removes most of the overprediction of uninterrupted orders but narrows the
predictive intervals and lowers coverage for the cohort. It does not change the findings.
The manuscript reports the model used in Parts II and III. Adopting the correction in that
model would also have to place the removed time (it is not in the setup pool either), which
changes the experiments: a decision for the authors, not made here.
