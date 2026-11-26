# What the replay and time-model diagnostics established (24 November 2026)

A short record of the findings kept from the feasibility, ledger, start-times and time-model
diagnostics. Their code and outputs were removed (Occam's razor); these statements are what
the revision may rely on.

## 1. Only completions are reliable timestamps

In the WMS export, a line's `BEGINN_ZEIT` equals the previous line's `ENDE_ZEIT` in about 84 %
of consecutive lines of one-person logins: it is bookkeeping, not the physical start. Only
`ENDE_ZEIT` is a physical event. A line's `BEGINN`→`ENDE` interval is the time between two
completions; it is not an activity interval, and the last record of a login is not a
departure.

## 2. Logins are not people

On weekdays, many logins hold orders whose scan windows overlap (Wednesday 15 April: 132 of
306 orders; only 4 of 19 login-days without overlap). Two people worked under one login, or
the records are wrong; the export does not say which, or how many people there were.
Consequence: a replay that makes each login one picker cannot validate throughput or the
workforce. On Wednesday it leaves 57–71 orders unfinished at 14:30, against 8–10 when the same
people, breaks and realized durations are assigned freely. The historical system replay is
therefore not used as validation.

## 3. Binding start times do not affect Part II or Part III

In paired runs (seeds 0–2), EDD pull gives identical traces with binding and forecast start
times: the pull decision plans only idle pickers, so the start is always "now". The submitted,
append-only, no-reaction and rolling policies set `start_times: forecast`, and their reported
runs used it. Binding mattered only in the chained historical replay (finding 2), which is no
longer used.

## 4. The time model's main open assumption: long silent gaps

The fitted model (`non_picking/week.json`, `scripts/ijpe/fit.py`) has three
parts:

- line time per quantity class: times between completions net of the walk, from
  one-person logins (empirical);
- setup per tour: the silent gap between two tours net of the walks (inferred from gaps);
- breaks: the longest silent spell of at least 600 s per break window (inferred from gaps).

No second is counted twice. But silent gaps of 600 s or more that are not taken as breaks stay
in the setup and line pools. They are 12 % of setup samples but 64 % of setup time, and 4–8 %
of line time. They are drawn for any tour at any time. Whether they are work, waiting or
absence is not observable in the export.

A paired comparison (same seeds, roster, breaks and policies) with these samples removed from
the pools shows how much the conclusions depend on this:

| | Current model (A) | Without gaps ≥ 600 s (B) |
|---|---:|---:|
| Week tour workload (h) | 604 | 520 |
| Part II base, late orders EDD / SUB (seeds 0–4) | 1.2 / 31.4 | 0 / 0 |
| Part II S2 severe, late orders EDD / SUB | 21.0 / 53.4 | 4.6 / 5.8 |
| Part II S2 severe, affected on time | 0.42–0.45 | 0.83–0.86 |
| Part III realistic, departure 11:00, ready in time | 7 / 10 | 10 / 10 |

These runs used the earlier selections (area share 0.20, 1 TE = 0.445 m³; "severe" is
now the full warehouse volume) and predate the break-end fix (C18 of the plan), which
changes the push policies; the comparison is to be repeated before it is cited.

Repeated on 26 November for the baseline week only (EDD pull, no disruption, current
roster and selections, seeds 0–9, sweep `baseline`, setting `no_long_gaps`; the fit is
`python -m scripts.ijpe.fit --without-long-gaps`, which removes the setup and line samples of
at least 10 minutes from `week.json`: 12 % of setup samples and 64 % of setup time, 0.1 % of
line samples and 5.4 % of line time). Tour time falls from 608 to 524 picker-hours and the
busy share of Tuesday to Thursday from 85 % to 74 % of the shift; the baseline's service is
the same (0.1 against 0 late orders). The silent spells set how close the loaded days are to
the capacity limit, not the baseline's service. The Part II and Part III rows above are not
repeated.

The Part II policy differences come mostly from carry-over to later days, which exists under
A and not under B. The Part III departure threshold is conditional on A. B is a
lower-workload bound, not a candidate model.

No independent validation of the time model against the WMS exists. A comparison on
"clean" one-person tours (model/WMS 0.92) is in-sample (the pools are fitted on those days)
and is not evidence.

## 5. What would settle it

Tour-boundary scans (cart or label start, drop-off), order release and assignment times per
login, presence records (clock, booked breaks, scanner login), records of non-picking tasks,
or the person-to-login mapping. None is in the current export.
