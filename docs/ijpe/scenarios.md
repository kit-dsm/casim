# Scenarios S1 to S4 and S2+S4: how they are set up

This document works out how the disruption scenarios of the IJPE revision are
defined and placed in experiments. The selections follow the partner's TE
convention (B, Decision) and are written by `scripts/ijpe/data.py`; the
proposals of D to G are not implemented unless stated. It holds aggregates only
(plan, Section 1). The capacity workbook
(`scenarios/ijpe/data/Kapazität_Volumen.xlsx`) and the WMS export are
confidential and ignored by git; the analysis ran from scratch scripts that
are not committed.

Every claim from the e-mails with the partner (May and June 2026) is treated
as a hypothesis. For each question the hypothesis, the test, the result and
the proposed decision follow; where the data cannot decide, the question for
Jonas is stated. Terms: "area" is aisles 1 to 9 as simulated (aisles 1 to 8 in
the layout plus the parts of mixed orders; aisle 10 excluded, plan Section 12),
"TE" is a transport unit (1 TE = 1 roll container according to Jonas), an
"order" is one zone order of a store-day (data audit, finding 3), α is the
area's share of the warehouse's volume.

## Summary

1. The capacity workbook is a warehouse-level planning table with hourly
   totals for Monday to Friday. It holds no stores, no orders and no
   Saturday, and its weekly volume (24,162 TE) is not the 21,286 TE of the
   e-mail. It motivates which day and hour are critical; it is not a source of
   orders and does not describe KW16 (consistent with Jonas' "nicht mit dem
   Datensatz aus April matchen").
2. The warehouse's lists S1 to S5 (sheets of the WMS export workbook, not of
   the capacity workbook) divide the warehouse-level TE by 2.6 and select that
   many area orders. They treat warehouse volume as area volume and are 3 to 4
   times too large if the area is a proportional part of the warehouse.
3. The selections use the partner's planning convention (B, Decision): an
   order is 2.6 TE on average, so a scenario's TE in the area becomes a number
   of orders; the area takes 0.17 of the warehouse's TE at the realistic level
   and all of it at the full warehouse volume (a stress test). The data alone
   would put the area's share of the early shift's volume at about 0.21 to
   0.25; that stays a sensitivity.
4. The workbook's own arithmetic shows a shortfall only for S2 (Thursday, 92
   TE short at 11:00, 98 TE at 12:00) and, for S4, on Wednesday at 11:00 (26
   TE). S1 leaves at least 167 TE of slack. S4 does not relieve Thursday in the
   workbook, because Wednesday's surplus would have pre-picked that volume
   anyway; in CASIM it does relieve Thursday, because orders are released on
   their own day.
5. The scaled S2 shortfall in the area (about 8 orders) is smaller than the
   model's Thursday throughput error by 12:00 (27 orders). The scenarios can
   therefore not decide on their own whether a bottleneck arises. Proposed:
   each scenario becomes a sweep over advanced volume and staffing, and the
   realistic volumes are marked points on it.
6. The synthetic dispatch plan has no 11:00 and no 13:00 slot. The current
   variants use 10:00 and 11:00 as picking deadlines without the 30 minutes of
   staging that every baseline deadline has, and S2's request at 10:30 leaves
   30 minutes to the deadline.
7. "Truck leaves and returns" fits P4.7 as an alternative for S2 and S3, not
   for S1 (no driver). It needs a price per extra trip from the partner.

## Checks of the e-mail claims

| Claim | Check | Result |
|---|---|---|
| 1. Scenarios derived from the capacity workbook, whole warehouse, TE | Workbook cells and formulas | Confirmed: one sheet, Monday to Friday, per hour the TE to be delivered ("Auslieferung"), their cumulative sum, the cumulative picking capacity and the difference. Monday has positive margin all day (smallest 69 TE at 13:00); Thursday's margin is 8 TE at 11:00 and 2 TE at 12:00. |
| 2. Workbook not the source of simulated orders | Contents and totals | Confirmed in substance: no orders or stores; totals differ from KW16 (below, A). |
| 3. Aisles 1 to 10 are 32 % of picks (35 % of pick time) on 13.04 | Not testable: the export holds only the area | Open. Aisle 10 holds 3.1 % of the area's lines on 13.04 (2.3 % over the week), so without it the pick share would be about 31 % if the 32 % is a line share. |
| 4. 8,182 orders = 21,286 TE, 2.6 TE per order, 1.6 TE per pallet | Export pivot, capacity workbook | 2.6 is a constant in the export pivot (`TE = 2.6 × orders`), not a measurement. 21,286 TE appears in neither workbook. For 1.6 TE per pallet see B. |
| 5. One shift until 14:30; pickers with gaps > 1.5 h or < 4 h of work removed; 25, 17, 19, 20, 18, 7 pickers | Export | The counts are the export's logins per pick date. The last line of every day is at 14:29 or earlier. The filter is not fully applied: 2 of 106 picker-days have less than 4 h between first and last line, 4 have a gap above 1.5 h. |
| 5. Weakest day is a Saturday | Dates | Refuted. The weakest day is Friday 17 April (83 orders in the export, 81 in the simulated cohort, 7 pickers). Saturday 11 April has 259 orders and 25 logins. The export pivot calls 11 April "Sonntag"; read in the order Monday to Saturday, the sixth day D6 (Friday) becomes a "Saturday". The manuscript's day labels need correcting (Rev2). |

## A. What level is the workbook?

**Hypothesis.** The workbook describes the whole warehouse, not the area.

**Test.** Monday's cumulative required volume up to the shift end, times the
area share, divided by 2.6 TE per order, against the area orders recorded on
Monday 13 April. Also the workbook's other totals against the export.

**Result.**

- Monday's required volume by 14:30 is about 3,180 TE (interpolated between
  the 14:00 and 15:00 rows). With α = 0.32 and 2.6 TE per order this predicts
  391 area orders; the export has 275 (259 in the simulated cohort). If the
  workbook were area-level, it would predict 1,223 orders, 4.4 times the
  record. The workbook is therefore warehouse-level, and with 2.6 TE per
  order the area is about 21 % of Monday's early-shift volume, not 32 %.
- Capacity: the workbook's early shift picks 506 TE per hour, written as
  `100 × 195 / 38.5` (100 pickers; 195 and 38.5 are not labelled). The area
  ran at about 95 TE per hour on Monday (export pivot, "Annahme TUs pro h":
  100) with 17 logins: 17 to 19 % of the warehouse by both measures.
- The workbook has no Saturday, its Monday to Friday volume is 24,162 TE (21,286
  TE in the e-mail; the export week is 3,965 TE at 2.6 per order), and each
  day ends with a 23:00 row (1,475 to 2,156 TE) picked by the late shift,
  which the export does not cover. It is a typical or planned week, not KW16.
- Store lists: none. The workbook is hourly totals only. The store lists are
  the sheets S1 to S5 of the WMS export workbook.

**Where the warehouse's list comes from.** The export pivot ("TE pro h") lists
the five disruptions with their TE (120, 100, 6, 80, 200), the TE in pallets
(TE divided by the day's TE per pallet) and, for S3, "Beispiel-Auftrag
duplizieren". Each list holds TE / 2.6 area orders (S1: 48, S2: 38, S5: 76)
completed shortly before or after the named hour (data audit, R0.5). The lists
therefore count the warehouse-level volume of the capacity workbook as area
volume. P0's "38 orders" is sheet S2. The "27" is what remains after three
filters: 2 listed orders lie outside the simulated cohort (aisle 10 or the
excluded article), 3 were picked on Wednesday and booked on Thursday, and of the
33 on Thursday 6 belong to stores already due at 09:30, earlier than the new
11:00, and keep their deadline. The 33 orders are 86 TE at 2.6 per order.

**Decision.** The workbook motivates the day, the hour and the warehouse-level
volume of each scenario. Simulated orders come from KW16. Volumes are scaled
to the area with α (C). The current list-based variants are kept as a named
upper point of the sweep (E), described as "the warehouse's list volume, which
counts warehouse TE as area TE".

**For Jonas.** (1) Is the workbook a planning week or a real week, and which?
(2) What are 195 and 38.5 in the capacity column? If 38.5 is lines per order
(the area has 38.4 lines per order on Monday), the capacity column is in orders
and the comparison with TE needs a factor of 2.6, which would remove every
shortfall in the workbook. (3) Does the row "10:00" mean departures by 10:00
or between 10:00 and 11:00? (4) Who built sheets S1 to S5, and was their TE
meant as area TE?

## B. How large is one area order in TE?

**Hypothesis.** 2.6 TE per order is a warehouse average that need not hold for
the area.

**Test.** Load carriers (PALNR) and their type (LHM_TYP) per order, weight and
volume per carrier, and the store-day volume against the 30 to 40 TE per store
of the e-mail.

**Result.**

- An area order has 1.83 load carriers in the simulated cohort (1.81 over all
  orders, 1.62 to 2.00 per day). 2,757 of 2,760 carriers hold one order.
- Carrier types: 39 (1,539 carriers) and 40 (1,182) cover 98.6 %; 38, 41 and
  43 together 39. Type 40 carries about twice type 39: median 635 against 309
  kg, and 1.9 times the volume. This fits type 39 as a roll container and
  type 40 as a pallet. Counting 39 as 1 TE and 40 as 2 TE gives 2.60 TE per
  area order, exactly the workbook's factor; counting a pallet as 1.6 TE (the
  e-mail) gives 2.29. Both rest on an unconfirmed reading of the codes.
- Volume, from the article dimensions (LBH file with length, width, height and
  weight per package for all 1,250 articles of the export; supplied by the
  partner, confidential, `scenarios/ijpe/data/lbh_kw16.xlsx`). VOLUMEN_KOLLI equals length ×
  width × height of the package in litres (median ratio 1.00, quartiles 1.00
  and 1.06). MENGE_IST counts single units, not packages: GEWICHT_SOLL divided
  by MENGE_IST × package weight is 1/6, 1/8 or 1/24 (median 8 units per
  package). Packages per line are therefore GEWICHT_SOLL / package weight; 78 %
  of lines give a whole number within 0.05. Quantity × VOLUMEN_KOLLI overstated
  volume by the units per package.
- Goods volume per carrier, with packages counted this way: type 39 median 0.43
  m³, 309 kg, 26 packages; type 40 median 0.82 m³, 635 kg, 49 packages. A
  regression of order volume on carrier counts gives 0.445 and 0.794 m³ per
  carrier (ratio 1.78), of order weight 340 and 637 kg (ratio 1.87). This fits a
  roll container (39) and a pallet (40) of about 1.8 roll containers, between
  the e-mail's 1.6 and the 2.0 assumed above.
- TE per area order: with 39 as 1 TE and 40 as 1.8 TE, about 2.45; by volume,
  with 1 TE = 0.445 m³ (the roll container's fitted load), 2.43 (1.08 m³ per
  order). The warehouse's 2.6 is 6 to 7 % above the area's measured value. An
  area store-day holds 1.3 m³ (median; 90th percentile 3.1, largest 8.2).
- TE is concentrated: a store-day has 1 to 20 TE in the area (median 3, 90th
  percentile 7, carrier-based); the top 10 % of store-days carry 23 % of the
  volume. Order count and TE correlate only at 0.59 per store-day.
- The tension of the e-mail. The area holds 4.0 TE per store-day on Thursday
  (704 TE, 174 stores). If every store of the day also receives goods from the
  rest of the warehouse, a store-day is 27.7 TE warehouse-wide (4,822 / 174),
  19 TE of it in the early shift. The area's share of a store is then 15 % of
  the day or 21 % of the early shift; with the e-mail's 30 to 40 TE it would be
  10 to 13 %. The three ways of estimating α give:

| Basis (aisle 10 excluded) | α |
|---|---|
| Area TE over the workbook's early-shift volume, Monday to Thursday | 0.21, 0.23, 0.25, 0.21 |
| Area TE over the workbook's whole day | 0.14 to 0.16 |
| Area TE over 21,286 TE (if that is the warehouse week) | 0.17 |
| Area logins over the workbook's 100 early-shift pickers (Monday) | 0.17 |
| Store-day: area 4.0 TE over 30 to 40 TE per store | 0.10 to 0.13 |
| Pick share of the e-mail, without aisle 10 | about 0.31 |

The data supports 0.2 for volume. The 32 % is a share of picks and is not
contradicted, since picks and volume need not be proportional, but it is not a
volume share.

**Decision (the partner's convention).** The partner plans with 2.6 TE per
average order ("8,182 orders = 21,286 TE") and 1.6 TE per pallet, and gives the
area (aisles 1 to 10) 32 % of the picks. The selections use the convention for
TE and derive the area's share of TE from first principles:

- 1 TE is one parking space (a roll container), a Euro pallet 1.6 TE
  (submitted manuscript, Section 4.1), and an order 2.6 TE on average; a
  scenario's TE in the area is therefore converted into a number of orders,
  TE x share / 2.6, and goods volume does not enter the rule;
- the area takes 0.17 of the TE the partner's mail names for a scenario at the
  realistic level, and all of it at the full warehouse volume (a stress test).
  The 32 % is a share of picks, not of TE. A share of a warehouse volume
  compares the same stores, day and unit, and the area serves practically all
  stores of a day (174 to 205 on Monday to Thursday, about 200 warehouse-wide),
  so the share is the area's TE per store and day (2.6 times its orders over
  its store-days, Monday to Thursday: 3.81 TE) over the warehouse's (about
  4,500 TE for about 200 stores, submitted manuscript, Section 4.1: 22.5 TE),
  0.17 (`area_share` in `scripts/ijpe/data.py`). By day, the area's 715 TE of
  4,500 give 0.16.

Paper wording: "Following the partner's planning convention, an order
corresponds to 2.6 TU on average (8,182 orders = 21,286 TU), so a scenario's
volume in the area is converted into a number of orders, and whole stores of
the affected departure are moved until it is reached. The studied area serves
practically all stores of a day; its share of a warehouse volume is the area's
TU per store and day divided by the warehouse's (4,500 TU for about 200
stores, Section 4.1), 0.17."

Checks: 2.6 TE per order holds for the moved volume only if the moved orders
are average ones, so stores are taken in a neutral order (C). They average
0.92 to 1.04 m³ of goods and 39 to 46 lines, against 1.04 m³ and 45 lines for
all area orders. The partner's own sheets use the same conversion (S2: 100 TE
= 38 orders; S5: 200 TE = 76 orders). The area's TE over the workbook's
required TE by 14:30 is 0.24 (0.20 to 0.30 on Monday to Thursday), a
sensitivity only. Open with the partner, and not part of the rule: what
carrier codes 39 and 40 are.

## C. How is the affected volume defined?

**Hypothesis.** A store count does not control volume; a TE target filled with
whole stores (S2, S3, S4) or whole dispatch groups (S1) does, with a small
deviation from the target.

**Test.** For each scenario, the scaled target, the pool of stores in the
named slot of the synthetic plan on the scenario day, and the TE achieved by
two selection rules: largest stores first, and stores in random order (2,000
draws), each until the target is reached. For S2, also the pair of stores
closest to the target. Slots per F (the 14:00 slot stands for "13:00", the
10:00 slot for Thursday 10:00).

**Result** (carrier-based TE; α = 0.21 per day, in brackets α = 0.31):

| Scenario | Target, area TE | Pool | Largest first | Random fill: stores, deviation (median, 90th percentile) |
|---|---|---|---|---|
| S1, Monday, 14:00 slot | 25.0 (37.2) | 50 stores, 148 TE | 4 stores, +20 % (6, +5 %) | 9 stores, +4 %, +16 % (13, +5 %, +13 %) |
| S2, Thursday, 14:00 slot | 21.4 (31.0) | 41 stores, 154 TE | 3 stores, +21 % (4, +6 %) | 6 stores, +12 %, +26 % (9, +3 %, +16 %) |
| S4, Thursday, 10:00 slot | 42.8 (62.0) | 45 stores, 176 TE | 5 stores, +3 % (9, +3 %) | 11 stores, +5 %, +12 % (16, +2 %, +8 %) |
| S3, Wednesday | 1.5 (1.9) | new store | one area order | |

- S2 as two stores: the two largest Thursday stores of the 14:00 slot have 18
  TE together (16 % below 21.4 TE). Over all slots the largest pair of a slot
  reaches 22 TE (10:00 slot, already due at 09:30) and 21 TE (16:00 slot,
  which would mean an advance of five hours instead of two). At α = 0.31 no pair
  reaches the target (largest Thursday store-days: 12, 11, 10, 10, 10 TE).
  Two stores of 50 TE each warehouse-wide would be about 11 TE each in the area,
  which only the six largest Thursday store-days reach.
- S1 as dispatch groups: three truckloads are 120 TE warehouse-wide, about 8
  TE each in the area. A store-day is 19 TE in the early shift, so a truck
  serves about two stores. The synthetic plan has no trucks (a slot holds 50
  to 80 stores), so a dispatch group cannot be selected; stores stand in for
  it.
- The current lists against the targets: S1 30 affected orders (78 TE at 2.6)
  against 25 TE, S2 27 (70 TE) against 21 TE, S4 63 (164 TE) against 43 TE, S3
  three template copies (about 9 TE at 17.3 lines per TE) against one order.
  The list orders lie in all four slots (S1: 17, 9, 8 and 13 orders in the
  10:00, 12:00, 14:00 and 16:00 slots), since the lists were selected by
  recorded completion time, not by departure.

The table above used α = 0.21 and carrier-based TE; the selections now
follow B's decision.

**Decision.** The target is the scenario's TE in the area as a number of
orders (TE x share / 2.6). The selection unit is the whole store (S1, S2, S4),
drawn from the original departure on the scenario day in a neutral order
(ascending SHA-256 number of the store, the number the synthetic dispatch plan
also uses) until the orders reach the target; a departure with fewer orders is
taken whole. Largest first would select larger than average orders, for which
2.6 TE per order does not hold. S3 is the target rounded up in orders of a new
store, seeded draws of the order generator without a volume target.
`python -m scripts.ijpe.data` writes and prints the selections:

| Scenario | Level | Target, orders | Stores | Orders | Lines |
|---|---|---:|---:|---:|---:|
| S1, Monday, 14:00 departure | realistic | 7.8 | 8 | 8 | 315 |
| | full | 46.2 | 41 | 47 | 1,881 |
| S2, Thursday, 14:00 departure | realistic | 6.5 | 5 | 7 | 296 |
| | full | 38.5 | 28 | 39 | 1,716 |
| S4, Thursday, 10:00 departure | realistic | 13.1 | 10 | 14 | 645 |
| | full | 76.9 | 45 | 72 | 3,014 (the whole departure, 5 short) |
| S3, Wednesday | realistic | 0.39 | new | 1 | 48 |
| | full | 2.3 | new | 3 | 110 |

## D. Selection sensitivity

**Hypothesis.** Which stores are chosen changes the result: large stores have
long orders and few of them meet the target.

**Proposal.** A fixed rule and alternative selections with the same target.

- Fixed rule, named in the paper: largest stores first within the slot. It
  uses the fewest stores and the largest orders and so is the conservative case
  for completion time.
- Alternatives: random fill (stores in random order until the target),
  accepted only within ±15 % of the target. The table in C shows how much a fill
  overshoots; for S2 the 90th percentile is +26 % at α = 0.21, so the
  acceptance band matters there.
- Within the replications of C8: replication j uses selection j and process
  time seed j, both the same for every policy (common random numbers extend to
  the selection). The fixed rule runs on its own with all seeds. The difference
  between the two spreads separates selection from process-time variation.
- Implementation without a core change: a script writes the selections as
  named lists into `lists.csv` (S2_fixed, S2_r00, ...), and a variant names the
  list (`exogenous.scenario2.orders.list`). The `due_change` rule already reads
  named lists.

## E. Sweep over advanced volume and staffing

**Why.** The scaled S2 shortfall (98 TE warehouse-wide at 12:00, about 21 TE
or 8 orders in the area) is smaller than the model's throughput error: the
week is 27 orders behind the WMS on Thursday by 12:00 and up to 50 on single
days (status of 19 November). Staffing per day is
not identified from the records. Whether one scaled scenario produces a
bottleneck is therefore not a result the model can support; where the
bottleneck starts, relative to the baseline with common random numbers, is.

**Proposal.**

- Factor V: advanced area volume as a multiple of the scaled target, 0, 0.5, 1
  (α = 0.21), 1.5 (about α = 0.31), 2, 3 and 4 (about the list volume of the
  current variants), filled with the selection rules of D.
- Factor staffing: the roster per day −2 to +2 pickers (P4.2), extended
  downwards until the baseline busy share reaches 62 to 70 %.
- Factor policy: the policies of P4.1.
- Onset of the bottleneck: the smallest V at which, paired with the baseline
  of the same seed, an affected order misses its deadline in at least 10 % of
  replications, or unaffected orders due by 12:00 become late.
- Figure: per scenario, affected on-time share (and capacity shortfall) over V
  and staffing, with the points α = 0.21, α = 0.31 and the list volume marked,
  and the workbook's unscaled volume named for reference.

**KPIs** (each tagged against the validity envelope, F):

| KPI | Definition | Envelope |
|---|---|---|
| Affected on-time share | affected orders done by their new deadline | inside (deadlines 09:30 to 10:30) |
| Completion of the last affected order | minutes after the new deadline, per store: the truck's wait for the area's goods | inside |
| Capacity shortfall | TE due by t minus TE completed by t, at 10:00, 11:00 and 12:00, paired with the baseline; the simulated counterpart of the workbook's margin | inside |
| Unaffected on-time share, deadlines up to 11:30 | paired change against the baseline; displaced orders (late in the scenario, on time in the baseline) | inside |
| Unaffected on-time share, 13:30 and 15:30 | as above | outside: policy comparison only |
| Truck waiting per dispatch group | excess of a group's last completion over its deadline, hours × 40 EUR | inside for groups up to 12:00 |
| Orders open at 12:00 | count and TE | inside |
| Carry-over to the next morning, S4 effect on the rest of Wednesday after 12:00 | | outside: policy comparison only |

The partner's mail proposes makespan, processing time, travel distance, travel
time and picker utilisation. Against the envelope: processing time per order
is inside (one-person order durations match the WMS); travel distance and time
rest on the U-shape route, whose ratio to the recorded sequence P1.7 reports;
makespan (first to last order of the day) depends on the end of the day, and
picker utilisation on busy shares, both not reproduced, so both are policy
comparisons only. None of the five measures lateness against a departure, which
is what the scenarios ask; they are reported next to the KPIs above, not instead
of them.

## F. Due times and the validity envelope

**Check of the slots.** The synthetic plan (`docs/ijpe/departure_fallback.md`)
has departures at 10:00, 12:00, 14:00 and 16:00 with 30 minutes of staging
(picking deadlines 09:30, 11:30, 13:30, 15:30). 10:00 exists; 11:00 and 13:00
do not.

The current variants set the picking deadline to 10:00 (S1, S3, S4) and 11:00
(S2), without staging, so a scenario deadline is 30 minutes laxer than a
baseline deadline at the same clock time. They select from all slots, so the
"13:00" origin is not represented. S2's request at 10:30 leaves 30 minutes
before its deadline; with staging it would leave none. Part of S2's 15 late
orders out of 27 (status, 20 November) follows from that by construction.

**Workbook profile against the area.** A plan with hourly departures weighted
by the workbook's early-shift profile (09:00 16 %, 10:00 29 %, 11:00 27 %,
12:00 15 %, 13:00 6 %, 14:00 4 %, 15:00 3 %, week average) would make 10:00, 11:00
and 13:00 exist, and could be configured without a core change by repeating
hours in the `hours` list. The area does not follow that profile: by 11:00 the
workbook needs 59 to 80 % of the early shift's volume, while the area completed
56 to 59 % of its orders by 11:00 (Monday to Thursday), and 70 to 73 % by
12:00 against 78 to 93 %. Either area orders feed later departures (the 23:00
row) or the profile differs by area. Under that plan the recorded schedule would
be much later than under the current one (24 to 28 % late).

**Decision proposed.** Keep the four-slot plan, as decided. Workbook times are
departures; picking deadline is departure minus 30 minutes in every scenario
(S1 09:30, S2 10:30, S3 and S4 09:30). The "13:00" origin is the 14:00 slot
(deadline 13:30), Thursday 10:00 is the 10:00 slot. Affected stores get the
scenario's departure as their own; no slot is added for other stores. S2's
request time becomes a parameter (it is a search variable in P4.7 anyway); the
main point uses a request at least one hour before the deadline (09:30), and the
submitted 10:30 is reported as the short-notice case. The user decides whether
to switch to the hourly plan instead; that would change the baseline of P3.

**Envelope (P1.7).** Throughput up to midday on Tuesday to Thursday: there
staffing L runs 3 to 8 points ahead of the record at 10:00 and 12:00 and the
first-activity arrivals (LG) within 6 points of it (`docs/ijpe/validation_section.md`,
Table 2); on Saturday, Monday and Friday CASIM is far ahead of the record and the
intra-day pace is not reproduced. Picker finish times are not validated. The new
deadlines of S2, S3 and S4 (09:30 to 10:30, Wednesday and Thursday) lie inside;
S1 (Monday) lies on a day whose pace is not reproduced. Outside, and reported only as policy comparisons: unaffected deadlines
at 13:30 and 15:30, truck waiting of the afternoon groups, carry-over into the
next morning, and S4's effect on Wednesday after 12:00 and on Thursday after
12:00.

## Workbook arithmetic per scenario

The workbook's formulas, rerun with each scenario's warehouse-level shift
(smallest margin between 09:00 and 15:00, TE; negative is a shortfall):

| Case | Monday | Wednesday | Thursday |
|---|---|---|---|
| Baseline | 69 at 13:00 | 174 at 11:00 | 2 at 12:00 (8 at 11:00) |
| S1: 120 TE 13:00 to 10:00, Monday | 69 at 13:00 (167 at 11:00) | | |
| S2: 100 TE 13:00 to 11:00, Thursday | | | −98 at 12:00 (−92 at 11:00) |
| S4: 200 TE Thursday 10:00 to Wednesday 10:00 | | −26 at 11:00 | unchanged |
| S3: 6 TE at 10:00, Wednesday | | 168 | −4 at 12:00 |

S4 leaves Thursday unchanged because the workbook carries a day's final
margin into the next day as pre-picked capacity (Wednesday's 200 TE): moving
200 TE to Wednesday consumes exactly that. The cross-day relief exists in the
workbook only if the late shift would not have pre-picked the volume. CASIM
releases orders at 05:30 of their own day and does not pre-pick, so in CASIM S4
does relieve Thursday. The paper has to say which of the two is the
warehouse's practice before S2+S4 is interpreted as "S4 makes room for S2".
The workbook also references the wrong day's cell in the margin rows from
16:00 to 22:00 (`$D$32` on Wednesday to Friday); this affects only those
displayed rows, not the margins above or the carry-over.

## G. Investment case: wait or leave and return

**Question of the main author.** Should a driver wait for goods still being
picked, and can the framework predict the wait?

**Proposal.** Add to P4.7 the alternative "the truck leaves on time without the
late goods and a second trip delivers them". Per affected store, the
simulation gives the distribution of the wait (completion of the store's last
area order minus its deadline) over the replications. Waiting costs 40 EUR per
hour (partner, submitted Section 5.5); leaving costs one extra trip. Waiting is
cheaper while the expected wait is below the trip price divided by 40 EUR per
hour. Without a trip price, the result is stated as the break-even trip price
per scenario and request time.

**Limits.** S1 is a missing driver, so a second trip is not available there; the
alternative applies to S2 and S3. The model sees only the area; the truck also
waits for the other areas, so the simulated wait is a lower bound unless the
other areas are assumed ready. Waits are inside the envelope only for
deadlines up to 12:00.

**Scenario 2b of the partner's mail.** Two trucks arrive while an order of 80
TE is not yet picked; the framework is to say how long picking takes. Order
information is complete before the shift starts, and a picker is not taken off
an order once started (both match the model: orders released at shift start,
one order per tour, no preemption). 80 TE is two truckloads at warehouse level.
In the area it is about 17 TE at α = 0.21, or 7 area orders: no single area
order is that large (a store-day holds at most 8.2 m³, about 18 TE). The case
fits this section as the waiting time of an advanced store group, with the
remaining area volume at truck arrival as the sweep variable instead of the
request time.

**Prices needed from the partner.** Cost of an extra trip (fixed, or per
kilometre and driver hour); whether stores accept a split delivery and at what
cost; whether 40 EUR per hour covers truck and driver; whether a waiting truck
delays its following stops.

## Differences from the submitted scenario definitions

Submitted: casim `main`, `scenarios/scenario_ijpe/config/simulation/` and
`scenario_specific_hooks.py`. Current: `scenarios/ijpe/variants/` (lists,
accepted on 20 November). Proposed: this document.

| | Submitted | Revision (`scenarios/ijpe/variants/`) |
|---|---|---|
| Volume basis | workbook TE unscaled, 1.6 TE per order | the mail's TE × 0.17 (realistic) or × 1 (full), over 2.6 TE per order |
| S1 | Monday 07:30; orders due 13:00 or later to 10:00 until 1.6 × orders ≥ 120: all 72 such orders | whole stores of the 14:00 departure, 8 orders (47 full), deadline 09:30 |
| S2 | Thursday 10:30, due 13:00 or later to 11:00, configured with 120 TE (not 100); 50 orders in the paper, unexplained (P2.2) | whole stores of the 14:00 departure, 7 orders (39 full), request 09:30, deadline 10:30 |
| S3 | Tuesday 08:30, ⌈6 / 1.6⌉ = 4 generated orders, due 10:00 | Wednesday 08:30, one generated order (3 full), deadline 09:30 |
| S4 | Wednesday 06:30, Thursday orders due exactly 10:00 (the 09:00 to 10:00 completion bucket) moved, up to 125: 20 orders; the TE did not bind | whole stores of Thursday's 10:00 departure moved to Wednesday 06:30, 14 orders (72 full), deadline 09:30 |
| S2+S4 | not run | union, with the pre-picking caveat above |
| Experiment | one point per scenario | two levels per scenario under five policies (sweep `part2`) |

## Open questions for Jonas

1. Is the capacity workbook a planning week or a measured week, and which?
2. What are 195 and 38.5 in the capacity formula (lines per hour, lines per TE
   or per order)?
3. Does a row such as "10:00" mean departures by 10:00 or between 10:00 and
   11:00, and is the 23:00 row the late shift's volume?
4. Answered: an order is 2.6 TE by the planning convention; the area's share
   of TE, 0.17, follows from TE per store and day (B). The 32 % is a share of
   picks.
5. What are carrier codes 39 and 40? (A roll container is 1 TE, B.)
   (Not part of the rule. The data shows that VOLUMEN_KOLLI is litres per
   package, MENGE_IST counts units, and a type-40 carrier holds 1.8 times a
   type-39 carrier.)
6. Answered: "8,182 orders = 21,286 TE" is the planning convention (B).
7. Who built sheets S1 to S5 of the export workbook, and was their TE meant as
   area TE?
8. S1: how many stores does a truck serve, and does the absence remove three
   trucks of the 13:00 departure?
9. S2: when does the warehouse learn of an early request (day before, shift
   start, during the morning)? Are the two stores large ones?
10. S3: is 6 TE the new store's total or the area's part?
11. S4: would Wednesday's late shift pre-pick Thursday's volume anyway?
12. Was the picker filter (gaps over 1.5 h, less than 4 h of work) applied to
    the export we have? Two short and four gapped picker-days remain.
13. For G: price of an extra trip, acceptance of split deliveries, what the 40
    EUR per hour covers.

## Decisions for the user

1. Decided: 2.6 TE per order by the partner's convention and the area's share
   0.17 from TE per store and day (B); 0.24 from the workbook is a sensitivity
   only.
2. Store selection from the original slot with a TE target, fixed rule plus
   selections within replications (C, D).
3. The four-slot plan with staging applied to scenario departures, or the
   hourly plan (F).
4. S2's main request time.
5. Decided: the list-based variants are retired; the full warehouse volume is
   the upper level.
