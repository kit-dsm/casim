# Part II for the manuscript: results subsection and discussion (draft)

Draft text for the main author, written from `docs/ijpe/part2_final_results.md`.
Numbers are means over ten paired seeds unless stated otherwise. Figure
references point to `docs/ijpe/figures/part2_policies`, `part2_combined` and
`part2_sensitivity`. Terms follow the plan: EDD pull, re-plan unstarted, append
only, no reaction.

## 5.x What-if analysis: consequences of disruptions and the role of the policy

### Design

We study five disruptions of the recorded week:
- an earlier departure requested on Monday (S1) and on Thursday (S2);
- an urgent order injected on Wednesday (S3);
- Thursday volume picked on Wednesday before the shift (S4);
- the combination of S2 and S4.

Each runs at two volumes, a realistic one and a severe one equal to the
volumes of the original submission. Four policies are compared:
- **EDD pull** is the area's practical dispatching rule: a free picker takes
  the unstarted order with the earliest deadline.
- **Re-plan unstarted** keeps a shift-start plan and, at a disruption,
  reschedules every tour not yet started.
- **Append only** commits new work behind the existing queues and revises
  nothing.
- **No reaction** waits for the next shift-start plan.

The last two are counterfactuals that isolate the value of reacting; they are
not benchmarks.

Each disrupted run is paired with the undisturbed week of the same policy and
the same process-time seed. We report:
- the disruption-induced tardiness ΔJ = J(π, s) − J(π, baseline);
- the share of affected orders on time;
- the additional late orders among unaffected orders.

All affected deadlines lie before 12:00, the part of the day in which the
model was validated for comparisons between policies (Section 4.x).
Afternoon results are reported as exploratory.

### Results

**Reacting matters more than how one reacts.** Policies that leave committed
queues unchanged leave most affected orders late (Figure Xa).
- In S2 at severe volume, 16 % of the 34 affected orders are on time without
  reaction against 46 % under either reacting policy.
- In S4, no moved order is on time under append only or no reaction, against
  93 % to 99 % under the reacting policies.

These losses arise from commitment, not from sequencing quality. Append only
places the 72 moved S4 orders behind about 270 tours already committed for
Wednesday.

**Between the reacting policies, severity decides.** At realistic volume, at
least 94 % of affected orders are on time under EDD pull in every scenario, and
at least 74 % under re-planning. At severe volume, S2 leaves about half of its
orders late under both policies (46 % on time each; paired difference −0.6
percentage points, 95 % interval −8.1 to 6.9). Moving from realistic to severe
volume lowers the on-time share under EDD pull by 48 points.

The reason is capacity. In every disrupted run, all present pickers remain busy
throughout the two hours after the request, so no policy can absorb the
additional urgent work. A policy can only decide which orders wait.

**Re-planning offers no advantage over the EDD pull rule.** On the tardiness of
orders due by 12:00, EDD pull is better than re-planning in all ten
scenario-volume cells. The 95 % interval of the paired difference excludes
zero in eight of them, with differences of 54 to 639 minutes per week. On
affected tardiness, EDD pull is never worse and is significantly better in five
cells. Re-planning also delays more unaffected orders (S2 severe: 4.8 against
1.4 additional late orders inside the envelope).

The executed sequences explain why. After the disruption, both policies start
the remaining orders of the day in almost the same order (rank correlation 0.93
to 0.97). Re-planning thus rebuilds the deadline order that the pull rule
follows at every tour boundary. What remains is execution: a push plan fixes
each picker's next tours using mean times, while pull assigns the next order
to whichever picker becomes free under realized times.

Already in the undisturbed week, the unrevised push plan leaves 3.9 orders late
before 12:00 where EDD pull leaves none. Re-planning at a disruption partly
corrects this drift. This is why its paired ΔJ is sometimes negative, which
should not be read as a benefit of the disruption.

**A planned volume shift mitigates a later departure request, but moves the
load.** When S4 has moved part of Thursday's 10:00 slot to Wednesday, the S2
request on Thursday finds more capacity (Figure Y). At severe volume:
- the S2 orders on time rise from 46 % to 61 % under EDD pull (paired +15
  points, 95 % interval 1 to 29);
- Thursday's tardiness before 12:00 falls by 151 minutes (interval 6 to 296);
- the interaction of the two disruptions is negative.

Wednesday pays for it: more tardiness before 12:00, and, in exploratory
afternoon results, more orders missing the end of the shift. Over the week, the
net change in tardiness before 12:00 cannot be distinguished from zero.

**Robustness.** For S2 at severe volume we varied realized line times and walk
speed by ±10 %, removed two pickers per day and set deadlines without the 30
minutes of staging (Figure Z).
- The ranking of the policies is unchanged; the gap in favour of EDD pull grows
  when the area is slower than planned.
- Line times move the on-time share by about ten points and walk speed by
  less.
- The deadline rule moves it by 35 points.
- Two fewer pickers overload even the undisturbed week.

A replanning decision for the whole area takes about 0.2 seconds and a
pull decision 0.02 seconds.

## 6.x Discussion of Part II

The what-if analysis answers a question managers ask after a disruption is
announced: will the area still finish on time, and will replanning help? Under
the area's recorded staffing and one-order-per-tour picking, the answer
depends mainly on the size of the disruption.
- Small disruptions are absorbed by any policy that reacts.
- Large ones exceed the capacity available in the following hours, and no
  reallocation recovers them.

Choosing a policy matters above all in one respect: whether committed work can
be re-sequenced at all. Full commitment of a day's queue turns a
manageable disruption into widespread lateness.

The comparison with EDD pull qualifies the value of replanning. A pull rule
that dispatches the most urgent order whenever a picker becomes free already
behaves like continuous replanning, and it uses realized rather than planned
times. A planning layer that revises push queues at disruptions reproduces this
sequence but not its timing. In this setting it should therefore be justified
by other benefits than on-time performance after disruptions:
- visibility of planned work;
- feasibility checks before a departure is accepted (Section 5.y);
- staffing decisions.

The value of a simulation model here lies less in prescribing a better
sequencing policy than in quantifying, before the shift or at the moment of a
request, how much of the disruption the area can absorb and what it costs the
other orders.

These findings are conditional on the model. Absolute on-time levels on
Thursday are, if anything, pessimistic: there the model completed fewer orders
by 12:00 than the record. Policy differences rest on common random numbers
and the validated part of the day. Results for afternoon deadlines and
carry-over are exploratory.

The realistic volume is an assumption, the dispatch plan is synthetic, and the
policy set is limited to rules the area could apply without new information.
Tour composition and routing are fixed by the warehouse and staffing is taken
from the record, so the policies differ only in sequencing, assignment and
commitment.
