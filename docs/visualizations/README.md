# Walk-or-wait instance 1: tour 5 comparison

Open [`tour_5_side_by_side.html`](tour_5_side_by_side.html) for the synchronized
two-panel replay. Drag the time slider or use the event buttons. The left panel
shows one nominal route marker and, after order 10 arrives, the reversed suffix
used for admission. The position computed by that buggy admission check is
shown in a fact box. The right panel shows CASIM's forward route. Both mark
order 10's shelf at `(2, 13)`, show their decisions, and continue through the
original batch-5 completion and CASIM's order-10 pick on tour 6. At its completion,
the original simulator resets the vehicle from the route end `(1, -1)` to the
start depot node `(0, 0)`; the replay shows that state change.
The standalone file has no external assets. Regenerate it with
`python docs/visualizations/build_tour_5_side_by_side.py`.

The route before order 10 arrives is reconstructed from the original S-shape
algorithm and the same published `instance_1.json` used in both runs. Its node
sequence matches both the original simulator's emitted tour and CASIM's logged
tour-5 arrivals (after removing duplicate pick-event nodes). The
original decision was observed directly in `tmp/verify_walk_wait_original.py`:
order 10 joins batch 5 even though its shelf is absent from the forward suffix.
CASIM's `tmp/verify_walk_wait_casim/kpis/tracker.json` places order 10 on tour
6. Its event log records the same arrival time, `t=295.767382`. The original
simulator has no continuous physical-position trace; the magenta line shows
the reversed suffix used in the admission decision, while the single cyan
marker is a nominal forward-route reconstruction. At `PickComplete`, the
original simulator explicitly sets the vehicle to its start depot node. Between arrival
and completion, the nominal position is derived from the recomputed whole-route
duration; it is not a recorded physical trajectory.

The pick markers distinguish **recorded picks** from **nominal route timing**.
CASIM's `PickComplete` events were captured on the same instance prefix with
`tmp/capture_walk_wait_picks.py`: tour 5 picks order 8 at `t=263.515`,
`285.515`, and `303.515`; tour 6 picks order 10 at `(2, 13)` at `t=354.515`.
The original simulator has only a batch-level `PickComplete`: after admitting
order 10 it nominally places that shelf's pick at `t=265.515`, **before** the
order's arrival at `t=295.767`, then marks order 10 fulfilled with batch 5 at
`t=330.515`. The visualization keeps O10 red in the original panel because no
individual physical pick is recorded there.

The earlier four-step summary remains available below.

Open [`tour_5_comparison.html`](tour_5_comparison.html) in a browser. It is a
standalone, four-step comparison of the original simulator and CASIM around
the arrival of order 10. One warehouse view marks the shelf and the expected
picker position on the forward tour; two summaries show the recorded order
assignments. The adjacent `.fragment.html` is the editable source, and
`reconstruct_routes.py` records how the route and positions were derived.

**This is not a captured event-by-event replay of the original simulator.**
The original run output available here contains order-to-batch assignments and
tour summaries, but no continuous picker coordinates or saved per-event route
trace. The visualization combines those recorded outcomes with a reconstruction
of the original S-Shape route and position calculation. The CASIM run log does
record node arrivals, including `(2, 13)` before order 10 arrives. The common
picker marker between nodes is interpolated from route travel and pick times;
the original code's reversed-route position is stated separately and is not
shown as a physical picker.

For standard-case benchmark instance 1:

- The input order JSON gives order 10's arrival at `t=295.767382` and its pick
  location `(2, 13)` through the article mapping.
- The original run's order and batch CSVs place orders 8 and 10 on batch 5;
  that batch has 78 distance units and four picks. Its completion is
  `t=330.514921`.
- The CASIM tracker places only order 8 on tour 5, ending at `t=329.514921`.
  Orders 9, 10, and 11 begin tour 6.
- Reconstructing the initial 78-unit S-Shape route puts the forward passage
  through `(2, 13)` at `t=264.514921`, about 31.25 seconds before order 10
  arrives. Applying the original `get_current_or_next_node` procedure to the
  route as stored (reversed) gives `(4, 6)` at the arrival; the suffix of that
  reversed list still includes `(2, 13)`.

The evidence establishes a concrete batch-membership difference and an
inconsistent position/admission calculation. It does not establish how much
of the aggregate KPI difference comes from this case or provide an exact
physical trajectory for the original simulator after its backdated replan.

Sources used to build the comparison:

- `scenarios/scenario_walk_or_wait/data/radar/selected/Instances/Orders/OFAT/Standard_case/instance_1.json`
- `tmp/original_orders.csv` and `tmp/original_batches.csv` (local run outputs)
- `tmp/radar_paper_exact_instance_1/kpis/tracker.json` and
  `tmp/radar_paper_exact_instance_1.log` (local CASIM run outputs)
- Sibling repository `project_4D4L/2_Stochastic_Waiting`: `Simulation/core.py`,
  `Utils/utils.py`, `Algorithms/routing.py`, and `Algorithms/batching.py`

The `tmp` outputs are local and are not included with this visualization. The
standalone HTML embeds the displayed values and routes, so it remains usable
when this side conversation is closed.
