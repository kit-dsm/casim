# Why the walk-or-wait simulators still diverge

The comparison below records the implementations before the explicit active-tour S-shape variant. The current CASIM active-tour router re-solves from the projected picker position and evaluates both exits of the current aisle. On the same instance, tour 29 ends at `t=2135.040349`, picks order 76 at `(6,9)`, and tour 30 contains only order 77. A full replay completed 408 tours and all 1,021 orders. The paper describes re-optimizing a remaining tour after admission.

## Controlled comparison

All runs used `scenarios/scenario_walk_or_wait/data/radar/selected/Instances/Orders/OFAT/Standard_case/instance_1.json`: 1,021 orders, one picker, capacity four orders, walking speed one, pick time one second, `wait_1`, and S-shape routing. CASIM's saved Hydra configuration in `tmp/verify_walk_wait_casim/.hydra/config.yaml` names that exact file. The original runs load the same order JSON, layout, and storage assignment. Changes to the original were injected only in Python memory, then restored.

“Different membership” counts an order when its set of batch companions differs from CASIM's, regardless of batch or tour ID. This avoids counting a numbering shift as a batching difference.

| Run | Batches/tours | Distance | Mean order completion time (s) | Orders with different companions |
| --- | ---: | ---: | ---: | ---: |
| Original source | 408 | 25,756 | 136.714 | 415 |
| Original with route reversal suppressed | 410 | 25,872 | 143.105 | 254 |
| Original with reversal and repeated-node lookup corrected | 408 | 25,962 | 144.608 | 63 |
| CASIM | 409 | 26,026 | 146.071 | 0 |

The second original correction is a diagnostic: immediately before the original batching decision it supplies the route suffix at the time-correct occurrence of the picker's node. It does not modify the source or the route used by the simulator after the decision.

## First remaining difference: active-tour rerouting at order 76

After suppressing reversal, the simulators agree on order groups and tour durations through tour 28. Tour 29 begins at `t=2085.040349` with orders 74 and 75. Its initial 46-unit route and three pick seconds give a planned end at `t=2134.040349` in both implementations. Order 76 arrives at `t=2096.367034` while the picker is on the edge from `(5,4)` to `(5,5)`. Its shelf `(6,9)` is on the existing forward route; both implementations admit it.

The original creates `Travel(batch.pick_start_time, ...)` in `Simulation/core.py` and recalculates the *whole* S-shape route from the depot. `__create_event_on_routing_decision` schedules its replacement batch-level `PickComplete` at the original start plus the new whole-tour duration. The distance remains 46; four picks make the reported duration 50 seconds and the end `t=2135.040349`. The new routing event is also placed back at `t=2085.040349`, before order 76 arrived. The original does not retain actual traversed edges or completed picks when making this calculation.

CASIM instead commits a residual route from the current continuous position. `picker_routing.py::SShape._get_inited_router` chooses the nearest end of the current aisle; at order 76 the origin is `(5,4.326685...)`, the next edge node is `(5,5)`, and the chosen exit is `(5,0)`. The logged physical path goes through `(5,5)` and back down aisle 5, then up and down aisle 6. Summing logged node-to-node movement gives 56 units, plus four pick seconds: tour 29 ends at `t=2145.040349`, ten seconds later than the corrected original. The paper explicitly calls for re-optimizing the remaining tour after admission, so changing the path is allowed. The extra distance here comes from this nearest-exit heuristic, which does not compare its replacement with the feasible continuation along the old path.

This timing difference changes batching immediately. Orders 77 and 78 arrive at `t=2138.853213` and `t=2141.068776`. The original picker is free, so it starts batch 30 for order 77; order 78 cannot join its active route. CASIM is still on tour 29, buffers both, and starts tour 30 with orders 77 and 78 at `t=2145.040349`.

A narrow counterfactual confirms causality: forcing CASIM's replacement route **only for order 76** to exit aisle 5 at the forward end `(5,17)` yields tour 29 end `t=2135.040349` and the original's order-77-only next tour. This is a diagnostic, not a general routing fix. At tour 39, forcing the same kind of forward exit makes that route longer.

## Second original bug: the first occurrence of a repeated node

Suppressing reversal leaves `Algorithms/batching.py` using `travel_tour.index(current_pos)` to locate progress. An S-shape tour revisits nodes on its outbound and return legs, so `.index` selects the outbound occurrence even when the picker is returning.

Order 130 illustrates the failure independently of tour numbering. It arrives at `t=3481.750337` for shelf `(5,16)`. In the route-fixed original, the picker is returning at `(3,0)`. That node's first list occurrence is index 3, while the time-correct occurrence is index 41. The suffix from index 3 includes `(5,16)`, so the original admits order 130 to batch 49 and retroactively credits another pick. CASIM recorded order 129's pick at `(5,16)` at `t=3464.242013`; at order 130's arrival, its actual remaining route is `(3,0) → (2,0) → (1,0) → (1,-1)`. CASIM rejects active insertion.

Across the route-fixed original run, 68 orders are admitted to active batches. A diagnostic reproduction of its route-time position calculation finds 18 admitted orders with at least one shelf absent from the suffix at the time-correct occurrence. Correcting this admission check in memory reduces the number of orders with different batch companions from 254 to 63.

## What remains after both admission fixes

The original still backdates replanning and calculates a whole depot-based route on every active insertion. CASIM tracks the actual position, already completed picks, and the residual route. Thus matching membership does not imply matching timing. In the unchanged CASIM run, tour 29 lasts 60 versus 50 seconds in the dual-fix original. In the narrow CASIM counterfactual that removes only tour 29's gap, the same order groups subsequently last 100 versus 90 seconds on tour 39 and 53 versus 47 seconds on tour 63. These timing gaps can shift later arrivals across tour boundaries; some are absorbed by idle time before they change membership.

The full-run differences are downstream outcomes of interacting routing and batching decisions. The experiments establish the two concrete causes above and their measured effects on this instance; they do not attribute every one of the final 63 membership differences to a single event. The paper specifies re-optimization of the remaining tour, but does not require choosing the nearest aisle exit or accepting a replacement longer than simply continuing along the route that already visits the new shelf. The two simulators implement this re-optimization very differently.

## Reproduction

- `tmp/compare_walk_wait_route_fix.py`: original baseline, in-memory no-reversal run, and in-memory no-reversal plus time-correct suffix run; writes JSON summaries to `tmp/`.
- `tmp/analyze_tour29_path.py`: measures CASIM tour 29's 56 traveled units from the saved event log.
- `tmp/check_tour29_forward_exit.py`: CASIM's single-order-76 counterfactual.
- `tmp/analyze_remaining_groups.py`: compares unchanged CASIM and the single-order counterfactual with the dual-fix original.

These scripts and local `tmp/` outputs are diagnostics. No file in `project_4D4L/2_Stochastic_Waiting` was edited.
