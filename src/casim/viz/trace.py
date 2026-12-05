"""Record a run as a JSON trace for replay and animation.

The trace holds what is needed to redraw a run: the layout nodes and storage
locations, order arrivals, every trigger with the result of its conditions,
the tours with their picker, annotated route and the graph path of legs that
skip nodes, the picker positions at
node arrivals, the picks and, if the state has a dock manager, the dock level
and the truck departures.
``scenarios/scenario_henn_online/scripts/make_opening_animation.py`` renders
such traces to video.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from casim.events.operational_events import (
    FlushRemainingOrders,
    TruckDeparture,
    NodeArrival,
    OrderArrival,
    PickComplete,
    TourEnd,
    TourStart,
)
from casim.loggers import EventLogger

if TYPE_CHECKING:
    from casim.domain_objects.sim_domain import SimWarehouseDomain
    from casim.events.base_events import Event
    from casim.simulation_engine import SimulationEngine


def _pos(p) -> list[float]:
    return [float(v) for v in p]


def _legs(ln, route: list) -> list:
    """Graph path of each leg between consecutive route nodes that are not adjacent.

    The simulation charges the graph distance between consecutive route nodes, but a
    route may skip the nodes in between (e.g. an aisle change). Each leg is returned as
    ``[[x, y, d], ...]`` from the predecessor matrix of the layout network, with ``d``
    the graph distance walked from the leg's first node.
    """
    if ln.predecessor_matrix is None or not ln.node_list:
        return []
    idx = {n: i for i, n in enumerate(ln.node_list)}
    legs = []
    for a, b in zip(route, route[1:]):
        if a == b or a not in idx or b not in idx:
            continue
        ia, ib = idx[a], idx[b]
        path = [ib]
        while path[-1] != ia:
            path.append(int(ln.predecessor_matrix[ia, path[-1]]))
            if path[-1] < 0:
                break
        if path[-1] != ia or len(path) <= 2:
            continue
        nodes = [ln.node_list[i] for i in reversed(path)]
        d, leg = 0.0, []
        for k, n in enumerate(nodes):
            if k:
                d += float(ln.distance_matrix.at[nodes[k - 1], n])
            leg.append(_pos(n) + [d])
        legs.append(leg)
    return legs


class TraceLogger(EventLogger):
    """Event logger that writes one JSON trace per run to ``out_file``."""

    def __init__(self, out_file: str | Path):
        self.out_file = Path(out_file)
        self.rec: dict = {}

    def on_reset(self, sim: SimulationEngine, domain: SimWarehouseDomain) -> None:
        ln = domain.layout.layout_network
        self._layout_network = ln
        nodes = list(ln.graph.nodes) if hasattr(ln, "graph") else []
        locations = getattr(domain.storage, "locations", None) or []
        self.rec = {
            "layout": {
                "nodes": [_pos(n) for n in nodes if isinstance(n, tuple)],
                "start": _pos(ln.start_node) if ln.start_node is not None else None,
                "locations": sorted({(float(l.x), float(l.y)) for l in locations}),
            },
            "n_pickers": len(domain.resources.resources),
            "orders": [],
            "decisions": [],
            "tours": [],
            "moves": [],
            "picks": [],
            "pipelines": [],
            "dock": [],
            "dock_capacity": None,
            "trucks": [],
        }
        self._dock_level = None

    def on_event(self, event: Event, sim: SimulationEngine) -> None:
        st = sim.state
        t = float(event.time)
        if isinstance(event, OrderArrival):
            self.rec["orders"].append({"t": t, "id": event.order.order_id})
        elif isinstance(event, TourStart):
            tour = st.tour_manager.get_tour(event.tour_id)
            self.rec["tours"].append({
                "id": event.tour_id,
                "picker": int(tour.assigned_resource),
                "start": t,
                "orders": [int(o) for o in tour.order_numbers],
                "route": [_pos(n.position) + [1 if n.node_type.name == "PICK" else 0]
                          for n in tour.annotated_route],
                "legs": _legs(self._layout_network, [tuple(n.position) for n in tour.annotated_route]),
            })
            self.rec["moves"].append([t, *_pos(tour.annotated_route[0].position), int(tour.assigned_resource)])
        elif isinstance(event, NodeArrival):
            tour = st.tour_manager.get_tour(event.tour_id)
            res = st.resource_manager.get_resource(tour.assigned_resource)
            self.rec["moves"].append([t, *_pos(res.current_location.position), int(res.id)])
        elif isinstance(event, PickComplete):
            tour = st.tour_manager.get_tour(event.tour_id)
            res = st.resource_manager.get_resource(tour.assigned_resource)
            self.rec["picks"].append([float(event.pick_start), t, *_pos(res.current_location.position), int(res.id)])
        elif isinstance(event, TruckDeparture):
            self.rec["trucks"].append(t)
        elif isinstance(event, TourEnd):
            for tr in self.rec["tours"]:
                if tr["id"] == event.tour_id:
                    tr["end"] = t

        dock = getattr(st, "dock_manager", None)
        if dock is not None:
            self.rec["dock_capacity"] = getattr(dock, "K_dock", None)
            level = int(dock.n_staged_pallets)
            if level != self._dock_level:
                self.rec["dock"].append([t, level])
                self._dock_level = level

        if event.__class__ in sim.triggers_map:
            problem = sim.triggers_map[event.__class__]
            snapshot = sim.state_adapters[problem].transform_state(st, problem)
            conditions = sim.conditions_map.get(problem) or []
            ok = (all(c.get_decision(snapshot) for c in conditions if c is not None)
                  or isinstance(event, FlushRemainingOrders))
            self.rec["decisions"].append({
                "t": t,
                "event": event.__class__.__name__,
                "ok": bool(ok),
                "waiting": len(st.order_manager.get_order_buffer()),
            })

    def record_pipeline(self, time: float, pipeline: str, solution=None) -> None:
        """Called by the experiment loop after each solved decision.

        With the committed ``solution``, the entry also lists its order numbers, which
        links each tour to the pipeline that released it.
        """
        entry = [float(time), str(pipeline)]
        if solution is not None:
            from casim.decision_engine.decision_engine import solution_order_ids
            entry.append([int(o) for o in solution_order_ids(solution)])
        self.rec["pipelines"].append(entry)

    def on_done(self, sim: SimulationEngine) -> None:
        self.out_file.parent.mkdir(parents=True, exist_ok=True)
        self.out_file.write_text(json.dumps(self.rec))
