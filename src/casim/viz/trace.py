"""Record a run as a JSON trace for replay and animation.

The trace holds what is needed to redraw a run: the layout nodes, order
arrivals, every trigger with the result of its conditions, the tours with
their annotated routes, the picker positions at node arrivals and the picks.
``scenarios/scenario_henn_online/scripts/make_opening_animation.py`` renders
such traces to video.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from casim.events.operational_events import (
    FlushRemainingOrders,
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


class TraceLogger(EventLogger):
    """Event logger that writes one JSON trace per run to ``out_file``."""

    def __init__(self, out_file: str | Path):
        self.out_file = Path(out_file)
        self.rec: dict = {}

    def on_reset(self, sim: SimulationEngine, domain: SimWarehouseDomain) -> None:
        ln = domain.layout.layout_network
        nodes = list(ln.graph.nodes) if hasattr(ln, "graph") else []
        self.rec = {
            "layout": {
                "nodes": [_pos(n) for n in nodes if isinstance(n, tuple)],
                "start": _pos(ln.start_node) if ln.start_node is not None else None,
            },
            "orders": [],
            "decisions": [],
            "tours": [],
            "moves": [],
            "picks": [],
            "pipelines": [],
        }

    def on_event(self, event: Event, sim: SimulationEngine) -> None:
        st = sim.state
        t = float(event.time)
        if isinstance(event, OrderArrival):
            self.rec["orders"].append({"t": t, "id": event.order.order_id})
        elif isinstance(event, TourStart):
            tour = st.tour_manager.get_tour(event.tour_id)
            self.rec["tours"].append({
                "id": event.tour_id,
                "start": t,
                "orders": [int(o) for o in tour.order_numbers],
                "route": [_pos(n.position) + [1 if n.node_type.name == "PICK" else 0]
                          for n in tour.annotated_route],
            })
            self.rec["moves"].append([t, *_pos(tour.annotated_route[0].position)])
        elif isinstance(event, NodeArrival):
            tour = st.tour_manager.get_tour(event.tour_id)
            res = st.resource_manager.get_resource(tour.assigned_resource)
            self.rec["moves"].append([t, *_pos(res.current_location.position)])
        elif isinstance(event, PickComplete):
            tour = st.tour_manager.get_tour(event.tour_id)
            res = st.resource_manager.get_resource(tour.assigned_resource)
            self.rec["picks"].append([float(event.pick_start), t, *_pos(res.current_location.position)])
        elif isinstance(event, TourEnd):
            for tr in self.rec["tours"]:
                if tr["id"] == event.tour_id:
                    tr["end"] = t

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

    def record_pipeline(self, time: float, pipeline: str) -> None:
        """Called by the experiment loop after each solved decision."""
        self.rec["pipelines"].append([float(time), str(pipeline)])

    def on_done(self, sim: SimulationEngine) -> None:
        self.out_file.parent.mkdir(parents=True, exist_ok=True)
        self.out_file.write_text(json.dumps(self.rec))
