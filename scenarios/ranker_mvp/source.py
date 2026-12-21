"""The ranker test case's source: single-line orders written out in ``scenario.yaml``.

Each order has a due date and one line of one unit at (aisle, location); each
order's line is its own article. ``n_pickers`` identical pickers with a one-order cart
arrive at ``shift_start_s``; every order arrives then and the stream closes.

The planner knows the walk and ``pick_time_s`` per line. With ``outcome`` set,
the realized line time is the planned one times a factor: bit ``j`` of
``outcome`` picks ``factors[1]`` for order ``j``, else ``factors[0]``. Each of
the ``2 ** n`` outcomes is one realization; weighted by ``p_high`` per set bit
they give exact expectations. Without ``outcome`` the realized times are the
planned ones.

The planner's belief of line times (planner information ``process_times``, for a
sampled ranker) puts ``belief_p_high`` (default ``p_high``) on ``factors[1]``; with
the default it is the distribution the outcomes are weighted by, not one outcome.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ware_ops_algos.domain_models.planner_information import (
    InformationType, PlannerInformation,
)
from ware_ops_algos.domain_models import (
    Article, Articles, ArticleType, DimensionType, Location, Order, OrderPosition,
    OrdersDomain, OrderType, PickCart, Resource, Resources, ResourceType,
    StorageLocations, StorageType, WarehouseInfo, WarehouseInfoType,
)

from casim.domain_objects.process_truth import EmpiricalProcessingTimes, ProcessTruth
from casim.domain_objects.sim_domain import SimWarehouseDomain, initial_dynamic_info
from casim.events.base_events import Event
from casim.sources.events import shift_start_release
from casim.sources.layout import conventional_layout


class ScenarioSource:
    def __init__(self, data_dir: Path, *, orders: list[dict], shift_start_s: float,
                 n_pickers: int, n_aisles: int, n_pick_locations: int, depot_aisle: int,
                 walking_speed: float, pick_time_s: float, factors: list[float],
                 p_high: float, outcome: int | None = None,
                 belief_p_high: float | None = None):
        self.orders = orders
        self.shift_start_s = float(shift_start_s)
        self.n_pickers = int(n_pickers)
        self.n_aisles = int(n_aisles)
        self.n_pick_locations = int(n_pick_locations)
        self.depot_aisle = int(depot_aisle)
        self.walking_speed = float(walking_speed)
        self.pick_time_s = float(pick_time_s)
        self.factors = [float(f) for f in factors]
        self.p_high = float(p_high)
        self.belief_p_high = self.p_high if belief_p_high is None else float(belief_p_high)
        if not 0.0 <= self.belief_p_high <= 1.0:
            raise ValueError("source.belief_p_high must be in [0, 1]")
        if outcome is not None and not 0 <= int(outcome) < 2 ** len(orders):
            raise ValueError(f"source.outcome must be in [0, {2 ** len(orders)})")
        self.outcome = None if outcome is None else int(outcome)
        self._domain: SimWarehouseDomain | None = None

    def initial_state(self) -> SimWarehouseDomain:
        layout = conventional_layout(
            n_aisles=self.n_aisles, n_pick_locations=self.n_pick_locations,
            start_connection_point=(self.depot_aisle, 0),
            end_connection_point=(self.depot_aisle, 0))
        orders, locations, line_s = [], [], {}
        for order_id, spec in enumerate(self.orders):
            aisle, location = (int(v) for v in spec["line"])
            orders.append(Order(
                order_id=order_id, order_date=self.shift_start_s,
                due_date=float(spec["due_s"]),
                order_positions=[OrderPosition(order_number=order_id, article_id=order_id,
                                               amount=1)]))
            locations.append(Location(x=aisle, y=location, article_id=order_id,
                                      amount=1))
            if self.outcome is not None:
                factor = self.factors[(self.outcome >> order_id) & 1]
                line_s[(order_id, order_id, 1)] = (factor * self.pick_time_s,)
        storage = StorageLocations(tpe=StorageType.DEDICATED, locations=locations)
        storage.build_article_location_mapping()
        pickers = [
            Resource(
                id=picker_id, capacity=1, speed=self.walking_speed,
                time_per_pick=self.pick_time_s, tour_setup_time=0.0,
                pick_cart=PickCart(n_dimension=1, capacities=[1],
                                   dimensions=[DimensionType.ORDERS], n_boxes=1,
                                   box_can_mix_orders=False),
                available=True, occupied=False,
                current_location=layout.graph_data.start_location)
            for picker_id in range(self.n_pickers)]
        self._domain = SimWarehouseDomain(
            problem_class="OBRSP", objective="tardiness",
            layout=layout,
            articles=Articles(ArticleType.STANDARD,
                              [Article(article_id=order.order_id, weight=1.0)
                               for order in orders]),
            orders=OrdersDomain(OrderType.STANDARD, orders),
            resources=Resources(ResourceType.HUMAN, pickers),
            storage=storage,
            dynamic_warehouse_info=initial_dynamic_info(),
            warehouse_info=WarehouseInfo(tpe=WarehouseInfoType.ONLINE),
            truth=ProcessTruth(line_s=line_s) if line_s else None,
            information=PlannerInformation(InformationType.PROCESS_INFORMATION,
                                           {"process_times": self.belief()}),
        )
        return self._domain

    def belief(self) -> EmpiricalProcessingTimes:
        """Line seconds: 100 equally likely values, the share ``belief_p_high`` of
        them at the high factor; no setup."""
        high = round(100 * self.belief_p_high)
        pool = ((self.factors[0] * self.pick_time_s,) * (100 - high)
                + (self.factors[1] * self.pick_time_s,) * high)
        return EmpiricalProcessingTimes((), (pool,), (0.0,))

    def events(self) -> Iterator[Event]:
        return shift_start_release(self._domain, self.shift_start_s)
