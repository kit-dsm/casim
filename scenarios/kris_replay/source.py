"""Replay a published Kris plan, with optional stochastic line times."""

from __future__ import annotations

from collections.abc import Iterator
from hashlib import sha256
from io import BytesIO
from itertools import product
from math import log1p, sqrt
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from ware_ops_algos.domain_models import (
    InformationType, PlannerInformation, RecordedLine, RecordedPickingPlan, RecordedTour,
)

from casim.domain_objects.process_truth import ProcessTruth
from casim.domain_objects.sim_domain import SimWarehouseDomain
from casim.events.base_events import Event
from casim.sources.casop.loader import load_casop_domain, to_static_sim_domain
from casim.sources.events import shift_start_release
from ware_ops_pipes.data_loaders import IBRSPLoader


SOLUTION_SHA256 = "c8bfd68409dbd8a934943e331c6788f705ea186980a50da8c4a506897c313215"


ASSIGNMENTS = ("published", "max_slack")


def _factor(rng: np.random.Generator, cv: float) -> float:
    """A lognormal factor with mean 1 and coefficient of variation ``cv``."""
    if not cv:
        return 1.0
    sigma = sqrt(log1p(cv ** 2))
    return float(rng.lognormal(-sigma ** 2 / 2, sigma))


def max_slack_assignment(durations: list[float], deadlines: list[float],
                         n_pickers: int) -> tuple[int, ...]:
    """The picker of each tour that maximises the smallest deadline slack.

    Every picker runs its tours back to back in order of their deadlines (a
    tour's deadline is the earliest due time of its orders). The total time of
    the tours does not depend on the assignment, so this only redistributes
    slack. Ties go to the larger total slack, then to the first assignment.
    """
    if n_pickers ** len(durations) > 2_000_000:
        raise ValueError("too many tours to enumerate the picker assignment")
    best, best_key = None, None
    for assignment in product(range(n_pickers), repeat=len(durations)):
        clock = [0.0] * n_pickers
        slacks = []
        for tour in sorted(range(len(durations)), key=lambda t: (deadlines[t], t)):
            picker = assignment[tour]
            clock[picker] += durations[tour]
            slacks.append(deadlines[tour] - clock[picker])
        key = (min(slacks), sum(slacks))
        if best_key is None or key > best_key:
            best, best_key = assignment, key
    return best


class ScenarioSource:
    def __init__(self, data_dir: Path, instance: str = "instances_100_1",
                 pick_cv: float = 0.0, seed: int = 0, assignment: str = "published",
                 setup_cv: float = 0.0, day_cv: float = 0.0):
        if not instance.startswith("instances_") or "/" in instance or "\\" in instance:
            raise ValueError("instance must be a Kris small instance stem")
        if min(pick_cv, setup_cv, day_cv) < 0:
            raise ValueError("pick_cv, setup_cv and day_cv must be nonnegative")
        if seed < 0:
            raise ValueError("seed must be nonnegative")
        if assignment not in ASSIGNMENTS:
            raise ValueError(f"assignment must be one of {ASSIGNMENTS}")
        self.data_dir = Path(data_dir)
        self.instance = instance
        self.pick_cv = float(pick_cv)
        self.setup_cv = float(setup_cv)
        self.day_cv = float(day_cv)
        self.seed = int(seed)
        self.assignment = assignment
        self._domain: SimWarehouseDomain | None = None

    def initial_state(self) -> SimWarehouseDomain:
        # The public Kris format is already a registered CASIM library source.
        casop_data = self.data_dir.parent.parent / "casop_static" / "data"
        instances = casop_data / "instances"
        raw = load_casop_domain(instances, "KrisSmallDataCorrected", self.instance)
        domain = to_static_sim_domain(raw, "KrisSmallDataCorrected")
        instance_path = (instances / "KrisSmallDataCorrected" /
                         f"{self.instance}.txt").resolve()
        published = IBRSPLoader(instance_path.parent).parse_instance(instance_path)
        matrix = domain.layout.layout_network.distance_matrix
        coordinates = published["vertices_coords"]
        for (start, end), distance in published["shortest_paths"].items():
            a = tuple(coordinates[start][:2])
            b = tuple(coordinates[end][:2])
            if float(matrix.at[a, b]) != distance:
                raise ValueError(f"{self.instance}: Kris geometry loader differs from the "
                                 "published shortest paths")

        archive_path = self.data_dir / "allSolutions.zip"
        if sha256(archive_path.read_bytes()).hexdigest() != SOLUTION_SHA256:
            raise ValueError("Kris published solution archive checksum mismatch")
        number = self.instance.removeprefix("instances_")
        with ZipFile(archive_path) as outer:
            with ZipFile(BytesIO(outer.read("solutionssmall.zip"))) as inner:
                lines = inner.read(
                    f"solutionssmall/solution_small_{number}.txt"
                ).decode("utf-8-sig").splitlines()

        batches, order_rows, line_rows = [], [], []
        for line in lines:
            fields = line.split("\t")
            if fields[0] not in {"PickerID", "OrderID", "OrderLine_ID"}:
                continue
            row = {fields[index]: int(fields[index + 1])
                   for index in range(0, len(fields), 2)}
            if fields[0] == "PickerID":
                batches.append(row)
            elif fields[0] == "OrderID":
                order_rows.append(row)
            else:
                line_rows.append(row)

        orders = {order.order_id: order for order in domain.orders.orders}
        article_order = {position.article_id: order.order_id
                         for order in orders.values() for position in order.order_positions}
        locations = {location.article_id: (location.x, location.y)
                     for location in domain.storage.locations}
        if len(article_order) != sum(len(order.order_positions) for order in orders.values()):
            raise ValueError("Kris replay requires one article per order line")
        if {row["OrderID"] for row in order_rows} != set(orders):
            raise ValueError("published plan does not cover every order")

        tours = []
        durations, deadlines = [], []
        completion = {}
        for index, batch in enumerate(sorted(batches, key=lambda row: (
                row["PickerID"], row["BatchID"]))):
            picker = batch["PickerID"]
            batch_id = batch["BatchID"]
            matching = [row for row in line_rows if
                        (row["PickerID"], row["BatchID"]) == (picker, batch_id)]
            links = {row["OrderLine_ID"]: row["NextLocation"] for row in matching}
            starts = set(links) - {next_id for next_id in links.values() if next_id}
            if len(starts) != 1:
                raise ValueError(f"published batch {picker}/{batch_id} has no unique start")
            sequence = []
            article = starts.pop()
            while article:
                if article in sequence or article not in links:
                    raise ValueError(f"published batch {picker}/{batch_id} has a broken route")
                sequence.append(article)
                article = links[article]
            if len(sequence) != len(links):
                raise ValueError(f"published batch {picker}/{batch_id} omits a line")
            batch_orders = [row for row in order_rows if
                            (row["PickerID"], row["BatchID"]) == (picker, batch_id)]
            if ({article_order[article] for article in sequence} !=
                    {row["OrderID"] for row in batch_orders}):
                raise ValueError(f"published batch {picker}/{batch_id} has wrong orders")
            if len(batch_orders) != batch["NoOders"] or len(sequence) != batch["NoOderLines"]:
                raise ValueError(f"published batch {picker}/{batch_id} has wrong counts")
            nodes = [domain.layout.layout_network.start_node,
                     *(locations[article] for article in sequence),
                     domain.layout.layout_network.end_node]
            distance = sum(float(matrix.at[a, b]) for a, b in zip(nodes, nodes[1:]))
            if distance != batch["BatchDistance"]:
                raise ValueError(f"published batch {picker}/{batch_id} has wrong distance")
            previous = completion.get(picker, 0.0)
            duration = (distance / domain.resources.resources[0].speed +
                        len(sequence) * domain.resources.resources[0].time_per_pick +
                        domain.resources.resources[0].tour_setup_time)
            if batch["PreviousBatch"] != batch_id - 1 or previous + duration != batch[
                    "BatchComplTime"]:
                raise ValueError(f"published batch {picker}/{batch_id} has wrong completion")
            completion[picker] = previous + duration
            if any(row["CompletionTime"] != completion[picker] or
                   row["DueTime"] != orders[row["OrderID"]].due_date or
                   row["CompletionTime"] > row["DueTime"] for row in batch_orders):
                raise ValueError(f"published batch {picker}/{batch_id} violates a due date")
            tours.append(RecordedTour(
                tour_id=index, picker_id=picker - 1,
                lines=tuple(RecordedLine(article_order[article], article, locations[article])
                            for article in sequence),
            ))
            durations.append(duration)
            deadlines.append(min(orders[row["OrderID"]].due_date for row in batch_orders))

        if self.assignment == "max_slack":
            # The published routes, redistributed over the pickers offline with the
            # planner's times; each picker takes its tours in order of their deadlines.
            pickers = max_slack_assignment(durations, deadlines,
                                           len(domain.resources.resources))
            order = sorted(range(len(tours)), key=lambda t: (pickers[t], deadlines[t], t))
            tours = [RecordedTour(tour_id=tours[t].tour_id, picker_id=pickers[t],
                                  lines=tours[t].lines) for t in order]

        domain.information = PlannerInformation(
            tpe=InformationType.PROCESS_INFORMATION,
            processes={"recorded_plan": RecordedPickingPlan(tuple(tours))},
        )
        if self.pick_cv or self.setup_cv or self.day_cv:
            domain.truth = self._truth(domain, orders)
        self._domain = domain
        return domain

    def _truth(self, domain: SimWarehouseDomain, orders: dict) -> ProcessTruth:
        """Realized line and setup times, the same for every policy of a seed.

        A day factor (``day_cv``) scales every line and setup: a slow or fast day.
        Each line has its own factor (``pick_cv``), each setup too (``setup_cv``).
        A tour's setup is drawn for its smallest order, so a policy that forms
        the same tour meets the same setup. A picker's first setup has only the
        day factor, because the process truth gives first setups per picker and
        the policies start different tours first. Travel is not varied: the
        process truth has no travel times.
        """
        resource = domain.resources.resources[0]
        day = _factor(np.random.default_rng([self.seed, 0, 0, 0]), self.day_cv)
        line_s = {}
        for order in orders.values():
            for position in order.order_positions:
                rng = np.random.default_rng([self.seed, order.order_id, position.article_id])
                realized = float(resource.time_per_pick) * _factor(rng, self.pick_cv) * day
                line_s[(order.order_id, position.article_id, position.amount)] = (realized,)
        if not (self.setup_cv or self.day_cv):
            return ProcessTruth(line_s=line_s)
        setup = float(resource.tour_setup_time)

        def setup_draw(*key: int) -> float:
            return setup * day * _factor(np.random.default_rng([self.seed, 0, *key]),
                                         self.setup_cv)

        return ProcessTruth(
            line_s=line_s,
            setup_s={picker.id: (setup * day,) for picker in domain.resources.resources},
            order_setup_s={order_id: setup_draw(1, order_id) for order_id in orders},
            setup_by="order",
        )

    def events(self) -> Iterator[Event]:
        return shift_start_release(self._domain, 0.0, closure_s=0.0)
