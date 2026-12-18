from ware_ops_algos.algorithms import (
    Batching, ClarkAndWrightBatching, DueDateBatching, FifoBatching, FirstFitFifoBatching,
    LocalSearchBatching, OrderNrFifoBatching, RecordedBatching, ShiftNeighborhood,
    SwapNeighborhood,
)
from ware_ops_algos.algorithms.batching.moves import Neighborhood
from ware_ops_algos.algorithms.routing.routing import Routing

from casim.pipelines.problem_based_template import (
    BatchingNode, recorded_plan,
)
from casim.pipelines.subproblems.routers import router_arguments


class OrderNrFiFo(BatchingNode):
    def _get_inited_batcher(self):
        articles = self._get_articles()
        resources = self._get_resources()
        return OrderNrFifoBatching(pick_cart=resources.resources[0].pick_cart, articles=articles)


class FiFo(BatchingNode):
    def _get_inited_batcher(self):
        articles = self._get_articles()
        resources = self._get_resources()
        return FifoBatching(pick_cart=resources.resources[0].pick_cart, articles=articles)


class FirstFitFiFo(BatchingNode):
    def _get_inited_batcher(self):
        articles = self._get_articles()
        resources = self._get_resources()
        return FirstFitFifoBatching(pick_cart=resources.resources[0].pick_cart,
                                    articles=articles)


class DueDate(BatchingNode):
    def _get_inited_batcher(self):
        articles = self._get_articles()
        resources = self._get_resources()
        return DueDateBatching(pick_cart=resources.resources[0].pick_cart, articles=articles)


class ConfiguredBatchingNode(BatchingNode):
    """Batching whose cost is a route length, configured from its card."""

    routing_class: type[Routing] | None = None

    def _routing_kwargs(self) -> dict:
        """Router arguments as ware_ops_pipes' configured batching passes them."""
        return router_arguments(self.routing_class, self._get_layout(),
                                self._get_resources().resources,
                                gen_tour=False, gen_item_sequence=False)


class ConfiguredLocalSearchNode(ConfiguredBatchingNode):
    """LocalSearchBatching with the neighbourhoods of ware_ops_pipes' generator."""

    start_batching_class: type[Batching] | None = None
    neighborhood_classes: tuple[type[Neighborhood], ...] = (SwapNeighborhood, ShiftNeighborhood)

    def _get_inited_batcher(self):
        return LocalSearchBatching(
            pick_cart=self._get_resources().resources[0].pick_cart,
            articles=self._get_articles(),
            routing_class=self.routing_class,
            routing_class_kwargs=self._routing_kwargs(),
            start_batching_class=self.start_batching_class,
            neighborhood_classes=list(self.neighborhood_classes),
            time_limit=self.pipeline_params.runtime,
        )


class ConfiguredClarkAndWrightNode(ConfiguredBatchingNode):
    """ClarkAndWrightBatching configured with its routing class."""

    def _get_inited_batcher(self):
        return ClarkAndWrightBatching(
            pick_cart=self._get_resources().resources[0].pick_cart,
            articles=self._get_articles(),
            routing_class=self.routing_class,
            routing_class_kwargs=self._routing_kwargs(),
            time_limit=self.pipeline_params.runtime,
        )


class RecordedTours(BatchingNode):
    """The tours of the recorded picking plan, one batch each."""

    def _get_inited_batcher(self):
        return RecordedBatching(pick_cart=self._get_resources().resources[0].pick_cart,
                                articles=self._get_articles(), plan=recorded_plan(self))
