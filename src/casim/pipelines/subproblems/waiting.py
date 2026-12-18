"""CoSy nodes for the warehouse waiting subproblem."""

from ware_ops_algos.algorithms import (
    HennWaiting, NoWaiting,
    Waiting,
)

from casim.pipelines.problem_based_template import AbstractWaiting


class NoWaitingNode(AbstractWaiting):
    def _get_inited_waiter(self) -> Waiting:
        return NoWaiting()


class HennWaitingNode(AbstractWaiting):
    single_picker = True

    def _get_inited_waiter(self) -> Waiting:
        routing_task = self.requires()["scheduling_sol"].requires()["routing_sol"]
        return HennWaiting(routing_task._get_inited_router())
