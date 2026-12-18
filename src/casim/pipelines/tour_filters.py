"""The tours of a decision's plan that each kind of CoSy stage may revise."""

from casim.planning import Accepts, PlanView, TourView


def rebuildable_tours(plan: PlanView) -> tuple[TourView, ...]:
    """Tours whose revision scope permits rebuilding them, in plan order."""
    return tuple(view for view in plan.tours if view.accepts is Accepts.REBUILD)
