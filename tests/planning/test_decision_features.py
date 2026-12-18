from itertools import combinations

from casim.planning.decision_features import decision_features
from casim.planning.lifecycle import Accepts, TourStates
from casim.planning.scope import RevisionScope, StateInformation
from casim.planning.validation import check_scope


def test_features_cover_all_admissible_scope_and_exposure_combinations():
    statuses = tuple(TourStates)
    for freeze_from in statuses:
        for frozen in (Accepts.NONE, Accepts.INSERT):
            scope = RevisionScope(freeze_from, frozen)
            for size in range(len(statuses) + 1):
                for exposed in combinations(statuses, size):
                    for orders in (False, True):
                        information = StateInformation(
                            orders=orders, tours=frozenset(exposed))
                        if check_scope(information, scope):
                            continue
                        features = decision_features(information, scope)
                        assert features["incumbent"] == any(
                            status in information.tours and
                            scope.accepts(status) is Accepts.REBUILD
                            for status in (TourStates.PLANNED,
                                           TourStates.SCHEDULED))
                        assert features["routing_origin"] == (
                            "live" if orders and TourStates.STARTED in exposed and
                            scope.accepts(TourStates.STARTED)
                            is Accepts.INSERT else "depot")
