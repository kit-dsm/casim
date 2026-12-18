"""Online problem classes and the subproblems synthesized for a decision."""

TAXONOMY = {
    "OBRP": {"variables": ["item_assignment", "batching", "routing"],
             "endpoint": "ResultAggregationRouting"},
    "SPRP": {"variables": ["routing"]},
    "ORP": {"variables": ["routing"],
            "endpoint": "ResultAggregationRouting"},
    "OBP": {"variables": ["item_assignment", "batching"],
            "endpoint": "ResultAggregationBatching"},
    "BSRP": {"variables": ["batching", "routing"]},
    "OBRSP": {"variables": [
        "item_assignment", "batching", "routing", "scheduling",
        "waiting",
    ], "endpoint": "ResultAggregationWaiting"},
    "ORSP": {"variables": ["routing", "scheduling"],
             "endpoint": "ResultAggregationScheduling"},
}


def variant(problem_class: str, features: dict[str, bool | str]) -> tuple[str, ...]:
    """Return the decision's ordered subproblem sequence."""
    if problem_class not in TAXONOMY:
        raise ValueError(f"Unknown online problem class {problem_class}")
    if features["routing_origin"] != "depot":
        # Admission to a started tour is not part of this release.
        raise ValueError(f"Unsupported routing_origin {features['routing_origin']}")
    return tuple(TAXONOMY[problem_class]["variables"])
