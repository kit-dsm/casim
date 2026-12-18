"""Compose the scenarios that tests run step by step."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig

from casim.run import compose_scenario

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"
MINIMAL = SCENARIOS / "minimal"


def minimal_config(output_dir: Path, *overrides: str,
                   orders: list[dict] | None = None) -> DictConfig:
    """minimal with ``overrides``; ``orders`` replaces its one order."""
    cfg = compose_scenario(MINIMAL, list(overrides), output_dir=output_dir)
    if orders is not None:
        cfg.source.orders = orders
    return cfg
