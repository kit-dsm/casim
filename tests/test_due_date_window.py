"""A due-date window needs due dates in the data card."""

from pathlib import Path

import pytest
from omegaconf import open_dict

from casim.run import check
from casim.config.scenario_check import compose_scenario

ROOT = Path(__file__).resolve().parents[1]


def test_window_by_due_date_needs_due_date_in_the_data_card():
    cfg = compose_scenario(ROOT / "scenarios" / "minimal", [])
    with open_dict(cfg):
        # The minimal data card without due_date on orders.
        cfg.data_card.orders.objects[0].features = [{"name": "order_date"},
                                                    {"name": "order_id"}]
        cfg.decisions.OBRSP.state_information.window = {"by": "due_date",
                                                        "horizon_s": 3600}
    with pytest.raises(ValueError, match="due_date"):
        check(cfg)

