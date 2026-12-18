"""The dock: pallet counts, and the check of a dock capacity condition."""

import pytest
from omegaconf import OmegaConf

from casim.config.setup import resolve
from casim.state.dock_manager import DockManager
from casim.config.data_card import load_and_flatten_data_card
from ware_ops_algos.domain_models import Dock
from tests.scenario_configs import minimal_config


def test_dock_manager_counts_without_dock_and_uses_pallet_yield():
    unbounded = DockManager(None)
    unbounded.stage_pallets(unbounded.pallets_per_tour)
    assert unbounded.capacity is None
    assert unbounded.n_staged_pallets == 1

    dock = DockManager(Dock(capacity=4, pallets_per_tour=2))
    dock.stage_pallets(dock.pallets_per_tour)
    assert dock.n_staged_pallets == 2
    dock.release_pallets(1)
    assert dock.n_staged_pallets == 1


def test_check_rejects_dock_capacity_condition_without_dock(tmp_path):
    cfg = minimal_config(tmp_path)
    condition = {"_target_": "casim.simulation_engine.conditions.DockCapacityCondition"}
    cfg.decisions.OBRSP.conditions.append(OmegaConf.create(condition))
    with pytest.raises(ValueError, match="DockCapacityCondition requires a warehouse Dock"):
        resolve(cfg, load_and_flatten_data_card(cfg.data_card))
