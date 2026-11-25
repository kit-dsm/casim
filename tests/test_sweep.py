"""Sweep files: the product of their axes, named cases, and the run names (casim.run)."""

from omegaconf import OmegaConf

from casim.run import sweep_overrides


def test_values_axes_and_named_cases_make_the_product_with_readable_names():
    cfg = OmegaConf.create({"sweep": {
        "staffing": {"L": {}, "P": {"source.roster.pickers": [25, 17]}},
        "source.days": ["2026-04-11", "2026-04-13"],
        "source.times.seed": [0],                        # one value: in every run, not in the name
        "presence": {"all_day": {"source.roster.shift": ["05:30", "23:59"]}},
        "+source.disruptions.s2.departure": "2026-04-16 11:00",
    }})
    runs = sweep_overrides(cfg)
    assert [name for name, _ in runs] == [
        "staffing=L,days=2026-04-11", "staffing=L,days=2026-04-13",
        "staffing=P,days=2026-04-11", "staffing=P,days=2026-04-13"]
    assert runs[2][1] == [
        "source.roster.pickers=[25,17]", "source.days=2026-04-11", "source.times.seed=0",
        "source.roster.shift=[05:30,23:59]", "+source.disruptions.s2.departure=2026-04-16 11:00"]


def test_names_are_folder_names_and_keep_ambiguous_keys_whole():
    cfg = OmegaConf.create({"sweep": {"a.seed": [1, 2], "b.seed": [3, 4],
                                      "source.at": ["10:00", "11:00"]}})
    names = [name for name, _ in sweep_overrides(cfg)]
    assert names[0] == "a.seed=1,b.seed=3,at=10_00"
    assert sweep_overrides(OmegaConf.create({"sweep": None})) == []
