"""The IJPE week's source on synthetic tables: the order stream (casim.sources.order_stream)
and what scenarios/ijpe_week/source.py adds to it (disruptions, due dates, roster, times)."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from casim.events.operational_events import (
    OrderArrival, OrderStreamClosed, PickerArrival, PickerDeparture, TruckDisruption,
)
from casim.run import check
from casim.sources.base import source_class
from casim.sources.order_stream import OrderStreamSource
from scenarios.ijpe.source import store_slot

H = 3600.0
A, B = (7500.0, 1200.0), (11350.0, 2000.0)      # pick nodes of the drawing below
WEEK = Path(__file__).resolve().parents[1] / "scenarios" / "ijpe_week"
PICKERS = {"count": 3, "speed": 1000.0, "time_per_pick": 15.0, "tour_setup_time": 200.0}
HOURS = [10, 12, 14, 16]


@pytest.fixture
def data(tmp_path):
    (tmp_path / "layout.csv").write_text(
        "-90;-90;-90;-90;-90;-90\n1001;-1;1002;1003;-2;1004\n"
        "1005;-1;1006;1007;-2;1008\n-90;-90;-90;-90;-90;-90\n", encoding="utf-8")
    (tmp_path / "orders.csv").write_text(
        "order_id,release,customer\n"
        "1,2026-04-13 05:30,north\n2,2026-04-13 05:30,south\n"
        "3,2026-04-14 05:30,north\n4,2026-04-14 05:30,east\n", encoding="utf-8")
    (tmp_path / "lines.csv").write_text(
        "order_id,article,quantity,x,y\n"
        f"1,10,5,{A[0]},{A[1]}\n1,11,30,{B[0]},{B[1]}\n2,10,2,{A[0]},{A[1]}\n"
        f"3,12,7,{B[0]},{B[1]}\n4,10,1,{A[0]},{A[1]}\n", encoding="utf-8")
    (tmp_path / "lists.csv").write_text("list,order_id\nS1,1\nS1,2\nS5,3\nS5,99\n",
                                        encoding="utf-8")
    (tmp_path / "templates").mkdir()
    (tmp_path / "templates" / "S3.csv").write_text(
        f"article,quantity,x,y\n20,4,{B[0]},{B[1]}\n10,3,{A[0]},{A[1]}\n", encoding="utf-8")
    (tmp_path / "fit.json").write_text(json.dumps({
        "quantity_bounds": [6, 12, 24], "line_s": [[10.0], [20.0], [30.0], [40.0]],
        "setup_s": [100.0, 300.0], "order_sd": 0.0}), encoding="utf-8")
    return tmp_path


def _week(data, disruptions):
    return source_class("local", WEEK)(
        data, epoch="2026-04-13", tables=".", pickers=PICKERS,
        roster={"days": ["2026-04-13", "2026-04-14"], "shift": ["05:30", "14:30"],
                "pickers": [2, 1], "breaks": [["08:30", "09:00"]]},
        due_dates={"hours": HOURS, "staging_minutes": 30, "attribute": "customer"},
        times={"fit": "fit.json", "seed": 3, "first_setup_s": 215},
        disruptions=disruptions)


def test_the_stream_releases_each_order_at_its_time_and_knows_none_before(data):
    source = OrderStreamSource(data, epoch="2026-04-13", pickers=PICKERS)
    domain = source.initial_state()
    events = list(source.events())
    assert domain.orders.orders == [] and len(domain.resources.resources) == 3
    assert [(e.order.order_id, e.time) for e in events if isinstance(e, OrderArrival)] == [
        (1, 5.5 * H), (2, 5.5 * H), (3, 29.5 * H), (4, 29.5 * H)]
    assert [e.time for e in events if isinstance(e, OrderStreamClosed)] == [29.5 * H]
    assert source.order_attributes[4] == {"customer": "east"}
    tours = domain.information.processes["recorded_plan"].tours
    assert [line.pick_node for line in tours[0].lines] == [A, B]


def test_disruptions_due_dates_roster_and_times(data):
    source = _week(data, {
        # Listed before the orders they act on: orders move first, deadlines follow.
        "truck": {"type": "due_change", "orders": {"list": "S1"}, "at": "2026-04-13 07:30",
                  "due": "2026-04-13 10:00"},
        "move": {"type": "order_move", "orders": {"list": "S5"}, "at": "2026-04-13 06:30",
                 "due": "2026-04-13 10:00"},
        "extra": {"type": "order_injection", "template": "S3", "copies": 2, "first_id": 900,
                  "at": "2026-04-13 08:30", "due": "2026-04-13 10:00"},
    })
    domain = source.initial_state()
    events = list(source.events())
    assert [e.time for e in events] == sorted(e.time for e in events)
    arrivals = {e.order.order_id: e for e in events if isinstance(e, OrderArrival)}
    # Order 3 moved from Tuesday to Monday 06:30 with its new due date; 99 is not in the stream.
    assert arrivals[3].time == 6.5 * H and arrivals[3].order.due_date == 10 * H
    # Two copies of the template arrive at 08:30; their articles are stored.
    assert arrivals[900].time == arrivals[901].time == 8.5 * H
    assert len(arrivals[900].order.order_positions) == 2
    assert 20 in {a.article_id for a in domain.articles.articles}
    # Due dates: the remaining orders get their store's slot minus staging on their day.
    due = {i: e.order.due_date for i, e in arrivals.items()}
    assert due[4] == 24 * H + HOURS[store_slot("east", 4)] * H - 1800
    # The truck takes only the listed orders due later than 10:00.
    [truck] = [e for e in events if isinstance(e, TruckDisruption)]
    expected = [i for i in (1, 2) if due[i] > 10 * H]
    assert (truck.time, truck.due_date, truck.order_ids) == (7.5 * H, 10 * H, expected)
    assert source.affected_order_ids == frozenset({3, 900, 901, *expected})
    # Roster: two pickers on Monday, one on Tuesday, each with the break and the shift end.
    monday = [e for e in events if isinstance(e, PickerArrival) and e.time < 24 * H]
    assert sorted(e.picker_id for e in monday) == [0, 1]
    tuesday = [e for e in events if isinstance(e, PickerArrival) and e.time >= 24 * H]
    assert [e.picker_id for e in tuesday] == [0]
    leaves = [e for e in events if isinstance(e, PickerDeparture) and e.picker_id == 0]
    assert [(e.time, e.duration) for e in leaves] == [
        (8.5 * H, 1800.0), (14.5 * H, None), (32.5 * H, 1800.0), (38.5 * H, None)]
    assert [e.time for e in events if isinstance(e, OrderStreamClosed)] == [29.5 * H]
    # Times: the truth covers the injected orders; the pickers plan with the means.
    assert domain.truth.setup_s[0][0] == 215 and (900, 20, 4) in domain.truth.line_s
    assert domain.resources.resources[0].tour_setup_time == 200.0
    assert domain.resources.resources[0].pick_time_model.means_s == (10.0, 20.0, 30.0, 40.0)
    assert domain.resources.resources[0].time_per_pick is None


def test_an_unknown_disruption_and_a_leftover_exogenous_block_are_refused(data):
    with pytest.raises(ValueError, match="type must be one of"):
        _week(data, {"x": {"type": "earthquake"}})
    with pytest.raises(ValueError, match="not a configuration key"):
        check(OmegaConf.create({"source": {"name": "local"}, "exogenous": {}}))


def test_recorded_presence_takes_the_logins_spans_and_their_breaks(data):
    # Login "b" starts first on Monday, so it is picker 0; "a" is picker 1.
    (data / "lines.csv").write_text(
        "order_id,article,quantity,x,y,picker,start,end,row\n"
        f"1,10,5,{A[0]},{A[1]},a,2026-04-13 06:00:00.000000,2026-04-13 06:01:00.000000,3\n"
        f"1,11,30,{B[0]},{B[1]},a,2026-04-13 06:01:00.000000,2026-04-13 12:00:00.000000,4\n"
        f"2,10,2,{A[0]},{A[1]},b,2026-04-13 05:50:00.000000,2026-04-13 09:00:00.000000,1\n"
        f"3,12,7,{B[0]},{B[1]},a,2026-04-14 07:00:00.000000,2026-04-14 13:00:00.000000,2\n"
        f"4,10,1,{A[0]},{A[1]},a,2026-04-14 07:10:00.000000,2026-04-14 07:20:00.000000,5\n",
        encoding="utf-8")
    fit = json.loads((data / "fit.json").read_text())
    fit["break_spells"] = {"2026-04-13": [[1, 8.0 * H, 1800.0]], "2026-04-14": []}
    (data / "fit.json").write_text(json.dumps(fit), encoding="utf-8")
    source = source_class("local", WEEK)(
        data, epoch="2026-04-13", tables=".", pickers=PICKERS,
        roster={"days": ["2026-04-13", "2026-04-14"], "shift": ["05:30", "14:30"],
                "pickers": [2, 1], "presence": "recorded", "breaks": "recorded"},
        due_dates={"hours": HOURS, "staging_minutes": 30, "attribute": "customer"},
        times={"fit": "fit.json", "seed": 3, "first_setup_s": 215}, disruptions={})
    source.initial_state()
    events = list(source.events())
    presence = sorted((e.time, type(e).__name__, e.picker_id, getattr(e, "duration", None))
                      for e in events if isinstance(e, (PickerArrival, PickerDeparture)))
    assert presence == [
        ((5 + 50 / 60) * H - 215, "PickerArrival", 0, None),
        (6 * H - 215, "PickerArrival", 1, None),
        (8 * H, "PickerDeparture", 1, 1800.0),
        (9 * H, "PickerDeparture", 0, None),
        (12 * H, "PickerDeparture", 1, None),
        (31 * H - 215, "PickerArrival", 0, None),
        (37 * H, "PickerDeparture", 0, None)]
    with pytest.raises(ValueError, match="need presence recorded"):
        source_class("local", WEEK)(
            data, epoch="2026-04-13", tables=".", pickers=PICKERS,
            roster={"days": ["2026-04-13"], "shift": ["05:30", "14:30"], "pickers": [1],
                    "breaks": "recorded"},
            due_dates={"hours": HOURS, "staging_minutes": 30, "attribute": "customer"},
            times={"fit": "fit.json", "seed": 3}, disruptions={}).initial_state()


def test_second_streams_are_the_overlaps_in_which_two_orders_confirm():
    from scenarios.ijpe_week.source import second_streams
    import pandas as pd
    lines = pd.DataFrame({
        "picker": ["a"] * 6, "order_id": ["1", "1", "1", "2", "2", "3"],
        # Order 1 open 0-100; order 2 open 40-80 and confirms inside: one further person
        # from 40 to 80. Order 3 opens at 90 and confirms only at 120 (after order 1 is
        # done), so its overlap 90-100 is not a second stream.
        "s": [0.0, 30.0, 70.0, 40.0, 60.0, 90.0], "e": [30.0, 70.0, 100.0, 60.0, 80.0, 120.0]})
    assert second_streams(lines) == [(40.0, 80.0)]


def test_a_break_list_applies_to_the_pickers_present_and_streams_add_pickers(data):
    (data / "lines.csv").write_text(
        "order_id,article,quantity,x,y,picker,start,end,row\n"
        f"1,10,5,{A[0]},{A[1]},a,2026-04-13 06:00:00.000000,2026-04-13 07:00:00.000000,1\n"
        f"1,11,30,{B[0]},{B[1]},a,2026-04-13 07:00:00.000000,2026-04-13 08:30:00.000000,2\n"
        f"1,12,7,{A[0]},{A[1]},a,2026-04-13 08:30:00.000000,2026-04-13 12:00:00.000000,6\n"
        f"2,10,2,{A[0]},{A[1]},a,2026-04-13 08:00:00.000000,2026-04-13 08:40:00.000000,3\n"
        f"2,11,3,{B[0]},{B[1]},a,2026-04-13 08:40:00.000000,2026-04-13 09:00:00.000000,7\n"
        f"3,12,7,{B[0]},{B[1]},b,2026-04-14 10:00:00.000000,2026-04-14 13:00:00.000000,4\n"
        f"4,10,1,{A[0]},{A[1]},b,2026-04-14 13:00:00.000000,2026-04-14 13:10:00.000000,5\n",
        encoding="utf-8")
    source = source_class("local", WEEK)(
        data, epoch="2026-04-13", tables=".", pickers=PICKERS,
        roster={"days": ["2026-04-13", "2026-04-14"], "shift": ["05:30", "14:30"],
                "pickers": [1, 1], "presence": "recorded", "second_streams": True,
                "breaks": [["08:50", "09:15"]]},
        due_dates={"hours": HOURS, "staging_minutes": 30, "attribute": "customer"},
        times={"fit": "fit.json", "seed": 3, "first_setup_s": 215}, disruptions={})
    source.initial_state()
    presence = sorted((e.time, type(e).__name__, e.picker_id, getattr(e, "duration", None))
                      for e in source.events() if isinstance(e, (PickerArrival, PickerDeparture)))
    assert presence == [
        (6 * H - 215, "PickerArrival", 0, None),
        (8 * H - 215, "PickerArrival", 1, None),           # order 2 under login a
        (8 * H + 50 * 60, "PickerDeparture", 0, 1500.0),   # the break of the login present
        (9 * H, "PickerDeparture", 1, None),
        (12 * H, "PickerDeparture", 0, None),
        (34 * H - 215, "PickerArrival", 0, None),          # Tuesday: arrives after the break
        (37 * H + 600, "PickerDeparture", 0, None)]


def test_per_day_picker_ids_give_every_picker_day_the_first_setup(data):
    def week(ids):
        source = source_class("local", WEEK)(
            data, epoch="2026-04-13", tables=".", pickers=PICKERS,
            roster={"days": ["2026-04-13", "2026-04-14"], "shift": ["05:30", "14:30"],
                    "pickers": [2, 1], "breaks": [], "picker_ids": ids},
            due_dates={"hours": HOURS, "staging_minutes": 30, "attribute": "customer"},
            times={"fit": "fit.json", "seed": 3, "first_setup_s": 215}, disruptions={})
        domain = source.initial_state()
        return domain, [e for e in source.events() if isinstance(e, PickerArrival)]

    domain, arrivals = week("per_week")
    # The same resource on both days: its setups run over the week, so Tuesday's
    # first tour would take its second setup, a pool draw.
    assert [(e.time // (24 * H), e.picker_id) for e in arrivals] == [(0, 0), (0, 1), (1, 0)]
    domain, arrivals = week("per_day")
    assert [(e.time // (24 * H), e.picker_id) for e in arrivals] == [(0, 0), (0, 1), (1, 2)]
    assert all(domain.truth.setup_s[e.picker_id][0] == 215 for e in arrivals)


@pytest.mark.parametrize("ids", ["per_week", "per_day"])
def test_every_picker_day_starts_with_the_first_setup_when_set_per_shift(data, tmp_path, ids):
    """A whole two-day run: with times.first_setup_per shift every picker-day's first
    tour takes the 215 s first setup, also when the resource is reused (per_week);
    with the default (identity) a reused resource's second day takes a pool draw."""
    import pandas as pd
    from casim.run import compose_scenario, run

    def first_setups(per):
        out = tmp_path / f"{ids}_{per}"
        cfg = compose_scenario(WEEK, [
            f"source.tables={data.as_posix()}", f"source.times.fit={(data / 'fit.json').as_posix()}",
            "source.epoch=2026-04-13", "source.pickers.count=3",
            "source.roster.days=[2026-04-13,2026-04-14]", "source.roster.pickers=[2,1]",
            f"+source.roster.picker_ids={ids}", f"+source.times.first_setup_per={per}",
            "source.roster.groups={}", "source.disruptions={}"], out)
        run(cfg)
        tours = pd.read_csv(out / "facts" / "tours.csv")
        tours["day"] = (tours["start"] // (24 * H)).astype(int)
        return tours.sort_values("start").groupby(["day", "picker_id"])["setup"].first()

    shift = first_setups("shift")
    assert (shift == 215.0).all(), shift
    identity = first_setups("identity")
    if ids == "per_week":
        assert identity.loc[0].eq(215.0).all() and identity.loc[1].isin([100.0, 300.0]).all()
    else:
        assert (identity == 215.0).all()
