"""Physical streams under one WMS login and their assignment to the workforce
(scripts/ijpe/physical_streams.py), on synthetic days; the source's worker
override (scenarios/ijpe/source.py) on the confidential data where present."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from casim.run import compose_scenario, run
from casim.sources.recorded import RecordedRow
from scripts.ijpe.fit_non_picking import observe
from scripts.ijpe.physical_streams import (
    Line, Worker, active, assign, conflicts, idle_gap, infeasible_transitions, orders_of, peak,
    streams,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "scenarios" / "ijpe" / "data"
END, START, A, B, C = (-1, -1), (0, -1), (1, 0), (2, 0), (3, 0)
DIST = {(A, B): 10.0, (B, C): 10.0, (A, C): 20.0}
DEPOT = (END, START)


def walk(a, b):
    """1 m/s; the depot is 5 m from every location."""
    if a == b:
        return 0.0
    if a in DEPOT or b in DEPOT:
        return 5.0
    return DIST.get((a, b), DIST.get((b, a)))


def test_streams_keep_whole_orders_and_their_recorded_line_order():
    lines = [Line(1, B, 30, 35, row=2), Line(1, A, 0, 5, row=1),      # rows out of time order
             Line(2, C, 10, 15, row=3), Line(2, A, 40, 45, row=4),    # inside order 1's window
             Line(3, A, 100, 105, row=5)]
    orders = orders_of(lines, login=7)
    assert [o.order for o in orders] == [1, 2, 3]
    assert [r.row for r in orders[0].lines] == [1, 2]
    stream = streams(orders, conflicts(orders, "strict", walk, DEPOT))
    assert stream == {1: 0, 2: 1, 3: 0}                        # an order is never split
    assert all(o.login == 7 for o in orders)                   # the login stays the order's


def test_a_confirmed_conflict_needs_a_walk_faster_than_the_speed():
    # Orders 1 and 2 confirm alternately 2 s apart: A -> C is 20 m, impossible.
    far = [Line(1, A, 0, 10), Line(2, C, 0, 12), Line(1, A, 12, 14)]
    orders = orders_of(far, 0)
    assert conflicts(orders, "confirmed", walk, DEPOT) == {(1, 2)}
    assert len(infeasible_transitions(far, walk)) == 2
    # The same timing at one location: interleaved but walkable (ambiguous, not confirmed).
    near = [Line(1, A, 0, 10), Line(2, A, 0, 12), Line(1, A, 12, 14)]
    orders = orders_of(near, 0)
    assert conflicts(orders, "confirmed", walk, DEPOT) == set()
    assert conflicts(orders, "confirmations", walk, DEPOT) == {(1, 2)}


def test_the_strict_rule_needs_the_walk_back_to_the_depot_and_out():
    # Order 1 ends at A at 10; order 2 starts at B. Via the depot: 5 + 5 = 10 s.
    tight = orders_of([Line(1, A, 0, 10), Line(2, B, 15, 20)], 0)
    loose = orders_of([Line(1, A, 0, 10), Line(2, B, 20, 25)], 0)
    assert conflicts(tight, "strict", walk, DEPOT) == {(1, 2)}
    assert conflicts(loose, "strict", walk, DEPOT) == set()
    assert streams(loose, set()) == {1: 0, 2: 0}


def test_a_worker_never_takes_two_things_at_once():
    def worker(login, zone=True):
        return Worker(login, zone, presence=(0.0, 1000.0), busy=[(100.0, 200.0)],
                      breaks=[(500.0, 600.0)])
    workers = {1: worker(1), 2: worker(2, zone=False)}
    jobs = [(10, 0, 1, 300.0, 400.0), (11, 0, 1, 350.0, 450.0),   # overlap each other
            (12, 0, 1, 150.0, 160.0),                             # own records of 1 and 2
            (13, 0, 1, 550.0, 560.0),                             # break
            (14, 0, 1, 990.0, 1100.0),                            # outside presence
            (15, 1, 1, 700.0, 710.0)]                             # login 1's own order
    done, left = assign(jobs, workers)
    assert done == {10: 1}                                        # zone only
    assert left[11] == {"took another order": 1}
    assert left[12] == {"own records": 1}
    assert left[13] == {"break": 1}
    assert left[14] == {"outside presence": 1}
    assert left[15] == {}                                         # its own login is no helper
    taken = sorted(workers[1].taken)
    assert all(b <= c for (_, b), (c, _) in zip(taken, taken[1:]))
    done, _ = assign([(11, 0, 1, 350.0, 450.0)], workers, cross_area=True)
    assert done == {11: 2}                                        # cross-area admits the outside login


def test_assignment_conserves_the_workforce():
    workers = {k: Worker(k, True, (0.0, 100.0), []) for k in range(3)}
    jobs = [(o, 9, 1, float(o), float(o) + 50.0) for o in range(6)]
    done, left = assign(jobs, workers)
    assert set(done.values()) <= set(workers)                     # no worker is added
    assert len(done) == 3 and len(left) == 3
    assert peak([iv for w in workers.values() for iv in w.taken]) <= len(workers)
    assert peak([(0, 2), (1, 3), (2, 4)]) == 2


def test_active_occupancy_leaves_out_held_open_lines_and_pauses():
    order = orders_of([Line(1, A, 0, 10), Line(1, B, 20, 900), Line(1, C, 905, 910),
                       Line(1, A, 2000, 2010)], 0)[0]
    assert active(order, idle_s=600) == [(0, 20), (900, 910), (2000, 2010)]


def _replay(rows):
    nodes = [START, END, A, B]
    d = {(START, A): 10, (START, B): 15, (A, B): 5, (A, END): 12, (B, END): 20}
    matrix = pd.DataFrame([[0.0 if x == y else d.get((x, y), d.get((y, x), 0.0))
                            for y in nodes] for x in nodes], index=nodes, columns=nodes)
    tours = {}
    for r in sorted(rows, key=lambda r: r.start_s):
        tours.setdefault((r.picker, r.order), []).append(r)
    tours = sorted(((p, ls) for (p, _), ls in tours.items()), key=lambda t: t[1][0].start_s)
    roster = {0: (min(r.start_s for r in rows), max(r.end_s for r in rows))}
    network = SimpleNamespace(distance_matrix=matrix, start_node=START, end_node=END)
    return SimpleNamespace(tours=tours, roster=lambda: roster, time_model=SimpleNamespace(speed=1.0),
                           layout=SimpleNamespace(layout_network=network))


def test_a_taken_order_is_removed_from_the_helpers_setup_sample():
    # Helper 0: tour 1 ends at A at 21700, tour 2 starts at B at 22000. The gap of
    # 300 s, less the walks A -> depot (12) and depot -> B (15), is a setup of 273 s.
    rows = [RecordedRow(0, 1, 1, 6, A, 21600.0, 21700.0), RecordedRow(0, 2, 1, 6, B, 22000.0, 22050.0)]
    windows = ((7 * 3600, 9.5 * 3600), (10.5 * 3600, 13.5 * 3600))
    plain = observe(_replay(rows), {}, windows, 600.0)
    assert plain.setups == [273.0]
    # It took another login's order from 21750 to 21850: 100 s of that gap was work.
    covered = observe(_replay(rows), {0: [(21750.0, 21850.0)]}, windows, 600.0)
    assert covered.setups == [173.0]
    # Upper bound: the whole idle gap that holds the order counts as work.
    helper = Worker(0, True, (21385.0, 22050.0), [(21600.0, 21700.0), (22000.0, 22050.0)])
    gap = idle_gap(helper, 21750.0, 21850.0)
    assert gap == (21700.0, 22000.0)
    assert observe(_replay(rows), {0: [gap]}, windows, 600.0).setups == [0.0]


def test_paired_runs_are_reproducible(tmp_path):
    scenario = ROOT / "scenarios" / "recorded_replay"
    for k in (1, 2):
        run(compose_scenario(scenario, ["variants=chained"], output_dir=tmp_path / str(k)))
    for name in ("tours.csv", "picks.csv", "orders.csv"):
        assert (tmp_path / "1" / "facts" / name).read_bytes() == (tmp_path / "2" / "facts" / name).read_bytes()


@pytest.mark.skipif(not (DATA_DIR / "canonical" / "layout.csv").exists(), reason="confidential IJPE data")
def test_the_source_keeps_the_login_and_executes_on_the_worker(tmp_path):
    from scenarios.ijpe.source import ScenarioSource
    settings = dict(day="2026-04-15", shift_start_s=19800.0, pause_threshold_s=300.0, speed=2306.0,
                    time_per_pick=19.0, tour_setup_time=215.0)
    plain = ScenarioSource(DATA_DIR, **settings)
    n = len(plain.picker_ids)
    orders = sorted(plain.login_by_order)
    moved, outside = orders[0], orders[1]
    to = (plain.login_by_order[moved] + 1) % n
    path = tmp_path / "workers.json"
    path.write_text(json.dumps({"2026-04-15": {str(moved): to, str(outside): n + 5}}))
    source = ScenarioSource(DATA_DIR, workers=str(path), **settings)
    assert source.login_by_order == plain.login_by_order          # the login is kept
    worker = {r.order: r.picker for r in source.replay.rows}
    assert worker[moved] == to                                     # executed by the worker
    assert worker[outside] == n                                    # outside login: next number
    assert source.replay.pickers == list(range(n + 1))
    assert all(worker[o] == plain.login_by_order[o] for o in orders if o not in (moved, outside))
