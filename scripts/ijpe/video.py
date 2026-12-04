"""Prototype: a clip of IJPE runs replayed from their outputs, several policies on one clock.

Runs no simulation and changes nothing in the core. A picker's position comes from the run's
facts: at the depot during a tour's setup, walking from pick node to pick node between
``walk_start`` and ``pick_start``, at the node while picking, and back to the depot after the
last pick; between tours it waits at the depot. A walk is drawn along the layout's shortest
path; the times are the run's, but about 5 % of legs follow the U-shape route on another path
than the drawn one (a finished version takes the route from the run).

The clip shows single orders and pickers of the confidential data: it is written to
``scenarios/ijpe/outputs/video/`` (ignored by git) and leaves it only by the user.

    python -m scripts.ijpe.video --variant scenario2_full \\
        --run "EDD pull=<run dir>" --run "Re-plan unstarted=<run dir>" \\
        --start "2026-04-16 09:15" --end "2026-04-16 10:45"
"""

from __future__ import annotations

import argparse
import bisect
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from casim.sources.base import build_source
from scripts.ijpe import OUTPUTS
from scripts.ijpe.report import EPOCH, STAGING, at, source_config

OUT = OUTPUTS / "video"
WALK, PICK, SETUP, IDLE = "walking", "picking", "setup", "waiting"
STATE_COLOR = {WALK: "#2a78d6", PICK: "#1f9e57", SETUP: "#52514e", IDLE: "#c9c8c4"}
AFFECTED = "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"


@dataclass
class Segment:
    t0: float
    t1: float
    kind: str
    path: np.ndarray            # (n, 2) polyline; one point for a stay
    tour: int


@dataclass
class Replay:
    """One run's pickers and orders as functions of time."""

    label: str
    segments: dict[int, list[Segment]]
    starts: dict[int, list[float]]
    affected_picks: pd.DataFrame        # node and pick_end of every affected order's line
    affected_tours: set[int]
    completion: pd.Series               # affected orders: completion times, sorted
    decisions: list[dict] = field(default_factory=list)

    def at(self, picker: int, t: float) -> Segment | None:
        k = bisect.bisect_right(self.starts[picker], t) - 1
        if k >= 0 and self.segments[picker][k].t1 > t:
            return self.segments[picker][k]
        return None


def position(segment: Segment, t: float) -> np.ndarray:
    path = segment.path
    if len(path) == 1 or segment.t1 <= segment.t0:
        return path[-1]
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    run = np.concatenate([[0.0], np.cumsum(steps)])
    s = (t - segment.t0) / (segment.t1 - segment.t0) * run[-1]
    k = min(int(np.searchsorted(run, s, side="right")) - 1, len(steps) - 1)
    f = 0.0 if steps[k] == 0 else (s - run[k]) / steps[k]
    return path[k] + f * (path[k + 1] - path[k])


def replay(label: str, run: Path, graph, depot) -> Replay:
    pos = nx.get_node_attributes(graph, "pos")
    node_at = {tuple(map(float, p)): n for n, p in pos.items()}

    @lru_cache(maxsize=None)
    def walk(a, b) -> np.ndarray:
        nodes = nx.shortest_path(graph, a, b, weight="weight")
        return np.array([pos[n] for n in nodes], dtype=float)

    tours = pd.read_csv(run / "facts" / "tours.csv").dropna(subset=["start"])
    picks = pd.read_csv(run / "facts" / "picks.csv").sort_values(["tour_id", "pick_start"])
    orders = pd.read_csv(run / "facts" / "orders.csv")
    segments: dict[int, list[Segment]] = {}
    lines = dict(tuple(picks.groupby("tour_id")))
    for tour in tours.itertuples():
        here = depot
        out = segments.setdefault(int(tour.picker_id), [])
        out.append(Segment(tour.start, tour.setup_end, SETUP, np.array([pos[depot]], float),
                           tour.tour_id))
        for line in lines.get(tour.tour_id, pd.DataFrame()).itertuples():
            node = node_at[(line.node_x, line.node_y)]
            if line.pick_start > line.walk_start:
                out.append(Segment(line.walk_start, line.pick_start, WALK, walk(here, node),
                                   tour.tour_id))
            out.append(Segment(line.pick_start, line.pick_end, PICK,
                               np.array([pos[node]], float), tour.tour_id))
            here = node
            last = line.pick_end
        out.append(Segment(last, tour.end, WALK, walk(here, depot), tour.tour_id))
    for picker in segments:
        segments[picker].sort(key=lambda s: s.t0)
    affected = set(orders.loc[orders["affected"], "order_id"])
    decisions = json.loads((run / "decisions.json").read_text())["decision_log"]
    return Replay(
        label, segments, {p: [s.t0 for s in seg] for p, seg in segments.items()},
        picks.loc[picks["order_id"].isin(affected), ["node_x", "node_y", "pick_end"]],
        set(picks.loc[picks["order_id"].isin(affected), "tour_id"]),
        orders.loc[orders["affected"], "completion"].sort_values().reset_index(drop=True),
        [d for d in decisions if "TruckDisruption" in d["trigger"]])


def clip(replays: list[Replay], layout, start: float, end: float, request: float,
         deadline: float, step: float, fps: int, name: str, stills: list[float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection

    graph = layout.layout_network.graph
    depot = layout.layout_network.start_node
    pos = nx.get_node_attributes(graph, "pos")
    # The pickers who work on the clip's day (a tour that day in any run).
    midnight = np.floor(start / 86400) * 86400
    pickers = sorted({p for r in replays for p, seg in r.segments.items()
                      if any(midnight <= s.t0 < midnight + 86400 for s in seg)})
    # Pickers between tours or in setup wait in a row at the depot.
    bench = {p: np.array([pos[depot][0] + 4000.0 * k, pos[depot][1] - 3000.0])
             for k, p in enumerate(pickers)}
    edges = [(pos[u], pos[v]) for u, v in graph.edges()]
    xs = [x for x, _ in pos.values()]
    ys = [y for _, y in pos.values()]

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    n = len(replays)
    figure = plt.figure(figsize=(12.8, 7.2), dpi=100)
    grid = figure.add_gridspec(2, 2, hspace=0.2, wspace=0.06,
                               left=0.04, right=0.99, top=0.92, bottom=0.07)
    cells = [grid[0, 0], grid[0, 1], grid[1, 0], grid[1, 1]]
    title = figure.text(0.03, 0.965, "", fontsize=11, color=INK, weight="bold")
    figure.text(0.99, 0.965, "  ".join(f"● {k}" for k in (WALK, PICK, SETUP, IDLE)),
                ha="right", fontsize=8, color=MUTED)
    panels = []
    for k, r in enumerate(replays):
        ax = figure.add_subplot(cells[k])
        ax.add_collection(LineCollection(edges, colors=GRID, linewidths=0.6, zorder=1))
        ax.set_xlim(min(xs) - 4000, max(xs) + 4000)
        ax.set_ylim(min(ys) - 8000, max(ys) + 2000)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(0.0, 1.0, r.label, transform=ax.transAxes, fontsize=10, color=INK,
                weight="bold", va="bottom")
        pending = ax.scatter([], [], s=6, marker="s", color=AFFECTED, alpha=0.35,
                             linewidths=0, zorder=2)
        dots = ax.scatter([], [], s=55, zorder=3)
        note = ax.text(0.0, -0.02, "", transform=ax.transAxes, ha="left", va="top",
                       fontsize=8.5, color=AFFECTED)
        panels.append((ax, pending, dots, note))

    chart = figure.add_subplot(cells[n])
    hours = lambda t: (t - np.floor(start / 86400) * 86400) / 3600
    for r, color in zip(replays, ("#2a78d6", "#eb6834", "#7b5ea7", "#8a8984")):
        done = r.completion[r.completion <= end]
        chart.step(hours(np.concatenate([[start], done, [end]])),
                   np.concatenate([[0], np.arange(1, len(done) + 1), [len(done)]]),
                   where="post", color=color, lw=1.6, label=r.label)
    total = max(len(r.completion) for r in replays)
    chart.axhline(total, color=GRID, lw=0.8)
    for t, text in ((request, "request"), (deadline, "deadline")):
        chart.axvline(hours(t), color=MUTED, lw=0.8, ls="--")
        chart.text(hours(t), total, f" {text}", color=MUTED, fontsize=7, va="top")
    cursor = chart.axvline(hours(start), color=INK, lw=1.0)
    chart.set_xlim(hours(start), hours(end))
    ticks = np.arange(np.ceil(hours(start) * 4) / 4, hours(end) + 1e-9, 0.25)
    chart.set_xticks(ticks, [f"{int(h):02d}:{int(round(h % 1 * 60)):02d}" for h in ticks])
    chart.set_ylabel("orders")
    chart.set_ylim(0, total * 1.12 + 0.5)
    chart.legend(loc="upper left", frameon=False, fontsize=7.5)
    chart.set_title("Affected orders completed", fontsize=10, color=INK, weight="bold",
                    loc="left")
    chart.grid(axis="y", color=GRID, lw=0.5)

    day = (EPOCH + pd.Timedelta(seconds=start)).strftime("%a %d %b")

    def draw(t: float) -> None:
        clock = (EPOCH + pd.Timedelta(seconds=t)).strftime("%H:%M")
        due = (EPOCH + pd.Timedelta(seconds=deadline)).strftime("%H:%M")
        title.set_text(f"{day}, {clock}   Scenario 2: a truck is moved earlier at "
                       f"{(EPOCH + pd.Timedelta(seconds=request)):%H:%M}; "
                       f"its stores' orders (orange) are due {due}")
        for r, (ax, pending, dots, note) in zip(replays, panels):
            xy, color, edge = [], [], []
            for k, p in enumerate(pickers):
                segment = r.at(p, t) if p in r.segments else None
                if segment is None:
                    xy.append(bench[p])
                    color.append(STATE_COLOR[IDLE])
                    edge.append("none")
                    continue
                xy.append(bench[p] if segment.kind == SETUP else position(segment, t))
                color.append(STATE_COLOR[segment.kind])
                edge.append(AFFECTED if segment.tour in r.affected_tours else "white")
            dots.set_offsets(np.array(xy))
            dots.set_facecolors(color)
            dots.set_edgecolors(edge)
            dots.set_linewidths([2.0 if e == AFFECTED else 0.6 for e in edge])
            left = r.affected_picks[(r.affected_picks["pick_end"] > t) & (t >= request)]
            pending.set_offsets(left[["node_x", "node_y"]].to_numpy() if len(left)
                                else np.empty((0, 2)))
            done = int((r.completion <= t).sum())
            recent = [d for d in r.decisions if t - 300 <= d["time"] <= t]
            busy = sum(e == AFFECTED for e in edge)
            text = (f"affected orders done: {done} of {len(r.completion)}; "
                    f"pickers on them: {busy}")
            if recent:
                d = recent[-1]
                text += (f"   reaction: {d['changed_tours']} tours rescheduled, "
                         f"{d['cancelled_tours']} cancelled")
            note.set_text(text)
        cursor.set_xdata([hours(t), hours(t)])

    OUT.mkdir(parents=True, exist_ok=True)
    for t in stills:
        draw(t)
        figure.savefig(OUT / f"{name}_{(EPOCH + pd.Timedelta(seconds=t)):%H%M}.png")
    times = np.arange(start, end + 1e-9, step)
    animation = FuncAnimation(figure, lambda i: draw(times[i]), frames=len(times))
    animation.save(OUT / f"{name}.gif", writer=PillowWriter(fps=fps), dpi=80)
    plt.close(figure)
    print(f"{len(times)} frames written to {OUT / (name + '.gif')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="scenario2_full")
    parser.add_argument("--run", action="append", required=True, help="label=run directory")
    parser.add_argument("--start", default="2026-04-16 09:15")
    parser.add_argument("--end", default="2026-04-16 10:45")
    parser.add_argument("--step", type=float, default=10.0, help="simulated seconds per frame")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--name", default="scenario2")
    args = parser.parse_args()
    cfg = source_config({"variants": args.variant})
    rule = next(iter(cfg.disruptions.values()))
    request, deadline = at(rule.at), at(rule.departure) - STAGING
    layout = build_source(OmegaConf.to_container(cfg, resolve=True),
                          OUTPUTS.parent).initial_state().layout
    graph, depot = layout.layout_network.graph, layout.layout_network.start_node
    replays = [replay(label, Path(path), graph, depot)
               for label, path in (item.split("=", 1) for item in args.run)]
    start, end = at(args.start), at(args.end)
    stills = [request - 300, request + 300, (request + deadline) / 2, deadline]
    clip(replays, layout, start, end, request, deadline, args.step, args.fps, args.name,
         stills)


if __name__ == "__main__":
    main()
