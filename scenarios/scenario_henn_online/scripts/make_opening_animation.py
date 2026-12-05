"""Render CASIM run traces as a video.

Each panel replays one run from the JSON trace written by
``casim.viz.trace.TraceLogger``: the racks (from the storage locations),
orders waiting at the depot, every picker on its tour with the remaining
items (pickers walk the graph paths of the layout; if the tours of a run come
from different pipelines, e.g. a routing portfolio, each tour is coloured by
the part of its pipeline name that differs, with a legend), a decision strip under
the warehouse (grey dots: order arrivals, green ticks: accepted decisions)
and, if the trace has one, the dock level. All panels share one simulation
clock, so runs can be compared side by side.

Reproduce the WSC 2026 opening (run from scenarios/scenario_henn_online):

    python experiment_henn.py sweep=opening_sweep
    python scripts/make_opening_animation.py \\
        --run outputs/opening/baseline "Start with the first order" \\
        --run outputs/opening/wait5 "Wait for five orders" \\
        --run outputs/opening/return "Return routing" \\
        --run outputs/opening/portfolio "Best routing per decision" \\
        --speed 160 --out outputs/opening/opening_four.mp4
    python scripts/make_opening_animation.py --run outputs/opening/baseline "" \\
        --speed 110 --panel-size 8.8 6.8 --out outputs/opening/opening_single.mp4

A run with many pickers and a dock (e.g. the grocery retailer, traced with
``trace.enabled=true``) is rendered the same way; ``--clock`` shows the time of
day and ``--t0 -1`` starts shortly before the first tour.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# colours of the talk slides
PICKER = "#009682"   # pickers, accepted decisions, end time
ITEM = "#002D4C"     # open pick locations
TEXT = "#002D4C"
MUTED = "#4C6375"
RACK = "#E1E7EB"
LIGHT = "#A8B9C4"    # order arrivals on the decision strip
# tour colours when tours come from different pipelines (largest group first)
GROUP_COLORS = [PICKER, "#4664AA", "#A3107C", "#23A1E0"]
DISPLAY_NAMES = {"SShape": "S-Shape"}


def hhmm(seconds: float, clock: bool = False) -> str:
    if clock:
        seconds %= 86400
        return f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}"
    return f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d} h"


def _pipeline_labels(names: set[str]) -> dict[str, str]:
    """Short label per pipeline name: the name parts that differ between the pipelines.

    E.g. ``EDDScheduler_InstanceLoader_OrdersProvider_SShape_<hash>_scheduling_sol`` and
    the same with ``NearestNeighbour`` give "S-Shape" and "Nearest Neighbour". With one
    pipeline there is nothing to tell apart and no label.
    """
    if len(names) <= 1:
        return {}
    parts = {n: n.split("_") for n in names}
    common = set.intersection(*(set(p) for p in parts.values()))

    def label(tokens):
        keep = [t for t in tokens if t not in common and not re.fullmatch(r"[0-9a-f]{8,}", t)]
        return " + ".join(DISPLAY_NAMES.get(t, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", t)) for t in keep)

    return {n: label(p) for n, p in parts.items()}


def _spacing(values: list[float], default: float = 1.0) -> float:
    diffs = [b - a for a, b in zip(values, values[1:]) if b - a > 1e-9]
    return statistics.median(diffs) if diffs else default


class Run:
    """Pre-processed trace of one run."""

    def __init__(self, trace_file: Path, pick_time: float):
        rec = json.loads(Path(trace_file).read_text())
        self.pick_time = pick_time
        self.n_orders = len(rec["orders"])
        self.arrivals = sorted(o["t"] for o in rec["orders"])
        self.depot = tuple(rec["layout"]["start"])
        self.n_pickers = rec.get("n_pickers", 1)
        self.decisions = [(d["t"], d["ok"]) for d in rec["decisions"]]
        self.dock = [(d[0], d[1]) for d in rec.get("dock", [])]
        self.dock_times = [d[0] for d in self.dock]
        self.dock_capacity = rec.get("dock_capacity")
        self._layout(rec["layout"])

        moves_by_picker: dict[int, list] = {}
        for m in rec["moves"]:
            moves_by_picker.setdefault(int(m[3]) if len(m) > 3 else 0, []).append(m)
        picks_by_picker: dict[int, list] = {}
        for p in rec["picks"]:
            picks_by_picker.setdefault(int(p[4]) if len(p) > 4 else 0, []).append(p)

        # pipeline of the last decision that committed each order (traces that list the orders)
        order_pipeline = {}
        for entry in sorted(rec.get("pipelines", []), key=lambda en: en[0]):
            for o in (entry[2] if len(entry) > 2 else []):
                order_pipeline[o] = entry[1]

        self.tours = []
        for tr in sorted(rec["tours"], key=lambda r: r["start"]):
            pid = int(tr.get("picker", 0))
            s, e = tr["start"], tr["end"]
            picks = [p for p in picks_by_picker.get(pid, []) if s <= p[0] <= e]
            keys = [(m[0], m[1], m[2]) for m in moves_by_picker.get(pid, []) if s <= m[0] <= e]
            keys += [(p[0], p[2], p[3]) for p in picks] + [(p[1], p[2], p[3]) for p in picks]
            keys.sort(key=lambda k: k[0])  # by time only: arrivals at one time (zero-length edges) keep their order
            # graph paths of legs whose route nodes are not adjacent (older traces have none)
            legs = {(tuple(lg[0][:2]), tuple(lg[-1][:2])): [tuple(p) for p in lg] for lg in tr.get("legs", [])}
            self.tours.append({"picker": pid, "start": s, "end": e, "n": len(tr["orders"]),
                               "keys": keys, "times": [k[0] for k in keys], "legs": legs,
                               "picks": [(p[0], p[1], p[2], p[3]) for p in picks],
                               "pipeline": next((order_pipeline[o] for o in tr["orders"] if o in order_pipeline), None)})
        self._colour_by_pipeline()
        self.finish = max(t["end"] for t in self.tours)
        self.first_start = min(t["start"] for t in self.tours)

    def _colour_by_pipeline(self) -> None:
        """One colour per pipeline label (e.g. the routing policy), largest group first.

        ``self.groups`` lists (label, colour, number of tours); it is empty, and every tour
        has the picker colour, when all tours come from one pipeline or the trace does not
        link tours to pipelines.
        """
        labels = _pipeline_labels({tr["pipeline"] for tr in self.tours if tr["pipeline"]})
        counts: dict[str, int] = {}
        for tr in self.tours:
            lab = labels.get(tr["pipeline"])
            if lab:
                counts[lab] = counts.get(lab, 0) + 1
        order = sorted(counts, key=lambda lab: -counts[lab])
        colour = {lab: GROUP_COLORS[i % len(GROUP_COLORS)] for i, lab in enumerate(order)}
        self.groups = [(lab, colour[lab], counts[lab]) for lab in order]
        for tr in self.tours:
            tr["color"] = colour.get(labels.get(tr["pipeline"]), PICKER)

    def _layout(self, layout: dict) -> None:
        """Racks on both sides of every aisle, one rack per block.

        Blocks are the y-ranges covered by storage locations, split where no
        aisle has a location (a cross aisle). Aisles are the x positions of the
        layout graph with nodes inside a block, stocked or not.
        """
        nodes = [tuple(n) for n in layout["nodes"]]
        locs = [tuple(l) for l in layout.get("locations", [])]
        if not locs:  # older traces: every node strictly between the outer cross aisles
            ys = sorted({n[1] for n in nodes})
            locs = [n for n in nodes if ys[1] < n[1] < ys[-2]]
        loc_ys = sorted({y for _, y in locs})
        self.cell = _spacing(loc_ys)
        blocks, start = [], loc_ys[0]
        for a, b in zip(loc_ys, loc_ys[1:]):
            if b - a > 1.5 * self.cell:
                blocks.append((start, a))
                start = b
        blocks.append((start, loc_ys[-1]))
        xs = sorted({x for x, y in nodes if any(y0 <= y <= y1 for y0, y1 in blocks)})
        self.aisle = _spacing(xs)
        self.racks = []
        for x in xs:
            for y0, y1 in blocks:
                h = y1 - y0 + self.cell
                self.racks.append((x - 0.5 * self.aisle, y0 - 0.5 * self.cell, 0.28 * self.aisle, h))
                self.racks.append((x + 0.22 * self.aisle, y0 - 0.5 * self.cell, 0.28 * self.aisle, h))
        ys_all = loc_ys + [self.depot[1]]
        self.xlim = (min(xs) - 1.6 * self.aisle, max(xs) + 0.9 * self.aisle)
        self.ylim = (min(ys_all) - 2.5 * self.cell, max(ys_all) + 1.5 * self.cell)

    def active(self, t: float):
        return [tr for tr in self.tours if tr["start"] <= t < tr["end"]]

    def dock_level(self, t: float) -> int:
        i = bisect.bisect_right(self.dock_times, t)
        return self.dock[i - 1][1] if i else 0

    @staticmethod
    def position(tr, t: float) -> tuple[float, float]:
        i = bisect.bisect_right(tr["times"], t)
        if i == 0:
            return tr["keys"][0][1:]
        if i >= len(tr["keys"]):
            return tr["keys"][-1][1:]
        (t0, x0, y0), (t1, x1, y1) = tr["keys"][i - 1], tr["keys"][i]
        f = (t - t0) / max(t1 - t0, 1e-9)
        leg = tr["legs"].get(((x0, y0), (x1, y1)))
        if leg:
            return _along(leg, f)
        return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f

    @staticmethod
    def remaining_path(tr, t: float) -> list[tuple[float, float]]:
        """The picker's position at t and the points it still walks through, along the legs."""
        keys = tr["keys"]
        pts = [Run.position(tr, t)]
        for i in range(bisect.bisect_right(tr["times"], t), len(keys)):
            kt, kx, ky = keys[i]
            if i > 0:
                pt, px, py = keys[i - 1]
                leg = tr["legs"].get(((px, py), (kx, ky)))
                if leg:  # skip the part of the leg already walked
                    walked = leg[-1][2] * min(max((t - pt) / max(kt - pt, 1e-9), 0.0), 1.0)
                    pts += [(lx, ly) for lx, ly, d in leg[1:-1] if d > walked]
            pts.append((kx, ky))
        return pts


def _along(leg: list[tuple[float, float, float]], f: float) -> tuple[float, float]:
    """Point at fraction f of the leg's graph distance (a zero-length edge is passed at once)."""
    total = leg[-1][2]
    if total <= 0:
        return leg[-1][:2]
    target = f * total
    ds = [p[2] for p in leg]
    j = min(max(bisect.bisect_right(ds, target), 1), len(leg) - 1)
    (xa, ya, da), (xb, yb, db) = leg[j - 1], leg[j]
    g = 0.0 if db <= da else (target - da) / (db - da)
    return xa + (xb - xa) * g, ya + (yb - ya) * g


def draw_panel(ax, run: Run, t: float, title: str, speed: float, setup_time: float,
               clock: bool, compact: bool = False, max_waiting_shown: int = 12):
    ax.clear()
    ax.set_xlim(*run.xlim)
    ax.set_ylim(*run.ylim)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=17, color=TEXT, loc="left", pad=8)

    ax.add_collection(PatchCollection([Rectangle((x, y), w, h) for x, y, w, h in run.racks],
                                      facecolor=RACK, edgecolor="none"))
    dx, dy = run.depot
    a, c = run.aisle, run.cell
    ax.add_patch(Rectangle((dx - 1.25 * a, dy - 0.55 * c), 1.5 * a, 0.5 * c, color=TEXT, lw=0))
    few = run.n_pickers <= 4

    active = run.active(t)
    todo, pickers, colors, picking = [], [], [], []
    for tour in active:
        x, y = Run.position(tour, t)
        pickers.append((x, y))
        colors.append(tour["color"])
        if few:
            path = Run.remaining_path(tour, t)
            if len(path) > 1:
                xs, ys = zip(*path)
                ax.plot(xs, ys, color=tour["color"], lw=1.5, ls=(0, (2, 3)), alpha=0.7, zorder=2)
        for ps, pe, px_, py_ in tour["picks"]:
            if t < ps:
                todo.append((px_, py_))
            elif ps <= t <= pe:
                picking.append((x, y))
    if todo:
        ax.scatter(*zip(*todo), s=40 if few else 12, color=ITEM, lw=0, zorder=3)
    if pickers:
        ax.scatter(*zip(*pickers), s=150 if few else 60, color=colors, lw=0, zorder=4)
    if run.groups:
        _group_legend(ax, run, dy, 10 if compact else 13)
    if picking and few:
        ax.scatter(*zip(*picking), s=330, facecolors="none", edgecolors=TEXT, lw=2, zorder=4)
    if run.n_pickers == 1 and not active:
        nxt = next((tr for tr in run.tours if tr["start"] > t), None)
        preparing = nxt is not None and nxt["start"] - t <= setup_time
        ax.scatter([dx], [dy + 0.35 * c], s=150, facecolors="white",
                   edgecolors=[PICKER] if preparing else TEXT, lw=3, zorder=4)

    # decision strip under the warehouse, as on the slides: order arrivals and accepted decisions so far
    span = max(run.t1 - run.t0, 1.0)
    xf = lambda tt: min(max((tt - run.t0) / span, 0.0), 1.0)
    ys = -0.035
    kw = dict(transform=ax.transAxes, clip_on=False)
    ax.plot([0, 1], [ys, ys], color=RACK, lw=2.5, solid_capstyle="butt", **kw)
    ax.plot([0, xf(t)], [ys, ys], color=TEXT, lw=1.5, solid_capstyle="butt", **kw)
    arr = [xf(ta) for ta in run.arrivals if ta <= t]
    if arr:
        ax.scatter(arr, [ys] * len(arr), s=30 if few else 8, color=LIGHT, edgecolors="white", linewidths=0.8, zorder=5, **kw)
    for td, ok in run.decisions:
        if ok and td <= t:
            ax.plot([xf(td)] * 2, [ys - 0.018, ys + 0.018], color=PICKER, lw=2 if few else 1, **kw)

    arrived = bisect.bisect_right(run.arrivals, t)
    started = sum(tr["n"] for tr in run.tours if tr["start"] <= t)
    done = sum(tr["n"] for tr in run.tours if tr["end"] <= t)
    waiting = max(0, arrived - started)
    for i in range(min(waiting, 8 if compact else max_waiting_shown)):
        ax.add_patch(Rectangle((dx + (0.6 + i * 0.66) * a, dy - 0.55 * c), 0.46 * a, 0.9 * c, color=TEXT, lw=0))

    if compact:  # only the clock, large; the end time stays once the run is done
        done_txt = t >= run.finish
        label = hhmm(run.finish, clock) if done_txt else hhmm(t, clock)
        ax.text(0.0, -0.075, label, transform=ax.transAxes, fontsize=24,
                color=PICKER if done_txt else TEXT, fontweight="bold" if done_txt else "normal", va="top")
    else:
        line = f"{done} / {run.n_orders} orders done, {waiting} waiting"
        if run.n_pickers > 1:
            line += f", {len(active)} of {run.n_pickers} pickers on a tour"
        ax.text(0.0, -0.075, line, transform=ax.transAxes, fontsize=14, color=MUTED, va="top")
        if t >= run.finish:
            label = f"all done at {hhmm(run.finish, True)}" if clock else f"all done after {hhmm(run.finish)}"
            ax.text(0.0, -0.14, label, transform=ax.transAxes, fontsize=15, color=PICKER, fontweight="bold", va="top")
        else:
            ax.text(0.0, -0.14, hhmm(t, clock), transform=ax.transAxes, fontsize=15, color=TEXT, va="top")

    if run.dock_capacity:
        level = run.dock_level(t)
        frac = min(level / run.dock_capacity, 1.0)
        ty, by = (-0.075, -0.125) if compact else (-0.14, -0.185)   # in compact mode next to the clock
        ax.text(0.62, ty, f"dock {level} / {run.dock_capacity}", transform=ax.transAxes,
                fontsize=14, color=TEXT, va="top", ha="right")
        ax.add_patch(Rectangle((0.64, by), 0.34, 0.035, transform=ax.transAxes, clip_on=False,
                               fc="white", ec=TEXT, lw=1.2))
        ax.add_patch(Rectangle((0.64, by), 0.34 * frac, 0.035, transform=ax.transAxes, clip_on=False,
                               fc=PICKER if level >= run.dock_capacity else TEXT, lw=0))


def _group_legend(ax, run: Run, dy: float, fontsize: float):
    """Tour colours with their pipeline label, right-aligned between the racks and the depot."""
    handles = [Line2D([], [], ls="", marker="o", markersize=fontsize * 0.6, color=c, label=lab)
               for lab, c, _ in run.groups]
    y = (min(r[1] for r in run.racks) + dy) / 2
    ax.legend(handles=handles, loc="center right", bbox_to_anchor=(run.xlim[1], y), bbox_transform=ax.transData,
              ncol=len(handles), frameon=False, fontsize=fontsize, handletextpad=0.2, columnspacing=1.0,
              borderaxespad=0, labelcolor=TEXT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", metavar=("DIR", "TITLE"), required=True,
                    help="run output directory containing trace.json, and the panel title")
    ap.add_argument("--out", required=True, help="output .mp4 file, or .png with --still")
    ap.add_argument("--speed", type=float, default=160.0, help="simulated seconds per video second")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--hold", type=float, default=6.0, help="seconds to hold the last frame")
    ap.add_argument("--panel-size", nargs=2, type=float, default=(4.4, 6.2), metavar=("W", "H"),
                    help="size of one panel in inches (100 dpi)")
    ap.add_argument("--pick-time", type=float, default=10.0, help="time per pick of the instance [s]")
    ap.add_argument("--setup-time", type=float, default=180.0, help="tour setup time of the instance [s]")
    ap.add_argument("--t0", type=float, default=None,
                    help="simulated time of the first frame (default 0); -1 starts 10 min before the first tour")
    ap.add_argument("--clock", action="store_true", help="show the time of day instead of elapsed time")
    ap.add_argument("--compact", action="store_true", help="only a large clock under each panel, for small panels")
    ap.add_argument("--font", nargs="*", default=[], help="font files (.ttf) to register; the first one is used")
    ap.add_argument("--still", type=float, default=None,
                    help="instead of a video, write a PNG of this simulated time (seconds)")
    args = ap.parse_args()

    runs = [Run(Path(d) / "trace.json", args.pick_time) for d, _ in args.run]
    titles = [t for _, t in args.run]
    t_end = max(r.finish for r in runs)
    t0 = 0.0 if args.t0 is None else (min(r.first_start for r in runs) - 600 if args.t0 < 0 else args.t0)
    n_frames = int((t_end - t0) / args.speed * args.fps) + 1
    n_hold = int(args.hold * args.fps)

    sns.set_theme(style="white", context="paper")
    if args.font:
        from matplotlib import font_manager
        for f in args.font:
            font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=args.font[0]).get_name()
    for r in runs:
        r.t0, r.t1 = t0, t_end
    w, h = args.panel_size
    fig, axes = plt.subplots(1, len(runs), figsize=(w * len(runs), h), dpi=100, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92 if any(titles) else 0.98,
                        bottom=0.15 if args.compact else 0.22, wspace=0.08)

    def frame(i):
        # the held last frame shows the state shortly after the end, when decision rings have faded
        t = t_end + args.speed if i >= n_frames - 1 else t0 + i / args.fps * args.speed
        for ax, run, title in zip(axes, runs, titles):
            draw_panel(ax, run, t, title, args.speed, args.setup_time, args.clock, args.compact)
        return []

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        for ax, run, title in zip(axes, runs, titles):
            draw_panel(ax, run, args.still, title, args.speed, args.setup_time, args.clock, args.compact)
        fig.savefig(out, dpi=100)
        return
    anim = FuncAnimation(fig, frame, frames=n_frames + n_hold, blit=False)
    writer = FFMpegWriter(fps=args.fps, codec="libx264",
                          extra_args=["-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])
    anim.save(str(out), writer=writer, dpi=100)
    for run, title in zip(runs, titles):
        print(f"{title or 'run'}: all done after {hhmm(run.finish)} "
              f"({(run.finish - t0) / args.speed:.1f} s of video)")


if __name__ == "__main__":
    main()
