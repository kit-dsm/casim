"""Render CASIM run traces as a video.

Each panel replays one run from the JSON trace written by
``casim.viz.trace.TraceLogger``: the racks (from the storage locations),
orders waiting at the depot, the decision points (green ring: conditions
hold, grey ring: trigger rejected), every picker on its tour with the
remaining items, and, if the trace has one, the dock level. All panels
share one simulation clock, so runs can be compared side by side.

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
day and ``--t0 -1`` starts shortly before the first tour. ``--compact`` lays out
small panels, e.g. ``--panel-size 5.6 5.2`` for a 560 x 520 px box on a slide.
"""
from __future__ import annotations

import argparse
import bisect
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

PAL = sns.color_palette("colorblind")
PICKER = PAL[2]
ITEM = PAL[1]
TEXT = "0.15"
MUTED = "0.45"
RACK = "0.84"
REJECT = "0.65"

# --compact layout, in pixels (at dpi 100)
COMPACT_PAD_BELOW_DEPOT = 26  # room below the depot for the decision rings
COMPACT_MIN_DEPOT = 10        # minimum height of the depot and waiting-order marks
COMPACT_RING_SCALE = 0.5      # decision rings at half size
COMPACT_ROW1 = 6              # footer row 1 (clock, dock), top edge below the axes
COMPACT_BAR = 22              # dock bar, bottom edge below the axes
COMPACT_BAR_HEIGHT = 13
COMPACT_ROW2 = 30             # footer row 2 (orders, pickers), top edge below the axes
COMPACT_FOOTER = 56           # figure margin below the axes: row 2 plus its text height and a gap


def hhmm(seconds: float, clock: bool = False) -> str:
    if clock:
        seconds %= 86400
        return f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}"
    return f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d} h"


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

        self.tours = []
        for tr in sorted(rec["tours"], key=lambda r: r["start"]):
            pid = int(tr.get("picker", 0))
            s, e = tr["start"], tr["end"]
            picks = [p for p in picks_by_picker.get(pid, []) if s <= p[0] <= e]
            keys = [(m[0], m[1], m[2]) for m in moves_by_picker.get(pid, []) if s <= m[0] <= e]
            keys += [(p[0], p[2], p[3]) for p in picks] + [(p[1], p[2], p[3]) for p in picks]
            keys.sort()
            self.tours.append({"picker": pid, "start": s, "end": e, "n": len(tr["orders"]),
                               "keys": keys, "times": [k[0] for k in keys],
                               "picks": [(p[0], p[1], p[2], p[3]) for p in picks]})
        self.finish = max(t["end"] for t in self.tours)
        self.first_start = min(t["start"] for t in self.tours)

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
        return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f


def draw_panel(ax, run: Run, t: float, title: str, speed: float, setup_time: float,
               clock: bool, max_waiting_shown: int = 12, compact: bool = False):
    ax.clear()
    ax.set_xlim(*run.xlim)
    ax.set_ylim(*run.ylim)
    a = run.aisle
    dh, ring = run.cell, 1.0  # height unit of the marks at the depot, scale of the decision rings
    if compact:
        # Small panels: keep room below the depot for the decision rings, draw the depot and
        # the waiting orders at least a few pixels high (a layout whose depot lies far from
        # the racks has a tiny cell spacing on screen), and use smaller rings.
        ax_h = _axes_height_px(ax)
        y0, y1 = run.ylim
        y0 = y1 - (y1 - y0) * ax_h / (ax_h - COMPACT_PAD_BELOW_DEPOT)
        ax.set_ylim(y0, y1)
        dh = max(dh, COMPACT_MIN_DEPOT * (y1 - y0) / ax_h)
        ring = COMPACT_RING_SCALE
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=13 if compact else 17, color=TEXT, loc="left", pad=8)

    ax.add_collection(PatchCollection([Rectangle((x, y), w, h) for x, y, w, h in run.racks],
                                      facecolor=RACK, edgecolor="none"))
    dx, dy = run.depot
    ax.add_patch(Rectangle((dx - 1.25 * a, dy - 0.55 * dh), 1.5 * a, 0.5 * dh, color=TEXT, lw=0))
    few = run.n_pickers <= 4

    active = run.active(t)
    todo, pickers, picking = [], [], []
    for tour in active:
        x, y = Run.position(tour, t)
        pickers.append((x, y))
        if few:
            future = [(kx, ky) for kt, kx, ky in tour["keys"] if kt > t]
            if future:
                xs, ys = zip(*([(x, y)] + future))
                ax.plot(xs, ys, color=PICKER, lw=2, ls=(0, (3, 3)), zorder=2)
        for ps, pe, px_, py_ in tour["picks"]:
            if t < ps:
                todo.append((px_, py_))
            elif ps <= t <= pe:
                picking.append((x, y))
            fade = pe - ps + 4 * run.pick_time
            if few and ps <= t < ps + fade:
                f = (t - ps) / fade
                ax.scatter([px_], [py_], s=60 + 500 * f, facecolors="none", edgecolors=[ITEM],
                           lw=2, alpha=1 - f, zorder=3)
    if todo:
        ax.scatter(*zip(*todo), s=40 if few else 12, color=ITEM, lw=0, zorder=3)
    if pickers:
        ax.scatter(*zip(*pickers), s=150 if few else 60, color=PICKER, lw=0, zorder=4)
    if picking and few:
        ax.scatter(*zip(*picking), s=330, facecolors="none", edgecolors=TEXT, lw=2, zorder=4)
    if run.n_pickers == 1 and not active:
        nxt = next((tr for tr in run.tours if tr["start"] > t), None)
        preparing = nxt is not None and nxt["start"] - t <= setup_time
        ax.scatter([dx], [dy + 0.35 * dh], s=150, facecolors="white",
                   edgecolors=[PICKER] if preparing else TEXT, lw=3, zorder=4)

    # decision points at the depot, each shown for 0.6 s of video
    for td, ok in run.decisions:
        f = (t - td) / (0.6 * speed)
        if 0 <= f < 1:
            ax.scatter([dx], [dy + 0.35 * dh], s=(300 + 1600 * f) * ring, facecolors="none",
                       edgecolors=[PICKER if ok else REJECT], lw=2.5, alpha=1 - f, zorder=5)

    arrived = bisect.bisect_right(run.arrivals, t)
    started = sum(tr["n"] for tr in run.tours if tr["start"] <= t)
    done = sum(tr["n"] for tr in run.tours if tr["end"] <= t)
    waiting = max(0, arrived - started)
    for i in range(min(waiting, max_waiting_shown)):
        ax.add_patch(Rectangle((dx + (0.6 + i * 0.66) * a, dy - 0.55 * dh), 0.46 * a, 0.9 * dh, color=TEXT, lw=0))

    if compact:
        _compact_footer(ax, run, t, done, waiting, len(active), clock)
        return

    line = f"{done} / {run.n_orders} orders done, {waiting} waiting"
    if run.n_pickers > 1:
        line += f", {len(active)} of {run.n_pickers} pickers on a tour"
    ax.text(0.0, -0.05, line, transform=ax.transAxes, fontsize=14, color=TEXT, va="top")
    if t >= run.finish:
        label = f"all done at {hhmm(run.finish, True)}" if clock else f"all done after {hhmm(run.finish)}"
        ax.text(0.0, -0.12, label, transform=ax.transAxes, fontsize=15, color=PICKER, fontweight="bold", va="top")
    else:
        ax.text(0.0, -0.12, f"time {hhmm(t, clock)}", transform=ax.transAxes, fontsize=14, color=MUTED, va="top")

    if run.dock_capacity:
        level = run.dock_level(t)
        frac = min(level / run.dock_capacity, 1.0)
        ax.text(0.62, -0.12, f"dock {level} / {run.dock_capacity}", transform=ax.transAxes,
                fontsize=14, color=TEXT, va="top", ha="right")
        ax.add_patch(Rectangle((0.64, -0.165), 0.34, 0.035, transform=ax.transAxes, clip_on=False,
                               fc="white", ec=TEXT, lw=1.2))
        ax.add_patch(Rectangle((0.64, -0.165), 0.34 * frac, 0.035, transform=ax.transAxes, clip_on=False,
                               fc=ITEM if level >= run.dock_capacity else TEXT, lw=0))


def _axes_height_px(ax) -> float:
    fig = ax.figure
    return ax.get_position().height * fig.get_figheight() * fig.dpi


def _compact_footer(ax, run: Run, t: float, done: int, waiting: int, n_active: int, clock: bool):
    """Footer for small panels (e.g. 560 x 520 px on a slide), placed in pixels below the axes.

    Row 1: the time (or "all done at") on the left and, if the trace has a dock, the dock
    level with a bar on the right. Row 2: orders done and pickers on a tour.
    """
    ax_h = _axes_height_px(ax)

    def below(px: float) -> float:  # pixels below the axes, in axes fraction
        return -px / ax_h

    if t >= run.finish:
        label = f"all done at {hhmm(run.finish, True)}" if clock else f"all done after {hhmm(run.finish)}"
        ax.text(0.0, below(COMPACT_ROW1), label, transform=ax.transAxes, fontsize=13, color=PICKER,
                fontweight="bold", va="top")
    else:
        ax.text(0.0, below(COMPACT_ROW1), hhmm(t, clock) if clock else f"time {hhmm(t)}",
                transform=ax.transAxes, fontsize=13, color=TEXT, fontweight="bold", va="top")

    line = f"{done} / {run.n_orders} orders done"
    line += f", {n_active} of {run.n_pickers} pickers on a tour" if run.n_pickers > 1 else f", {waiting} waiting"
    ax.text(0.0, below(COMPACT_ROW2), line, transform=ax.transAxes, fontsize=10.5, color=MUTED, va="top")

    if run.dock_capacity:
        level = run.dock_level(t)
        frac = min(level / run.dock_capacity, 1.0)
        full = level >= run.dock_capacity
        ax.text(0.60, below(COMPACT_ROW1), f"dock {level} / {run.dock_capacity}", transform=ax.transAxes,
                fontsize=11, color=ITEM if full else TEXT, va="top", ha="right")
        y0, bh = below(COMPACT_BAR), COMPACT_BAR_HEIGHT / ax_h
        ax.add_patch(Rectangle((0.62, y0), 0.36, bh, transform=ax.transAxes, clip_on=False,
                               fc="white", ec=TEXT, lw=1.0))
        ax.add_patch(Rectangle((0.62, y0), 0.36 * frac, bh, transform=ax.transAxes, clip_on=False,
                               fc=ITEM if full else TEXT, lw=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", metavar=("DIR", "TITLE"), required=True,
                    help="run output directory containing trace.json, and the panel title")
    ap.add_argument("--out", required=True, help="output .mp4 file, or .png with --still")
    ap.add_argument("--speed", type=float, default=160.0, help="simulated seconds per video second")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--hold", type=float, default=6.0, help="seconds to hold the last frame")
    ap.add_argument("--hold-at", type=float, default=None,
                    help="simulated time of the held last frame (seconds, not before the last tour ends); "
                         "default: --speed seconds after the last tour, when its decision rings have faded")
    ap.add_argument("--panel-size", nargs=2, type=float, default=(4.4, 6.2), metavar=("W", "H"),
                    help="size of one panel in inches (100 dpi)")
    ap.add_argument("--pick-time", type=float, default=10.0, help="time per pick of the instance [s]")
    ap.add_argument("--setup-time", type=float, default=180.0, help="tour setup time of the instance [s]")
    ap.add_argument("--t0", type=float, default=None,
                    help="simulated time of the first frame (default 0); -1 starts 10 min before the first tour")
    ap.add_argument("--clock", action="store_true", help="show the time of day instead of elapsed time")
    ap.add_argument("--compact", action="store_true",
                    help="small panels (e.g. 5.6 x 5.2 in for a slide): smaller fonts, two-row footer")
    ap.add_argument("--still", type=float, default=None,
                    help="instead of a video, write a PNG of this simulated time (seconds)")
    args = ap.parse_args()

    runs = [Run(Path(d) / "trace.json", args.pick_time) for d, _ in args.run]
    titles = [t for _, t in args.run]
    t_end = max(r.finish for r in runs)
    t0 = 0.0 if args.t0 is None else (min(r.first_start for r in runs) - 600 if args.t0 < 0 else args.t0)
    n_frames = int((t_end - t0) / args.speed * args.fps) + 1
    n_hold = int(args.hold * args.fps)
    t_hold = t_end + args.speed if args.hold_at is None else args.hold_at
    if t_hold < t_end:
        ap.error(f"--hold-at {args.hold_at:.0f} is before the last tour ends ({t_end:.0f})")

    sns.set_theme(style="white", context="paper")
    w, h = args.panel_size
    fig, axes = plt.subplots(1, len(runs), figsize=(w * len(runs), h), dpi=100, squeeze=False)
    axes = axes[0]
    if args.compact:
        # fixed room in pixels for the footer, whatever the panel height
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93 if any(titles) else 0.99,
                            bottom=COMPACT_FOOTER / (h * 100), wspace=0.08)
    else:
        fig.subplots_adjust(left=0.01, right=0.99, top=0.92 if any(titles) else 0.98, bottom=0.17, wspace=0.08)

    def draw(t):
        for ax, run, title in zip(axes, runs, titles):
            draw_panel(ax, run, t, title, args.speed, args.setup_time, args.clock, compact=args.compact)

    def frame(i):
        draw(t_hold if i >= n_frames - 1 else t0 + i / args.fps * args.speed)
        return []

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        draw(args.still)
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
