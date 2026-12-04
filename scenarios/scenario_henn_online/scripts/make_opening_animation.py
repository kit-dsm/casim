"""Render CASIM run traces of the Henn scenario as a video.

Each panel replays one run from the JSON trace written by
``casim.viz.trace.TraceLogger``: orders waiting at the depot, the decision
points (green ring: conditions hold, grey ring: trigger rejected), the
current tour with its remaining route and items, and the picker stopping at
every pick. All panels share one simulation clock, so runs on the same
instance can be compared side by side.

Reproduce the WSC 2026 opening (run from scenarios/scenario_henn_online):

    python experiment_henn.py sweep=opening_sweep
    python scripts/make_opening_animation.py \\
        --run outputs/opening/baseline "Start with the first order" \\
        --run outputs/opening/wait5 "Wait for five orders" \\
        --run outputs/opening/return "Return routing" \\
        --run outputs/opening/portfolio "Best routing per decision" \\
        --out outputs/opening/opening_four.mp4
    python scripts/make_opening_animation.py \\
        --run outputs/opening/baseline "" --out outputs/opening/opening_single.mp4
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle, Rectangle

PAL = sns.color_palette("colorblind")
PICKER = PAL[2]
ITEM = PAL[1]
TEXT = "0.15"
MUTED = "0.45"
RACK = "0.84"
REJECT = "0.65"


def hhmm(seconds: float) -> str:
    h, m = int(seconds // 3600), int(seconds % 3600 // 60)
    return f"{h}:{m:02d} h"


class Run:
    """Pre-processed trace of one run."""

    def __init__(self, trace_file: Path, pick_time: float):
        rec = json.loads(Path(trace_file).read_text())
        self.n_orders = len(rec["orders"])
        self.arrivals = sorted(o["t"] for o in rec["orders"])
        self.depot = tuple(rec["layout"]["start"])
        nodes = rec["layout"]["nodes"]
        self.aisles = sorted({n[0] for n in nodes if n[1] >= 1})
        self.cells = max(n[1] for n in nodes)
        self.decisions = [(d["t"], d["ok"]) for d in rec["decisions"]]
        self.tours = []
        for tr in sorted(rec["tours"], key=lambda r: r["start"]):
            s, e = tr["start"], tr["end"]
            picks = [p for p in rec["picks"] if s <= p[0] <= e]
            keys = [(m[0], m[1], m[2]) for m in rec["moves"] if s <= m[0] <= e]
            keys += [(p[0], p[2], p[3]) for p in picks] + [(p[1], p[2], p[3]) for p in picks]
            keys.sort()
            self.tours.append({"start": s, "end": e, "n": len(tr["orders"]),
                               "keys": keys, "times": [k[0] for k in keys],
                               "picks": [(p[0], p[1], p[2], p[3]) for p in picks]})
        self.finish = max(t["end"] for t in self.tours)
        self.pick_time = pick_time

    def tour_at(self, t: float):
        for tr in self.tours:
            if tr["start"] <= t < tr["end"]:
                return tr
        return None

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
               max_waiting_shown: int = 12):
    ax.clear()
    ax.set_xlim(-0.6, max(run.aisles) + 0.9)
    ax.set_ylim(-1.6, run.cells + 1.5)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=17, color=TEXT, loc="left", pad=8)

    # racks between and beside the aisles, depot below the first aisle
    first, last = min(run.aisles), max(run.aisles)
    for i in range(int(first) - 1, int(last) + 1):
        xl = i + 0.22 if i >= first else i + 0.45
        xr = i + 0.78 if i < last else i + 0.55
        ax.add_patch(Rectangle((xl, 0.5), xr - xl, run.cells, color=RACK, lw=0))
    dx, dy = run.depot
    ax.add_patch(Rectangle((dx - 1.25, dy - 0.55), 1.5, 0.5, color=TEXT, lw=0))

    tour = run.tour_at(t)
    if tour is not None:
        x, y = Run.position(tour, t)
        future = [(kx, ky) for kt, kx, ky in tour["keys"] if kt > t]
        if future:
            xs, ys = zip(*([(x, y)] + future))
            ax.plot(xs, ys, color=PICKER, lw=2, ls=(0, (3, 3)), zorder=2)
        todo = [(px_, py_) for ps, pe, px_, py_ in tour["picks"] if t < ps]
        if todo:
            ax.scatter(*zip(*todo), s=40, color=ITEM, lw=0, zorder=3)
        picking = False
        for ps, pe, px_, py_ in tour["picks"]:
            fade = pe - ps + 4 * run.pick_time
            if ps <= t < ps + fade:
                a = (t - ps) / fade
                ax.scatter([px_], [py_], s=60 + 500 * a, facecolors="none", edgecolors=[ITEM],
                           lw=2, alpha=1 - a, zorder=3)
                picking = picking or t <= pe
        ax.scatter([x], [y], s=150, color=PICKER, lw=0, zorder=4)
        if picking:
            ax.scatter([x], [y], s=330, facecolors="none", edgecolors=TEXT, lw=2, zorder=4)
    else:
        nxt = next((tr for tr in run.tours if tr["start"] > t), None)
        preparing = nxt is not None and nxt["start"] - t <= setup_time
        ax.scatter([dx], [dy + 0.35], s=150, facecolors="white",
                   edgecolors=[PICKER] if preparing else TEXT, lw=3, zorder=4)

    # decision points at the depot, each shown for 0.6 s of video
    for td, ok in run.decisions:
        a = (t - td) / (0.6 * speed)
        if 0 <= a < 1:
            ax.scatter([dx], [dy + 0.35], s=300 + 1600 * a, facecolors="none",
                       edgecolors=[PICKER if ok else REJECT], lw=2.5, alpha=1 - a, zorder=5)

    arrived = bisect.bisect_right(run.arrivals, t)
    started = sum(tr["n"] for tr in run.tours if tr["start"] <= t)
    done = sum(tr["n"] for tr in run.tours if tr["end"] <= t)
    waiting = max(0, arrived - started)
    for i in range(min(waiting, max_waiting_shown)):
        ax.add_patch(Rectangle((dx + 0.6 + i * 0.66, dy - 0.55), 0.46, 0.9, color=TEXT, lw=0))

    ax.text(0.0, -0.05, f"{done} / {run.n_orders} orders done, {waiting} waiting",
            transform=ax.transAxes, fontsize=14, color=TEXT, va="top")
    if t >= run.finish:
        ax.text(0.0, -0.12, f"all done after {hhmm(run.finish)}", transform=ax.transAxes,
                fontsize=15, color=PICKER, fontweight="bold", va="top")
    else:
        ax.text(0.0, -0.12, f"time {hhmm(t)}", transform=ax.transAxes, fontsize=14, color=MUTED, va="top")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", metavar=("DIR", "TITLE"), required=True,
                    help="run output directory containing trace.json, and the panel title")
    ap.add_argument("--out", required=True, help="output .mp4 file")
    ap.add_argument("--speed", type=float, default=160.0, help="simulated seconds per video second")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--hold", type=float, default=6.0, help="seconds to hold the last frame")
    ap.add_argument("--panel-size", nargs=2, type=float, default=(4.4, 6.2), metavar=("W", "H"),
                    help="size of one panel in inches (100 dpi)")
    ap.add_argument("--pick-time", type=float, default=10.0, help="time per pick of the instance [s]")
    ap.add_argument("--setup-time", type=float, default=180.0, help="tour setup time of the instance [s]")
    ap.add_argument("--still", type=float, default=None,
                    help="instead of a video, write a PNG of this simulated time (seconds)")
    args = ap.parse_args()

    runs = [Run(Path(d) / "trace.json", args.pick_time) for d, _ in args.run]
    titles = [t for _, t in args.run]
    t_end = max(r.finish for r in runs)
    n_frames = int(t_end / args.speed * args.fps) + 1
    n_hold = int(args.hold * args.fps)

    sns.set_theme(style="white", context="paper")
    w, h = args.panel_size
    fig, axes = plt.subplots(1, len(runs), figsize=(w * len(runs), h), dpi=100, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92 if any(titles) else 0.98, bottom=0.17, wspace=0.08)

    def frame(i):
        # the held last frame shows the state shortly after the end, when decision rings have faded
        t = t_end + args.speed if i >= n_frames - 1 else i / args.fps * args.speed
        for ax, run, title in zip(axes, runs, titles):
            draw_panel(ax, run, t, title, args.speed, args.setup_time)
        return []

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        frame(int(args.still / args.speed * args.fps))
        fig.savefig(out, dpi=100)
        return
    anim = FuncAnimation(fig, frame, frames=n_frames + n_hold, blit=False)
    writer = FFMpegWriter(fps=args.fps, codec="libx264",
                          extra_args=["-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])
    anim.save(str(out), writer=writer, dpi=100)
    for run, title in zip(runs, titles):
        print(f"{title or 'run'}: all done after {hhmm(run.finish)} "
              f"({run.finish / args.speed:.1f} s of video)")


if __name__ == "__main__":
    main()
