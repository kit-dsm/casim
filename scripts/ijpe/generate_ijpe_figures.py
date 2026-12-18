"""The three IJPE data figures, from the holdout and throughput runs.

Run with ``python -m scripts.ijpe.generate_ijpe_figures --output-dir PATH``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import networkx as nx
import numpy as np
import pandas as pd

from casim.sources.grid_layout import GridLayout
from scripts.ijpe import CACHE, CANONICAL, OUTPUTS, STUDY_DAYS
from scripts.ijpe import report
from scripts.ijpe.wms_export import lines as export_lines
from scripts.ijpe.ijpe_figure_style import (
    AMBER, BLUE, BLUE_LIGHT, GRAY, INK, LIGHT, RULE, WIDTH, apply_style,
)


def digest(*arrays) -> str:
    """Hash the numeric plot inputs, independent of PDF metadata."""
    value = hashlib.sha256()
    for array in arrays:
        value.update(np.asarray(array, dtype="<f8").tobytes())
    return value.hexdigest()


def save(fig, path: Path) -> None:
    fig.savefig(path, metadata={"Creator": "generate_ijpe_figures.py",
                                "CreationDate": None, "ModDate": None})
    plt.close(fig)


def heldout(out: Path, layout) -> dict:
    export = export_lines(CACHE)[["row", "picker", "start", "end"]].copy()
    distance = layout.layout_network.distance_matrix
    all_orders = pd.concat([report.observed(day, export, distance)
                            for day in STUDY_DAYS], ignore_index=True)
    cohort = all_orders[all_orders.eligible].copy()
    runs = report.runs("holdout")
    draws = pd.concat([report.simulated(runs, "heldout", day)[0]
                       for day in STUDY_DAYS], axis=0)
    rows = pd.DataFrame(report.breakdown("heldout", "pooled", cohort, draws))
    rows = rows.set_index("group")
    obs = cohort.wms_s.to_numpy() / 60
    sim = draws.loc[cohort.order].to_numpy() / 60
    error = np.median(sim, axis=1) - obs
    gap = cohort.long_gap.to_numpy()
    groups = [("all", "All eligible orders", np.ones(len(obs), bool)),
              ("no_gap", "No gap ≥ 10 min", ~gap),
              ("gap", "At least one gap ≥ 10 min", gap)]
    expected = [(686, 6.5, 84), (612, 3.9, 91), (74, 27.8, 30)]
    observed = [(int(rows.loc[k, "orders"]), round(rows.loc[k, "mae"], 1),
                 round(100 * rows.loc[k, "cover90"])) for k, _, _ in groups]
    if observed != expected:
        raise ValueError(f"Held-out results differ from manuscript: {observed}")
    if (round(obs.mean(), 1), round(sim.mean(), 1)) != (19.7, 19.4):
        raise ValueError("Held-out mean durations differ from manuscript")

    fig = plt.figure(figsize=(WIDTH, 2.85))
    a = fig.add_axes([.09, .27, .39, .58])
    b = fig.add_axes([.67, .27, .22, .58])
    grid = np.linspace(.02, .98, 97)
    a.plot(np.quantile(obs, grid), grid, color=INK, lw=1.6,
           label="WMS observed")
    a.plot(np.quantile(sim.ravel(), grid), grid, color=BLUE, lw=1.6, ls="--",
           label="CASIM predictive")
    a.set(xscale="log", xlim=(.5, 120), ylim=(0, 1),
          xlabel="First-to-last pick confirmation interval (min)",
          ylabel="Share of picking orders")
    a.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    a.set_title("(a) Processing-time distributions", loc="left", pad=8)
    a.legend(loc="upper left")
    a.grid(axis="y")

    b.boxplot([error[mask] for _, _, mask in groups][::-1],
              orientation="horizontal", whis=(5, 95), showfliers=False,
              widths=.46, medianprops={"color": BLUE, "linewidth": 1.5},
              boxprops={"color": GRAY}, whiskerprops={"color": GRAY},
              capprops={"color": GRAY})
    labels = [label.replace("At least one gap", "At least one\ngap")
              for _, label, _ in groups]
    b.set_yticks([1, 2, 3], labels[::-1])
    b.axvline(0, color=RULE, ls=":", lw=.9)
    b.set_xlabel("Predicted median − observed (min)")
    b.set_title("(b) Order-level processing-time errors", loc="left", pad=8,
                x=-.68)
    b.grid(axis="x")
    for y, (key, _, _) in zip([3, 2, 1], groups):
        r = rows.loc[key]
        fig.text(.895, .27 + .58 * (y - .48) / 3,
                 f"n = {r.orders:.0f}\nMAE {r.mae:.1f}\n90% {r.cover90:.0%}",
                 fontsize=8.3, va="center", linespacing=1.1)
    save(fig, out / "execution_time_heldout.pdf")
    return {"orders": observed, "means_min": [float(obs.mean()), float(sim.mean())],
            "plot_data_sha256": digest(obs, sim, error)}


def throughput(out: Path) -> dict:
    record = report.wms_completion()
    runs = report.runs("throughput")
    hours = report.GRID_H
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.985, bottom=.19, top=.92,
                        hspace=.32, wspace=.16)
    hashes = []
    counts = []
    for ax, day in zip(axes.flat, STUDY_DAYS):
        ref = record[day]
        counts.append(len(ref))
        observed = np.array([(ref <= h).mean() for h in hours])
        hashes.append(observed)
        curves = {}
        for staffing in ("L", "LG", "P"):
            subset = runs[(runs.days == day) & (runs.staffing == staffing)]
            if len(subset) != 10:
                raise ValueError(f"Expected 10 {staffing} runs for {day}; found {len(subset)}")
            values = []
            for run in subset.sort_values("seed").itertuples():
                path = run.path / "facts" / "orders.csv"
                orders = pd.read_csv(path)
                done = (orders.set_index("order_id").completion.fillna(np.inf) / 3600
                        ).reindex(ref.index)
                if done.isna().any():
                    raise ValueError(f"Missing orders in {path}")
                values.append([(done <= h).mean() for h in hours])
            curves[staffing] = np.asarray(values)
            hashes.append(curves[staffing])
        band = curves["L"]
        ax.fill_between(hours, band.min(axis=0), band.max(axis=0),
                        color=BLUE_LIGHT, lw=0)
        ax.plot(hours, observed, color=INK, lw=1.55)
        ax.plot(hours, band.mean(axis=0), color=BLUE, lw=1.45, ls="--")
        ax.plot(hours, curves["LG"].mean(axis=0), color=AMBER, lw=1.2, ls="-.")
        ax.plot(hours, curves["P"].mean(axis=0), color=GRAY, lw=1.2,
                ls=(0, (1.5, 1.5)))
        ax.axvline(report.SHIFT_END_H, color=RULE, lw=.8, ls=":")
        ax.set_title(f"{report.DAY_LABEL[day]} ({len(ref)} orders)", loc="left", pad=5)
        ax.set_xlim(hours.min(), hours.max())
        ax.set_ylim(0, 1.02)
        ax.set_xticks([6, 8, 10, 12, 14, 16, 18, 20])
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.grid(axis="y")
    fig.supxlabel("Hour of day", y=.115)
    fig.supylabel("Share of the day's orders completed", x=.008)
    handles = [Line2D([], [], color=INK, lw=1.55, label="WMS observed"),
               Line2D([], [], color=BLUE, lw=1.45, ls="--", label="L"),
               Patch(facecolor=BLUE_LIGHT, edgecolor="none", label="L range"),
               Line2D([], [], color=AMBER, lw=1.2, ls="-.", label="LG"),
               Line2D([], [], color=GRAY, lw=1.2, ls=(0, (1.5, 1.5)), label="P"),
               Line2D([], [], color=RULE, lw=.8, ls=":", label="14:30 shift end")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=3, columnspacing=1.4)
    table = pd.read_csv(OUTPUTS / "report" / "throughput.csv")
    if counts != table.orders.tolist():
        raise ValueError("Daily counts differ from the retained throughput report")
    save(fig, out / "system_level.pdf")
    return {"daily_order_counts": counts, "hour_range": [float(hours[0]),
            float(hours[-1])], "plot_data_sha256": digest(*hashes)}


def graph(out: Path, layout, locations) -> dict:
    network = layout.layout_network
    source = (OUTPUTS / "throughput" /
              "staffing=L,days=2026-04-11,seed=0" / "facts")
    picks = pd.read_csv(source / "picks.csv")
    tours = pd.read_csv(source / "tours.csv").set_index("tour_id")
    rails = sorted({n[0] for n, d in network.graph.nodes(data=True)
                    if d.get("node_type") == "intersection"
                    and n[1] == network.min_aisle_position})
    pairs = list(zip(rails[::2], rails[1::2]))
    candidates = []
    for tour_id, group in picks.groupby("tour_id", sort=True):
        nodes = list(zip(group.node_x, group.node_y))
        aisles = {i for i, pair in enumerate(pairs)
                  if any(x in pair for x, _ in nodes)}
        if 8 <= len(nodes) <= 20 and len(aisles) == 2:
            candidates.append((tour_id, group, aisles))
    if not candidates:
        raise ValueError("No retained two-aisle route with 8–20 picks")
    tour_id, selected, aisles = candidates[0]
    pick_nodes = list(zip(selected.node_x, selected.node_y))
    route = [network.closest_node_to_start]
    bottom, top = network.min_aisle_position, network.max_aisle_position
    for i, (left, right) in enumerate(pairs):
        if i not in aisles:
            continue
        waypoints = [(right, bottom)]
        waypoints += [(right, y) for y in sorted({y for x, y in pick_nodes if x == right})]
        waypoints += [(right, top), (left, top)]
        waypoints += [(left, y) for y in sorted(
            {y for x, y in pick_nodes if x == left}, reverse=True)]
        waypoints += [(left, bottom)]
        for target in waypoints:
            route += nx.shortest_path(network.graph, route[-1], target,
                                      weight="weight")[1:]
    route += nx.shortest_path(network.graph, route[-1],
                              network.closest_node_to_start, weight="weight")[1:]
    distance = sum(network.graph[a][b]["weight"] for a, b in zip(route, route[1:]))
    recorded = float(tours.loc[tour_id, "route_distance"])
    if abs(distance - recorded) > 1e-6:
        raise ValueError(f"Route distance mismatch: reconstructed {distance}, saved {recorded}")

    fig, ax = plt.subplots(figsize=(WIDTH, 3.03))
    fig.subplots_adjust(left=.045, right=.89, bottom=.20, top=.94)
    for loc in locations:
        box = loc.bbox
        ax.add_patch(Rectangle((box.x_min / 1000, box.y_min / 1000),
                               (box.x_max - box.x_min) / 1000,
                               (box.y_max - box.y_min) / 1000,
                               facecolor=LIGHT, edgecolor="none"))
    for a, b, attrs in network.graph.edges(data=True):
        if attrs.get("edge_type") == "depot":
            continue
        ax.plot([a[0] / 1000, b[0] / 1000], [a[1] / 1000, b[1] / 1000],
                color=RULE, lw=.34, zorder=1)
    path = np.asarray(route) / 1000
    ax.plot(path[:, 0], path[:, 1], color=BLUE, lw=1.7, zorder=3)
    nodes = np.unique(np.asarray(pick_nodes), axis=0) / 1000
    ax.scatter(nodes[:, 0], nodes[:, 1], s=10, facecolor="white",
               edgecolor=BLUE, linewidth=.9, zorder=4)
    for i, (left, right) in enumerate(pairs, start=1):
        ax.text((left + right) / 2000, (top + 3500) / 1000, str(i),
                ha="center", va="bottom", fontsize=8.5)
    depot = np.asarray(network.closest_node_to_start) / 1000
    ax.scatter([depot[0]], [depot[1]], marker="s", color=INK, s=22, zorder=5)
    ax.annotate("Depot", depot, xytext=(depot[0] + 4, depot[1] - 4),
                fontsize=8.5, arrowprops={"arrowstyle": "-", "color": GRAY})
    for label, y in [("Rear", top), ("Middle", 28400), ("Front", bottom)]:
        ax.text(max(rails) / 1000 + 5, y / 1000, label,
                va="center", fontsize=8.3, color=GRAY)
    for idx in np.linspace(10, len(path) - 12, 3, dtype=int):
        a, b = path[idx], path[idx + 1]
        if np.linalg.norm(b - a) > .3:
            ax.annotate("", b, a, arrowprops={"arrowstyle": "->",
                        "color": BLUE, "lw": 1.1, "mutation_scale": 8})
    ax.set_aspect("equal")
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Distance (m)")
    ax.set_xlim(-4, max(rails) / 1000 + 18)
    ax.set_ylim(bottom / 1000 - 8, top / 1000 + 8)
    fig.legend(handles=[Patch(facecolor=LIGHT, label="Storage locations"),
                        Line2D([], [], color=BLUE, lw=1.7, label="Route"),
                        Line2D([], [], marker="o", color=BLUE, markerfacecolor="white",
                               linestyle="none", label="Pick locations")],
               loc="lower center", bbox_to_anchor=(.5, .012), ncol=3)
    save(fig, out / "fig_graph.pdf")
    return {"selection": "First ascending tour ID with 8–20 picks in two aisles",
            "tour_id": int(tour_id), "pick_count": len(pick_nodes),
            "aisles": sorted(i + 1 for i in aisles),
            "distance_m": distance / 1000, "plot_data_sha256": digest(route, pick_nodes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    required = [CANONICAL / "layout.csv", CANONICAL / "lines.csv",
                CANONICAL / "orders.csv", OUTPUTS / "holdout", OUTPUTS / "throughput"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        parser.error("Missing retained IJPE inputs: " + ", ".join(missing))
    apply_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layout, locations = GridLayout().build(CANONICAL / "layout.csv")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                     text=True).strip()
    manifest = {"source_commit": commit}
    input_files = [CANONICAL / name for name in ("layout.csv", "lines.csv", "orders.csv")]
    input_files.append(CACHE / "OP_Daten_KW16_2026.parquet")
    input_files += sorted((OUTPUTS / "holdout").glob(
        "days=*,fit=non_picking,seed=*/facts/picks.csv"))
    input_files += sorted((OUTPUTS / "throughput").glob("*/facts/orders.csv"))
    input_files += [OUTPUTS / "throughput" /
                    "staffing=L,days=2026-04-11,seed=0" / "facts" / name
                    for name in ("picks.csv", "tours.csv")]
    if len(input_files) != 426 or any(not path.exists() for path in input_files):
        raise ValueError("Missing retained validation facts or WMS cache; expected 426 files")
    value = hashlib.sha256()
    for path in input_files:
        value.update(str(path.relative_to(OUTPUTS.parent.parent)).encode())
        value.update(hashlib.sha256(path.read_bytes()).digest())
    manifest["retained_input_sha256"] = value.hexdigest()
    manifest["retained_input_files"] = len(input_files)
    manifest["figure_3"] = graph(args.output_dir, layout, locations)
    manifest["figure_5"] = heldout(args.output_dir, layout)
    manifest["figure_6"] = throughput(args.output_dir)
    path = args.output_dir / "figure_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
