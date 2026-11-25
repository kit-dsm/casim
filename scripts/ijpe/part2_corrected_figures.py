"""Part II tables and figures regenerated from the corrected runs (``part2_corrected.py``).

Uses the analysis functions of ``scripts/ijpe/part2.py`` and ``scripts/ijpe/final_results.py``
unchanged, pointed at ``scenarios/ijpe_week/outputs/part2_corrected/<roster>``. Policies:
EDD pull, re-plan unstarted (SUB), no reaction (NOR); APP, the rolling grid and the P4.5
sensitivities were not rerun and are absent. Nothing of the original Part II is overwritten:

- tables: ``scenarios/ijpe_week/outputs/part2_corrected/<roster>/final/``;
- figures: ``docs/ijpe/figures/corrected/part2_policies_<roster>``, ``part2_combined_L``,
  ``final_part2_L`` (.png and .pdf).

    uv run python -m scripts.ijpe.part2_corrected_figures
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.ijpe import final_results, part2
from scripts.ijpe.part2_corrected import CELLS, POLICIES, ROOT, SEEDS

FIGURES = Path("docs/ijpe/figures/corrected")
NOTE = ("Roster {r}: {desc}; 05:30-14:30, two 30-min breaks (08:30, 11:30 assumed); "
        "first setup per picker-day.\nMarker: mean over 10 seeds; line: min to max.")
DESC = {"L": "21/17/16/19/15/7 zone login-days", "P": "25/17/19/20/18/7 partner login-days"}


def point(roster: str) -> None:
    part2.OUT = ROOT / roster
    part2.CORE = POLICIES
    part2.FIGURES = FIGURES
    final_results.PART2 = ROOT / roster
    final_results.CELLS = [(s, v) for s, v in CELLS[roster] if s != "base"]


def sequences() -> pd.DataFrame:
    """``part2.sequences`` for the pairs of the corrected policies (it also pairs APP)."""
    rows = []
    for scenario, volume in (("base", ""), ("S1", "V5"), ("S2", "V1"), ("S2", "V5"),
                             ("S3", "V5"), ("S4", "V5"), ("S24", "V5")):
        event = part2.EVENTS.get(scenario, part2.EVENTS["S2"])
        end = (np.floor(event / part2.DAY) + 1) * part2.DAY
        for seed in SEEDS:
            o = {p: pd.read_csv(part2.OUT / part2.name(p, scenario, volume, "main", seed)
                                / "facts" / "orders.csv").set_index("order_id") for p in POLICIES}
            for a, b in (("EDD", "SUB"), ("SUB", "NOR")):
                x, y = o[a], o[b]
                both = x.index.intersection(y.index)
                x, y = x.loc[both], y.loc[both]
                keep = x["tour_start"].between(event, end) & y["tour_start"].between(event, end)
                x, y = x[keep], y[keep]
                rows.append({"scenario": scenario, "volume": volume, "seed": seed,
                             "pair": f"{a}-{b}", "orders": int(keep.sum()),
                             "rank_corr": float(x["tour_start"].rank().corr(y["tour_start"].rank())),
                             "same_picker": float((x["picker_id"] == y["picker_id"]).mean())})
    return pd.DataFrame(rows)


def tables(roster: str) -> None:
    point(roster)
    out = ROOT / roster / "final"
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(ROOT / roster / "runs.csv").fillna({"volume": ""})
    part2.absolute(runs).to_csv(ROOT / roster / "absolute.csv", index=False)
    base = runs[runs["scenario"] == "base"]
    rows = []
    for r in base.itertuples(index=False):
        o = part2.orders_of(part2.OUT / part2.name(r.policy, "base", "", "main", r.seed))
        rows.append({**r._asdict(), "late_all": int((o["tard_min"] > 0).sum()),
                     "late_in": int(((o["tard_min"] > 0) & o["inside"]).sum()),
                     "tard_in_min": float(o["tard_min"][o["inside"]].sum()),
                     "open_or_carried": int((np.floor(o["done"] / part2.DAY)
                                             > np.floor(o["due_date"] / part2.DAY)).sum())})
    pd.DataFrame(rows).to_csv(ROOT / roster / "baselines.csv", index=False)
    if roster == "L":
        part2.combined().to_csv(ROOT / roster / "combined.csv", index=False)
        sequences().to_csv(ROOT / roster / "sequences.csv", index=False)
    cells, effects = final_results.part2_tables()
    cells.to_csv(out / "part2_cells.csv", index=False)
    flat = effects.copy()
    for column in ("on_time_pp", "aff_tard_min", "unaff_extra_late_in", "J_in_min"):
        flat[[f"{column}_mean", f"{column}_lo", f"{column}_hi"]] = pd.DataFrame(
            flat[column].tolist(), index=flat.index)
        flat = flat.drop(columns=column)
    flat.to_csv(out / "part2_effects.csv", index=False)


def figures(roster: str) -> None:
    point(roster)
    plt = part2._plt()
    p = pd.read_csv(part2.OUT / "paired.csv").fillna({"volume": ""})
    m = p[p["sens"] == "main"].copy()
    m["cell"] = m["scenario"].map(part2.LABEL) + "\n" + m["volume"].map({"V1": "real.", "V5": "sev."})
    cells = [f"{part2.LABEL[s]}\n{'real.' if v == 'V1' else 'sev.'}" for s, v in CELLS[roster] if s != "base"]
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    part2._dots(axes[0], cells, m, "aff_on_time", POLICIES, scale=100)
    axes[0].set_ylabel("Affected orders on time (%)")
    axes[0].set_ylim(-4, 104)
    part2._dots(axes[1], cells, m.assign(h=m["dJ_in"] / 60), "h", POLICIES)
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].axhline(0, color=part2.MUTED, lw=0.8)
    axes[1].set_ylabel("Disruption-induced tardiness,\ndeadlines to 12:00 (h)")
    for axis in axes:
        axis.grid(axis="y", color=part2.GRID, lw=0.6)
    axes[1].set_xticks(range(len(cells)), cells, fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.97))
    figure.text(0.99, -0.01, NOTE.format(r=roster, desc=DESC[roster]) +
                " Delta J paired with the undisturbed week of the same policy and seed.",
                ha="right", fontsize=6, color=part2.MUTED)
    part2._save(plt, figure, f"part2_policies_{roster}")
    if roster != "L":
        return

    c = pd.read_csv(part2.OUT / "combined.csv")
    c = c[c["volume"] == "V5"].copy()
    c["cell"] = c["scenario"].map({"base": "Baseline", "S2": "S2", "S4": "S4", "S24": "S2+S4"})
    order = ["Baseline", "S2", "S4", "S2+S4"]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for axis, day, title in ((axes[0], "wed", "Wednesday"), (axes[1], "thu", "Thursday")):
        part2._dots(axis, order, c.assign(h=c[f"{day}_in_tard"] / 60), "h", ["EDD", "SUB"])
        axis.set_title(f"{title}, deadlines to 12:00", fontsize=8.5)
        axis.set_xticks(range(4), order, fontsize=7.5)
        axis.grid(axis="y", color=part2.GRID, lw=0.6)
    axes[0].set_ylabel("Tardiness (h)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.06))
    figure.text(0.99, -0.05, "Severe volume. " + NOTE.format(r="L", desc=DESC["L"]),
                ha="right", fontsize=6, color=part2.MUTED)
    part2._save(plt, figure, "part2_combined_L")

    # final_results' Figure 1 (nominal volume), without the rolling policy.
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "legend.fontsize": 8.5})
    m = p[(p["sens"] == "main") & (p["volume"] == "V1")]
    scenarios = ["S1", "S2", "S3", "S4", "S24"]
    policies = (("EDD", "#2a78d6", "o", "EDD pull"), ("SUB", "#eb6834", "s", "Re-plan unstarted"),
                ("NOR", "#8a8984", "v", "No reaction"))
    figure, axis = plt.subplots(figsize=(6.6, 3.2))
    for k, (policy, color, marker, label) in enumerate(policies):
        x = np.arange(len(scenarios)) + (k - 1) * 0.2
        ci = [final_results.interval(100 * m[(m["scenario"] == sc) & (m["policy"] == policy)]["aff_on_time"])
              for sc in scenarios]
        mean = np.array([c[0] for c in ci])
        axis.vlines(x, np.clip([c[1] for c in ci], 0, 100), np.clip([c[2] for c in ci], 0, 100), color=color, lw=1.5)
        axis.scatter(x, mean, color=color, marker=marker, s=34, zorder=3, edgecolor="white", lw=0.6, label=label)
    affected = m.groupby("scenario")["affected"].first()
    axis.set_xticks(range(len(scenarios)),
                    [f"{final_results.NAMES[sc]}\n{affected[sc]} order{'s' if affected[sc] > 1 else ''}"
                     for sc in scenarios])
    axis.set_ylabel("Affected orders on time (%)")
    axis.set_ylim(-5, 105)
    axis.grid(axis="y", color=part2.GRID, lw=0.6)
    axis.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16), frameon=False)
    figure.text(0.99, -0.04, NOTE.format(r="L", desc=DESC["L"]).replace("Marker: mean over 10 seeds; line: min to max.",
                "Mean and 95 % interval over 10 seeds."), ha="right", fontsize=6, color=part2.MUTED)
    part2._save(plt, figure, "final_part2_L")


def main() -> None:
    for roster in ("L", "P"):
        tables(roster)
        figures(roster)
    pd.set_option("display.width", 220)
    for roster in ("L", "P"):
        c = pd.read_csv(ROOT / roster / "final" / "part2_cells.csv")
        print(f"== {roster}: affected on time and Delta J (min), means over seeds")
        print(c.pivot_table(index=["scenario", "volume"], columns="policy",
                            values=["on_time_mean", "dJ_in_mean"]).round(2).to_string())
    e = pd.read_csv(ROOT / "L" / "final" / "part2_effects.csv")
    print("== L contrasts: on-time difference in percentage points (mean [95 % interval])")
    e["on_time"] = e.apply(lambda r: f"{r.on_time_pp_mean:+.1f} [{r.on_time_pp_lo:+.1f}, {r.on_time_pp_hi:+.1f}]", axis=1)
    e["J_in"] = e.apply(lambda r: f"{r.J_in_min_mean:+.0f} [{r.J_in_min_lo:+.0f}, {r.J_in_min_hi:+.0f}]", axis=1)
    print(e.pivot_table(index=["scenario", "volume"], columns="contrast", values=["on_time", "J_in"],
                        aggfunc="first").to_string())
    comb = pd.read_csv(ROOT / "L" / "combined.csv")
    print("== L combined (severe): Wednesday and Thursday tardiness inside the envelope (h, mean)")
    print((comb[comb.volume == "V5"].groupby(["policy", "scenario"])[["wed_in_tard", "thu_in_tard"]].mean() / 60)
          .round(1).unstack("scenario").to_string())


if __name__ == "__main__":
    main()
