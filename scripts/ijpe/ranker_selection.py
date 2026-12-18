"""Adaptive selection on the IJPE case: sweeps ``within_slot`` and ``select_wide``.

Per case and policy: late orders and minutes late over the week (shift-bounded, as in
Part II), late affected orders, and for a selection how often each candidate was chosen at
the pull decision ("replan") and how often the candidates' scores differed. Each policy is
paired with EDD pull (``edd``) of the same case and seed; sweep ``rolling_f0_check`` shows
that the selection's own EDD pull (``edd_F0``) gives the same runs.

    python -m scripts.ijpe.ranker_selection [sweep,sweep]   (e.g. select_nogaps)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from scripts.ijpe import SCENARIO
from scripts.ijpe.report import orders_of, runs

SWEEPS = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("within_slot", "select_wide")
SHORT = {"tardiness": "tard", "late_orders_then_tardiness": "late>tard"}


def choices(out) -> dict:
    data = json.loads((out / "decisions.json").read_text())
    components = data.get("pipeline_components", {}).get("replan", {})
    scheduler = {index: next((c for c in names if c.endswith("Scheduler")), "")
                 for index, names in components.items()}
    log = pd.DataFrame(data["decision_log"])
    log = log[log["decision"] == "replan"]
    chosen = log["chosen_pipeline"].map(lambda key: scheduler.get(str(key).split(":")[0], ""))
    result = {"pulls": len(log), "solve_s": float(log["solve_seconds"].sum())}
    for name in ("EDDScheduler", "EDDThenSPTScheduler", "EDDGiveUpScheduler"):
        result[name.removesuffix("Scheduler")] = int((chosen == name).sum())

    def differ(candidates):
        values = [c["score"] for c in candidates if c.get("score") is not None]
        return len(values) > 1 and max(values) - min(values) > 1e-12

    result["scores_differ"] = int(log["candidates"].map(differ).sum())
    return result


def measures(row) -> dict:
    o = orders_of(row.path)
    affected = o[o["affected"]]
    return {"late": int(o["late"].sum()), "tard_min": float(o["tard_min"].sum()),
            "aff_late": int(affected["late"].sum()), "open_late": int(o["open_late"].sum()),
            **choices(row.path)}


def main() -> None:
    frames = []
    for name in SWEEPS:
        try:
            frame = runs(name)
        except FileNotFoundError:
            continue
        if "objective" not in frame:
            frame["objective"] = ""
        if "decisions" not in frame or frame["decisions"].isna().any():
            # A sweep with one decision leaves it out of its folder names.
            only = OmegaConf.load(SCENARIO / "sweep" / f"{name}.yaml").decisions[0]
            frame["decisions"] = frame.get("decisions", pd.Series(index=frame.index,
                                                                  dtype=object)).fillna(only)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    frame["objective"] = frame["objective"].fillna("").map(lambda o: SHORT.get(o, o))
    frame = frame.drop(columns=[c for c in ("belief", "known", "fit") if c in frame])
    frame["policy"] = np.where(frame["objective"] == "", frame["decisions"],
                               frame["decisions"] + " [" + frame["objective"] + "]")
    rows = [{"scenario": r.scenario, "policy": r.policy, "seed": r.seed, **measures(r)}
            for r in frame.itertuples()]
    table = pd.DataFrame(rows)
    edd = table[table["policy"] == "edd"].set_index(["scenario", "seed"])
    for column in ("late", "tard_min", "aff_late"):
        table[f"d_{column}"] = table[column].to_numpy() - edd[column].reindex(
            pd.MultiIndex.from_frame(table[["scenario", "seed"]])).to_numpy()
    pd.set_option("display.width", 160)
    summary = table.groupby(["scenario", "policy"]).agg(
        runs=("seed", "size"), late=("late", "mean"), d_late=("d_late", "mean"),
        d_late_min=("d_late", "min"), d_late_max=("d_late", "max"),
        tard_min=("tard_min", "mean"), d_tard_min=("d_tard_min", "mean"),
        aff_late=("aff_late", "mean"), pulls=("pulls", "mean"),
        scores_differ=("scores_differ", "mean"), EDD=("EDD", "mean"),
        EDDThenSPT=("EDDThenSPT", "mean"), EDDGiveUp=("EDDGiveUp", "mean"),
        solve_s=("solve_s", "mean"))
    print(summary.round(1).to_string())


if __name__ == "__main__":
    sys.exit(main())
