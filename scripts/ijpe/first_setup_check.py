"""Paired check of the first-setup correction on Part II and Part III (no defaults changed).

The reported runs use ``picker_ids: per_week`` and the default ``times.first_setup_per:
identity``: a picker identity's 215 s first setup is applied only on its first day; every
later day's first tour takes a pool draw. The corrected runs add
``+source.times.first_setup_per=shift`` and are otherwise identical (demand, policies,
seeds, line and setup draws). Reported originals are read, never overwritten.

Cells: Part II base and S2 severe (V5) for EDD and SUB, seeds 0-4; Part III realistic
volume, departure 11:00, seeds 0-9. One original Part II run is also rerun unchanged to
confirm the default still reproduces it.

    uv run python -m scripts.ijpe.first_setup_check

Outputs (ignored): ``scenarios/ijpe_week/outputs/first_setup_check/``.
"""

from __future__ import annotations

import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("scenarios/ijpe_week/outputs/first_setup_check")
FIX = "+source.times.first_setup_per=shift"
P2_CELLS = [("base", ""), ("S2", "V5")]
P2_POLICIES = ["EDD", "SUB"]
P2_SEEDS = range(5)
P3_SEEDS = range(10)


def run_task(task):
    from casim.run import compose_scenario, run
    kind = task[0]
    if kind == "repro":
        from scripts.ijpe import part2
        out = (OUT / "repro" / part2.name("EDD", "base", "", "main", 0)).resolve()
        if not (out / "trace.json").exists():
            run(compose_scenario(part2.SCENARIO, part2.overrides("EDD", "base", "", "main", 0), out))
        return
    if kind == "part2":
        from scripts.ijpe import part2
        policy, scenario, volume, seed = task[1:]
        part2.OUT = OUT / "part2"
        base = part2.overrides
        part2.overrides = lambda *a: [*base(*a), FIX]
        part2.run_case((policy, scenario, volume, "main", seed))
        return
    from scripts.ijpe import departure_feasibility as p3
    seed = task[1]
    out = (OUT / "part3" / f"V1__1100__s{seed}").resolve()
    if not (out / "facts" / "orders.csv").exists():
        run(compose_scenario(p3.SCENARIO, [
            "variants=scenario2", f"source.times.seed={seed}",
            f"source.disruptions.scenario2.due='{p3.deadline('11:00')}'",
            "+source.disruptions.scenario2.only_earlier=false", FIX], out))


def part3_metrics(out: Path) -> dict:
    """``departure_feasibility.run_case``'s measures, the deadline taken from the request
    (an affected order completed before 09:30 keeps its old due date)."""
    from scripts.ijpe import departure_feasibility as p3
    due = p3.THURSDAY_S + 10.5 * 3600
    orders = pd.read_csv(out / "facts" / "orders.csv")
    affected, unaffected = orders[orders["affected"]], orders[~orders["affected"]]
    ready = affected["completion"].max() if affected["completion"].notna().all() else np.inf
    late = unaffected["completion"].fillna(np.inf) > unaffected["due_date"]
    tardy = ((unaffected["completion"].fillna(orders["completion"].max())
              - unaffected["due_date"]).clip(lower=0) / 3600)
    thursday = unaffected["due_date"].between(p3.THURSDAY_S, p3.THURSDAY_S + 86400)
    return {"on_time": bool(ready <= due), "ready_h": (ready % 86400) / 3600,
            "unaff_late_thu": int((late & thursday).sum()),
            "unaff_tard_h_thu": float(tardy[thursday].sum())}


def first_setups(out: Path) -> pd.Series:
    tours = pd.read_csv(out / "facts" / "tours.csv")
    tours["day"] = (tours["start"] // 86400).astype(int)
    return tours.sort_values("start").groupby(["day", "picker_id"])["setup"].first()


def main() -> None:
    from scripts.ijpe import part2
    original = part2.OUT
    todo = [("repro",)] + [("part2", p, sc, v, s) for sc, v in P2_CELLS for p in P2_POLICIES
                           for s in P2_SEEDS] + [("part3", s) for s in P3_SEEDS]
    with get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(run_task, todo))
    pd.set_option("display.width", 250)
    digest = lambda p: json.loads((p / "trace.json").read_text())["trace_digest"]
    n = part2.name("EDD", "base", "", "main", 0)
    print("default reproduces the reported run:", digest(OUT / "repro" / n) == digest(original / n))

    fs = {"original": first_setups(original / n), "corrected": first_setups(OUT / "part2" / n)}
    for k, s in fs.items():
        print(f"first-tour setup per picker-day, {k} (EDD base s0): day 0 all 215: "
              f"{bool((s.loc[0] == 215).all())}; later days == 215: {(s.drop(0, level=0) == 215).mean():.2f}, "
              f"mean {s.drop(0, level=0).mean():.0f} s, max {s.drop(0, level=0).max():.0f} s")

    rows = []
    for spec, root in (("original", original), ("corrected", OUT / "part2")):
        part2.OUT = root
        for sc, v in P2_CELLS:
            for p in P2_POLICIES:
                for seed in P2_SEEDS:
                    o = part2.orders_of(root / part2.name(p, sc, v, "main", seed))
                    row = {"spec": spec, "cell": sc + v, "policy": p, "seed": seed,
                           "late": int((o.tard_min > 0).sum()),
                           "late_in": int(((o.tard_min > 0) & o.inside).sum()),
                           "tard_h": o.tard_min.sum() / 60,
                           "carried": int((o.done // 86400 > o.due_date // 86400).sum())}
                    if sc != "base":
                        r = part2.paired(pd.Series({"policy": p, "scenario": sc, "volume": v,
                                                    "sens": "main", "seed": seed}))
                        row |= {k: r[k] for k in ("aff_on_time", "aff_late", "d_unaff_late_in", "dJ_in")}
                    rows.append(row)
    part2.OUT = original
    p2 = pd.DataFrame(rows)
    p2.to_csv(OUT / "part2.csv", index=False)
    print("== Part II (seeds 0-4, means)")
    print(p2.groupby(["cell", "policy", "spec"]).mean(numeric_only=True).drop(columns="seed").round(2).to_string())
    for metric in ("late", "tard_h", "aff_on_time", "dJ_in"):
        d = p2.pivot_table(index=["cell", "seed"], columns=["spec", "policy"], values=metric)
        diff = pd.DataFrame({s: d[(s, "SUB")] - d[(s, "EDD")] for s in ("original", "corrected")}).dropna()
        if len(diff):
            g = diff.groupby(level=0)
            print(f"-- SUB - EDD, {metric}: means; seeds with the same sign")
            print(pd.concat([g.mean(), g.apply(lambda x: int((np.sign(x.original) == np.sign(x.corrected)).sum()))
                             .rename("same_sign"), g.size().rename("n")], axis=1).round(2).to_string())

    rows = []
    for seed in P3_SEEDS:
        for spec, root in (("original", Path("scenarios/ijpe_week/outputs/departure")), ("corrected", OUT / "part3")):
            rows.append({"spec": spec, "seed": seed, **part3_metrics(root / f"V1__1100__s{seed}")})
    p3 = pd.DataFrame(rows)
    p3.to_csv(OUT / "part3.csv", index=False)
    print("== Part III realistic, departure 11:00 (seeds 0-9; published 40 seeds p = 0.625)")
    print(p3.groupby("spec")[["on_time", "ready_h", "unaff_late_thu", "unaff_tard_h_thu"]].mean().round(3).to_string())
    w = p3.pivot(index="seed", columns="spec", values="on_time")
    print("on time (original, corrected):", list(zip(w.original.astype(int), w.corrected.astype(int))))


if __name__ == "__main__":
    main()
