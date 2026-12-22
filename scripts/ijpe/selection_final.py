"""Final RQ2 comparison of planned tardiness and late-orders-first ranking.

Part A uses the completed controlled RQ2 results. Part B reads only the 30
new late-orders-first runs and the matching existing RQ2 runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy import stats

from casim.decision_engine.solution_ranker import TARDINESS_WEIGHT
from casim.run import apply_decision, compose_scenario, prepare
from scripts.ijpe import OUTPUTS, SCENARIO
from scripts.ijpe.report import orders_of, runs


FIXED = ("algo_edd", "algo_edd_spt", "algo_giveup")
ALGORITHMS = ("EDD", "EDD-SPT", "Give-up")
SCHEDULERS = ("EDD", "EDDThenSPT", "EDDGiveUp")
DYNAMIC = "algo_selection"
CASES = ("S2_full", "S4_full", "S24_full")
NEW = "select_F0_late"
MEASURES = ("late", "tard_min")


def existing(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    wanted = [*FIXED, DYNAMIC]
    frame = frame[frame.policy.isin(wanted)].copy()
    assert not frame.duplicated(["scenario", "seed", "policy"]).any()
    assert set(frame.policy) == set(wanted)
    assert (frame.groupby(["scenario", "seed"]).size() == 4).all()
    assert frame.groupby(["scenario", "policy"]).seed.nunique().eq(50).all()
    assert frame.groupby("scenario").config_hash.nunique().eq(1).all()
    assert frame.groupby("scenario").input_hash.nunique().eq(1).all()
    assert frame.groupby("scenario").code_state.nunique().eq(1).all()
    return frame


def retrospective(frame: pd.DataFrame, output: Path) -> pd.DataFrame:
    rows = []
    for case, group in frame.groupby("scenario", sort=True):
        fixed = group[group.policy.isin(FIXED)]
        averages = fixed.groupby("policy")[["late", "tard_min"]].mean()
        scenario_best = {
            "tardiness": min(FIXED, key=lambda p: (
                averages.loc[p, "tard_min"], FIXED.index(p))),
            "late_orders_then_tardiness": min(FIXED, key=lambda p: (
                averages.loc[p, "late"], averages.loc[p, "tard_min"], FIXED.index(p))),
        }
        for seed, replication in group.groupby("seed"):
            by = replication.set_index("policy")
            for preference, best_fixed in scenario_best.items():
                hindsight = min(FIXED, key=lambda p: (
                    by.loc[p, "tard_min"] if preference == "tardiness" else by.loc[p, "late"],
                    0 if preference == "tardiness" else by.loc[p, "tard_min"],
                    FIXED.index(p)))
                choices = {
                    "Fixed EDD": FIXED[0],
                    "Scenario-best fixed": best_fixed,
                    "Planned-tardiness selection": DYNAMIC,
                    "Per-replication hindsight": hindsight,
                }
                for method, policy in choices.items():
                    outcome = by.loc[policy]
                    algorithm = ALGORITHMS[FIXED.index(policy)] if policy in FIXED else "dynamic"
                    rows.append({"scenario": case, "seed": seed, "preference": preference,
                                 "method": method, "selected_algorithm": algorithm,
                                 "late_orders": int(outcome.late),
                                 "cumulative_tardiness_min": float(outcome.tard_min)})
    table = pd.DataFrame(rows)
    assert len(table) == frame.scenario.nunique() * 50 * 2 * 4
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.chmod(0o700)
    table.to_csv(output / "retrospective.csv", index=False)
    summary = table.groupby(["preference", "method"], as_index=False)[
        ["late_orders", "cumulative_tardiness_min"]].mean()
    print(summary.to_string(index=False), flush=True)
    return table


def verify_configuration() -> None:
    directory = OUTPUTS / "late_objective"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
    for case, variant in (("S2_full", "S2_full"),
                          ("S4_full", "S4_due_thursday_full"),
                          ("S24_full", "S2_S4_due_thursday_full")):
        configs = {}
        for name in (DYNAMIC, NEW):
            cfg = compose_scenario(SCENARIO, [f"variants={variant}",
                                              f"decisions={name}",
                                              "data_card.objective=tardiness",
                                              "source.times.seed=0"])
            configs[name] = OmegaConf.to_container(cfg, resolve=True)
        old, new = configs[DYNAMIC], configs[NEW]
        assert new["decisions"]["replan"].pop("rank_objective") == (
            "late_orders_then_tardiness")
        assert old["choices"].pop("decisions") == DYNAMIC
        assert new["choices"].pop("decisions") == NEW
        assert old == new, f"{case}: configurations differ beyond replan ranking"
    print("All three cases differ only in replan.rank_objective", flush=True)

    def first_candidates(decisions: str):
        cfg = compose_scenario(SCENARIO, ["variants=S2_full", f"decisions={decisions}",
                                          "data_card.objective=tardiness",
                                          "source.times.seed=0"],
                               OUTPUTS / "late_objective" / "verify" / decisions)
        prepared = prepare(cfg)
        prepared.reset()
        sim, engine = prepared.sim, prepared.engine
        while True:
            done, snapshot = sim.run()
            assert not done
            context = snapshot.dynamic_warehouse_info.context
            if context.decision == "replan" and context.solve:
                solver = engine.solver_map["replan"]
                solutions = solver.solve(snapshot)
                signature = {name: tuple((tuple(job.order_numbers), job.picker_id,
                                          job.start_time, job.end_time)
                                         for job in solution.jobs)
                             for name, solution in solutions.items()}
                return prepared.recorder.digest(), sim.state.current_time, signature, (
                    solver.components(), engine.solution_rankers["replan"].objective)
            apply_decision(sim, engine, engine.on_trigger(snapshot), snapshot)

    before = first_candidates(DYNAMIC)
    after = first_candidates(NEW)
    assert before[:3] == after[:3]
    assert before[3][0] == after[3][0]
    assert before[3][1] == "tardiness"
    assert after[3][1] == "late_orders_then_tardiness"
    print("Same state, candidate order and schedules at the first solved replan", flush=True)


def verify_priority() -> None:
    paths = [OUTPUTS / "select_common" /
             f"scenario={case},decisions={DYNAMIC},seed={seed}" / "decisions.json"
             for case in CASES for seed in range(10)]
    maximum = 0.0
    for path in paths:
        data = json.loads(path.read_text())
        for entry in data["decision_log"]:
            if entry["decision"] == "replan":
                scores = [float(c["score"]) for c in entry["candidates"]
                          if c["score"] is not None]
                maximum = max([maximum, *scores])
    assert TARDINESS_WEIGHT * maximum < 1.0, maximum
    print(f"Largest observed planned tardiness {maximum:.1f} s; weighted term "
          f"{TARDINESS_WEIGHT * maximum:.6f} < one late order", flush=True)


def new_outcomes() -> pd.DataFrame:
    frame = runs("select_late")
    assert len(frame) == 30
    assert set(frame.scenario) == set(CASES)
    assert set(frame.seed) == set(range(10))
    assert not frame.duplicated(["scenario", "seed"]).any()
    rows = []
    for run in frame.itertuples():
        orders = orders_of(run.path)
        log = json.loads((run.path / "decisions.json").read_text())
        names = {index: next(c for c in components if c.endswith("Scheduler"))
                 .removesuffix("Scheduler")
                 for index, components in log["pipeline_components"]["replan"].items()}
        assert tuple(names[str(i)] for i in range(3)) == SCHEDULERS
        count = {name: 0 for name in SCHEDULERS}
        for entry in log["decision_log"]:
            if entry["decision"] != "replan" or not entry["candidates"]:
                continue
            assert len(entry["candidates"]) == 3
            selected = str(entry["chosen_pipeline"]).split(":")[0]
            assert selected in names
            count[names[selected]] += 1
            scores = {c["pipeline"]: c["score"] for c in entry["candidates"]}
            expected = min(scores, key=lambda name: (scores[name], int(name.split(":")[0])))
            assert entry["chosen_pipeline"] == expected
        rows.append({"scenario": run.scenario, "seed": int(run.seed), "policy": NEW,
                     "late": int(orders.late.sum()), "tard_min": float(orders.tard_min.sum()),
                     **count})
    return pd.DataFrame(rows)


def compare(frame: pd.DataFrame, output: Path) -> None:
    fixed = frame[frame.scenario.isin(CASES) & frame.seed.lt(10)].copy()
    new = new_outcomes()
    for case in CASES:
        prior = fixed[fixed.scenario == case]
        assert len(prior) == 40
        assert prior.groupby("policy").seed.nunique().eq(10).all()
        assert prior.input_hash.nunique() == 1
    combined = pd.concat([fixed, new], ignore_index=True)
    assert len(combined) == 150
    labels = {FIXED[0]: "Fixed EDD", FIXED[1]: "Fixed EDD-SPT",
              FIXED[2]: "Fixed Give-up", DYNAMIC: "Tardiness-based selection",
              NEW: "Late-orders-first selection"}
    table = combined[["scenario", "seed", "policy", "late", "tard_min",
                      *SCHEDULERS]].copy()
    table["method"] = table.policy.map(labels)
    table = table.rename(columns={"late": "late_orders",
                                  "tard_min": "cumulative_tardiness_min",
                                  "EDD": "selected_EDD",
                                  "EDDThenSPT": "selected_EDD_SPT",
                                  "EDDGiveUp": "selected_Give_up"})
    table = table[["scenario", "seed", "method", "late_orders",
                   "cumulative_tardiness_min", "selected_EDD", "selected_EDD_SPT",
                   "selected_Give_up"]].sort_values(["scenario", "seed", "method"])
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.chmod(0o700)
    table.to_csv(output / "alternative_objective.csv", index=False)
    summary = table.groupby(["scenario", "method"])[
        ["late_orders", "cumulative_tardiness_min"]].mean()
    print(summary.to_string(), flush=True)
    paired = []
    frequencies = []
    for case in CASES:
        group = table[table.scenario == case].set_index(["method", "seed"])
        a = group.loc[labels[NEW]].sort_index()
        b = group.loc[labels[DYNAMIC]].sort_index()
        assert a.index.equals(b.index)
        for measure in ("late_orders", "cumulative_tardiness_min"):
            difference = a[measure] - b[measure]
            mean = float(difference.mean())
            half = float(stats.t.ppf(0.975, 9) * difference.std(ddof=1) / np.sqrt(10))
            paired.append({"scenario": case, "measure": measure,
                           "late_first_minus_tardiness_mean": mean,
                           "ci95_low": mean - half, "ci95_high": mean + half})
        for method in (labels[DYNAMIC], labels[NEW]):
            chosen = group.loc[method]
            frequencies.append({"scenario": case, "method": method,
                                **{name: int(chosen[name].sum()) for name in (
                                    "selected_EDD", "selected_EDD_SPT", "selected_Give_up")}})
    print(pd.DataFrame(paired).to_string(index=False), flush=True)
    print(pd.DataFrame(frequencies).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("retrospective", "verify", "compare"))
    parser.add_argument("--rq2-csv", type=Path, default=OUTPUTS / "report" / "selection"
                        / "runs_select_common.csv")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "late_objective")
    args = parser.parse_args()
    if args.action == "verify":
        verify_configuration()
        verify_priority()
    elif args.action == "retrospective":
        retrospective(existing(args.rq2_csv), args.output)
    else:
        compare(existing(args.rq2_csv), args.output)


if __name__ == "__main__":
    main()
