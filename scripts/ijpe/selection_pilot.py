"""Validate and report the seven-scheduler IJPE selection pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy import stats

from casim.run import compose_scenario, sweep_overrides
from scripts.ijpe import OUTPUTS, SCENARIO
from scripts.ijpe.report import orders_of, runs


CASES = ("S2_full", "S4_full")
SEEDS = tuple(range(10))
SCHEDULERS = ("EDD", "EDDThenSPT", "EDDGiveUp", "SPT", "LPT", "FIFO", "ERD")
COMPONENTS = tuple(f"casim.pipelines.subproblems.scheduling.{name}Scheduler"
                   for name in SCHEDULERS)
PUSH_DECISIONS = ("replan_due", "replan_arrival", "rebalance")
LABELS = {
    "fixed_immediate": "Fixed EDD, immediate",
    "restricted_immediate": "Restricted selection, immediate",
    "expanded_immediate": "Expanded selection, immediate",
    "fixed_push": "Fixed EDD, replan + rebalance",
    "expanded_push": "Expanded selection, replan + rebalance",
}


def assignment_hash(orders: pd.DataFrame) -> str:
    pairs = sorted((int(order_id), -1 if pd.isna(picker) else int(picker))
                   for order_id, picker in orders.picker_id.items())
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def verify() -> None:
    files = SCENARIO / "decisions"
    for base, expanded, selected in (
            ("select_F0_mean", "select_F0_expanded", ("replan",)),
            ("submitted_rebalance", "submitted_rebalance_expanded", PUSH_DECISIONS)):
        old = OmegaConf.to_container(OmegaConf.load(files / f"{base}.yaml"))
        new = OmegaConf.to_container(OmegaConf.load(files / f"{expanded}.yaml"))
        assert old.keys() == new.keys()
        for decision in old:
            if decision in selected:
                original = old[decision]["solver"]["repo"]["components"]
                expanded_list = new[decision]["solver"]["repo"]["components"]
                expected = ([*original, *COMPONENTS[3:]] if base == "select_F0_mean"
                            else [*original, *COMPONENTS[1:]])
                assert expanded_list == expected, (expanded, decision)
                new[decision]["solver"]["repo"]["components"] = original
            assert old[decision] == new[decision], (expanded, decision)
        print(f"{expanded}: only {', '.join(selected)} gains scheduling candidates")
    sweep = sweep_overrides(compose_scenario(SCENARIO, ["sweep=selection_pilot"]))
    assert len(sweep) == 40
    assert len({name for name, _ in sweep}) == 40
    print("The sweep has exactly 40 unique runs")


def baseline(root: Path, output: Path) -> None:
    rows = []
    for case in CASES:
        for seed in SEEDS:
            path = root / f"scenario={case},seed={seed}"
            assert (path / "service.json").exists(), path
            orders = orders_of(path)
            rows.append({"scenario": case, "seed": seed, "method": "fixed_push",
                         "late_orders": int(orders.late.sum()),
                         "tardiness_min": float(orders.tard_min.sum()),
                         "order_count": len(orders),
                         "assignment_hash": assignment_hash(orders)})
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.chmod(0o700)
    pd.DataFrame(rows).to_csv(output / "push_baseline.csv", index=False)
    print(f"Read {len(rows)} existing fixed replan + rebalance runs")


def expanded() -> pd.DataFrame:
    frame = runs("selection_pilot")
    assert len(frame) == 40, len(frame)
    assert set(frame.scenario) == set(CASES)
    assert set(frame.policy) == {"immediate", "replan_rebalance"}
    assert set(frame.seed) == set(SEEDS)
    assert not frame.duplicated(["scenario", "policy", "seed"]).any()
    rows = []
    for run in frame.itertuples():
        orders = orders_of(run.path)
        log = json.loads((run.path / "decisions.json").read_text())
        selected = (("replan",) if run.policy == "immediate" else PUSH_DECISIONS)
        counts = {name: 0 for name in SCHEDULERS}
        solved = score_different = 0
        for decision in selected:
            components = log["pipeline_components"][decision]
            names = {index: next(c for c in classes if c.endswith("Scheduler"))
                     .removesuffix("Scheduler")
                     for index, classes in components.items()}
            assert tuple(names[str(i)] for i in range(7)) == SCHEDULERS
            for entry in log["decision_log"]:
                if entry["decision"] != decision or not entry["candidates"]:
                    continue
                assert len(entry["candidates"]) == 7
                scores = {c["pipeline"]: c["score"] for c in entry["candidates"]}
                best = min(scores, key=lambda name: (scores[name], int(name.split(":")[0])))
                assert entry["chosen_pipeline"] == best
                counts[names[best.split(":")[0]]] += 1
                solved += 1
                score_different += max(scores.values()) - min(scores.values()) > 1e-9
        rows.append({"scenario": run.scenario, "seed": int(run.seed),
                     "method": ("expanded_immediate" if run.policy == "immediate"
                                else "expanded_push"),
                     "late_orders": int(orders.late.sum()),
                     "tardiness_min": float(orders.tard_min.sum()),
                     "order_count": len(orders),
                     "assignment_hash": assignment_hash(orders),
                     "solved_decisions": solved,
                     "different_scores": score_different,
                     **{f"selected_{name}": count for name, count in counts.items()}})
    return pd.DataFrame(rows)


def compare(output: Path) -> None:
    rq2 = pd.read_csv(OUTPUTS / "report" / "selection" / "runs_select_common.csv")
    rq2 = rq2[(rq2.scenario.isin(CASES)) & rq2.seed.isin(SEEDS)
              & rq2.policy.isin(("edd_F0", "select_F0_mean"))]
    assert len(rq2) == 40
    assert rq2.groupby("scenario").input_hash.nunique().eq(1).all()
    assert rq2.groupby("scenario").config_hash.nunique().eq(1).all()
    prior = rq2.assign(method=rq2.policy.map({
        "edd_F0": "fixed_immediate", "select_F0_mean": "restricted_immediate"}))
    prior = prior.rename(columns={"late": "late_orders", "tard_min": "tardiness_min"})
    prior["assignment_hash"] = prior.run_dir.map(
        lambda path: assignment_hash(orders_of(OUTPUTS / path)))
    prior = prior[["scenario", "seed", "method", "late_orders", "tardiness_min",
                   "assignment_hash", "EDD", "EDDThenSPT", "EDDGiveUp"]].copy()
    prior["order_count"] = np.nan
    for name in SCHEDULERS:
        prior[f"selected_{name}"] = prior[name] if name in prior else 0
    prior["solved_decisions"] = prior[[f"selected_{name}" for name in SCHEDULERS]].sum(axis=1)
    prior["different_scores"] = np.nan
    prior = prior.drop(columns=["EDD", "EDDThenSPT", "EDDGiveUp"])
    push = pd.read_csv(output / "push_baseline.csv")
    assert len(push) == 20
    assert set(push.seed) == set(SEEDS)
    assert set(push.scenario) == set(CASES)
    new = expanded()
    results = pd.concat([prior, push, new], ignore_index=True)
    assert len(results) == 100
    assert (results.groupby(["scenario", "seed"]).size() == 5).all()
    order_counts = results.dropna(subset=["order_count"]).groupby(
        ["scenario", "seed"]).order_count.nunique()
    assert order_counts.eq(1).all()
    results = results.sort_values(["scenario", "seed", "method"])
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    output.chmod(0o700)
    results.drop(columns="assignment_hash").to_csv(output / "per_replication.csv", index=False)
    summary = results.groupby(["scenario", "method"])[["late_orders", "tardiness_min"]].mean()
    print(summary.to_string(), flush=True)

    paired = []
    for case in CASES:
        data = results[results.scenario == case].set_index(["method", "seed"])
        pairs = (("expanded_immediate", "fixed_immediate"),
                 ("expanded_immediate", "restricted_immediate"),
                 ("expanded_push", "fixed_push"))
        for first, second in pairs:
            a, b = data.loc[first].sort_index(), data.loc[second].sort_index()
            assert a.index.equals(b.index)
            for measure in ("late_orders", "tardiness_min"):
                difference = a[measure] - b[measure]
                difference = difference.where(difference.abs() > 1e-9, 0.0)
                mean = float(difference.mean())
                half = float(stats.t.ppf(0.975, 9) * difference.std(ddof=1)
                             / np.sqrt(10))
                paired.append({"scenario": case, "comparison": f"{first} - {second}",
                               "measure": measure, "mean": mean,
                               "ci95_low": mean - half, "ci95_high": mean + half})
        for measure in ("late_orders", "tardiness_min"):
            d = (data.loc["expanded_push", measure].sort_index()
                 - data.loc["fixed_push", measure].sort_index()
                 - data.loc["expanded_immediate", measure].sort_index()
                 + data.loc["fixed_immediate", measure].sort_index())
            d = d.where(d.abs() > 1e-9, 0.0)
            mean = float(d.mean())
            half = float(stats.t.ppf(0.975, 9) * d.std(ddof=1) / np.sqrt(10))
            paired.append({"scenario": case, "comparison": "policy interaction",
                           "measure": measure, "mean": mean,
                           "ci95_low": mean - half, "ci95_high": mean + half})
    print(pd.DataFrame(paired).to_string(index=False), flush=True)
    counts = new.groupby(["scenario", "method"])[
        [f"selected_{name}" for name in SCHEDULERS]
        + ["solved_decisions", "different_scores"]].sum()
    print(counts.to_string(), flush=True)
    for case in CASES:
        by = results[results.scenario == case].set_index(["method", "seed"])
        for first, second in (("expanded_immediate", "restricted_immediate"),
                              ("expanded_immediate", "fixed_immediate"),
                              ("expanded_push", "fixed_push")):
            a = by.loc[first, "assignment_hash"].sort_index()
            b = by.loc[second, "assignment_hash"].sort_index()
            print(f"{case}: same realized order-to-picker assignment, "
                  f"{first} vs {second}: {int((a == b).sum())}/10", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "baseline", "compare"))
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUTS / "selection_pilot_report")
    args = parser.parse_args()
    if args.action == "verify":
        verify()
    elif args.action == "baseline":
        if args.baseline_root is None:
            parser.error("baseline needs --baseline-root")
        baseline(args.baseline_root, args.output)
    else:
        compare(args.output)


if __name__ == "__main__":
    main()
