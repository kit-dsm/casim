"""Scheduling selection by simulation at the S2 and S4 disruption decisions.

Stage A compares the original future of each fixed scheduling pipeline. Its
checkpoint is a pending decision, so every continuation applies that decision
through the normal decision engine and commitment path.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from casim.checkpoint import load, save
from casim.decision_engine.decision_engine import candidate_order
from casim.run import apply_decision, compose_scenario, prepare
from scripts.ijpe import SCENARIO
from scripts.ijpe.report import DAY, SHIFT_END_H, shift_bounded


CASES = {
    "S2_full": ("S2_full", "2026-04-16 09:30", "TruckDisruption"),
    "S4_full": ("S4_due_thursday_full", "2026-04-15 06:30", "OrderArrival"),
}
SCHEDULERS = {
    "EDD": "EDDScheduler",
    "EDD-SPT": "EDDThenSPTScheduler",
    "Give-up": "EDDGiveUpScheduler",
}
SEEDS = tuple(range(10))


def config(case: str, seed: int, decisions: str, output: Path):
    variant = CASES[case][0]
    return compose_scenario(SCENARIO, [
        f"variants={variant}", f"decisions={decisions}",
        "data_card.objective=tardiness", f"source.times.seed={seed}",
        "+source.times.belief=non_picking/week.json",
    ], output)


def identities(engine) -> dict[str, int]:
    components = engine.solver_map["replan"].components()
    assert len(components) == len(SCHEDULERS)
    found = {}
    for label, scheduler in SCHEDULERS.items():
        indices = [int(index) for index, classes in components.items()
                   if scheduler in classes]
        assert len(indices) == 1, (label, components)
        found[label] = indices[0]
    assert len(set(found.values())) == 3
    return found


def checkpoint(case: str, seed: int, root: Path) -> tuple[Path, float, set[int]]:
    path = root / "checkpoints" / case / f"seed={seed}.pkl"
    cfg = config(case, seed, "algo_selection", root / "cache" / case / str(seed))
    prepared = prepare(cfg)
    prepared.reset()
    sim, engine = prepared.sim, prepared.engine
    edd = identities(engine)["EDD"]
    target = prepared.source.at(CASES[case][1])
    batch_at_target = False
    while True:
        done, snapshot = sim.run()
        assert not done, f"{case} seed {seed}: no disruption decision"
        context = snapshot.dynamic_warehouse_info.context
        now = sim.state.current_time
        if now == target and context.decision == "batch":
            batch_at_target = True
        if now >= target and context.decision == "replan":
            assert now == target, (case, now, target)
            assert CASES[case][2] in context.cause, context
            assert context.solve, context
            if case == "S4_full":
                assert batch_at_target, "S4 batch must precede replan"
            assert sim.state.truth is not None
            population = {order.order_id for order in sim.state.order_manager.known_orders()
                          if int(order.due_date // DAY) == int(target // DAY)
                          and order.due_date <= int(target // DAY) * DAY + SHIFT_END_H * 3600}
            assert population
            save(path, prepared, snapshot)
            return path, target, population
        assert now <= target, (case, now, target)
        action = edd if context.decision == "replan" and context.solve else None
        result = engine.on_trigger(snapshot, action=action)
        if action is not None:
            assert candidate_order(result.solver_name)[0] == action
        apply_decision(sim, engine, result, snapshot)


def outcome(prepared, population: set[int], target: float) -> tuple[float, int]:
    orders = pd.DataFrame(prepared.facts.orders(prepared.sim)).set_index("order_id")
    assert population <= set(orders.index)
    frame = shift_bounded(orders.loc[sorted(population)].copy())
    assert frame["in_shift"].all()
    assert (np.floor(frame["due_date"] / DAY) == np.floor(target / DAY)).all()
    return float(frame["tard_min"].sum()), int(frame["late"].sum())


def continue_original(path: Path, case: str, label: str, population: set[int],
                      target: float):
    prepared, snapshot = load(path, SCENARIO)
    sim, engine = prepared.sim, prepared.engine
    identity = identities(engine)[label]
    first_score = None
    horizon = int(target // DAY) * DAY + SHIFT_END_H * 3600
    while True:
        if snapshot is None:
            done, snapshot = sim.run()
            if done:
                break
        if sim.state.current_time > horizon:
            break
        context = snapshot.dynamic_warehouse_info.context
        action = identity if context.decision == "replan" and context.solve else None
        result = engine.on_trigger(snapshot, action=action)
        if action is not None:
            assert candidate_order(result.solver_name)[0] == identity
            if first_score is None:
                assert sim.state.current_time == target
                first_score = dict(result.candidate_scores)
        apply_decision(sim, engine, result, snapshot)
        snapshot = None
    assert first_score is not None
    score_name = next(name for name in first_score
                      if candidate_order(name)[0] == identity)
    assert first_score[score_name] is not None
    tard, late = outcome(prepared, population, target)
    return float(first_score[score_name]), tard, late


def stage_a(root: Path, cases: tuple[str, ...], seeds: tuple[int, ...]) -> None:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root.chmod(0o700)
    output = root / "candidates.csv"
    existing = []
    if output.exists():
        with output.open(newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    seen = {(row["scenario"], int(row["seed"]), row["candidate_algorithm"])
            for row in existing}
    rows = existing
    for case in cases:
        for seed in seeds:
            if all((case, seed, label) in seen for label in SCHEDULERS):
                continue
            path, target, population = checkpoint(case, seed, root)
            for label in SCHEDULERS:
                if (case, seed, label) in seen:
                    continue
                planned, realized, late = continue_original(
                    path, case, label, population, target)
                rows.append({"scenario": case, "seed": seed,
                             "candidate_algorithm": label,
                             "planned_cumulative_tardiness_s": planned,
                             "realized_cumulative_tardiness_min": realized,
                             "realized_late_orders": late,
                             "deterministic_simulated_tardiness_min": "",
                             "mean_stochastic_simulated_tardiness_min": ""})
                with output.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                output.chmod(0o600)
                print(f"{case} seed={seed} {label}: {realized:.3f} min, "
                      f"{late} late", flush=True)


def verify_existing(root: Path) -> None:
    """Compare the pilot checkpoint and EDD outcome with stored controlled EDD runs."""
    results = pd.read_csv(root / "candidates.csv")
    for case in CASES:
        path = root / "checkpoints" / case / "seed=0.pkl"
        prepared, snapshot = load(path, SCENARIO)
        target = prepared.sim.state.current_time
        context = snapshot.dynamic_warehouse_info.context
        assert context.decision == "replan" and context.solve
        assert CASES[case][2] in context.cause
        assert set(identities(prepared.engine)) == set(SCHEDULERS)
        fixed = (SCENARIO / "outputs" / "select_common" /
                 f"scenario={case},decisions=algo_edd,seed=0")
        assert fixed.exists(), fixed
        observed = pd.DataFrame(prepared.facts.picks)
        reference = pd.read_csv(fixed / "facts" / "picks.csv")
        reference = reference[reference.pick_end <= target]
        assert list(observed.columns) == list(reference.columns)
        assert len(observed) == len(reference), (case, len(observed), len(reference))
        for column in observed:
            a, b = observed[column].to_numpy(), reference[column].to_numpy()
            if pd.api.types.is_numeric_dtype(observed[column]):
                assert np.allclose(a, b, atol=1e-6), (case, column)
            else:
                assert np.array_equal(a, b), (case, column)
        due_day = int(target // DAY)
        full = shift_bounded(pd.read_csv(fixed / "facts" / "orders.csv"))
        full = full[(np.floor(full.due_date / DAY) == due_day) & full.in_shift]
        pilot = results[(results.scenario == case) & (results.seed == 0)
                        & (results.candidate_algorithm == "EDD")].iloc[0]
        assert abs(full.tard_min.sum() - pilot.realized_cumulative_tardiness_min) < 1e-6
        assert int(full.late.sum()) == int(pilot.realized_late_orders)
        print(f"{case}: fixed EDD pre-disruption picks and restored outcome equal", flush=True)


def summarize(root: Path) -> None:
    parts = (root.parent / f"rq3_part{i}" / "candidates.csv" for i in (1, 2, 3))
    paths = [root / "candidates.csv", *(path for path in parts if path.exists())]
    candidates = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    key = ["scenario", "seed", "candidate_algorithm"]
    repeated = candidates[candidates.duplicated(key, keep=False)]
    if len(repeated):
        assert (repeated.groupby(key).nunique(dropna=False) <= 1).all().all()
        candidates = candidates.drop_duplicates(key)
    assert len(candidates) == 60, len(candidates)
    assert set(candidates.scenario) == set(CASES)
    assert set(candidates.seed) == set(SEEDS)
    assert (candidates.groupby(["scenario", "seed"]).size() == 3).all()
    candidates = candidates.sort_values(key)
    candidates.to_csv(root / "candidates.csv", index=False)
    methods = []
    for (case, seed), group in candidates.groupby(["scenario", "seed"]):
        group = group.set_index("candidate_algorithm").loc[list(SCHEDULERS)]
        hindsight = group.realized_cumulative_tardiness_min.min()
        choices = {
            "Fixed EDD": "EDD",
            "Plan-based selection": group.planned_cumulative_tardiness_s.idxmin(),
            "Hindsight selection": group.realized_cumulative_tardiness_min.idxmin(),
        }
        for method, label in choices.items():
            selected = group.loc[label]
            methods.append({"scenario": case, "seed": seed, "method": method,
                            "selected_algorithm": label,
                            "realized_tardiness_min": selected.realized_cumulative_tardiness_min,
                            "realized_late_orders": selected.realized_late_orders,
                            "hindsight_regret_min":
                                selected.realized_cumulative_tardiness_min - hindsight})
    choices = pd.DataFrame(methods)
    summary = choices.groupby(["scenario", "method"], as_index=False).agg(
        mean_realized_tardiness_min=("realized_tardiness_min", "mean"),
        mean_late_orders=("realized_late_orders", "mean"),
        mean_hindsight_regret_min=("hindsight_regret_min", "mean"))
    paired = []
    for case in CASES:
        group = choices[choices.scenario == case]
        pivot = group.pivot(index="seed", columns="method", values="realized_tardiness_min")
        for method in ("Fixed EDD", "Hindsight selection"):
            differences = pivot[method] - pivot["Plan-based selection"]
            mean = float(differences.mean())
            half = float(stats.t.ppf(0.975, len(differences) - 1)
                         * differences.std(ddof=1) / np.sqrt(len(differences)))
            paired.append({"scenario": case, "method_minus_plan": method,
                           "mean_difference_min": mean, "ci95_low_min": mean - half,
                           "ci95_high_min": mean + half})
    summary.to_csv(root / "summary_stage_a.csv", index=False)
    pd.DataFrame(paired).to_csv(root / "paired_stage_a.csv", index=False)
    choices.to_csv(root / "selected_stage_a.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(pd.DataFrame(paired).to_string(index=False), flush=True)
    print(choices.groupby(["scenario", "method", "selected_algorithm"]).size(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SCENARIO / "outputs" / "rq3")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    assert set(args.seeds) <= set(SEEDS)
    if args.verify_existing:
        verify_existing(args.output)
        return
    if args.summarize:
        summarize(args.output)
        return
    stage_a(args.output, tuple(args.cases), tuple(args.seeds))


if __name__ == "__main__":
    main()
