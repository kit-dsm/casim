"""Departure readiness per synthetic dispatch slot, from the order facts of the runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy import stats

from casim.run import compose_scenario


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def time_of(value, epoch: datetime) -> int:
    return int((datetime.fromisoformat(str(value)) - epoch).total_seconds())


def calendar_time(seconds: float) -> str:
    if not math.isfinite(seconds):
        return ""
    return (datetime(2026, 4, 11) + timedelta(seconds=seconds)).isoformat()


def case_definitions(scenario: Path) -> tuple[dict, int, int, list[str]]:
    sweep = OmegaConf.to_container(OmegaConf.load(scenario / "sweep/part2.yaml"),
                                   resolve=True)["scenario"]
    lists = pd.read_csv(scenario / "data/canonical/lists.csv")
    selected = {name: set(group.order_id.astype(int)) for name, group in
                lists.groupby("list")}
    cases = {}
    for case, overrides in sweep.items():
        cfg = compose_scenario(scenario, [f"{key}={value}" for key, value in
                                          (overrides or {}).items()])
        source = cfg.source
        epoch = datetime.fromisoformat(str(source.roster.days[0]))
        staging = int(source.due_dates.staging_minutes) * 60
        shift_end = str(source.roster.shift[1])
        rules = []
        for name, rule in source.disruptions.items():
            departure = time_of(rule.departure, epoch)
            if rule.type == "order_injection":
                ids = {int(rule.first_id) + i for i in range(int(rule.copies))}
            else:
                ids = selected[str(rule.orders["list"])]
            assert ids, (case, name)
            rules.append({"name": name, "departure_s": departure,
                          "event_s": time_of(rule.at, epoch), "ids": ids})
        assert len({i for rule in rules for i in rule["ids"]}) == sum(
            len(rule["ids"]) for rule in rules), case
        cases[case] = rules
    return cases, staging, int(shift_end[:2]) * 3600 + int(shift_end[3:]) * 60, list(sweep)


def group_results(run: dict, mode: str, outputs: Path, rules: list[dict],
                  staging: int, shift_end: int, exclude_ids: set[int] = frozenset()) -> list[dict]:
    path = outputs / run["run_dir"] / "facts/orders.csv"
    assert path.is_file(), path
    selected = {i: rule for rule in rules for i in rule["ids"]}
    target_departures = defaultdict(list)
    for rule in rules:
        target_departures[rule["departure_s"]].append(rule)
    cohorts = defaultdict(list)
    fact_affected = set()
    for order in read_csv(path):
        order_id = int(order["order_id"])
        if order["affected"] == "True":
            fact_affected.add(order_id)
        if order_id in exclude_ids:
            continue
        if order_id in selected:
            departure = selected[order_id]["departure_s"]
        else:
            assert order["due_date"], (path, order_id)
            departure = round(float(order["due_date"]) + staging)
        cohorts[departure].append(order)
    if rules:
        assert fact_affected == set(selected), (run["run_dir"],
                                                len(fact_affected), len(selected))
    result = []
    policy = run["policy"]
    seed = int(run["seed"])
    for departure, orders in sorted(cohorts.items()):
        day = (departure // 86400) * 86400
        day_end = day + 86400
        cutoff = departure - staging
        completions = [float(o["completion"]) if o["completion"] else math.nan
                       for o in orders]
        valid = [t for t in completions if math.isfinite(t)]
        same_day = [t for t in valid if t < day_end]
        missing = len(completions) - len(valid)
        next_day = len(valid) - len(same_day)
        censored = bool(missing or next_day)
        latest = math.inf if missing else max(valid)
        horizon = day + shift_end
        eligible = cutoff <= horizon
        matched_rules = target_departures.get(departure, [])
        affected = sum(int(o["order_id"]) in selected for o in orders)
        if matched_rules:
            assert affected, (run["run_dir"], matched_rules)
        result.append({
            "dataset": mode, "scenario": run["scenario"],
            "volume": run.get("volume", ""), "policy": policy, "seed": seed,
            "group_type": "affected" if matched_rules else "unaffected",
            "event": "+".join(rule["name"] for rule in matched_rules),
            "departure_s": departure, "readiness_cutoff_s": cutoff,
            "scheduled_departure_iso": calendar_time(departure),
            "picking_deadline_iso": calendar_time(cutoff),
            "required_orders": len(orders), "disruption_selected_orders": affected,
            "_membership_digest": hashlib.sha256(",".join(sorted(
                o["order_id"] for o in orders)).encode()).hexdigest(),
            "selected_completed_before_event": sum(
                int(o["order_id"]) in selected and bool(o["completion"])
                and float(o["completion"]) <= selected[int(o["order_id"])]["event_s"]
                for o in orders),
            "latest_sim_completion_s": max(valid) if valid else math.nan,
            "latest_due_day_completion_s": max(same_day) if same_day else math.nan,
            "latest_sim_completion_iso": calendar_time(max(valid)) if valid else "",
            "latest_due_day_completion_iso": (
                calendar_time(max(same_day)) if same_day else ""),
            "missing_completion_orders": missing, "next_day_completion_orders": next_day,
            "completed_by_shift_end": sum(t <= horizon for t in valid),
            "completed_by_dispatch": sum(t <= departure for t in valid),
            "completion_status": ("unobserved" if missing else "next_day"
                                  if next_day else "same_day"),
            "readiness_eligible": int(eligible),
            "bounded_readiness_delay_min": (
                max(0.0, (min(latest, horizon) - cutoff) / 60)
                if eligible else math.nan),
            "exact_same_day_delay_min": (
                math.nan if censored else max(0.0, (latest - cutoff) / 60)),
            "on_time": int(latest <= cutoff) if eligible else math.nan,
            "shift_end_s": horizon,
            "shift_end_iso": calendar_time(horizon),
        })
    assert all(any(row["departure_s"] == rule["departure_s"]
                   and row["group_type"] == "affected" for row in result)
               for rule in rules)
    return result


def interval(differences: pd.Series) -> tuple[int, float, float, float]:
    values = differences.dropna().astype(float)
    n = len(values)
    if not n:
        return 0, math.nan, math.nan, math.nan
    mean = float(values.mean())
    if n < 2:
        return n, mean, math.nan, math.nan
    half = float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))
    return n, mean, mean - half, mean + half


def summaries(frame: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # One value per replication and event; unaffected slots are averaged within a run.
    frame = frame[frame.readiness_eligible.eq(1)].copy()
    keys = ["scenario", "volume", "policy", "seed", "group_type", "event"]
    by_seed = frame.groupby(keys, dropna=False).agg(
        groups=("on_time", "size"),
        complete_same_day_groups=("exact_same_day_delay_min", "count"),
        mean_bounded_delay_min=("bounded_readiness_delay_min", "mean"),
        mean_exact_same_day_delay_min=("exact_same_day_delay_min", "mean"),
        on_time_proportion=("on_time", "mean"),
        censored_groups=("completion_status", lambda x: int((x != "same_day").sum()))
    ).reset_index()
    summary = by_seed.groupby(["scenario", "volume", "policy", "group_type", "event"],
                              dropna=False).agg(
        replications=("seed", "nunique"), groups=("groups", "sum"),
        complete_same_day_groups=("complete_same_day_groups", "sum"),
        censored_groups=("censored_groups", "sum"),
        mean_bounded_readiness_delay_min=("mean_bounded_delay_min", "mean"),
        mean_exact_same_day_delay_min=("mean_exact_same_day_delay_min", "mean"),
        on_time_departure_proportion=("on_time_proportion", "mean")
    ).reset_index()
    reference = "EDD" if mode == "rq1" else "algo_edd"
    paired = []
    for (scenario, volume, kind, event), group in by_seed.groupby(
            ["scenario", "volume", "group_type", "event"], dropna=False):
        ref = group[group.policy == reference].set_index("seed")
        assert len(ref) == 50, (scenario, volume, kind, event)
        for policy, mine in group.groupby("policy"):
            mine = mine.set_index("seed")
            assert mine.index.equals(ref.index) or set(mine.index) == set(ref.index)
            for metric in ("mean_bounded_delay_min", "on_time_proportion",
                           "mean_exact_same_day_delay_min"):
                n, mean, low, high = interval(mine[metric].sort_index()
                                               - ref[metric].sort_index())
                paired.append({"scenario": scenario, "volume": volume,
                               "group_type": kind, "event": event,
                               "policy": policy, "reference": reference,
                               "measure": metric, "paired_n": n,
                               "mean_difference": mean, "ci95_low": low,
                               "ci95_high": high})
    return by_seed, summary, pd.DataFrame(paired)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rq1", "rq2"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scenario = Path.cwd() / "scenarios/ijpe"
    cases, staging, shift_end, names = case_definitions(scenario)
    index = read_csv(args.runs)
    if args.mode == "rq1":
        assert len(index) == 3300
        for run in index:
            if run["volume"] == "full" and not run["scenario"].endswith("_full"):
                run["scenario"] += "_full"
            if run["scenario"] == "base":
                run["volume"] = ""
    else:
        assert len(index) == 2200
        for run in index:
            run["volume"] = run["volume"] or ""
    assert set(r["scenario"] for r in index) == set(names)
    results = []
    collateral = []
    bases = {(r["policy"], r["seed"]): r for r in index if r["scenario"] == "base"}
    assert len(bases) == (300 if args.mode == "rq1" else 200)
    for i, run in enumerate(index, 1):
        rules = cases[run["scenario"]]
        groups = group_results(run, args.mode, args.outputs, rules, staging, shift_end)
        results.extend(groups)
        if rules:
            excluded = {order_id for rule in rules for order_id in rule["ids"]}
            base = bases[run["policy"], run["seed"]]
            ordinary = group_results(run, args.mode, args.outputs, [], staging,
                                     shift_end, excluded)
            reference = group_results(base, args.mode, args.outputs, [], staging,
                                      shift_end, excluded)
            lookup = {group["departure_s"]: group for group in reference}
            targets = {rule["departure_s"] for rule in rules}
            for group in ordinary:
                if not group["readiness_eligible"]:
                    continue
                before = lookup[group["departure_s"]]
                assert group["required_orders"] == before["required_orders"], (
                    run["run_dir"], group["departure_s"], group["required_orders"],
                    before["required_orders"])
                assert group["_membership_digest"] == before["_membership_digest"]
                after_delay = group["bounded_readiness_delay_min"]
                before_delay = before["bounded_readiness_delay_min"]
                collateral.append({
                    "dataset": args.mode, "scenario": run["scenario"],
                    "volume": run["volume"], "policy": run["policy"],
                    "seed": run["seed"], "departure_s": group["departure_s"],
                    "group_scope": ("ordinary_in_target_slot" if group["departure_s"]
                                    in targets else "unaffected_slot"),
                    "required_orders": group["required_orders"],
                    "run_bounded_delay_min": after_delay,
                    "base_bounded_delay_min": before_delay,
                    "delta_bounded_delay_min": after_delay - before_delay,
                    "run_on_time": group["on_time"],
                    "base_on_time": before["on_time"],
                    "delta_on_time": group["on_time"] - before["on_time"],
                    "run_completion_status": group["completion_status"],
                    "base_completion_status": before["completion_status"]})
        if i % 500 == 0:
            print(f"Read {i}/{len(index)} completed runs", flush=True)
    frame = pd.DataFrame(results)
    assert frame.groupby(["scenario", "policy", "seed"]).ngroups == len(index)
    assert frame.groupby(["scenario", "seed", "departure_s"])[
        "_membership_digest"].nunique().eq(1).all()
    base_columns = ["policy", "seed", "departure_s", "required_orders",
                    "_membership_digest", "bounded_readiness_delay_min",
                    "on_time", "completion_status"]
    baseline = frame[frame.scenario.eq("base")][base_columns].rename(columns={
        "required_orders": "base_required_orders",
        "_membership_digest": "base_membership_digest",
        "bounded_readiness_delay_min": "base_bounded_readiness_delay_min",
        "on_time": "base_on_time",
        "completion_status": "base_completion_status"})
    assert not baseline.duplicated(["policy", "seed", "departure_s"]).any()
    frame = frame.merge(baseline, on=["policy", "seed", "departure_s"], how="left",
                        validate="many_to_one")
    frame["base_membership_matches"] = (
        frame["_membership_digest"] == frame["base_membership_digest"])
    frame["delta_vs_base_bounded_delay_min"] = (
        frame["bounded_readiness_delay_min"]
        - frame["base_bounded_readiness_delay_min"])
    frame["delta_vs_base_on_time"] = frame["on_time"] - frame["base_on_time"]
    by_seed, summary, paired = summaries(frame, args.mode)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=["_membership_digest", "base_membership_digest"]).to_csv(
        args.out / "departure_groups_by_replication.csv", index=False)
    by_seed.to_csv(args.out / "replication_summary.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    paired.to_csv(args.out / "paired_95ci.csv", index=False)
    eligible = frame[frame.readiness_eligible.eq(1)].copy()
    eligible["not_ready"] = 1 - eligible["on_time"]
    eligible["affected_not_ready"] = eligible["not_ready"] * eligible.group_type.eq(
        "affected")
    weekly = eligible.groupby(["scenario", "volume", "policy", "seed"]).agg(
        groups=("not_ready", "size"), groups_not_ready=("not_ready", "sum"),
        affected_groups_not_ready=("affected_not_ready", "sum")
    ).reset_index()
    weekly["unaffected_groups_not_ready"] = (
        weekly.groups_not_ready - weekly.affected_groups_not_ready)
    weekly.to_csv(args.out / "weekly_not_ready_by_replication.csv", index=False)
    weekly.groupby(["scenario", "volume", "policy"])[[
        "groups_not_ready", "affected_groups_not_ready",
        "unaffected_groups_not_ready"]].mean().reset_index().to_csv(
            args.out / "weekly_not_ready_summary.csv", index=False)
    reference = "EDD" if args.mode == "rq1" else "algo_edd"
    weekly_pairs = []
    for (case, volume), group in weekly.groupby(["scenario", "volume"]):
        baseline = group[group.policy == reference].set_index("seed")
        for policy, mine in group.groupby("policy"):
            mine = mine.set_index("seed")
            for metric in ("groups_not_ready", "affected_groups_not_ready",
                           "unaffected_groups_not_ready"):
                n, mean, low, high = interval(mine[metric].sort_index()
                                               - baseline[metric].sort_index())
                weekly_pairs.append({"scenario": case, "volume": volume,
                                     "policy": policy, "reference": reference,
                                     "measure": metric, "paired_n": n,
                                     "mean_difference": mean, "ci95_low": low,
                                     "ci95_high": high})
    pd.DataFrame(weekly_pairs).to_csv(args.out / "weekly_not_ready_paired_95ci.csv",
                                      index=False)
    if collateral:
        paired_groups = pd.DataFrame(collateral)
        paired_groups.to_csv(args.out / "unaffected_vs_base_by_replication.csv",
                             index=False)
        by_rep = paired_groups.groupby([
            "scenario", "volume", "policy", "seed", "group_scope"]).agg(
            groups=("departure_s", "size"),
            paired_delay_groups=("delta_bounded_delay_min", "count"),
            mean_delta_delay_min=("delta_bounded_delay_min", "mean"),
            mean_delta_on_time=("delta_on_time", "mean")
        ).reset_index()
        by_rep.to_csv(args.out / "unaffected_vs_base_replication_summary.csv", index=False)
        comparisons = []
        for (case, volume, policy, scope), group in by_rep.groupby(
                ["scenario", "volume", "policy", "group_scope"]):
            assert len(group) == 50
            for metric in ("mean_delta_delay_min", "mean_delta_on_time"):
                n, mean, low, high = interval(group[metric])
                comparisons.append({"scenario": case, "volume": volume,
                                    "policy": policy, "group_scope": scope,
                                    "measure": metric,
                                    "paired_n": n, "mean_difference": mean,
                                    "ci95_low": low, "ci95_high": high,
                                    "groups": int(group["groups"].sum()),
                                    "paired_delay_groups": int(
                                        group["paired_delay_groups"].sum())})
        pd.DataFrame(comparisons).to_csv(
            args.out / "unaffected_vs_base_95ci.csv", index=False)
    print(f"{args.mode}: {len(index)} runs, {len(frame)} group rows, "
          f"{len(summary)} summary rows, {len(paired)} paired rows", flush=True)


if __name__ == "__main__":
    main()
