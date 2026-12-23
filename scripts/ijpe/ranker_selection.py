"""Algorithm selection on the IJPE case: sweep ``select_common`` and the other selection sweeps.

Per case and policy: late orders and minutes late over the week (shift-bounded, as in
sweep part2), late affected orders, and for a selection how often each candidate was chosen at
the pull decision ("replan") and how often the candidates' scores differed. Each policy is
paired with every fixed policy of the same case and seed (EDD pull ``edd_pull``, EDD-SPT pull
``edd_spt``, give-up pull ``algo_giveup`` where it ran); sweep ``rolling_f0_check`` shows that
the selection's own EDD pull (``algo_edd``) gives the same runs as ``edd_pull``.

Tables, written to ``outputs/report/selection/`` (suffix: the sweeps when given):

- ``runs``: one row per run, the measures below and the decision statistics of the run;
- ``paired``: per case, pair of policies and measure, the mean difference over the paired
  seeds, its 95 % t interval, and the seeds where the first policy has less, as much, more;
- ``decisions``: per case, the selection's pull decisions pooled over the seeds: candidates
  evaluated, ties, the candidate chosen and the candidates scored best, the score gap of
  EDD to the best candidate where they differ, and the time of a decision;
- ``decision_log`` (csv.gz): every decision of every selection run, with its triggers,
  whether a solver ran, each candidate's score, the candidate chosen and the solve time;
- ``phases``: per case, the selection's assignment decisions that solved, before and after
  each disruption (times from the resolved scenario): how often each candidate was chosen
  and how often all scores were equal.

``runs`` carries per run the case, volume, manuscript name, seed, the configuration and
input hashes (``selection_configs``), the code state (hash of the source and scenario files
the run used), the run folder and the trace digest.

A candidate's score is the tardiness of its plan as planned with the belief's mean times,
in seconds; equal scores go to EDD, the first listed candidate.

    python -m scripts.ijpe.ranker_selection [sweep,sweep]   (e.g. select_nogaps)
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy import stats

from scripts.ijpe import OUTPUTS, SCENARIO
from scripts.ijpe.report import (SHIFT_END_H, at, orders_of, runs, source_config,
                                 sweep)

SWEEPS = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("select_common",)
SUFFIX = "" if len(sys.argv) <= 1 else "_" + "_".join(SWEEPS)
TABLES = OUTPUTS / "report" / "selection"
SHORT = {"tardiness": "tard", "late_orders_then_tardiness": "late>tard"}
CANDIDATES = ("EDD", "EDDThenSPT", "EDDGiveUp")
FIXED = ("algo_edd", "algo_edd_spt", "algo_giveup", "edd_pull", "edd_spt")
MANUSCRIPT = {"algo_edd": "Fixed EDD", "algo_edd_spt": "Fixed EDD-SPT", "algo_giveup": "Fixed Give-up",
              "algo_selection": "Dynamic selection", "edd_pull": "EDD pull (idle pickers only)",
              "edd_spt": "EDD-SPT pull (idle pickers only)"}
PULL = ("replan", "ORSP")
MEASURES = ("late", "tard_min", "aff_late", "aff_tard_min", "handed_over", "open_late")
DAY = 86400.0


def decisions_of(out) -> pd.DataFrame:
    """The pull decisions of a run ("replan"; "ORSP" in ``edd_pull`` and ``edd_spt``): per decision
    the candidates' scores (seconds of planned tardiness, by candidate), the candidate chosen
    and the solver's time."""
    data = json.loads((out / "decisions.json").read_text())
    pull = next((name for name in PULL if name in data.get("pipeline_components", {})), "")
    components = data["pipeline_components"].get(pull, {}) if pull else {}
    scheduler = {index: next((c for c in names if c.endswith("Scheduler")), "")
                 .removesuffix("Scheduler") for index, names in components.items()}
    rows = []
    for entry in data["decision_log"]:
        if entry["decision"] != pull or not entry["candidates"]:
            continue        # a decision that did not solve (nothing to plan) has no candidates
        row = {"time": entry["time"], "solve_s": entry["solve_seconds"],
               "chosen": scheduler.get(str(entry["chosen_pipeline"]).split(":")[0], ""),
               "n_candidates": len(entry["candidates"])}
        for candidate in entry["candidates"]:
            row[scheduler.get(candidate["pipeline"].split(":")[0], "")] = candidate["score"]
        rows.append(row)
    return pd.DataFrame(rows, columns=["time", "solve_s", "chosen", "n_candidates"]
                        if not rows else None)


def decision_measures(log: pd.DataFrame) -> dict:
    result = {"pulls": len(log), "solve_s": float(log["solve_s"].sum()),
              "solve_ms_mean": 1e3 * float(log["solve_s"].mean()) if len(log) else 0.0}
    for name in CANDIDATES:
        result[name] = int((log["chosen"] == name).sum())
    scored = [c for c in CANDIDATES if c in log]
    if len(scored) > 1:
        values = log[scored].to_numpy(dtype=float)
        result["scores_differ"] = int((np.nanmax(values, 1) - np.nanmin(values, 1) > 1e-9).sum())
    else:
        result["scores_differ"] = 0
    return result


def measures(row) -> tuple[dict, pd.DataFrame]:
    o = orders_of(row.path)
    affected = o[o["affected"]]
    log = decisions_of(row.path)
    data = json.loads((row.path / "decisions.json").read_text())
    trace = json.loads((row.path / "trace.json").read_text())
    return ({"late": int(o["late"].sum()), "tard_min": float(o["tard_min"].sum()),
             "affected": len(affected),
             "aff_on_time": float((~affected["late"]).mean()) if len(affected) else np.nan,
             "aff_late": int(affected["late"].sum()),
             "aff_tard_min": float(affected["tard_min"].sum()),
             "handed_over": int(o["handed_over"].sum()), "open_late": int(o["open_late"].sum()),
             **decision_measures(log),
             "decision_s_all": float(data["solve_seconds"] + data["conversion_seconds"]
                                     + data["apply_seconds"]),
             "trace_digest": trace["trace_digest"], "event_count": trace["event_count"]}, log)


def code_state() -> str:
    """Hash of the source and scenario files a run reads (line endings normalized)."""
    root = SCENARIO.parents[1]
    files = sorted([*root.glob("src/casim/**/*.py"), SCENARIO / "source.py",
                    SCENARIO / "scenario.yaml",
                    *[p for group in ("decisions", "variants", "data_card", "cosy_repo")
                      for p in (SCENARIO / group).rglob("*") if p.is_file()]])
    blob = b"".join(p.relative_to(root).as_posix().encode() + b"\0"
                    + p.read_bytes().replace(b"\r\n", b"\n") for p in files)
    return hashlib.sha256(blob).hexdigest()[:16]


def full_log(out, scenario: str, seed: int) -> pd.DataFrame:
    """Every decision of a run: time, decision, triggers, whether a solver ran, the
    candidates' components and scores, the candidate chosen, and the times."""
    data = json.loads((out / "decisions.json").read_text())
    names = {decision: {index: next((c for c in components if c.endswith("Scheduler")), "")
                        .removesuffix("Scheduler") for index, components in pipes.items()}
             for decision, pipes in data["pipeline_components"].items()}
    rows = []
    for entry in data["decision_log"]:
        scheduler = names.get(entry["decision"], {})
        row = {"case": scenario, "seed": seed, "time": entry["time"],
               "decision": entry["decision"], "triggers": "+".join(entry["trigger"]),
               "reconsider": "+".join(entry.get("reconsider") or []),
               "solver_invoked": bool(entry["candidates"]),
               "candidates": " ".join(scheduler.get(c["pipeline"].split(":")[0], "?")
                                      for c in entry["candidates"]),
               "n_candidates": len(entry["candidates"]),
               "chosen": scheduler.get(str(entry["chosen_pipeline"]).split(":")[0], "")
               if entry["candidates"] else "",
               "solve_s": entry["solve_seconds"],
               "conversion_s": entry.get("conversion_seconds", np.nan),
               "apply_s": entry.get("apply_seconds", np.nan)}
        for c in entry["candidates"]:
            row["score_" + scheduler.get(c["pipeline"].split(":")[0], "?")] = c["score"]
        rows.append(row)
    return pd.DataFrame(rows)


def clock(t: float) -> str:
    return (pd.Timestamp(source_config().roster.days[0]) + pd.Timedelta(seconds=t)) \
        .strftime("%a %H:%M")


def boundaries(case: dict) -> list[tuple[str, float, float]]:
    """Non-overlapping phases of a case: before the first disruption, from each disruption
    to the shift end of its day, and between these; the undisrupted week is one phase."""
    events = sorted(at(rule.at) for rule in source_config(case).disruptions.values())
    cuts = sorted({t for e in events for t in (e, np.floor(e / DAY) * DAY + SHIFT_END_H * 3600)})
    edges = [-np.inf, *cuts, np.inf]
    phases = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        label = ("before first disruption" if lo == -np.inf and events else
                 "whole week" if not events else
                 f"{clock(lo)} to {clock(hi) if hi < np.inf else 'end of week'}")
        phases.append((label, lo, hi))
    return phases


def phase_table(logs: dict, sweep_name: str) -> pd.DataFrame:
    """Per case and phase: the selection's assignment decisions that solved (decision
    ``replan``; not preparation or shift start; a decision whose conditions fail is not
    logged), the candidate chosen, and the decisions whose candidate scores were all equal."""
    cases = sweep(sweep_name)["scenario"]
    rows = []
    for (scenario, policy), frames in logs.items():
        log = pd.concat(frames, ignore_index=True)
        log = log[(log["decision"] == "replan") & log["solver_invoked"]]
        scored = [c for c in ("score_EDD", "score_EDDThenSPT", "score_EDDGiveUp") if c in log]
        values = log[scored].to_numpy(dtype=float)
        equal = np.nanmax(values, 1) - np.nanmin(values, 1) <= 1e-9
        for label, lo, hi in boundaries(cases[scenario] or {}):
            inside = ((log["time"] >= lo) & (log["time"] < hi)).to_numpy()
            n = int(inside.sum())
            row = {"case": scenario, "policy": policy, "phase": label,
                   "from_s": lo, "to_s": hi, "seeds": len(frames), "decisions": n,
                   "all_scores_equal": int(equal[inside].sum()),
                   "share_all_equal": equal[inside].mean() if n else np.nan}
            for name in CANDIDATES:
                k = int((log["chosen"][inside] == name).sum())
                row[f"chosen_{name}"] = k
                row[f"share_{name}"] = k / n if n else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def paired(table: pd.DataFrame) -> pd.DataFrame:
    """Every policy against every fixed policy of the same case, paired by seed."""
    rows = []
    policies = table["policy"].unique()
    for scenario, group in table.groupby("scenario"):
        by = group.set_index(["policy", "seed"])
        for first in policies:
            for second in FIXED:
                if first == second or first not in by.index.get_level_values(0) \
                        or second not in by.index.get_level_values(0):
                    continue
                if first in FIXED and FIXED.index(first) < FIXED.index(second):
                    continue        # each pair of fixed policies once
                a, b = by.loc[first], by.loc[second]
                seeds = a.index.intersection(b.index)
                for measure in MEASURES:
                    d = (a.loc[seeds, measure] - b.loc[seeds, measure]).to_numpy(dtype=float)
                    n, mean = len(d), float(d.mean())
                    half = (float(stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
                            if n > 1 else np.nan)
                    rows.append({"scenario": scenario, "policy": first, "against": second,
                                 "measure": measure, "seeds": n, "mean_first": a.loc[seeds,
                                 measure].mean(), "mean_against": b.loc[seeds, measure].mean(),
                                 "diff": mean, "ci_low": mean - half, "ci_high": mean + half,
                                 "first_less": int((d < -1e-9).sum()),
                                 "equal": int((np.abs(d) <= 1e-9).sum()),
                                 "first_more": int((d > 1e-9).sum())})
    return pd.DataFrame(rows)


def pooled_decisions(logs: dict) -> pd.DataFrame:
    """Per (scenario, policy) of a selection: its pull decisions pooled over the seeds."""
    rows = []
    for (scenario, policy), frames in logs.items():
        log = pd.concat(frames, ignore_index=True)
        scored = [c for c in CANDIDATES if c in log]
        values = log[scored].to_numpy(dtype=float)
        best = np.nanmin(values, 1)
        differ = np.nanmax(values, 1) - best > 1e-9
        gap_min = (log["EDD"].to_numpy(dtype=float) - best)[differ] / 60
        row = {"scenario": scenario, "policy": policy, "decisions": len(log),
               "candidates_min": int(log["n_candidates"].min()),
               "candidates_max": int(log["n_candidates"].max()),
               "all_equal": int((~differ).sum()), "scores_differ": int(differ.sum()),
               "edd_not_best": int((gap_min > 1e-9).sum())}
        for i, name in enumerate(scored):
            row[f"chosen_{name}"] = int((log["chosen"] == name).sum())
            row[f"best_{name}"] = int((np.abs(values[:, i] - best) <= 1e-9).sum())
        # Consistency: give-up is EDD when EDD's plan has no late tour, so where EDD scores
        # zero, give-up must too (all candidates plan the same instance).
        if "EDDGiveUp" in log:
            row["giveup_differs_at_edd_zero"] = int(
                ((log["EDD"] == 0) & (log["EDDGiveUp"] != 0)).sum())
        row.update({"gap_edd_to_best_min_median": float(np.median(gap_min)) if len(gap_min)
                    else np.nan,
                    "gap_edd_to_best_min_p90": float(np.quantile(gap_min, 0.9)) if len(gap_min)
                    else np.nan,
                    "gap_edd_to_best_min_max": float(gap_min.max()) if len(gap_min) else np.nan,
                    "solve_ms_median": 1e3 * float(log["solve_s"].median()),
                    "solve_ms_p95": 1e3 * float(log["solve_s"].quantile(0.95)),
                    "solve_ms_max": 1e3 * float(log["solve_s"].max())})
        rows.append(row)
    return pd.DataFrame(rows)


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
        if "seed" not in frame:     # one seed: not in the folder names
            frame["seed"] = int(OmegaConf.load(SCENARIO / "sweep" / f"{name}.yaml")
                                ["source.times.seed"])
        frame["sweep"] = name
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    frame["objective"] = frame["objective"].fillna("").map(lambda o: SHORT.get(o, o))
    frame = frame.drop(columns=[c for c in ("belief", "known", "fit") if c in frame])
    frame["policy"] = np.where(frame["objective"] == "", frame["decisions"],
                               frame["decisions"] + " [" + frame["objective"] + "]")
    hashes = pd.concat([pd.read_csv(TABLES / f"configs_{name}.csv").assign(sweep=name)
                        for name in SWEEPS if (TABLES / f"configs_{name}.csv").exists()]
                       or [pd.DataFrame(columns=["sweep", "case", "decisions"])])
    hashes = hashes.set_index(["sweep", "case", "decisions"])
    state = code_state()
    rows, logs, full = [], {}, {}
    for r in frame.itertuples():
        values, log = measures(r)
        key = (r.sweep, r.scenario, r.decisions)
        rows.append({"sweep": r.sweep, "scenario": r.scenario,
                     "volume": "" if r.scenario == "base" else
                     ("full" if r.scenario.endswith("_full") else "realistic"),
                     "policy": r.policy, "name": MANUSCRIPT.get(r.decisions, r.decisions),
                     "seed": r.seed,
                     "config_hash": hashes["config_hash"].get(key, ""),
                     "input_hash": hashes["input_hash"].get(key, ""),
                     "code_state": state, "run_dir": r.path.relative_to(OUTPUTS).as_posix(),
                     **values})
        if "select" in r.policy:
            logs.setdefault((r.scenario, r.policy), []).append(log)
            full.setdefault((r.scenario, r.policy), []).append(full_log(r.path, r.scenario,
                                                                         r.seed))
    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"runs{SUFFIX}.csv", index=False)
    pairs = paired(table)
    pairs.to_csv(TABLES / f"paired{SUFFIX}.csv", index=False)
    pooled = pooled_decisions(logs)
    pooled.to_csv(TABLES / f"decisions{SUFFIX}.csv", index=False)
    if full:
        pd.concat([f for frames in full.values() for f in frames], ignore_index=True).to_csv(
            TABLES / f"decision_log{SUFFIX}.csv.gz", index=False)
        phases = pd.concat([phase_table({key: frames}, name)
                            for name in SWEEPS for key, frames in full.items()
                            if key[0] in sweep(name)["scenario"]])
        phases.to_csv(TABLES / f"phases{SUFFIX}.csv", index=False)
        print(phases.round(4).to_string(index=False))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    late = pairs[pairs.measure.isin(["late", "tard_min"])]
    print(late.round(2).to_string(index=False))
    print()
    print(pooled.round(2).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
