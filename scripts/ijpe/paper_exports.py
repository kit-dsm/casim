"""Manuscript evidence from existing IJPE report tables and run facts.

This module reads saved outputs only. It never invokes a sweep or report generator.
"""

import json
import hashlib
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from scripts.ijpe import OUTPUTS


REPORT = OUTPUTS / "report"
PAPER = REPORT / "paper"
POLICY = {"EDD": "EDD pull", "ROL": "Rolling", "SUB": "Replanning",
          "NOR": "No reaction", "APP": "Append only", "REB": "Rebalance",
          "F10": "F=10", "F30": "F=30", "F60": "F=60"}
VOLUME = {"realistic": "nominal (17%)", "full": "overload (100%)"}
SCENARIO = {"S24": "S2+S4"}


def ci(values):
    """Mean and two-sided 95% Student t interval across independent seed units."""
    x = pd.Series(values, dtype=float).dropna()
    assert len(x) > 0
    mean = float(x.mean())
    if len(x) < 2:
        return mean, np.nan, np.nan
    half = float(stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return mean, mean - half, mean + half


def write(name, frame, sources, filters, metric, aggregation, interval, producer):
    PAPER.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PAPER / name, index=False, float_format="%.15g")
    return {"file": name, "source_reports": sources, "filters": filters,
            "metric_definition": metric, "aggregation": aggregation,
            "interval_method": interval, "rows": len(frame),
            "seed_count": int(frame["seed_count"].max()) if "seed_count" in frame else None,
            "producer": producer}


def part2_exports(p2, effects, absolute, combined, sensitivity):
    keys = ["scenario", "volume", "policy", "setting", "seed"]
    assert not p2.duplicated(keys).any()
    assert p2.groupby(keys[:-1]).seed.apply(
        lambda seeds: set(seeds) == set(range(50))).all()
    collateral = p2[keys + ["affected", "d_unaff_late_in", "d_unaff_late_out",
        "d_unaff_handed_over"]].copy()
    collateral["d_unaff_late_shift"] = (collateral.d_unaff_late_in +
                                          collateral.d_unaff_late_out)
    tradeoff_file = REPORT / "part2_unaffected_runs.csv"
    sources = ["part2_paired.csv"]
    if tradeoff_file.exists():
        gross = pd.read_csv(tradeoff_file)
        gross["setting"] = "main"
        assert not gross.duplicated(keys).any()
        collateral = collateral.merge(gross[keys + ["made_late", "made_on_time",
            "net_late", "handed_over_net"]], on=keys, how="left", validate="one_to_one")
        matched = collateral.net_late.notna()
        assert matched.sum() == len(gross)
        assert (collateral.loc[matched, "net_late"] ==
                collateral.loc[matched, "d_unaff_late_shift"]).all()
        assert (collateral.loc[matched, "handed_over_net"] ==
                collateral.loc[matched, "d_unaff_handed_over"]).all()
        sources.append(tradeoff_file.name)
    collateral["scenario"] = collateral.scenario.replace(SCENARIO)
    collateral["volume"] = collateral.volume.map(VOLUME)
    collateral["policy"] = collateral.policy.map(POLICY)
    collateral_manifest = [write("paper_policy_collateral_seed.csv", collateral, sources,
        "All disrupted Part II cells and available sensitivity settings; matched baseline "
        "by policy, setting and seed",
        "Unaffected IDs in the disrupted run are compared with the same IDs in its "
        "undisrupted reference. Within-shift late counts exclude 15:30 deadlines; "
        "handover counts open after-shift-deadline orders at due-day end. "
        "Gross transitions are available for main cells.",
        "One paired run per row; 50 seeds per cell.", "None", "paper_exports.part2_exports")]
    collateral_rows = []
    for (scenario, volume, policy, setting), g in collateral.groupby(keys[:-1]):
        row = dict(scenario=scenario, volume=volume, policy=policy, setting=setting,
                   seed_count=len(g), affected_count=int(g.affected.iloc[0]))
        assert len(g) == 50 and g.affected.nunique() == 1
        for metric in ("d_unaff_late_shift", "d_unaff_late_in", "d_unaff_late_out",
                       "d_unaff_handed_over", "made_late", "made_on_time",
                       "net_late", "handed_over_net"):
            if metric not in g or g[metric].isna().all():
                continue
            row[metric + "_mean"], row[metric + "_ci_low"], row[metric + "_ci_high"] = ci(g[metric])
        collateral_rows.append(row)
    collateral_manifest.append(write("paper_policy_collateral_summary.csv",
        pd.DataFrame(collateral_rows), sources,
        "All disrupted Part II cells and available sensitivity settings",
        "Full-shift net collateral lateness, noon and later within-shift partitions, "
        "handover, and available gross transitions.",
        "Mean over 50 same-policy baseline differences per cell.",
        "Two-sided Student t interval across 50 paired seed differences.",
        "paper_exports.part2_exports"))
    overload = collateral[(collateral.scenario == "S4") &
        (collateral.volume == VOLUME["full"]) & (collateral.setting == "main")]
    repl = overload[overload.policy == "Replanning"].set_index("seed").sort_index()
    edd = overload[overload.policy == "EDD pull"].set_index("seed").sort_index()
    assert repl.index.equals(edd.index) and len(repl) == 50
    contrast = repl[["d_unaff_late_shift", "d_unaff_handed_over"]].subtract(
        edd[["d_unaff_late_shift", "d_unaff_handed_over"]])
    assert np.isclose(repl.d_unaff_late_shift.mean(), 24.8)
    assert np.isclose(edd.d_unaff_late_shift.mean(), 13.3)
    assert np.isclose(contrast.d_unaff_late_shift.mean(), 11.5)
    if "made_late" in repl:
        assert round(repl.made_late.mean(), 1) == 26.8
    contrast = contrast.reset_index()
    contrast["scenario"] = "S4"
    contrast["volume"] = VOLUME["full"]
    contrast["setting"] = "main"
    collateral_manifest.append(write("paper_s4_collateral_contrast_seed.csv", contrast,
        ["paper_policy_collateral_seed.csv"], "S4 overload main; Replanning minus EDD pull",
        "Seedwise difference of each policy's net change against its own undisrupted run.",
        "One paired policy contrast per seed.", "None", "paper_exports.part2_exports"))
    contrast_summary = []
    for metric in ("d_unaff_late_shift", "d_unaff_handed_over"):
        mean, low, high = ci(contrast[metric])
        contrast_summary.append(dict(scenario="S4", volume=VOLUME["full"], setting="main",
            measure=metric, seed_count=50, paired_difference=mean, ci_low=low, ci_high=high))
    collateral_manifest.append(write("paper_s4_collateral_contrast_summary.csv",
        pd.DataFrame(contrast_summary), ["paper_s4_collateral_contrast_seed.csv"],
        "S4 overload main; Replanning minus EDD pull",
        "Full-shift net collateral contrast and handover contrast.",
        "Mean of 50 seedwise policy contrasts.", "Two-sided Student t interval on contrasts.",
        "paper_exports.part2_exports"))
    records = []
    main = p2[p2.setting.eq("main")]
    for (scenario, volume), cell in main.groupby(["scenario", "volume"]):
        edd = cell[cell.policy.eq("EDD")].set_index("seed").sort_index()
        for policy in ("EDD", "ROL", "SUB", "NOR"):
            g = cell[cell.policy.eq(policy)].set_index("seed").sort_index()
            assert len(g) == len(edd) == 50 and g.index.equals(edd.index)
            assert g.affected.nunique() == 1
            if scenario == "S3" and int(g.affected.iloc[0]) == 1:
                successes = int(g.aff_on_time.sum())
                rate = successes / len(g)
                low = (0.0 if successes == 0 else
                       float(stats.beta.ppf(.025, successes, len(g) - successes + 1)))
                high = (1.0 if successes == len(g) else
                        float(stats.beta.ppf(.975, successes + 1, len(g) - successes)))
                discordant_policy_only = int(((g.aff_on_time == 1) &
                                              (edd.aff_on_time == 0)).sum())
                discordant_edd_only = int(((g.aff_on_time == 0) &
                                           (edd.aff_on_time == 1)).sum())
                n_discordant = discordant_policy_only + discordant_edd_only
                mcnemar_p = (stats.binomtest(discordant_policy_only, n_discordant,
                                             .5).pvalue if n_discordant else 1.0)
                interval_method = "exact binomial"
            else:
                rate, low, high = ci(g.aff_on_time)
                discordant_policy_only = discordant_edd_only = 0
                mcnemar_p = np.nan
                interval_method = "replication t"
            contrast, c_low, c_high = ci(100 * (g.aff_on_time - edd.aff_on_time))
            records.append(dict(scenario=SCENARIO.get(scenario, scenario),
                volume=VOLUME[volume], policy=POLICY[policy], seed_count=len(g),
                affected_count=int(g.affected.iloc[0]), affected_on_time_rate=rate,
                affected_on_time_ci_low=low, affected_on_time_ci_high=high,
                absolute_interval_method=interval_method,
                discordant_policy_only=discordant_policy_only,
                discordant_EDD_only=discordant_edd_only,
                exact_McNemar_p=mcnemar_p,
                affected_total_tardiness_min=g.aff_tard_min.mean(),
                late_unaffected_due_by_noon_change=g.d_unaff_late_in.mean(),
                versus_EDD_pull_on_time_pp=contrast, versus_EDD_pull_ci_low_pp=c_low,
                versus_EDD_pull_ci_high_pp=c_high))
    summary = pd.DataFrame(records)
    assert len(summary) == 40
    for scenario in summary.scenario.unique():
        for volume in VOLUME.values():
            x = summary[(summary.scenario == scenario) & (summary.volume == volume)]
            e = effects[(effects.scenario == scenario) &
                (effects.volume == ("realistic volume" if volume.startswith("nominal")
                 else "full warehouse volume"))]
            for policy, label in (("Rolling", "rolling"), ("Replanning", "replan")):
                expected = float(str(e[e.contrast.eq(label)].on_time_pp.iloc[0]).split()[0])
                assert abs(x[x.policy.eq(policy)].versus_EDD_pull_on_time_pp.iloc[0] - expected) < .51
    manifest = collateral_manifest + [write("paper_policy_summary.csv", summary,
        ["part2_paired.csv", "part2_effects.csv"], "setting=main; four manuscript policies",
        "Affected-order on-time fraction and total tardiness per run; collateral change is each run minus its same-policy, same-seed undisrupted baseline; policy contrasts are same-seed differences to EDD pull.",
        "Arithmetic mean of 50 seed-level run values per scenario, volume and policy.",
        "Single-order S3 absolute rates: exact Clopper-Pearson; all other absolute rates and paired contrasts: two-sided Student t across 50 seed units. S3 discordance has exact McNemar p. A zero-width sample t interval is not certainty.",
        "paper_results.ipynb Part II / paper_exports.part2_exports")]
    base = absolute[absolute.scenario.eq("base") & absolute.setting.eq("main")]
    rows = []
    for policy in ("EDD", "ROL", "SUB", "NOR"):
        g = base[base.policy.eq(policy)]
        assert len(g) == g.seed.nunique() == 50
        rows.append(dict(policy=POLICY[policy], seed_count=50,
            within_shift_late_orders=g.late_shift.mean(),
            open_at_due_day_end_due_after_shift=g.handed_over.mean(),
            idle_picker_hours_committed_work_elsewhere=g.idle_while_waiting_min.mean()/60))
    baseline = pd.DataFrame(rows)
    manifest.append(write("paper_baseline.csv", baseline, ["part2_absolute.csv"],
        "scenario=base; setting=main; four manuscript policies",
        "Late orders due within shift; orders open at due-day end with deadline after shift (handed_over); idle picker-minutes while another picker has a committed waiting tour, divided by 60. Tardiness is capped at due-day shift end. No late shift is simulated.",
        "Arithmetic means over 50 undisrupted weekly runs, one per seed.", "None",
        "paper_results.ipynb Part II / paper_exports.part2_exports"))
    contrasts = summary[["scenario", "volume", "policy", "seed_count",
        "versus_EDD_pull_on_time_pp", "versus_EDD_pull_ci_low_pp",
        "versus_EDD_pull_ci_high_pp"]].copy()
    manifest.append(write("paper_policy_contrasts.csv", contrasts, ["part2_paired.csv"],
        "setting=main", "Affected-order on-time rate difference in percentage points versus EDD pull.",
        "Paired by seed within scenario and volume; 50 differences.",
        "Two-sided Student t interval on unrounded paired differences.",
        "paper_results.ipynb Part II / paper_exports.part2_exports"))
    nominal = summary[summary.volume.eq("nominal (17%)")]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    cases = ["S1", "S2", "S3", "S4", "S2+S4"]
    for j, policy in enumerate(("EDD pull", "Rolling", "Replanning", "No reaction")):
        g = nominal[nominal.policy.eq(policy)].set_index("scenario").loc[cases]
        ax.scatter(np.arange(len(cases)) + (j-1.5)*.065, 100*g.affected_on_time_rate,
                   marker=("o", "D", "s", "^")[j], s=40, label=policy)
    ax.set(xticks=np.arange(len(cases)), xticklabels=cases, ylabel="Affected orders on time (%)",
           ylim=(-3, 103))
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(PAPER / "policy_nominal.pdf")
    plt.close(fig)
    manifest[-1]["figure"] = "policy_nominal.pdf"
    srows = []
    setting_map = dict(zip(sensitivity.setting, sensitivity.group))
    from scripts.ijpe.report import SETTINGS
    for (volume, setting), g in p2[p2.scenario.eq("S2") & p2.policy.isin(["EDD", "SUB"])].groupby(["volume", "setting"]):
        by = {k: v.set_index("seed").sort_index() for k, v in g.groupby("policy")}
        assert len(by["EDD"]) == len(by["SUB"]) == 50 and by["EDD"].index.equals(by["SUB"].index)
        label = SETTINGS[setting]
        diff, lo, hi = ci(100 * (by["SUB"].aff_on_time - by["EDD"].aff_on_time))
        srows.append(dict(volume=VOLUME[volume], group=setting_map[label], setting=label,
            seed_count=50, affected_count=int(by["EDD"].affected.iloc[0]),
            EDD_pull_affected_on_time_rate=by["EDD"].aff_on_time.mean(),
            Replanning_affected_on_time_rate=by["SUB"].aff_on_time.mean(),
            Replanning_minus_EDD_pull_pp=diff, ci_low_pp=lo, ci_high_pp=hi))
    sensitivity_out = pd.DataFrame(srows)
    assert len(sensitivity_out) == len(sensitivity) == 16
    manifest.append(write("paper_s2_sensitivity.csv", sensitivity_out,
        ["part2_sensitivity.csv", "part2_paired.csv"], "S2; all eight settings; nominal and overload",
        "Per-run affected-order on-time fractions; same-seed Replanning minus EDD pull in percentage points.",
        "50 seed-level runs per policy and setting.", "Two-sided Student t interval on unrounded paired differences.",
        "paper_results.ipynb Part II / paper_exports.part2_exports"))
    from scripts.ijpe import report as R
    main_runs = R.runs("part2").assign(setting="main")
    all_runs = pd.concat([main_runs, R.runs("sensitivity")], ignore_index=True)
    all_runs = all_runs[all_runs.scenario.isin(["S2", "S2_full"]) &
                        all_runs.decisions.isin(["edd_pull", "replan"])]
    decision = {"edd_pull": "EDD", "replan": "SUB"}
    hashes = []
    for run in all_runs.itertuples():
        facts = pd.read_csv(run.path / "facts" / "orders.csv", usecols=["order_id", "affected"])
        identifiers = sorted(facts.loc[facts.affected, "order_id"].astype(str))
        digest = hashlib.sha256("\n".join(identifiers).encode()).hexdigest()
        hashes.append(dict(setting=run.setting, scenario="S2",
            volume="full" if run.scenario.endswith("_full") else "realistic",
            policy=decision[run.decisions], seed=run.seed,
            affected_set_hash=digest, affected_count=len(identifiers)))
    hashes = pd.DataFrame(hashes)
    assert hashes.groupby(["setting", "volume", "seed"]).affected_set_hash.nunique().eq(1).all()
    raw_s2 = p2[p2.scenario.eq("S2") & p2.policy.isin(["EDD", "SUB"])].merge(
        hashes, on=["setting", "scenario", "volume", "policy", "seed"],
        validate="one_to_one")
    assert len(raw_s2) == len(hashes)
    assert (raw_s2.affected == raw_s2.affected_count).all()
    raw_s2 = raw_s2[["setting", "volume", "seed", "policy", "affected_count",
                     "affected_set_hash", "aff_late", "aff_open", "aff_on_time"]].copy()
    raw_s2["on_time_numerator"] = (raw_s2.aff_on_time * raw_s2.affected_count).round().astype(int)
    assert np.allclose(raw_s2.on_time_numerator / raw_s2.affected_count,
                       raw_s2.aff_on_time)
    raw_s2 = raw_s2.drop(columns="aff_on_time")
    manifest.append(write("paper_s2_sensitivity_seed.csv", raw_s2,
        ["part2_paired.csv", "saved S2 facts/orders.csv"],
        "S2, all settings and both volumes, EDD pull and Replanning",
        "Same-seed numerator, affected count, and SHA-256 of sorted affected IDs; IDs are excluded.",
        "One row per run.", "None", "paper_exports.part2_exports"))
    raw_s2["setting_label"] = raw_s2.setting.map(SETTINGS)
    raw_s2["volume_label"] = raw_s2.volume.map(VOLUME)
    assert raw_s2.groupby(["setting_label", "volume_label"]).affected_set_hash.nunique().eq(1).all()
    digest = raw_s2.groupby(["setting_label", "volume_label"]).affected_set_hash.first()
    sensitivity_out["affected_set_hash"] = [digest[(r.setting, r.volume)]
                                            for r in sensitivity_out.itertuples()]
    totals = raw_s2.groupby(["setting_label", "volume_label", "policy"])[
        ["on_time_numerator", "affected_count"]].sum()
    for policy, label in (("EDD", "EDD_pull"), ("SUB", "Replanning")):
        sensitivity_out[f"{label}_on_time_numerator"] = [
            int(totals.loc[(r.setting, r.volume, policy), "on_time_numerator"])
            for r in sensitivity_out.itertuples()]
        sensitivity_out[f"{label}_affected_denominator"] = [
            int(totals.loc[(r.setting, r.volume, policy), "affected_count"])
            for r in sensitivity_out.itertuples()]
    sensitivity_out.to_csv(PAPER / "paper_s2_sensitivity.csv", index=False,
                           float_format="%.15g")
    evidence = []
    for scenario, volume, metric in (("S2", "full", "aff_tard_min"),
        ("S4", "full", "d_unaff_late_in"), ("S4", "full", "d_unaff_late_out")):
        cell = main[main.scenario.eq(scenario) & main.volume.eq(volume)]
        edd = cell[cell.policy.eq("EDD")].set_index("seed").sort_index()
        for policy in ("EDD", "SUB"):
            g = cell[cell.policy.eq(policy)].set_index("seed").sort_index()
            d, lo, hi = ci(g[metric] - edd[metric])
            evidence.append(dict(scenario=scenario, volume=VOLUME[volume],
                policy=POLICY[policy], measure=metric, seed_count=50,
                policy_mean=g[metric].mean(), reference_mean=edd[metric].mean(),
                paired_difference=d, ci_low=lo, ci_high=hi))
    for volume in ("realistic", "full"):
        for policy in ("EDD", "SUB"):
            g = combined[combined.volume.eq(volume) & combined.policy.eq(policy)]
            by = {k: v.set_index("seed").sort_index() for k, v in g.groupby("scenario")}
            by["S24"]["wed_shift_late"] = by["S24"].wed_in_late + by["S24"].wed_out_late
            by["base"]["wed_shift_late"] = by["base"].wed_in_late + by["base"].wed_out_late
            for metric in ("S2_on_time", "wed_in_late", "wed_out_late",
                           "wed_shift_late", "thu_in_late"):
                x = by["S24"][metric]
                d, lo, hi = ci(x - by["base"][metric])
                evidence.append(dict(scenario="S2+S4", volume=VOLUME[volume],
                    policy=POLICY[policy], measure=metric, seed_count=50,
                    policy_mean=x.mean(), reference_mean=by["base"][metric].mean(),
                    paired_difference=d,
                    ci_low=lo, ci_high=hi))
            pair = main[main.scenario.eq("S24") & main.volume.eq(volume) &
                        main.policy.eq(policy)].set_index("seed").sort_index()
            evidence.append(dict(scenario="S2+S4", volume=VOLUME[volume],
                policy=POLICY[policy], measure="combined_group_on_time", seed_count=50,
                policy_mean=pair.aff_on_time.mean(), reference_mean=np.nan,
                paired_difference=np.nan, ci_low=np.nan, ci_high=np.nan))
            d, lo, hi = ci(pair.d_unaff_handed_over)
            baseline = absolute[absolute.scenario.eq("base") & absolute.setting.eq("main") &
                absolute.policy.eq(policy)].set_index("seed").sort_index()
            disrupted = absolute[absolute.scenario.eq("S24") &
                absolute.volume.eq(volume) & absolute.setting.eq("main") &
                absolute.policy.eq(policy)].set_index("seed").sort_index()
            assert np.isclose(d, (disrupted.handed_over-baseline.handed_over).mean())
            evidence.append(dict(scenario="S2+S4", volume=VOLUME[volume],
                policy=POLICY[policy], measure="weekly_handed_over_change", seed_count=50,
                policy_mean=disrupted.handed_over.mean(),
                reference_mean=baseline.handed_over.mean(), paired_difference=d,
                ci_low=lo, ci_high=hi))
    ev = pd.DataFrame(evidence)
    manifest.append(write("paper_workload_evidence.csv", ev,
        ["part2_paired.csv", "part2_combined.csv"], "S2 and S4 overload; combined S2+S4 both volumes",
        "Per-policy run means and same-seed differences; reference is EDD pull for S2/S4 or the same-policy undisrupted run for combined S2+S4. Combined S2_on_time covers S2 orders alone; combined_group_on_time covers both affected groups. Wednesday/Thursday late counts use day and noon deadline partitions. Handed-over difference is weekly, not a Wednesday-only count.",
        "50 seeds per policy and cell.", "Two-sided Student t interval on paired seed differences.",
        "paper_results.ipynb Part II / paper_exports.part2_exports"))
    combined_s2 = combined[combined.scenario.isin(["S2", "S24"])].copy()
    assert not combined_s2.duplicated(["scenario", "policy", "volume", "seed"]).any()
    assert combined_s2.groupby(["scenario", "policy", "volume"]).seed.apply(
        lambda seeds: set(seeds) == set(range(50))).all()
    for day in ("wed", "thu"):
        combined_s2[f"{day}_shift_late"] = (combined_s2[f"{day}_in_late"] +
                                             combined_s2[f"{day}_out_late"])
    handover = absolute[absolute.setting.eq("main") &
        absolute.scenario.isin(["base", "S2", "S24"])][
        ["scenario", "policy", "volume", "seed", "handed_over"]].copy()
    baseline = handover[handover.scenario.eq("base")][
        ["policy", "seed", "handed_over"]].rename(
            columns={"handed_over": "baseline_handed_over"})
    assert not baseline.duplicated(["policy", "seed"]).any()
    combined_s2 = combined_s2.merge(handover[handover.scenario.ne("base")],
        on=["scenario", "policy", "volume", "seed"], validate="one_to_one")
    combined_s2 = combined_s2.merge(baseline, on=["policy", "seed"],
        validate="many_to_one")
    combined_s2["handed_over_change"] = (combined_s2.handed_over -
                                            combined_s2.baseline_handed_over)
    assert len(combined_s2) == 1000
    combined_s2 = combined_s2.pivot(
        index=["policy", "volume", "seed"], columns="scenario",
        values=["S2_on_time", "S2_tard", "thu_in_late", "wed_in_late",
                "wed_out_late", "thu_out_late", "wed_shift_late",
                "thu_shift_late", "handed_over", "handed_over_change"]).reset_index()
    combined_s2.columns = ["_".join(str(x) for x in c if x) if isinstance(c, tuple)
                           else c for c in combined_s2.columns]
    assert len(combined_s2) == 500
    paired_measures = ("S2_on_time", "S2_tard", "thu_in_late", "thu_out_late",
                       "wed_in_late", "wed_out_late", "wed_shift_late",
                       "thu_shift_late", "handed_over", "handed_over_change")
    for measure in paired_measures:
        combined_s2[f"delta_{measure}"] = (
            combined_s2[f"{measure}_S24"] - combined_s2[f"{measure}_S2"])
    manifest.append(write("paper_s2_combined_paired_seed.csv", combined_s2,
        ["part2_combined.csv", "part2_absolute.csv"],
        "S2+S4 versus S2 alone, matched policy, volume, seed",
        "S2 subgroup service and tardiness; Wednesday and Thursday full-shift late "
        "orders and noon partitions; weekly handover and change against the "
        "same-policy undisrupted run.",
        "One paired row per seed and policy.", "None", "paper_exports.part2_exports"))
    paired_summary = []
    for (policy, volume), g in combined_s2.groupby(["policy", "volume"]):
        for measure in paired_measures:
            avg, low, high = ci(g[f"delta_{measure}"])
            paired_summary.append(dict(policy=POLICY.get(policy, policy),
                volume=VOLUME[volume], measure=measure, seed_count=len(g),
                S2_alone_mean=g[f"{measure}_S2"].mean(),
                S2_plus_S4_mean=g[f"{measure}_S24"].mean(),
                paired_difference=avg, ci_low=low, ci_high=high))
    manifest.append(write("paper_s2_combined_paired_summary.csv",
        pd.DataFrame(paired_summary), ["part2_combined.csv", "part2_absolute.csv"],
        "S2+S4 versus S2 alone",
        "Same-seed S2 subgroup, full-shift daily lateness, and weekly handover differences.",
        "Mean over 50 paired seeds per cell.",
        "Two-sided Student t interval on 50 paired differences.",
        "paper_exports.part2_exports"))
    return manifest


def rolling_exports(rc, f0, p2, absolute, rolling_runs, exact_runs, exact_references):
    measures = sorted(rc.measure.unique())
    metric = {"Affected orders on time (%)": ("aff_on_time", 100),
              "Orders late within the shift": ("late_shift", 1),
              "Open at shift end, due within the shift": ("open_late", 1),
              "Picker-minutes idle while work waits": ("idle_while_waiting_min", 1)}
    reference = absolute[absolute.setting.eq("main")].merge(
        p2[p2.setting.eq("main")][["policy", "scenario", "volume", "seed", "aff_on_time"]],
        on=["policy", "scenario", "volume", "seed"], how="left")
    drawn = pd.concat([reference, rolling_runs], ignore_index=True)
    exact = pd.concat([exact_references, exact_runs], ignore_index=True)
    exact["seed"] = exact["seed"].fillna(0).astype(int)
    rows = []
    for r in rc.itertuples():
        case, _, vol = r.case.partition(", ")
        scenario = "base" if case == "undisturbed" else "S24" if case == "S2+S4" else case
        volume = "" if scenario == "base" else vol
        column, scale = metric[r.measure]
        for regime, source in (("stochastic", drawn), ("deterministic", exact)):
            cell = source[source.scenario.eq(scenario) & source.policy.eq(r.policy)]
            edd = source[source.scenario.eq(scenario) & source.policy.eq("EDD")]
            if scenario != "base":
                cell, edd = cell[cell.volume.eq(volume)], edd[edd.volume.eq(volume)]
            assert len(cell) == len(edd) == (50 if regime == "stochastic" else 1)
            cell = cell.set_index("seed").sort_index()
            edd = edd.set_index("seed").sort_index()
            assert cell.index.equals(edd.index), (r.case, r.policy, regime, cell.index, edd.index)
            value, low, high = ci(scale * cell[column])
            difference, dlow, dhigh = ci(scale * (cell[column] - edd[column]))
            reported = float(str(r.minus_EDD_drawn if regime == "stochastic"
                                 else r.minus_EDD_exact).split()[0])
            assert abs(difference-reported) <= (.51 if regime == "stochastic" else .051)
            rows.append(dict(case=r.case, volume=("undisturbed" if r.case == "undisturbed" else
                VOLUME["realistic"] if "realistic" in r.case else VOLUME["full"]),
                policy=POLICY.get(r.policy, r.policy), processing_time_regime=regime,
                measure=r.measure, seed_count=len(cell), value=value, ci_low=low, ci_high=high,
                difference_versus_EDD_pull=difference, difference_ci_low=dlow,
                difference_ci_high=dhigh))
    control = pd.DataFrame(rows)
    assert len(f0) == 110 and f0.orders_identical.all() and f0.tours_identical.all()
    manifest = [write("paper_deterministic_control.csv", control,
        ["rolling_compare.csv", "part2_paired.csv", "part2_absolute.csv",
         "rolling_runs.csv", "rolling_exact_runs.csv", "exact_runs.csv"],
        "all cases, measures and compared policies",
        "Unrounded run-level values and same-seed policy-minus-EDD contrasts cross-checked against rolling_compare.csv. Deterministic means expected process times are realized exactly.",
        "Stochastic: 50 runs per configuration; deterministic: one run per configuration.",
        "Stochastic: two-sided Student t interval on 50 run values or paired differences. Deterministic: none.",
        "paper_results.ipynb rolling / paper_exports.rolling_exports")]
    appendix = control[control.policy.isin(["F=10", "F=30", "F=60"])].copy()
    manifest.append(write("paper_frozen_appendix.csv", appendix,
        ["rolling_compare.csv", "part2_paired.csv", "part2_absolute.csv",
         "rolling_runs.csv", "rolling_exact_runs.csv", "exact_runs.csv"],
        "all scenarios, both volumes, F=10/30/60, all four measures and both regimes",
        "Unrounded run-level policy levels and same-seed differences to EDD pull.",
        "50 stochastic seeds or one deterministic run per configuration.",
        "Stochastic two-sided Student t interval; deterministic none.",
        "paper_results.ipynb rolling / paper_exports.rolling_exports"))
    out = []
    for scenario in ("S3", "S2", "base"):
        for volume in (("" if scenario == "base" else "realistic"),):
            for policy in ("EDD", "F10", "F30", "F60"):
                for regime, src in (("stochastic", drawn), ("deterministic", exact)):
                    g = src[src.scenario.eq(scenario) & src.policy.eq(policy)]
                    if scenario != "base":
                        g = g[g.volume.eq(volume)]
                    assert len(g) == (50 if regime == "stochastic" else 1)
                    metric = "idle_while_waiting_min" if scenario == "base" else "aff_on_time"
                    mean, lo, hi = ci(g[metric])
                    out.append(dict(scenario="undisturbed" if scenario == "base" else scenario,
                        volume="undisturbed" if scenario == "base" else VOLUME[volume],
                        policy=POLICY[policy], F_min=0 if policy == "EDD" else int(policy[1:]),
                        processing_time_regime=regime, measure=metric, seed_count=len(g),
                        value=mean, ci_low=lo, ci_high=hi))
    freeze = pd.DataFrame(out)
    manifest.append(write("paper_frozen_main.csv", freeze,
        ["part2_paired.csv", "part2_absolute.csv", "rolling_runs.csv",
         "rolling_exact_runs.csv", "exact_runs.csv", "rolling_f0_check.csv"],
        "nominal S3 and S2 F=0/10/30/60; undisrupted queue idle",
        "Affected-order on-time fraction, or total picker-minutes idle while committed tours wait in another queue.",
        "Stochastic: mean across 50 seeds; deterministic: one run; F=0 verified identical in 110 saved checks.",
        "Stochastic two-sided Student t interval; deterministic none.",
        "paper_results.ipynb rolling / paper_exports.rolling_exports"))
    return manifest, measures


def trace_export(edd, replanning, deadline_h=9.5):
    assert edd.index.equals(replanning.index) and len(edd) == 50
    t = pd.DataFrame({"seed": edd.index,
        "EDD_pull_start_h": edd.start_h.to_numpy(),
        "EDD_pull_completion_h": (deadline_h - edd.margin_min.to_numpy()/60),
        "EDD_pull_duration_min": edd.pick_min.to_numpy(),
        "EDD_pull_busy_at_event": edd.busy_at_event.to_numpy(),
        "Replanning_start_h": replanning.start_h.to_numpy(),
        "Replanning_completion_h": (deadline_h - replanning.margin_min.to_numpy()/60),
        "Replanning_duration_min": replanning.pick_min.to_numpy(),
        "Replanning_busy_at_event": replanning.busy_at_event.to_numpy()})
    t["different_on_time"] = ((t.EDD_pull_completion_h <= deadline_h) !=
                                (t.Replanning_completion_h <= deadline_h))
    t["start_delay_min"] = 60 * (t.Replanning_start_h - t.EDD_pull_start_h)
    later = t.loc[t.start_delay_min.idxmax()]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(t.EDD_pull_completion_h, t.Replanning_completion_h, s=22, alpha=.65)
    special = t[t.different_on_time]
    ax.scatter(special.EDD_pull_completion_h, special.Replanning_completion_h,
               s=65, facecolors="none", edgecolors="#d45a26", linewidths=1.5)
    bounds = (min(t.EDD_pull_completion_h.min(), t.Replanning_completion_h.min())-.05,
              max(t.EDD_pull_completion_h.max(), t.Replanning_completion_h.max())+.05)
    ax.plot(bounds, bounds, color="black", linewidth=.8)
    ax.axvline(deadline_h, color="grey", linestyle="--")
    ax.axhline(deadline_h, color="grey", linestyle="--")
    ax.annotate(f"seed {int(later.seed)}: {later.start_delay_min:.0f} min later start",
                (later.EDD_pull_completion_h, later.Replanning_completion_h),
                xytext=(5, 8), textcoords="offset points", fontsize=8)
    ax.set(xlim=bounds, ylim=bounds, aspect="equal", xlabel="EDD pull completion time (hours)",
           ylabel="Replanning completion time (hours)")
    fig.tight_layout()
    PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER / "paper_s3_completion.pdf")
    plt.close(fig)
    entry = write("paper_s3_trace.csv", t,
        ["saved S3 facts/orders.csv", "saved S3 facts/tours.csv"],
        "S3, nominal; EDD pull and Replanning; 50 paired seeds",
        "Urgent order's start, completion, tour duration and picker busy at event; completion is 09:30 minus observed margin. Three discordant on-time outcomes are marked in figure.",
        "One row per paired seed.", "None", "paper_results.ipynb Part II s3_trace / paper_exports.trace_export")
    entry["figure"] = "paper_s3_completion.pdf"
    return entry


def saved_s3_traces():
    """Read the urgent order and its executing tour from existing S3 run facts."""
    from scripts.ijpe import report as R
    runs = R.runs("part2")
    rules = list(R.source_config(R.sweep("part2")["scenario"]["S3"]).disruptions.values())
    event = (pd.Timestamp(rules[-1].at) - R.EPOCH).total_seconds()
    traces = {}
    for decision in ("edd_pull", "replan"):
        rows = []
        for row in runs[runs.scenario.eq("S3") & runs.decisions.eq(decision)].itertuples():
            orders = pd.read_csv(row.path / "facts" / "orders.csv")
            tours = pd.read_csv(row.path / "facts" / "tours.csv").query("status == 'done'")
            order = orders[orders.affected].iloc[0]
            tour = tours[tours.order_ids.astype(str).eq(str(order.order_id))].iloc[0]
            previous = tours[tours.picker_id.eq(tour.picker_id) & tours.start.lt(tour.start)]
            rows.append(dict(seed=row.seed, start_h=tour.start % 86400 / 3600,
                busy_at_event=bool(((previous.start <= event) &
                                    (previous.end > event)).any()),
                pick_min=(order.completion-tour.start)/60,
                margin_min=(order.due_date-order.completion)/60))
        traces[decision] = pd.DataFrame(rows).set_index("seed").sort_index()
    return traces


def departure_exports(dep, ready, check):
    from scripts.ijpe import report as R
    from scripts.ijpe.report import clopper_pearson
    rows = []
    for r in dep.itertuples():
        context = ready[ready.setting.eq(r.setting) & ready.volume.eq(r.volume)].iloc[0]
        low, high = clopper_pearson(int(r.on_time), int(r.n)) if r.n else (np.nan, np.nan)
        assert (r.n == 0 or np.allclose([low, high], [r.p_low, r.p_high]))
        rows.append(dict(setting=r.setting, volume=VOLUME["realistic"] if r.volume.startswith("realistic")
            else VOLUME["full"], departure=r.departure, eligible_count=r.n,
            success_count=r.on_time, readiness=r.p, cp95_low=low, cp95_high=high,
            order_on_time_rate=r.order_on_time,
            group_ready_median_h=context.ready_p50 if r.departure == "11:00" else np.nan,
            collateral_scope=("Thursday, actual 11:00 request" if r.departure == "11:00"
                              else "not evaluated for this candidate departure"),
            additional_late_unaffected_Thursday_orders=(context.extra_late_thu_mean
                if r.departure == "11:00" else np.nan),
            additional_handed_over_unaffected_Thursday_orders=(
                context.extra_handed_over_thu_mean if r.departure == "11:00" else np.nan)))
    table = pd.DataFrame(rows)
    manifest = [write("paper_departure_summary.csv", table,
        ["departure.csv", "departure_ready.csv"], "all saved settings and candidate departures",
        "Eligibility requires no competing open deadline before candidate; success is entire group's completion by departure minus staging; order service is the affected-order fraction. Thursday collateral late and handover means compare the actual 11:00 request with same-seed undisrupted runs, for all within-shift deadlines and after-shift deadlines respectively.",
        "50 seeds per setting and volume; readiness denominator is eligible count. Median completion across 50 runs.",
        "Exact two-sided 95% Clopper-Pearson binomial interval on eligible successes.",
        "paper_results.ipynb Part III / paper_exports.departure_exports")]
    runs = R.departure_runs()
    paths = {(r.case, r.seed): r.path for r in runs.itertuples()}
    rows = []
    for run in runs[runs.volume.ne("")].itertuples():
        facts = pd.read_csv(run.path / "facts" / "orders.csv")
        affected = facts[facts.affected]
        ids = sorted(affected.order_id.astype(str))
        affected_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        ready_s = affected.completion.fillna(np.inf).max()
        open_ = facts[(~facts.affected) & (facts.release_time <= run.request) &
                      ((facts.tour_start.isna()) | (facts.tour_start >= run.request))]
        future = facts[(~facts.affected) & (facts.release_time > run.request)]
        for departure in ("11:00", "11:15", "11:30"):
            hour, minute = map(int, departure.split(":"))
            deadline = R.THU + hour * 3600 + minute * 60 - R.STAGING
            # A tied or earlier competing deadline can alter EDD ordering.
            priority_eligible = not (((open_.due_date <= deadline) |
                                     (future.due_date <= deadline)).any())
            rows.append(dict(case=run.case, setting=R.DEPARTURE_SETTINGS[run.setting],
                volume=VOLUME[run.volume], seed=run.seed, request_time=
                pd.Timestamp(R.EPOCH + pd.Timedelta(seconds=run.request)).strftime("%H:%M"),
                candidate_departure=departure, deadline_h=(deadline-R.THU)/3600,
                affected_count=len(ids), affected_set_hash=affected_hash,
                priority_eligible=priority_eligible, stochastic_ready_h=(ready_s-R.THU)/3600,
                stochastic_ready=bool(ready_s <= deadline)))
    raw = pd.DataFrame(rows).merge(check.rename(columns={"departure": "candidate_departure",
        "work_h": "capacity_work_h", "capacity_h": "capacity_time_h",
        "feasible": "capacity_feasible"}),
        on=["case", "seed", "candidate_departure"], validate="one_to_one")
    raw["capacity_slack_h"] = raw.capacity_time_h - raw.capacity_work_h
    assert raw.groupby(["case", "candidate_departure"]).seed.nunique().eq(50).all()
    for (setting, volume, departure), g in raw.groupby(
            ["setting", "volume", "candidate_departure"]):
        valid = g[g.priority_eligible]
        key = (table.setting.eq(setting) & table.volume.eq(volume) &
               table.departure.eq(departure))
        assert key.sum() == 1
        n, k = len(valid), int(valid.stochastic_ready.sum())
        low, high = clopper_pearson(k, n) if n else (np.nan, np.nan)
        table.loc[key, ["eligible_count", "success_count", "readiness",
                        "cp95_low", "cp95_high"]] = [n, k, k/n if n else np.nan,
                                                     low, high]
        if n < len(g):
            table.loc[key, "order_on_time_rate"] = np.nan
    table.to_csv(PAPER / "paper_departure_summary.csv", index=False,
                 float_format="%.15g")
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    for j, setting in enumerate(R.DEPARTURE_SETTINGS.values()):
        g = table[table.setting.eq(setting) & table.volume.eq("nominal (17%)") &
                  table.departure.isin(["11:00", "11:15", "11:30"])].sort_values("departure")
        assert len(g) == 3
        x = np.arange(3) + (j-1.5)*.045
        ax.errorbar(x, 100*g.readiness,
            yerr=[100*(g.readiness-g.cp95_low), 100*(g.cp95_high-g.readiness)],
            marker=("o", "s", "D", "^")[j], capsize=2, linewidth=1, label=setting)
    ax.set(xticks=np.arange(3), xticklabels=["11:00", "11:15", "11:30"],
           xlabel="Requested departure", ylabel="Whole group ready (%)", ylim=(-3, 103))
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(PAPER / "paper_departure_readiness.pdf")
    plt.close(fig)
    manifest[0]["figure"] = "paper_departure_readiness.pdf"
    write("paper_departure_capacity_legacy_seed.csv", raw,
        ["departure_capacity_check.csv", "saved departure facts/orders.csv"],
        "three departure candidates, all saved settings and both volumes",
        "Raw priority eligibility, affected-set hash, retrospective capacity calculation and observed readiness. The saved capacity calculation uses later realized tour durations and is not a valid prospective forecast.",
        "One row per saved run and candidate.", "None", "paper_exports.departure_exports")
    paired = []
    for (setting, volume, departure), g in raw[raw.priority_eligible].groupby(
            ["setting", "volume", "candidate_departure"]):
        tab = pd.crosstab(g.capacity_feasible, g.stochastic_ready)
        count = lambda a, b: int(tab.loc[a, b]) if a in tab.index and b in tab.columns else 0
        paired.append(dict(setting=setting, volume=volume, departure=departure,
            seed_count=len(g), feasible_and_ready=count(True, True),
            feasible_not_ready=count(True, False),
            infeasible_and_ready=count(False, True),
            infeasible_not_ready=count(False, False)))
    cap = pd.DataFrame(paired)
    write("paper_departure_capacity_legacy.csv", cap,
        ["paper_departure_capacity_legacy_seed.csv"],
        "three candidates, all saved settings and volumes, priority-equivalent seeds only",
        "Paired retrospective capacity/readiness contingency counts computed from seed rows.",
        "One saved run per seed.", "None", "paper_exports.departure_exports")
    model_seed = PAPER / "paper_departure_capacity_seed.csv"
    model_summary = PAPER / "paper_departure_capacity.csv"
    if model_seed.exists() and model_summary.exists():
        corrected = pd.read_csv(model_seed)
        corrected_summary = pd.read_csv(model_summary)
        assert len(corrected) == 150 and len(corrected_summary) == 3
        assert corrected.groupby("candidate_departure").seed.nunique().eq(50).all()
        manifest.append(write(model_seed.name, corrected,
            ["saved nominal S2 09:30 runs", "nominal_capacity.py"],
            "S2 nominal, request 09:30, departures 11:00/11:15/11:30",
            "Notification-time expected active and planned work, picker availability, "
            "known break state, capacity slack, binary feasibility, and saved realized readiness.",
            "One paired row per seed and candidate.", "None",
            "scripts.ijpe.nominal_capacity"))
        manifest.append(write(model_summary.name, corrected_summary,
            [model_seed.name], "S2 nominal, three priority-equivalent candidates",
            "Paired capacity feasibility versus saved stochastic readiness; TP/FP/FN/TN "
            "and false acceptance among accepted cases.",
            "50 saved seed states per candidate.", "None",
            "scripts.ijpe.nominal_capacity"))
    return manifest


def manifest_write(entries):
    PAPER.mkdir(parents=True, exist_ok=True)
    (PAPER / "benchmark_status.md").write_text(
        "# Deterministic EDD continuation status\n\n"
        "A replay to the 09:30 S2 event exposes the live tour progress, planned routes, "
        "picker presence and break requests through existing CASIM objects. The saved "
        "runs alone have no notification-time snapshot. The EDD solver makes a one-time "
        "assignment; it does not execute later idle, dispatch and break events. Its "
        "normal availability projection also contains the realized end of a pick in "
        "progress. A same-state deterministic completion estimate cannot be validated "
        "without continuation or branching, so no benchmark prediction is exported.\n\n"
        "The prospective nominal capacity check replays seeds 0–49 only to notification. "
        "It uses planned route processing times and current tour progress, with a fresh "
        "fitted mean from now for a pick or setup already underway. This is a coarse "
        "remaining-work convention, not a conditional residual expectation. Picker "
        "availability includes ongoing breaks and known break requests. The legacy "
        "capacity calculation is retained under legacy filenames for audit only; it "
        "averaged later realized tour durations and is not prospective.\n",
        encoding="utf-8")
    pd.DataFrame([{"artifact": e.get("figure", e["file"]),
                   "evidence_csv": e["file"],
                   "columns": ", ".join(pd.read_csv(PAPER / e["file"], nrows=0).columns),
                   "filters": e["filters"],
                   "source": ", ".join(e["source_reports"]),
                   "seed_ids": "0-49" if e.get("seed_count") == 50 else
                               "see source and seed_count",
                   "unit": e["aggregation"]} for e in entries]).to_csv(
        PAPER / "paper_index.csv", index=False)
    root = Path(__file__).resolve().parents[2]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              capture_output=True, text=True, check=True).stdout.strip()
    source_files = ["scripts/ijpe/data.py", "scenarios/ijpe/source.py",
                    "scenarios/ijpe/scenario.yaml", "scenarios/ijpe/sweep/departure.yaml",
                    "scripts/ijpe/paper_exports.py", "scripts/ijpe/nominal_capacity.py",
                    "scripts/ijpe/paper_notebook.py"]
    (PAPER / "provenance.json").write_text(json.dumps({
        "source_revision": revision,
        "source_file_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                               for name in source_files},
        "seed_ids": list(range(50)),
        "source_report_directory": str(REPORT), "replication_unit": "one saved weekly run per seed",
        "interval_rule": "Intervals are computed on unrounded run values unless a source report explicitly stores rounded display strings.",
        "exports": entries}, indent=2) + "\n", encoding="utf-8")


def validation_exports():
    cohort = pd.read_csv(REPORT / "holdout_eligibility.csv")
    strata = pd.read_csv(REPORT / "holdout.csv")
    throughput = pd.read_csv(REPORT / "throughput.csv")
    assert int(cohort.loc[cohort.day.eq("all"), "eligible"].iloc[0]) == 686
    entries = [write("paper_holdout_cohort.csv", cohort,
        ["holdout_eligibility.csv"], "all six held-out days and pooled eligibility",
        "Eligible first-to-last confirmation intervals, not full tour durations.",
        "Recorded orders by day.", "None", "paper_exports.validation_exports")]
    entries.append(write("paper_holdout_gap_strata.csv", strata,
        ["holdout.csv"], "heldout fit and diagnostic alternatives, all days and pooled",
        "First-to-last confirmation interval error and coverage by long-gap group.",
        "40 replications per held-out day; one order is the coverage unit.",
        "Saved report statistics.", "paper_exports.validation_exports"))
    entries.append(write("paper_throughput.csv", throughput,
        ["throughput.csv"], "six study days; WMS, main roster L, LG and P",
        "Daily completion shares and half-completion differences.",
        "Ten saved runs per simulated roster and day.", "Saved report range.",
        "paper_exports.validation_exports"))
    return entries


if __name__ == "__main__":
    def read(name):
        return pd.read_csv(REPORT / f"{name}.csv")

    entries = validation_exports()
    entries.extend(part2_exports(*(read(n) for n in (
        "part2_paired", "part2_effects", "part2_absolute", "part2_combined",
        "part2_sensitivity"))))
    s3 = saved_s3_traces()
    entries.append(trace_export(s3["edd_pull"], s3["replan"]))
    rolling, _ = rolling_exports(*(read(n) for n in (
        "rolling_compare", "rolling_f0_check", "part2_paired", "part2_absolute",
        "rolling_runs", "rolling_exact_runs", "exact_runs")))
    entries.extend(rolling)
    entries.extend(departure_exports(*(read(n) for n in (
        "departure", "departure_ready", "departure_capacity_check"))))
    manifest_write(entries)
