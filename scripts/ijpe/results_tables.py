"""LaTeX tables of the policy comparison (RQ1) and the algorithm selection (RQ2), with a
source map that gives for every number the file, rows, column and statistic it comes from.

Reads only aggregate tables of ``outputs/report/``:

- ``policy_kpis_runs.csv`` (``python -m scripts.ijpe.report policy_kpis``),
- ``part2_combined.csv`` (``python -m scripts.ijpe.report part2``),
- ``selection/{runs,paired,phases,timing}_<sweep>.csv``
  (``python -m scripts.ijpe.ranker_selection <sweep>``, ``selection_timing.csv``).

Writes ``outputs/report/latex/*.tex`` and ``outputs/report/latex/source_map.csv``.

    python -m scripts.ijpe.results_tables
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from scripts.ijpe import OUTPUTS

REPORT = OUTPUTS / "report"
SELECTION = REPORT / "selection"
LATEX = REPORT / "latex"
POLICIES = ["No reaction", "Replan", "Replan + rebalance", "Rolling", "EDD pull"]
APPENDIX_POLICIES = [*POLICIES, "Append only"]
CASES = [(s, v) for v in ("realistic", "full") for s in ("S1", "S2", "S3", "S4", "S24")]
CASE_NAME = {"S1": "S1", "S2": "S2", "S3": "S3", "S4": "S4", "S24": "S2+S4"}
CONFIGS = ["algo_edd", "algo_edd_spt", "algo_giveup", "algo_selection"]
CONFIG_NAME = {"algo_edd": "Fixed EDD", "algo_edd_spt": "Fixed EDD-SPT",
               "algo_giveup": "Fixed Give-up", "algo_selection": "Dynamic selection"}
SHORT = {"algo_edd": "EDD", "algo_edd_spt": "EDD-SPT", "algo_giveup": "Give-up",
         "algo_selection": "Selection"}
SWEEP_CASES = ["base", "S1", "S2", "S3", "S4", "S24", "S1_full", "S2_full", "S3_full",
               "S4_full", "S24_full"]
SOURCES: list[dict] = []


def case_label(case: str) -> str:
    if case == "base":
        return "Undisturbed"
    name = CASE_NAME[case.removesuffix("_full")]
    return f"{name}, {'full' if case.endswith('_full') else 'realistic'}"


def num(value: float, digits: int) -> str:
    text = f"{value:,.{digits}f}".replace(",", "{,}")
    return f"${text}$" if value < 0 else text


def ci(mean: float, lo: float, hi: float, digits: int) -> str:
    if np.isclose(lo, hi):
        return num(mean, digits)
    return f"{num(mean, digits)} [{num(lo, digits)}, {num(hi, digits)}]"


def t_interval(x) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    mean, sem = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    if sem == 0:
        return mean, mean, mean
    half = stats.t.ppf(0.975, len(x) - 1) * sem
    return mean, mean - half, mean + half


def note(table: str, row: str, column: str, text: str, source: str, rows: str,
         statistic: str) -> str:
    SOURCES.append({"table": table, "row": row, "column": column, "value": text,
                    "file": source, "rows": rows, "statistic": statistic})
    return text


def write(name: str, caption: str, label: str, spec: str, header: list[str],
          body: list[str], foot: str = "") -> None:
    lines = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", r"\small", r"\begin{adjustbox}{max width=\linewidth}",
             rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *header, r"\midrule", *body,
             r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    if foot:
        lines += [r"\par\smallskip", rf"\parbox{{\linewidth}}{{\footnotesize {foot}}}"]
    lines.append(r"\end{table}")
    (LATEX / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# RQ1 ---------------------------------------------------------------------------------------

def rq1_affected(k: pd.DataFrame) -> None:
    """Main text: on-time rates of the affected orders, five policies."""
    src = "rq1/policy_kpis_runs.csv"
    body, last = [], None
    for scenario, volume in CASES:
        if scenario == "S24":
            continue
        if volume != last:
            if last:
                body.append(r"\addlinespace")
            body.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{volume.capitalize()} volume}}}} \\")
            last = volume
        cell = k[(k.scenario == scenario) & (k.volume == volume)]
        n = int(cell["affected"].iloc[0])
        row = [scenario, note("tab:rq1-affected", f"{scenario} {volume}", "n", str(n), src,
                              f"scenario={scenario}, volume={volume}", "affected (constant)")]
        for policy in POLICIES:
            v = 100 * cell[cell.name == policy]["aff_on_time"].mean()
            row.append(note("tab:rq1-affected", f"{scenario} {volume}", policy, f"{v:.1f}", src,
                            f"scenario={scenario}, volume={volume}, name={policy}",
                            "100 x mean of aff_on_time over 50 seeds"))
        body.append(" & ".join(row) + r" \\")
    header = [r"Scenario & $n$ & No reaction & Replan & \shortstack{Replan +\\rebalance} & "
              r"Rolling & EDD pull \\"]
    write("rq1_affected_on_time",
          "Affected-order on-time rates (\\%) under changed requirements. $n$: affected orders "
          "per replication; means over 50 replications.", "tab:rq1-affected",
          "@{}lrrrrrr@{}", header, body)


def two(a: str, b: str) -> str:
    return rf"\shortstack{{{a}\\{b}}}"


KPI_COLUMNS = [("late_shift", "Late", 2), ("tard_shift_min", two("Tard.", "(min)"), 1),
               ("handed_over", "Handover", 2),
               ("aff_on_time", two("Aff.\\ on", "time (\\%)"), 1),
               ("aff_tard_min", two("Aff.\\ tard.", "(min)"), 1),
               ("d_unaff_late", two("$\\Delta$ late", "unaff."), 2),
               ("d_unaff_handed_over", two("$\\Delta$ handover", "unaff."), 2),
               ("idle_while_waiting_h", two("Idle, work", "queued (h)"), 1),
               ("busy_shift", two("Busy", "(\\%)"), 1)]


def rq1_kpis(k: pd.DataFrame) -> None:
    """Appendix: every scenario KPI, six policies, means over 50 seeds."""
    src = "rq1/policy_kpis_runs.csv"
    for part, cases in (("undisturbed", [("base", None)]),
                        ("realistic", [(s, "realistic") for s in CASE_NAME]),
                        ("full", [(s, "full") for s in CASE_NAME])):
        body = []
        for scenario, volume in cases:
            cell = k[(k.scenario == scenario) & ((k.volume == volume) if volume else
                                                  k.volume.isna())]
            label = "Undisturbed" if scenario == "base" else CASE_NAME[scenario]
            if body:
                body.append(r"\addlinespace")
            for i, policy in enumerate(APPENDIX_POLICIES):
                g = cell[cell.name == policy]
                row = [label if i == 0 else "", policy]
                for column, title, digits in KPI_COLUMNS:
                    if column not in g or g[column].isna().all():
                        row.append("--")
                        continue
                    v = g[column].mean() * (100 if column in ("aff_on_time", "busy_shift") else 1)
                    row.append(note(f"tab:rq1-kpis-{part}", f"{label} {policy}", title,
                                    num(v, digits), src,
                                    f"scenario={scenario}, volume={volume or ''}, name={policy}",
                                    f"mean of {column} over {len(g)} seeds"
                                    + (" x 100" if column in ("aff_on_time", "busy_shift") else "")))
                body.append(" & ".join(row) + r" \\")
        header = ["Case & Policy & " + " & ".join(t for _, t, _ in KPI_COLUMNS) + r" \\"]
        title = {"undisturbed": "the undisturbed week", "realistic": "realistic volume",
                 "full": "full warehouse volume"}[part]
        write(f"rq1_kpis_{part}",
              f"Scenario KPIs of the decision policies, {title}. Means over 50 replications. "
              "Late and tardiness: orders due within the modeled shift (tardiness stopped at "
              "shift end); handover: orders due after shift end and open at the end of their "
              "due day; $\\Delta$: net change of unaffected orders against the undisrupted run "
              "of the same policy and replication; idle: picker-hours idle while a committed "
              "tour waits in another picker's queue; busy: tour time over scheduled shift time "
              "including breaks.", f"tab:rq1-kpis-{part}",
              "@{}ll" + "r" * len(KPI_COLUMNS) + "@{}", header, body)


CONTRAST_PARTS = {
    "service": [("late_shift", "Late orders", 2), ("tard_shift_min", "Tardiness (min)", 1),
                ("handed_over", "Handover", 2)],
    "affected": [("aff_on_time", "Affected on time (pp)", 1),
                 ("d_unaff_late", "$\\Delta$ late unaffected", 2),
                 ("d_unaff_handed_over", "$\\Delta$ handover unaffected", 2)]}


def rq1_contrasts(k: pd.DataFrame) -> None:
    """Appendix: every policy minus EDD pull, paired by seed, 95 % t intervals; per volume
    one table of the week's service and one of the affected and unaffected orders."""
    src = "rq1/policy_kpis_runs.csv"
    for volume in ("realistic", "full"):
        for part, columns in CONTRAST_PARTS.items():
            body = []
            for scenario in CASE_NAME:
                cell = k[(k.scenario == scenario) & (k.volume == volume)]
                ref = cell[cell.name == "EDD pull"].set_index("seed").sort_index()
                if body:
                    body.append(r"\addlinespace")
                for i, policy in enumerate([p for p in APPENDIX_POLICIES if p != "EDD pull"]):
                    g = cell[cell.name == policy].set_index("seed").sort_index()
                    row = [CASE_NAME[scenario] if i == 0 else "", policy]
                    for column, title, digits in columns:
                        scale = 100 if column == "aff_on_time" else 1
                        m = t_interval(scale * (g[column] - ref[column]))
                        row.append(note(f"tab:rq1-contrasts-{part}-{volume}",
                                        f"{scenario} {policy}", title, ci(*m, digits), src,
                                        f"scenario={scenario}, volume={volume}, name={policy} "
                                        "and EDD pull, paired by seed",
                                        f"mean and 95% t interval of {column} difference"
                                        + (" x 100" if scale == 100 else "")))
                    body.append(" & ".join(row) + r" \\")
            header = ["Case & Policy & " + " & ".join(t for _, t, _ in columns) + r" \\"]
            what = ("late orders, tardiness and handover over the week" if part == "service"
                    else "affected-order on-time rate and net changes of unaffected orders")
            write(f"rq1_contrasts_{part}_{volume}",
                  f"Paired differences to EDD pull, {volume} volume: {what} (policy minus EDD "
                  "pull; mean and two-sided 95\\% Student-$t$ interval over 50 matched "
                  "replications). An interval containing zero does not establish equivalence.",
                  f"tab:rq1-contrasts-{part}-{volume}", "@{}llrrr@{}", header, body)


def rq1_redistribution(k: pd.DataFrame, combined: pd.DataFrame) -> None:
    """S2+S4 against S2 under EDD pull: S2 orders on time, Wednesday-Thursday late orders,
    weekly handover."""
    src_c, src_k = "rq1/part2_combined.csv", "rq1/policy_kpis_runs.csv"
    c = combined[combined.policy == "EDD"].copy()
    c["wedthu_late"] = c[["wed_in_late", "wed_out_late", "thu_in_late", "thu_out_late"]].sum(axis=1)
    body = []
    for volume in ("realistic", "full"):
        s2 = c[(c.volume == volume) & (c.scenario == "S2")].set_index("seed").sort_index()
        s24 = c[(c.volume == volume) & (c.scenario == "S24")].set_index("seed").sort_index()
        ho = k[(k.name == "EDD pull") & (k.volume == volume)]
        h2 = ho[ho.scenario == "S2"].set_index("seed").sort_index()["handed_over"]
        h24 = ho[ho.scenario == "S24"].set_index("seed").sort_index()["handed_over"]
        tag = f"{volume}"
        row = [volume.capitalize(),
               note("tab:rq1-redistribution", tag, "S2 on time, S2", f"{100 * s2.S2_on_time.mean():.1f}",
                    src_c, f"policy=EDD, volume={volume}, scenario=S2", "100 x mean S2_on_time"),
               note("tab:rq1-redistribution", tag, "S2 on time, S2+S4",
                    f"{100 * s24.S2_on_time.mean():.1f}", src_c,
                    f"policy=EDD, volume={volume}, scenario=S24", "100 x mean S2_on_time"),
               note("tab:rq1-redistribution", tag, "Wed-Thu late, difference",
                    ci(*t_interval(s24.wedthu_late - s2.wedthu_late), 2), src_c,
                    f"policy=EDD, volume={volume}, scenario S24 minus S2 by seed",
                    "mean and 95% t interval of wed/thu in/out late sum"),
               note("tab:rq1-redistribution", tag, "Weekly handover, difference",
                    ci(*t_interval(h24 - h2), 2), src_k,
                    f"name=EDD pull, volume={volume}, scenario S24 minus S2 by seed",
                    "mean and 95% t interval of handed_over")]
        body.append(" & ".join(row) + r" \\")
    header = [r"Volume & \shortstack{S2 orders on time (\%)\\S2} & "
              r"\shortstack{S2 orders on time (\%)\\S2+S4} & "
              r"\shortstack{Late orders Wed--Thu\\S2+S4 $-$ S2} & "
              r"\shortstack{Handover per week\\S2+S4 $-$ S2} \\"]
    write("rq1_redistribution",
          "Workload redistribution under EDD pull: S2+S4 against S2 alone (means; differences "
          "paired by replication with 95\\% Student-$t$ intervals, 50 replications).",
          "tab:combined-workload", "@{}lrrrr@{}", header, body)


# RQ2 ---------------------------------------------------------------------------------------

def rq2_tables(sweep: str, runs: pd.DataFrame, paired: pd.DataFrame,
               phases: pd.DataFrame) -> list[str]:
    src_r, src_p = f"rq2/runs_{sweep}.csv", f"rq2/paired_{sweep}.csv"
    differs = []
    for case in SWEEP_CASES:
        p = paired[(paired.scenario == case) & (paired.measure.isin(["late", "tard_min"]))]
        if len(p) and ((p.ci_low > 0) | (p.ci_high < 0)).any():
            differs.append(case)

    def means_body(cases, table):
        body = []
        for case in cases:
            g = runs[runs.scenario == case]
            row = [case_label(case)]
            for measure, digits in (("late", 2), ("tard_min", 0)):
                for config in CONFIGS:
                    v = g[g.policy == config][measure].mean()
                    row.append(note(table, case, f"{measure} {SHORT[config]}", num(v, digits),
                                    src_r, f"scenario={case}, policy={config}",
                                    f"mean of {measure} over {(g.policy == config).sum()} seeds"))
            body.append(" & ".join(row) + r" \\")
        return body

    header = [r" & \multicolumn{4}{c}{Late orders per week} & "
              r"\multicolumn{4}{c}{Tardiness (min per week)} \\",
              r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
              "Case & " + " & ".join(SHORT[c] for c in CONFIGS) + " & "
              + " & ".join(SHORT[c] for c in CONFIGS) + r" \\"]
    rest = [case_label(c) for c in SWEEP_CASES if c not in differs]
    write(f"rq2_means_{sweep}_main",
          "Realized service under fixed scheduling algorithms and dynamic selection (means "
          "over 50 matched replications; all four configurations share every decision setting "
          "except the scheduling algorithm of the assignment decision). Shown are the cases in "
          "which at least one paired difference has a 95\\% interval excluding zero.",
          f"tab:rq2-main{'' if sweep == 'select_common' else '-' + sweep}",
          "@{}l" + "r" * 8 + "@{}", header, means_body(differs, "tab:rq2-main"),
          foot=("Remaining cases (no paired difference with an interval excluding zero): "
                + "; ".join(rest) + ". See Table~\\ref{tab:rq2-all}.") if rest else "")
    write(f"rq2_means_{sweep}_all",
          "Realized service under fixed scheduling algorithms and dynamic selection, all "
          "cases (means over 50 matched replications).",
          f"tab:rq2-all{'' if sweep == 'select_common' else '-' + sweep}",
          "@{}l" + "r" * 8 + "@{}", header, means_body(SWEEP_CASES, "tab:rq2-all"))

    body = []
    for case in SWEEP_CASES:
        p = paired[(paired.scenario == case) & (paired.policy == "algo_selection")]
        if p.empty:
            continue
        if body:
            body.append(r"\addlinespace")
        for i, against in enumerate([c for c in CONFIGS if c != "algo_selection"]):
            row = [case_label(case) if i == 0 else "", SHORT[against]]
            for measure, digits in (("late", 2), ("tard_min", 1)):
                q = p[(p.against == against) & (p.measure == measure)]
                if q.empty:
                    row += ["--", "--"]
                    continue
                q = q.iloc[0]
                row.append(note("tab:rq2-paired", f"{case} vs {against}", f"{measure} diff",
                                ci(q["diff"], q.ci_low, q.ci_high, digits), src_p,
                                f"scenario={case}, policy=algo_selection, against={against}, "
                                f"measure={measure}", "diff, ci_low, ci_high (95% t)"))
                row.append(note("tab:rq2-paired", f"{case} vs {against}", f"{measure} b/e/w",
                                f"{q.first_less}/{q.equal}/{q.first_more}", src_p,
                                f"scenario={case}, policy=algo_selection, against={against}, "
                                f"measure={measure}", "first_less/equal/first_more"))
            body.append(" & ".join(row) + r" \\")
    header = [r" & & \multicolumn{2}{c}{Late orders} & \multicolumn{2}{c}{Tardiness (min)} \\",
              r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
              r"Case & Against & Difference [95\% CI] & B/E/W & Difference [95\% CI] & B/E/W \\"]
    write(f"rq2_paired_{sweep}",
          "Dynamic selection minus each fixed algorithm, paired by replication (mean and "
          "two-sided 95\\% Student-$t$ interval over 50 replications). B/E/W: replications in "
          "which the selection is better (fewer), equal or worse. An interval containing zero "
          "does not establish equivalence.",
          f"tab:rq2-paired{'' if sweep == 'select_common' else '-' + sweep}",
          "@{}llrrrr@{}", header, body)

    if not phases.empty:
        src_f = f"rq2/phases_{sweep}.csv"
        body = []
        for case in SWEEP_CASES:
            g = phases[phases.case == case]
            if g.empty or case == "base":
                continue
            if body:
                body.append(r"\addlinespace")
            for i, r in enumerate(g.itertuples()):
                row = [case_label(case) if i == 0 else "", r.phase.replace(" to ", "--"),
                       note("tab:rq2-phases", f"{case} {r.phase}", "decisions",
                            f"{r.decisions:,}".replace(",", "{,}"), src_f,
                            f"case={case}, phase={r.phase}", "decisions (pooled over seeds)")]
                v = r.share_all_equal
                row.append(note("tab:rq2-phases", f"{case} {r.phase}", "equal",
                                "--" if pd.isna(v) else f"{100 * v:.2f}", src_f,
                                f"case={case}, phase={r.phase}", "100 x share_all_equal"))
                for column, title in (("chosen_EDD", "EDD"), ("chosen_EDDThenSPT", "EDD-SPT"),
                                      ("chosen_EDDGiveUp", "Give-up")):
                    row.append(note("tab:rq2-phases", f"{case} {r.phase}", title,
                                    f"{int(getattr(r, column)):,}".replace(",", "{,}"), src_f,
                                    f"case={case}, phase={r.phase}", column))
                body.append(" & ".join(row) + r" \\")
        base = phases[phases.case == "base"]
        foot = ""
        if not base.empty:
            b = base.iloc[0]
            count = lambda v: f"{int(v):,}".replace(",", "{,}")
            foot = (f"Undisturbed week: {count(b.decisions)} decisions, all scores equal "
                    f"in {100 * b.share_all_equal:.2f}\\%, EDD chosen in "
                    f"{count(b.chosen_EDD)}.")
        write(f"rq2_phases_{sweep}",
              "Assignment decisions of the dynamic selection before and after the disruptions "
              "(decisions that invoked the solver, pooled over 50 replications; tour "
              "preparation and shift-start decisions excluded). Equal: share of decisions with all "
              "three candidate scores equal; EDD, EDD-SPT, Give-up: decisions selecting the "
              "algorithm. Phases are bounded by the disruption times of the resolved scenario "
              "and the shift end of the disruption day (simulated clock times).",
              f"tab:rq2-phases{'' if sweep == 'select_common' else '-' + sweep}",
              "@{}llrrrrr@{}",
              [r"Case & Phase & Decisions & Equal (\%) & EDD & EDD-SPT & Give-up \\"],
              body, foot=foot)
    return differs


def rq2_nogaps(runs: pd.DataFrame, paired: pd.DataFrame) -> None:
    src_r, src_p = "rq2/runs_select_common_nogaps.csv", "rq2/paired_select_common_nogaps.csv"
    body = []
    for case in ("S2_full", "S4_full", "S24_full"):
        g = runs[runs.scenario == case]
        row = [case_label(case)]
        for measure, digits in (("late", 2), ("tard_min", 1)):
            for config in ("algo_edd", "algo_selection"):
                v = g[g.policy == config][measure].mean()
                row.append(note("tab:rq2-nogaps", case, f"{measure} {SHORT[config]}",
                                num(v, digits), src_r, f"scenario={case}, policy={config}",
                                f"mean of {measure}"))
            q = paired[(paired.scenario == case) & (paired.policy == "algo_selection")
                       & (paired.against == "algo_edd") & (paired.measure == measure)].iloc[0]
            row.append(note("tab:rq2-nogaps", case, f"{measure} diff",
                            ci(q["diff"], q.ci_low, q.ci_high, digits), src_p,
                            f"scenario={case}, policy=algo_selection, against=algo_edd, "
                            f"measure={measure}", "diff [ci_low, ci_high] (95% t)"))
        body.append(" & ".join(row) + r" \\")
    header = [r" & \multicolumn{3}{c}{Late orders per week} & "
              r"\multicolumn{3}{c}{Tardiness (min per week)} \\",
              r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
              r"Case & EDD & Selection & Difference [95\% CI] & EDD & Selection & "
              r"Difference [95\% CI] \\"]
    write("rq2_nogaps", "Fixed EDD and dynamic selection under the lower-workload "
          "processing-time fit (long confirmation intervals excluded); means and paired "
          "differences (selection minus fixed EDD) over 50 matched replications.",
          "tab:rq2-nogaps", "@{}lrrrrrr@{}", header, body)


def rq2_runtime(timing: pd.DataFrame, runs: pd.DataFrame) -> None:
    src_t, src_r = "rq2/timing_select_common.csv", "rq2/runs_select_common.csv"
    body = []
    full = runs[runs.scenario.str.endswith("_full") | (runs.scenario == "base")]
    for config in CONFIGS:
        t = timing[timing.decisions == config]
        g = full[full.policy == config]
        row = [CONFIG_NAME[config],
               note("tab:rq2-runtime", config, "wall", f"{t.wall_s.mean():.1f}", src_t,
                    f"decisions={config}", "wall-clock seconds of one simulated week, "
                    f"mean of {len(t)} runs"),
               note("tab:rq2-runtime", config, "decision", f"{t.decision_s.mean():.1f}", src_t,
                    f"decisions={config}", "seconds in decisions (solve+conversion+apply)"),
               note("tab:rq2-runtime", config, "ms per assignment, one core",
                    f"{t.solve_ms_per_assignment.mean():.1f}", src_t, f"decisions={config}",
                    "solver ms per solved assignment decision in the timed runs"),
               note("tab:rq2-runtime", config, "ms per assignment, sweep",
                    f"{g.solve_ms_mean.mean():.1f}", src_r,
                    f"policy={config}, base and full-volume cases",
                    "mean over runs of mean solve ms per solved assignment decision")]
        body.append(" & ".join(row) + r" \\")
    write("rq2_runtime", "Computation time. One simulated week (S2, full volume, replication "
          "0) run alone in one process on an Intel Xeon w5-2445 (10 cores, 20 threads; load "
          "average 4.5--5.7), mean of two repetitions: wall-clock time, time spent in "
          "decisions, and solver time per solved assignment decision. Last column: solver time "
          "per solved assignment decision in the sweep (undisturbed and full-volume runs, 10 "
          "parallel workers on the same machine).", "tab:rq2-runtime",
          "@{}lrrrr@{}", [r" & \multicolumn{3}{c}{One week, one process} & Sweep \\",
                          r"\cmidrule(lr){2-4}\cmidrule(l){5-5}",
                          r"Configuration & Wall (s) & Decisions (s) & Per decision (ms) & "
                          r"Per decision (ms) \\"], body)


def main() -> None:
    LATEX.mkdir(parents=True, exist_ok=True)
    k = pd.read_csv(REPORT / "policy_kpis_runs.csv")
    rq1_affected(k)
    rq1_kpis(k)
    rq1_contrasts(k)
    rq1_redistribution(k, pd.read_csv(REPORT / "part2_combined.csv"))
    for sweep in ("select_common",):
        if not (SELECTION / f"runs_{sweep}.csv").exists():
            continue
        runs = pd.read_csv(SELECTION / f"runs_{sweep}.csv")
        paired = pd.read_csv(SELECTION / f"paired_{sweep}.csv")
        phases = (pd.read_csv(SELECTION / f"phases_{sweep}.csv")
                  if (SELECTION / f"phases_{sweep}.csv").exists() else pd.DataFrame())
        differs = rq2_tables(sweep, runs, paired, phases)
        print("RQ2 cases with an interval excluding zero:", differs)
        if (SELECTION / "timing_select_common.csv").exists():
            rq2_runtime(pd.read_csv(SELECTION / "timing_select_common.csv"), runs)
    if (SELECTION / "runs_select_common_nogaps.csv").exists():
        rq2_nogaps(pd.read_csv(SELECTION / "runs_select_common_nogaps.csv"),
                   pd.read_csv(SELECTION / "paired_select_common_nogaps.csv"))
    pd.DataFrame(SOURCES).to_csv(LATEX / "source_map.csv", index=False)
    print(f"{len(list(LATEX.glob('*.tex')))} tables, {len(SOURCES)} numbers mapped")


if __name__ == "__main__":
    main()
