"""Earliest reliable departure for Scenario 2's early request (IJPE week).

At Thursday 09:30 the stores of Scenario 2 ask to leave at 11:00 instead of
14:00. Each candidate departure d is one plain ``casim run`` of
``scenarios/ijpe_week`` (EDD pull, ``variants=scenario2``) with the affected
orders' deadline set to d - 30 min at 09:30; d = 14:00 keeps the original
deadline 13:30 and is the reference (the same orders are marked affected).
Candidates share a process-time seed per replication, so their histories are
identical until 09:30 (``check_shared_history``).

Per run: the readiness of the affected group (completion of its last order),
whether it meets d - 30 min, and the unaffected orders' lateness. Unaffected
effects are paired with the reference of the same seed.

Outputs go to ``scenarios/ijpe_week/outputs/departure/`` (ignored by git):
CASIM's outputs per run and ``runs.csv`` with one row of aggregates per run.

    python -m scripts.ijpe.departure_feasibility run --seeds 0-9 --workers 8
    python -m scripts.ijpe.departure_feasibility summary
"""

from __future__ import annotations

import argparse
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
from scipy.stats import beta

from casim.run import compose_scenario, run

SCENARIO = Path("scenarios/ijpe_week")
OUT = SCENARIO / "outputs" / "departure"
THURSDAY_S = 5 * 86400.0            # midnight of 16 April, seconds from 11 April
REQUEST_S = THURSDAY_S + 9.5 * 3600
ENVELOPE_S = THURSDAY_S + 12 * 3600  # throughput validated up to 12:00 (P1.7)
DEPARTURES = ("11:00", "11:15", "11:30", "12:00", "12:30", "14:00")
REFERENCE = "14:00"
VOLUMES = {"V1": [], "V5": ["source.disruptions.scenario2.orders.list=S2_v5_fixed"]}


def deadline(departure: str) -> str:
    hours, minutes = map(int, departure.split(":"))
    total = hours * 60 + minutes - 30
    return f"2026-04-16 {total // 60:02d}:{total % 60:02d}"


def run_case(task: tuple[str, str, int]) -> dict:
    volume, departure, seed = task
    out = (OUT / f"{volume}__{departure.replace(':', '')}__s{seed}").resolve()
    cfg = compose_scenario(SCENARIO, [
        "variants=scenario2", *VOLUMES[volume], f"source.times.seed={seed}",
        f"source.disruptions.scenario2.due='{deadline(departure)}'",
        "+source.disruptions.scenario2.only_earlier=false"], out)
    run(cfg)
    orders = pd.read_csv(out / "facts" / "orders.csv")
    affected = orders[orders["affected"]]
    unaffected = orders[~orders["affected"]]
    due = float(affected["due_date"].iloc[0])
    assert (affected["due_date"] == due).all()
    ready = affected["completion"].max() if affected["completion"].notna().all() \
        else float("inf")
    late = unaffected["completion"].fillna(float("inf")) > unaffected["due_date"]
    tardy_h = ((unaffected["completion"].fillna(orders["completion"].max())
                - unaffected["due_date"]).clip(lower=0) / 3600)
    thursday = unaffected["due_date"].between(THURSDAY_S, THURSDAY_S + 86400)
    inside = unaffected["due_date"] <= ENVELOPE_S
    return {"volume": volume, "departure": departure, "seed": seed,
            "affected": len(affected), "deadline_s": due, "ready_s": ready,
            "on_time": bool(ready <= due), "wait_min": max(0.0, ready - due) / 60,
            "unaff_late": int(late.sum()), "unaff_late_thu": int((late & thursday).sum()),
            "unaff_late_thu_inside": int((late & thursday & inside).sum()),
            "unaff_tard_h": float(tardy_h.sum()),
            "unaff_tard_h_thu": float(tardy_h[thursday].sum()),
            "unaff_tard_h_thu_inside": float(tardy_h[thursday & inside].sum())}


def check_shared_history(volume: str, seed: int) -> None:
    """Every candidate of a seed commits the same tours, at the same times and to the
    same pickers, before the request at 09:30."""
    columns = ["tour_id", "picker_id", "commit_time", "start", "end", "order_ids"]
    frames = []
    for departure in DEPARTURES:
        tours = pd.read_csv(OUT / f"{volume}__{departure.replace(':', '')}__s{seed}"
                            / "facts" / "tours.csv")
        frames.append(tours.loc[tours["commit_time"] < REQUEST_S, columns]
                      .sort_values("tour_id").reset_index(drop=True))
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frame, frames[0])


def clopper_pearson(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval of a binomial proportion."""
    alpha = 1 - level
    low = 0.0 if successes == 0 else beta.ppf(alpha / 2, successes, n - successes + 1)
    high = 1.0 if successes == n else beta.ppf(1 - alpha / 2, successes + 1, n - successes)
    return float(low), float(high)


def summary(runs: pd.DataFrame) -> pd.DataFrame:
    ref = runs[runs["departure"] == REFERENCE].set_index(["volume", "seed"])
    rows = []
    for (volume, departure), group in runs.groupby(["volume", "departure"]):
        paired = group.set_index(["volume", "seed"])
        extra_late = paired["unaff_late_thu"] - ref.loc[paired.index, "unaff_late_thu"]
        extra_h = paired["unaff_tard_h_thu"] - ref.loc[paired.index, "unaff_tard_h_thu"]
        extra_in = (paired["unaff_late_thu_inside"]
                    - ref.loc[paired.index, "unaff_late_thu_inside"])
        extra_in_min = 60 * (paired["unaff_tard_h_thu_inside"]
                             - ref.loc[paired.index, "unaff_tard_h_thu_inside"])
        n, k = len(group), int(group["on_time"].sum())
        low, high = clopper_pearson(k, n)
        rows.append({"volume": volume, "departure": departure, "n": n, "on_time": k,
                     "p": k / n, "p_low": low, "p_high": high,
                     "wait_min_mean": group["wait_min"].mean(),
                     "wait_min_max": group["wait_min"].max(),
                     "extra_late_thu_mean": extra_late.mean(),
                     "extra_late_thu_max": extra_late.max(),
                     "extra_late_thu_inside_mean": extra_in.mean(),
                     "extra_late_thu_inside_max": extra_in.max(),
                     "share_seeds_extra_late_inside": (extra_in > 0).mean(),
                     "extra_tard_min_inside_mean": extra_in_min.mean(),
                     "extra_tard_min_inside_max": extra_in_min.max(),
                     "ready_h_mean": (group["ready_s"].mean() - THURSDAY_S) / 3600,
                     "ready_h_p90": (group["ready_s"].quantile(0.9) - THURSDAY_S) / 3600,
                     "extra_tard_h_thu_mean": extra_h.mean(),
                     "extra_tard_h_thu_sd": extra_h.std(),
                     "unaff_late_thu_mean": group["unaff_late_thu"].mean()})
    return pd.DataFrame(rows)


def seeds(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "summary"))
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--volumes", default="V1,V5")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    path = OUT / "runs.csv"
    if args.action == "run":
        todo = [(volume, departure, seed) for volume in args.volumes.split(",")
                for seed in seeds(args.seeds) for departure in DEPARTURES]
        with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            rows = []
            for row in pool.imap_unordered(run_case, todo):
                rows.append(row)
                print(f"{row['volume']} {row['departure']} s{row['seed']:<3} "
                      f"on_time={row['on_time']} wait={row['wait_min']:.1f} min "
                      f"unaff_late_thu={row['unaff_late_thu']}", flush=True)
        frame = pd.DataFrame(rows)
        if path.exists():
            old = pd.read_csv(path)
            keys = ["volume", "departure", "seed"]
            old = old.merge(frame[keys], on=keys, how="left", indicator=True)
            frame = pd.concat([old[old["_merge"] == "left_only"].drop(columns="_merge"),
                               frame])
        frame.sort_values(["volume", "departure", "seed"]).to_csv(path, index=False)
        for volume, seed in frame[["volume", "seed"]].drop_duplicates().itertuples(index=False):
            check_shared_history(volume, int(seed))
        print("shared history before 09:30: identical for every seed")
    runs = pd.read_csv(path)
    table = summary(runs)
    table.to_csv(OUT / "summary.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
