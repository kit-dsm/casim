"""Part I: individual-order processing time of the final time model.

No fitting and no simulation runs. The script reads the runs of
``scripts/ijpe/capacity_validation.py`` with FIFO as a pull
(``outputs/capacity_fifo``) and the anchored replays of
``scripts/ijpe/order_validation.py`` (``outputs/order_validation``).

The sample is the one-person orders of ``credibility.py``: orders whose scan
window overlaps no other order of their login. An order's duration is its
first line start to its last line end, in the WMS and in CASIM
(``first_pick_start`` to ``last_pick_end``: the walk from and to the depot and
the tour setup lie outside it in both). The WMS duration is also given net of
the breaks the fit finds inside the order (``capacity_validation._wms``).

For configuration C (fitted line time with order factor, setup and breaks,
each day fitted on the other five; 30 replications) each order's expected
duration is its mean over the replications and its 90 % interval the 5th to
95th percentile of the replications. An order's duration depends only on its
own line draws (stream seeded by seed, day and order) and its route, not on
assignment, so FIFO and EDD give the same durations.

Context, on the same orders: A, the submitted deterministic model (19 s per
line, one run), and the anchored replay of P1.2 with the Monday-to-Wednesday
fit and the leave-one-day-out fit (model span from the walk to the first
line, ``replay.compare_run``), over all its orders as well, which reproduces
``validation.md``.

Writes order-level rows to ``outputs/order_time_validation`` (ignored) and
prints aggregates only.

    python -m scripts.ijpe.order_time_validation
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scenarios.ijpe.source import STUDY_DAYS, day_lines
from scripts.ijpe import OUTPUTS
from scripts.ijpe.capacity_validation import break_spells, one_person_orders
from scripts.ijpe.fit_non_picking import _merged, calibrated_source, foreign_records

RUNS = OUTPUTS / "capacity_fifo"
REPLAY = OUTPUTS / "order_validation"
DIRECTORY = OUTPUTS / "order_time_validation"
SEEDS = 30
SIZE_EDGES = (0, 20, 40, 60, 80, np.inf)
SIZE_LABELS = ("1–20", "21–40", "41–60", "61–80", "over 80")
HELD_OUT = ("2026-04-11", "2026-04-16", "2026-04-17")     # of the Mon–Wed fit


def _inside(low, high, pickers, spells) -> np.ndarray:
    """Seconds of each [low, high] covered by its login's intervals."""
    return np.array([sum(max(0.0, min(h, b) - max(l, a)) for a, b in spells.get(p, ()))
                     for l, h, p in zip(low, high, pickers)])


def wms_orders(day: str) -> pd.DataFrame:
    """Every located order of the day: lines, login, recorded span (s), and
    whether it is a one-person order with the breaks and foreign records inside."""
    lines, _ = day_lines(day)
    clean = one_person_orders(lines)
    midnight = pd.Timestamp(day)
    frame = lines.groupby("order").agg(lines=("row", "size"), picker=("picker", "first"),
                                       start=("start", "min"), end=("end", "max"))
    frame.index = frame.index.astype(int)
    low = (frame["start"] - midnight).dt.total_seconds().to_numpy()
    high = (frame["end"] - midnight).dt.total_seconds().to_numpy()
    source = calibrated_source(day)
    login = {index: picker for picker, index in source.picker_ids.items()}
    foreign = {login[p]: _merged([tuple(map(float, i)) for i in v])
               for p, v in foreign_records(source).items()}
    return pd.DataFrame({
        "day": day, "lines": frame["lines"].to_numpy(), "one_person": frame.index.isin(clean),
        "first_s": low, "recorded_min": (high - low) / 60,
        "break_min": _inside(low, high, frame["picker"], break_spells(day)) / 60,
        "foreign_min": _inside(low, high, frame["picker"], foreign) / 60,
    }, index=frame.index.rename("order"))


def model_spans(root, ids) -> pd.Series:
    orders = pd.read_csv(root / "facts" / "orders.csv").set_index("order_id")
    orders = orders.reindex(ids)
    return (orders["last_pick_end"] - orders["first_pick_start"]) / 60


def replay_spans(root, ids) -> pd.Series:
    """The span of ``replay.compare_run``: walk start of the first line to the last pick end."""
    picks = pd.read_csv(root / "facts" / "picks.csv")
    g = picks.groupby("order_id")
    return ((g["pick_end"].max() - g["walk_start"].min()) / 60).reindex(ids)


def collect() -> pd.DataFrame:
    frames = []
    for day in STUDY_DAYS:
        wms = wms_orders(day)
        ids = wms.index
        draws = pd.concat({seed: model_spans(RUNS / "C" / f"seed{seed:02d}" / day, ids)
                           for seed in range(SEEDS)
                           if (RUNS / "C" / f"seed{seed:02d}" / day / "facts").exists()},
                          axis=1)
        b = pd.concat({seed: model_spans(RUNS / "B" / f"seed{seed:02d}" / day, ids)
                       for seed in range(SEEDS)}, axis=1)
        wms["C_runs"] = draws.notna().sum(axis=1)
        wms["C_mean"] = draws.mean(axis=1)
        wms["C_sd"] = draws.std(axis=1, ddof=1)
        wms["C_p05"] = draws.quantile(0.05, axis=1)
        wms["C_p95"] = draws.quantile(0.95, axis=1)
        wms["C_rank"] = draws.lt(wms["recorded_min"] - wms["break_min"], axis=0).sum(axis=1)
        wms["B_equals_C"] = (b - draws).abs().max(axis=1) < 1e-6
        wms["A"] = model_spans(RUNS / "A" / "seed00" / day, ids)
        wms["replay_lodo"] = replay_spans(REPLAY / "leave_one_day_out" / day, ids)
        if day in HELD_OUT:
            wms["replay_monwed"] = replay_spans(REPLAY / "mon_wed" / day, ids)
        frames.append(wms)
    frame = pd.concat(frames)
    frame["net_min"] = frame["recorded_min"] - frame["break_min"]
    frame["size"] = pd.cut(frame["lines"], SIZE_EDGES, labels=SIZE_LABELS)
    return frame


def errors(model: pd.Series, observed: pd.Series) -> dict:
    e = (model - observed).dropna()
    return {"orders": len(e), "bias": e.mean(), "MAE": e.abs().mean(),
            "RMSE": float(np.sqrt((e ** 2).mean()))}


def c_row(group: pd.DataFrame, observed: str = "net_min") -> dict:
    """Errors of C's expected duration, and the interval and dispersion checks."""
    obs = group[observed]
    inside = (obs >= group["C_p05"]) & (obs <= group["C_p95"])
    return {**errors(group["C_mean"], obs),
            "obs SD": obs.std(ddof=1),
            "R2": 1 - ((group["C_mean"] - obs) ** 2).mean() / obs.var(ddof=0),
            "corr": np.corrcoef(group["C_mean"], obs)[0, 1],
            "model SD (rms)": float(np.sqrt((group["C_sd"] ** 2).mean())),
            "in 90 %": inside.mean(),
            "below": (obs < group["C_p05"]).mean(), "above": (obs > group["C_p95"]).mean()}


def main() -> None:
    pd.set_option("display.width", 220)
    frame = collect()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DIRECTORY / "orders.csv")
    clean = frame[frame["one_person"]]

    print("Completeness")
    print(f"  located orders {len(frame)}, one-person {len(clean)}; per day "
          f"{clean.groupby('day').size().to_dict()}")
    print(f"  one-person orders with fewer than {SEEDS} C runs: "
          f"{int((clean['C_runs'] < SEEDS).sum())}; missing in A: {int(clean['A'].isna().sum())};"
          f" in the anchored replay: {int(clean['replay_lodo'].isna().sum())}")
    print(f"  WMS spans missing: {int(clean['recorded_min'].isna().sum())}; "
          f"B spans equal to C: {int(clean['B_equals_C'].sum())} of {len(clean)}")
    print(f"  orders with a break inside: {int((clean['break_min'] > 0).sum())} "
          f"({clean['break_min'].sum() / 60:.1f} h); with foreign records inside: "
          f"{int((clean['foreign_min'] > 0).sum())} ({clean['foreign_min'].sum() / 60:.1f} h)")

    print("\nC, expected duration against the WMS net of breaks (minutes)")
    rows = {"all": c_row(clean)}
    rows |= {f"day {d}": c_row(g) for d, g in clean.groupby("day")}
    rows |= {f"size {s}": c_row(g) for s, g in clean.groupby("size", observed=True)}
    table = pd.DataFrame(rows).T
    table.to_csv(DIRECTORY / "c_net.csv")
    print(table.round(3).to_string())

    print("\nRobustness: orders without a break inside (WMS recorded = net)")
    nobreak = clean[clean["break_min"] == 0]
    rows = {"all": c_row(nobreak)}
    rows |= {f"day {d}": c_row(g) for d, g in nobreak.groupby("day")}
    rows |= {f"size {s}": c_row(g) for s, g in nobreak.groupby("size", observed=True)}
    rows["no break, no foreign record"] = c_row(nobreak[nobreak["foreign_min"] == 0])
    table = pd.DataFrame(rows).T
    table.to_csv(DIRECTORY / "c_nobreak.csv")
    print(table.round(3).to_string())

    print("\nC against the WMS as recorded (breaks inside left in)")
    print(pd.DataFrame({"all": c_row(clean, "recorded_min")}).T.round(3).to_string())

    print("\nRank of the WMS net duration among the 30 replications (0 = below all)")
    ranks = pd.cut(clean["C_rank"], [-1, 0, 2, 9, 19, 26, 29, 30],
                   labels=["0", "1-2", "3-9", "10-19", "20-26", "27-28", "29-30"])
    print(ranks.value_counts(sort=False).to_string())

    print("\nContext: other models and cohorts (minutes)")
    held = frame[frame["day"].isin(HELD_OUT)]
    held_clean = held[held["one_person"]]
    context = {
        "P1.2 Mon-Wed fit, 586 held-out orders, recorded": errors(
            held["replay_monwed"], held["recorded_min"]),
        "P1.2 LODO fit, 1,414 orders, recorded": errors(
            frame["replay_lodo"], frame["recorded_min"]),
        "P1.2 Mon-Wed fit, held-out one-person, recorded": errors(
            held_clean["replay_monwed"], held_clean["recorded_min"]),
        "P1.2 Mon-Wed fit, held-out one-person, net": errors(
            held_clean["replay_monwed"], held_clean["net_min"]),
        "P1.2 LODO fit, one-person, recorded": errors(
            clean["replay_lodo"], clean["recorded_min"]),
        "P1.2 LODO fit, one-person, net": errors(clean["replay_lodo"], clean["net_min"]),
        "A submitted, one-person, net": errors(clean["A"], clean["net_min"]),
        "C mean, held-out days of P1.2, one-person, net": errors(
            held_clean["C_mean"], held_clean["net_min"]),
        "C mean, one-person, net": errors(clean["C_mean"], clean["net_min"]),
        "C replication 0, one-person, net": errors(model_spans_all(clean), clean["net_min"]),
        "no model: six-day mean of WMS net": errors(
            pd.Series(clean["net_min"].mean(), index=clean.index), clean["net_min"]),
    }
    table = pd.DataFrame(context).T
    table.to_csv(DIRECTORY / "context.csv")
    print(table.round(2).to_string())

    print("\nDistribution, one-person orders, minutes: mean / p10 / p50 / p90")
    for label, values in (("WMS net", clean["net_min"]), ("WMS recorded", clean["recorded_min"]),
                          ("C expected per order", clean["C_mean"])):
        q = np.quantile(values, [.1, .5, .9])
        print(f"  {label:22s} {values.mean():5.1f} / {q[0]:5.1f} / {q[1]:5.1f} / {q[2]:5.1f}")


def model_spans_all(clean: pd.DataFrame) -> pd.Series:
    """C's durations of replication 0, for the one-person orders."""
    parts = [model_spans(RUNS / "C" / "seed00" / day, group.index)
             for day, group in clean.groupby("day")]
    return pd.concat(parts).reindex(clean.index)


if __name__ == "__main__":
    main()
