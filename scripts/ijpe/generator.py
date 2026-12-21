"""Fit an order generator on the canonical IJPE tables and generate weeks.

The partner allows a generated or fitted order stream to be published, not
the recorded one (plan, P5 release). The generator is fitted on
``scenarios/ijpe/data/canonical`` and writes the same canonical format, so a
generated week runs as ``source.tables`` of ``scenarios/ijpe``.

An order is a zone order of a store-day. Each store-day is a profile (its zone
orders and their line counts) resampled from the same day, the draw whose
total lines come closest to the recorded day; stores are drawn by frequency
without replacement. A zone order includes each article stored in the zone's
aisles with a probability proportional to its share of the zone's lines
(systematic sampling), so article frequencies match; each line takes a
quantile of its article's recorded quantities through a normal score with a
per-store effect (one fitted share of variance between stores), so stores that
order large quantities do so on every line and day. (Generator G3 of the
revision; G0 to G2, simpler variants, are in the archive.)

Zones are found in the data: the two most frequent disjoint sets of aisles
that orders cover; every aisle belongs to the zone whose set holds it, and an
order to the zone with most of its lines. Articles keep their pick position;
article, store and order identifiers are new. Generated tables go to
``scenarios/ijpe/data/generated/G3_<seed>/`` (ignored with the confidential data
until the partner approves a release); only aggregates are printed.
``scripts/ijpe/data.py`` draws Scenario 3's new store order with ``zone_order``.

    python -m scripts.ijpe.generator --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from scripts.ijpe import CANONICAL, DATA

OUT = DATA / "generated"
RELEASE = "05:30"
NORMAL = NormalDist()
DRAWS = 200  # store-day profile samples per day; the one closest to the day's lines is kept


def load(tables: Path = CANONICAL) -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = pd.read_csv(tables / "orders.csv")
    wanted = {"order_id", "article", "quantity", "x", "y", "volume"}
    lines = pd.read_csv(tables / "lines.csv", usecols=lambda column: column in wanted)
    return orders, lines.merge(orders[["order_id", "day", "customer"]], on="order_id")


def aisle_of(lines: pd.DataFrame) -> pd.Series:
    """Aisle number from the rack face: two neighbouring faces form an aisle."""
    faces = sorted(lines["x"].round(-2).unique())
    rank = {face: i // 2 + 1 for i, face in enumerate(faces)}
    return lines["x"].round(-2).map(rank)


def zone_of(lines: pd.DataFrame) -> dict[int, int]:
    """Aisle to zone: the two most frequent disjoint aisle sets of orders."""
    sets = lines.groupby("order_id")["aisle"].agg(lambda s: frozenset(s))
    ranked = [s for s, _ in Counter(sets).most_common() if len(s) > 1]
    first = ranked[0]
    second = next(s for s in ranked if not s & first)
    zones = {a: 0 for a in first} | {a: 1 for a in second}
    for aisle in lines["aisle"].unique():
        if aisle not in zones:
            near = min(zones, key=lambda a: abs(a - aisle))
            zones[aisle] = zones[near]
    return zones


def fit(orders: pd.DataFrame, lines: pd.DataFrame) -> dict:
    lines = lines.assign(aisle=aisle_of(lines))
    zones = zone_of(lines)
    lines["zone"] = lines["aisle"].map(zones)
    order_zone = lines.groupby("order_id")["zone"].agg(lambda s: s.value_counts().idxmax())
    lines["order_zone"] = lines["order_id"].map(order_zone)
    articles = lines.groupby("article").agg(x=("x", "first"), y=("y", "first"), picks=("x", "size"))
    return {
        "days": sorted(orders["day"].unique()),
        "store_days_per_day": orders.groupby("day")["customer"].nunique().to_dict(),
        "store_freq": orders["customer"].value_counts(normalize=True),
        "articles": articles,
        "zone_pool": {
            z: lines[lines["zone"] == z]["article"].value_counts() for z in sorted(set(zones.values()))},
        "day_profiles": {
            day: [tuple(sorted(p)) for p in group.groupby(["customer"])[["order_zone", "n"]]
                  .apply(lambda g: list(zip(g["order_zone"], g["n"])))]
            for day, group in lines.groupby(["day", "customer", "order_id"], as_index=False)
            .agg(order_zone=("order_zone", "first"), n=("article", "size")).groupby("day")},
        # the stores of each day, in the order of day_profiles (both sorted by store)
        "day_stores": {day: sorted(group.unique()) for day, group in lines.groupby("day")["customer"]},
        "day_lines": lines.groupby("day").size().to_dict(),
        "sorted_quantities": lines.groupby("article")["quantity"].apply(np.sort).to_dict(),
        "store_share": store_share(lines),
        # m³ per unit of an article (canonical volume per line over its quantity); 0 without volumes
        "unit_volume": (lines["volume"] / lines["quantity"]).groupby(lines["article"]).median().to_dict()
        if "volume" in lines else {},
    }


def store_share(lines: pd.DataFrame) -> float:
    """Share of the variance of quantity normal scores that lies between stores.

    A line's score is the normal quantile of its quantity's mid-rank among its
    article's recorded quantities; the between-store variance is the variance of
    the store means less their sampling variance (one-way random effects).
    """
    rank = lines.groupby("article")["quantity"].rank(method="average")
    count = lines.groupby("article")["quantity"].transform("size")
    score = ((rank - 0.5) / count).clip(1e-6, 1 - 1e-6).map(NORMAL.inv_cdf)
    by_store = score.groupby(lines["customer"])
    within = by_store.var().mean()
    between = by_store.mean().var() - (by_store.var() / by_store.size()).mean()
    return float(np.clip(between / (between + within), 0.0, 1.0))


def _systematic(rng, pool: pd.Series, n: int) -> np.ndarray:
    """n distinct articles, each included with probability n times its share."""
    ids, share = pool.index.to_numpy(), pool.to_numpy(float) / pool.sum()
    n = min(n, len(ids))
    order = rng.permutation(len(ids))
    ids, weight = ids[order], n * share[order]
    capped = np.zeros(len(ids), bool)
    while (weight > 1).any():  # an article cannot be in an order twice
        capped |= weight >= 1
        weight[capped] = 1.0
        rest = ~capped
        weight[rest] *= (n - capped.sum()) / weight[rest].sum()
    points = rng.uniform() + np.arange(n)
    return ids[np.searchsorted(np.cumsum(weight), points, side="right").clip(max=len(ids) - 1)]


def zone_order(cal: dict, rng, zone, n_lines: int, effect: float) -> list[tuple]:
    """The lines of one G3 zone order: (article, quantity, x, y, volume)."""
    rows = []
    for article in _systematic(rng, cal["zone_pool"][zone], n_lines):
        score = effect + rng.normal(0.0, np.sqrt(1.0 - cal["store_share"]))
        values = cal["sorted_quantities"][article]
        quantity = int(values[min(int(NORMAL.cdf(score) * len(values)), len(values) - 1)])
        x, y = cal["articles"].at[article, "x"], cal["articles"].at[article, "y"]
        rows.append((article, quantity, x, y, quantity * cal["unit_volume"].get(article, 0.0)))
    return rows


def _closest(rng, profiles, pool: np.ndarray, size: int, target: float) -> np.ndarray:
    """``size`` profiles drawn from ``pool``: of DRAWS draws, the one whose total
    lines come closest to ``target``."""
    draws = [rng.choice(pool, size=size) for _ in range(DRAWS)]
    totals = [sum(n for i in d for _, n in profiles[i]) for d in draws]
    return draws[int(np.argmin(np.abs(np.array(totals) - target)))]


def generate(cal: dict, seed: int, name_stores=None, slot_of=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``name_stores``: recorded stores to their new names (default ``S001``, ... by
    frequency). ``slot_of``: a store's departure slot; with it, each day keeps its
    recorded stores, and a store's store-day profile is drawn from the profiles of
    that day's stores of the same slot, closest to the slot's recorded lines, so
    every departure keeps its load (``scripts.ijpe.release``)."""
    rng = np.random.default_rng(seed)
    stores = cal["store_freq"]
    store_name = (name_stores(stores.index) if name_stores
                  else {s: f"S{i:03d}" for i, s in enumerate(stores.index, 1)})
    popularity = cal["articles"]["picks"]
    order_rows, line_rows = [], []
    store_effect = {}
    for day in cal["days"]:
        profiles, target = cal["day_profiles"][day], cal["day_lines"][day]
        m = cal["store_days_per_day"][day]
        if slot_of is None:
            draws = [rng.integers(len(profiles), size=m) for _ in range(DRAWS)]
            totals = [sum(n for i in d for _, n in profiles[i]) for d in draws]
            chosen = draws[int(np.argmin(np.abs(np.array(totals) - target)))]
            present = rng.choice(stores.index, size=m, replace=False, p=stores.to_numpy())
        else:
            present = cal["day_stores"][day]
            slots = np.array([slot_of(store) for store in present])
            chosen = np.empty(len(present), int)
            for slot in np.unique(slots):
                pool = np.flatnonzero(slots == slot)
                lines_of_slot = sum(n for i in pool for _, n in profiles[i])
                chosen[pool] = _closest(rng, profiles, pool, len(pool), lines_of_slot)
        for store, i in zip(present, chosen):
            for zone, n_lines in profiles[i]:
                order_id = 9_000_000 + len(order_rows)  # the source reads integer order ids
                order_rows.append((order_id, day, f"{day} {RELEASE}", store_name[store]))
                effect = store_effect.setdefault(store, rng.normal(0.0, np.sqrt(cal["store_share"])))
                line_rows.extend((order_id, *row)
                                 for row in zone_order(cal, rng, zone, int(n_lines), effect))
    orders = pd.DataFrame(order_rows, columns=["order_id", "day", "release", "customer"])
    lines = pd.DataFrame(line_rows, columns=["order_id", "article", "quantity", "x", "y", "volume"])
    # New integer article ids by pick frequency (the source reads integers).
    article_name = {a: i for i, a in enumerate(popularity.sort_values(ascending=False).index, 1)}
    return orders, lines.assign(article=lines["article"].map(article_name))


def write(orders: pd.DataFrame, lines: pd.DataFrame, name: str) -> Path:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    orders.to_csv(out / "orders.csv", index=False)
    lines.to_csv(out / "lines.csv", index=False)
    shutil.copy2(CANONICAL / "layout.csv", out / "layout.csv")
    return out


def statistics(orders: pd.DataFrame, lines: pd.DataFrame) -> dict:
    """Aggregates of a week that matter to the model."""
    lines = lines.merge(orders[["order_id", "day", "customer"]], on="order_id", suffixes=("", "_o"))
    lines = lines.assign(aisle=aisle_of(lines))
    per_order = lines.groupby("order_id").agg(n=("article", "size"), aisles=("aisle", "nunique"),
                                              faces=("x", "nunique"))
    store_day = lines.groupby(["day", "customer"]).size().sort_values(ascending=False)
    picks = lines["article"].value_counts()
    share = lines["aisle"].value_counts(normalize=True).sort_index()
    return {
        "orders": len(orders),
        "lines": len(lines),
        "store-days": orders.groupby("day")["customer"].nunique().sum(),
        "lines/order p10": per_order["n"].quantile(.1),
        "lines/order p50": per_order["n"].median(),
        "lines/order p90": per_order["n"].quantile(.9),
        "aisles/order mean": per_order["aisles"].mean(),
        "orders with <= 2 aisles": (per_order["aisles"] <= 2).mean(),
        "orders with >= 6 aisles": (per_order["aisles"] >= 6).mean(),
        "rack faces/order p50": per_order["faces"].median(),
        "share of lines, aisles 7-8": share.loc[share.index >= 7].sum(),
        "share of lines, top 50 articles": picks.head(50).sum() / len(lines),
        "articles picked": lines["article"].nunique(),
        "quantity/line p50": lines["quantity"].median(),
        "quantity/line p90": lines["quantity"].quantile(.9),
        "orders/store-day mean": orders.groupby(["day", "customer"]).size().mean(),
        "lines/store-day p90": store_day.quantile(.9),
        "share of lines, top 10 % store-days": store_day.head(max(1, len(store_day) // 10)).sum()
        / len(lines),
    }


def main(seeds: list[int]) -> None:
    orders, lines = load()
    cal = fit(orders, lines)
    table = {"recorded": statistics(orders, lines.drop(columns=["day", "customer"]))}
    rows = []
    for seed in seeds:
        g_orders, g_lines = generate(cal, seed)
        write(g_orders, g_lines, f"G3_{seed}")
        rows.append(statistics(g_orders, g_lines))
    table[f"G3 (mean of {len(seeds)})"] = pd.DataFrame(rows).mean()
    print(pd.DataFrame(table).to_string(float_format=lambda v: f"{v:,.2f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    main(parser.parse_args().seeds)
