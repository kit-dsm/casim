"""The IJPE data: the WMS export as canonical tables, and the disruption selections.

    uv run --with openpyxl python -m scripts.ijpe.data

Prints counts and aggregates only. Three steps, in this order:

1. Cache the sheets of the confidential workbook as parquet in ``data/cache/``
   (``scripts.ijpe.wms_export``; needs openpyxl), when the cache is missing.

2. The canonical tables in ``data/canonical/`` (confidential, ignored by git),
   the only form the scenario, the fit and the report read; only this step
   reads the export:

- ``orders.csv``: ``order_id``, ``day`` (the pick date), ``release`` (05:30 of
  the day: orders are known from the start of picking), ``customer`` (store);
- ``lines.csv``: the replayed cohort, one row per line in recorded order:
  ``order_id``, ``article``, ``quantity``, ``x``, ``y`` (pick node), and the
  record: ``picker`` (login), ``start``, ``end`` (on the pick date) and ``row``
  (the sheet row), and ``weight`` (kg, GEWICHT_SOLL) and ``volume`` (m³: the
  line's packages, its weight over the package weight of the article file,
  times the package volume VOLUMEN_KOLLI). The cohort: the six study days by pick date, lines with a
  pick node (aisles 1 to 8 without aisle 10 and one location), orders of one
  login;
- ``records.csv``: every record of the export, also outside the cohort
  (``row``, ``picker``, ``pick_date``, ``start``, ``end``), for the work the fit
  counts outside the replayed lines;
- ``excluded.csv``: per day what the cohort leaves out (``day``, ``item``, ``count``);
- ``lists.csv``: the warehouse's disruption lists S1, S2, S4, S5 (``list``, ``order_id``);
- ``templates/S3.csv``: the template order of list S3, located lines;
- ``layout.csv``: the grid layout.

3. The disruption selections of the experiments (the variants of scenarios/ijpe).
   Following the partner's planning convention, an order corresponds to 2.6 TE
on average (8,182 orders = 21,286 TE), so a scenario's volume in the area is
converted into a number of orders: the TE the partner's mail names for it (S1
120, S2 100, S3 6, S4 200) times the area's share, over 2.6. Two levels:

- ``realistic``: the area's share of a warehouse volume (``area_share``). The
  area serves practically all stores of a day (174 to 205 on Monday to
  Thursday, against about 200 warehouse-wide), so its share is the area's TE
  per store and day (2.6 times its orders over its store-days, Monday to
  Thursday) over the warehouse's (about 4,500 TE for about 200 stores a day,
  submitted manuscript, Section 4.1): 0.17. The partner's 32 % is a share of
  picks, not of TE;
- ``full``: share 1, all of it in the area (a stress test).

- S1 (Monday), S2 (Thursday), S4 (Thursday): whole stores of the original
  departure on the scenario day ("13:00" is the 14:00 departure; S4's
  Thursday 10:00 is the 10:00 departure), in a neutral order (ascending
  ``store_hash``, the number the dispatch rule also uses), until their orders
  reach the target. A departure with fewer orders is taken whole. The neutral
  order keeps the moved orders average ones, for which 2.6 TE holds; largest
  first would pick larger orders. A store's departure comes from the
  scenario's own dispatch rule (``source.due_dates`` of
  ``scenarios/ijpe/scenario.yaml`` with ``scenarios.ijpe.source.store_slot``),
  so another store-to-departure rule changes the selection with it. Goods
  volume does not enter; it is printed as a description.
- S3 (Wednesday): the target rounded up, in orders of a new store drawn from
  the order generator G3 (``scripts.ijpe.generator``): zone orders of
  Wednesday store-day profiles with one store effect, seeded draws without a
  volume target (realistic one order, full three).

Selections are named lists in ``lists.csv`` (``S1_realistic``, ``S1_full``,
...) next to the warehouse's lists, and the S3 orders templates
(``templates/S3_1.csv`` to ``S3_3.csv``: the realistic level injects the
first, the full level all three), all in the confidential canonical folder.
The variants ``scenario<k>`` name the realistic level, ``scenario<k>_full`` the
full one.

The fit (``scripts/ijpe/fit.py``) reads the tables next.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import yaml

from casim.sources.grid_layout import GridLayout
from scenarios.ijpe.source import store_hash, store_slot
from scripts.ijpe import CACHE, CANONICAL, DATA, EXPORT, SCENARIO, STUDY_DAYS
from scripts.ijpe.generator import fit, load, zone_order
from scripts.ijpe.wms_export import (
    convert, day_lines, disruption_lines, disruption_orders, lines as export_lines, with_pick_date,
)

RELEASE = "05:30"
STAMP = "%Y-%m-%d %H:%M:%S.%f"


def _stamp(column: pd.Series) -> pd.Series:
    return column.dt.strftime(STAMP)


def package_weights() -> pd.Series:
    """kg per package by article number, from the partner's article file."""
    master = pd.read_excel(DATA / "lbh_kw16.xlsx", dtype=str)
    article = master["ARTIKELNR"].str.strip().str.replace(r"\.0$", "", regex=True)
    weight = master["Gewicht (kg)"].str.replace(",", ".", regex=False).astype(float)
    return pd.Series(weight.to_numpy(), index=article.to_numpy())


def volume_m3(frame: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Goods volume per line: packages (weight over package weight) times litres per package.

    MENGE_IST counts single units, not packages.
    """
    packages = frame["weight"] / frame["article"].map(weights)
    return packages * frame["package_volume"] / 1000.0


def canonical() -> None:
    weights = package_weights()
    _, locations = GridLayout().build(DATA / "layout.csv")
    nodes = GridLayout.pick_nodes(locations)
    orders, lines, excluded = [], [], []
    for day in STUDY_DAYS:
        frame, left_out = day_lines(day, nodes, CACHE)
        frame = frame.sort_values(["start", "row"])
        firsts = frame.groupby("order", sort=False).first()
        orders.append(pd.DataFrame({"order_id": firsts.index.astype(int), "day": day,
                                    "release": f"{day} {RELEASE}",
                                    "customer": firsts["customer"].to_numpy()}))
        lines.append(pd.DataFrame({
            "order_id": frame["order"].astype(int), "article": frame["article"].astype(int),
            "quantity": frame["quantity"].astype(int),
            "x": [n[0] for n in frame["node"]], "y": [n[1] for n in frame["node"]],
            "picker": frame["picker"], "start": _stamp(frame["start"]),
            "end": _stamp(frame["end"]), "row": frame["row"].astype(int),
            "weight": frame["weight"].to_numpy(), "volume": volume_m3(frame, weights).to_numpy()}))
        excluded += [{"day": day, "item": item, "count": count} for item, count in left_out.items()]
    orders, lines = pd.concat(orders, ignore_index=True), pd.concat(lines, ignore_index=True)
    records = with_pick_date(export_lines(CACHE))
    records = pd.DataFrame({"row": records["row"].astype(int), "picker": records["picker"],
                            "pick_date": records["pick_date"].dt.strftime("%Y-%m-%d"),
                            "start": _stamp(records["start"]), "end": _stamp(records["end"])})
    lists = disruption_orders(CACHE).rename(columns={"sheet": "list", "order": "order_id"})
    lists = lists[["list", "order_id"]].assign(order_id=lambda f: f["order_id"].astype(int))
    template = disruption_lines(CACHE)
    located = [nodes.get((int(a), int(h), int(p))) for a, h, p in
               zip(template["aisle"], template["house"], template["place"])]
    template = pd.DataFrame({"article": template["article"].astype(int),
                             "quantity": template["quantity"].astype(int),
                             "x": [n[0] if n else None for n in located],
                             "y": [n[1] if n else None for n in located]}).dropna()
    (CANONICAL / "templates").mkdir(parents=True, exist_ok=True)
    orders.to_csv(CANONICAL / "orders.csv", index=False)
    lines.to_csv(CANONICAL / "lines.csv", index=False)
    records.to_csv(CANONICAL / "records.csv", index=False)
    pd.DataFrame(excluded).to_csv(CANONICAL / "excluded.csv", index=False)
    lists.to_csv(CANONICAL / "lists.csv", index=False)
    template.to_csv(CANONICAL / "templates" / "S3.csv", index=False)
    shutil.copyfile(DATA / "layout.csv", CANONICAL / "layout.csv")
    print(f"lines without a package weight: {int(lines['volume'].isna().sum())}; "
          f"volume {lines['volume'].sum():.0f} m3 over {lines['order_id'].nunique()} orders")
    print(f"{len(orders)} orders, {len(lines)} lines, {len(records)} records, "
          f"lists {lists['list'].value_counts().to_dict()}, template {len(template)} lines")


TE_PER_ORDER = 2.6     # the partner's planning convention: TE of the average order
WAREHOUSE_TE_PER_DAY = 4500      # submitted manuscript, Section 4.1: about 4,500 roll containers
WAREHOUSE_STORES_PER_DAY = 200   # ... a day for approximately 200 customers
TYPICAL_DAYS = ("2026-04-13", "2026-04-14", "2026-04-15", "2026-04-16")  # Monday to Thursday
FULL = 1.0             # the full warehouse volume: all of the mail's TE in the area
STORE_SCENARIOS = {  # day, departure hour of the selected stores, TE of the mail
    "S1": ("2026-04-13", 14, 120),
    "S2": ("2026-04-16", 14, 100),
    "S4": ("2026-04-16", 10, 200),
}
S3 = ("2026-04-15", 6)
SEED = 2101


def slot_hour(stores: pd.Series) -> pd.Series:
    """Departure hour of each store under the week's dispatch rule."""
    rule = yaml.safe_load((SCENARIO / "scenario.yaml").read_text(encoding="utf-8"))["source"]["due_dates"]
    hours = list(rule["hours"])
    return stores.map(lambda store: hours[store_slot(store, len(hours))])


def area_share(orders: pd.DataFrame) -> float:
    """The area's share of a warehouse volume: its TE per store and day over the
    warehouse's, Monday to Thursday (Saturday and the partial Friday are not
    typical); the area serves practically all stores of a day."""
    days = orders[orders["day"].isin(TYPICAL_DAYS)]
    area = TE_PER_ORDER * len(days) / days.groupby(["day", "customer"]).ngroups
    return round(area / (WAREHOUSE_TE_PER_DAY / WAREHOUSE_STORES_PER_DAY), 2)


def levels(orders: pd.DataFrame) -> dict[str, float]:
    """Share of the mail's TE in the area per volume level."""
    return {"realistic": area_share(orders), "full": FULL}


def target_orders(mail: float, share: float) -> float:
    """A scenario's volume in the area as a number of average orders of 2.6 TE."""
    return share * mail / TE_PER_ORDER


def neutral(counts: pd.Series) -> pd.Series:
    """The stores (index) in ascending ``store_hash``, independent of their size."""
    return counts.iloc[np.argsort([store_hash(store) for store in counts.index], kind="stable")]


def fill(counts: pd.Series, target: float) -> list:
    """Whole stores in the order of ``counts`` until their orders reach ``target``."""
    chosen, total = [], 0
    for store, count in counts.items():
        if total >= target:
            break
        chosen.append(store)
        total += count
    return chosen


def store_selections(orders: pd.DataFrame, lines: pd.DataFrame):
    volume = lines.groupby("order_id")["volume"].sum()
    per_order = lines.groupby("order_id").size()
    rows, report = [], []
    for name, (day, hour, mail) in STORE_SCENARIOS.items():
        today = orders[orders["day"] == day]
        counts = today.groupby("customer")["order_id"].count()
        pool = neutral(counts[slot_hour(counts.index.to_series()) == hour])
        for level, share in levels(orders).items():
            target = target_orders(mail, share)
            stores = fill(pool, target)
            ids = today.loc[today["customer"].isin(stores), "order_id"]
            rows += [(f"{name}_{level}", int(i)) for i in ids]
            report.append({"scenario": name, "level": level, "target orders": target,
                           "departure orders": int(pool.sum()), "stores": len(stores),
                           "orders": len(ids), "lines": int(per_order[ids].sum()),
                           "m3 per order": float(volume[ids].mean()),
                           "lines per order": float(per_order[ids].mean())})
    return rows, pd.DataFrame(report)


def s3_templates(orders: pd.DataFrame, lines: pd.DataFrame, rng,
                 out: Path = CANONICAL / "templates", volume: bool = True) -> pd.DataFrame:
    """The new store's orders: seeded G3 draws, as many as the full level needs,
    written to ``out`` (``volume=False``: without the volume column, for the release)."""
    cal = fit(orders, lines)
    day, mail = S3
    profiles = cal["day_profiles"][day]
    effect = rng.normal(0.0, np.sqrt(cal["store_share"]))
    report = []
    for k in range(1, int(np.ceil(target_orders(mail, FULL))) + 1):
        zone, n_lines = profiles[rng.integers(len(profiles))][0]
        frame = pd.DataFrame(zone_order(cal, rng, zone, int(n_lines), effect),
                             columns=["article", "quantity", "x", "y", "volume"])
        (frame if volume else frame.drop(columns="volume")).to_csv(out / f"S3_{k}.csv", index=False)
        report.append({"scenario": "S3", "level": f"order {k}", "orders": 1,
                       "lines": len(frame), "m3 per order": float(frame["volume"].sum()),
                       "lines per order": float(len(frame))})
    return pd.DataFrame(report)


def selections() -> None:
    rng = np.random.default_rng(SEED)
    orders, lines = load()
    rows, report = store_selections(orders, lines)
    for stale in (CANONICAL / "templates").glob("S3_*.csv"):
        stale.unlink()
    report = pd.concat([report, s3_templates(orders, lines, rng)], ignore_index=True)
    lists = pd.read_csv(CANONICAL / "lists.csv")
    lists = lists[~lists["list"].str.contains("_")]  # keep the warehouse's lists, replace ours
    lists = pd.concat([lists, pd.DataFrame(rows, columns=["list", "order_id"])], ignore_index=True)
    lists.to_csv(CANONICAL / "lists.csv", index=False)
    targets = {name: mail for name, (_, _, mail) in STORE_SCENARIOS.items()} | {"S3": S3[1]}
    share = area_share(orders)
    print(f"area share {share:.2f}; target orders (realistic / full): " + ", ".join(
        f"{name} {target_orders(mail, share):.1f} / {target_orders(mail, FULL):.1f}"
        for name, mail in targets.items()))
    print(f"all area orders: {lines.groupby('order_id')['volume'].sum().mean():.2f} m3, "
          f"{lines.groupby('order_id').size().mean():.0f} lines on average")
    print(report.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


def main() -> None:
    if not CACHE.exists():
        convert(EXPORT, CACHE)
        print(f"cached {EXPORT.name} in {CACHE}")
    canonical()
    selections()


if __name__ == "__main__":
    main()
