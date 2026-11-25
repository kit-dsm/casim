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

3. The disruption selections of the experiments (plan P2.1, docs/ijpe/scenarios.md).
   A store's volume is counted in transport units (TE) by the partner's
planning convention: the average order is 2.6 TE, so an order's TE is 2.6
times its goods volume (``volume`` of the canonical lines) over the mean goods
volume of the area's orders (``te_m3``: 1 TE is that mean over 2.6). Recorded
and generated orders follow the same rule. Each scenario advances or adds a
share of the TE the partner's mail names for it (S1 120, S2 100, S3 6, S4 200),
at two levels:

- ``realistic``: 0.32 of it, the partner's share of the area (aisles 1 to 10)
  in the warehouse's picks;
- ``full``: all of it in the area (a stress test).

- S1 (Monday), S2 (Thursday), S4 (Thursday): whole stores of the slot of the
  original departure on the scenario day ("13:00" is the 14:00 slot; S4's
  Thursday 10:00 is the 10:00 slot), largest first until the target is
  reached. A slot holding less than the target is taken whole and the
  shortfall is printed. A store's slot comes from the scenario's own dispatch
  rule (``source.due_dates`` of ``scenarios/ijpe/scenario.yaml`` with
  ``scenarios.ijpe.source.store_slot``), so another store-to-slot rule changes
  the selection with it.
- S3 (Wednesday): one order of a new store from the order generator G3
  (``scripts.ijpe.generator``): a zone order of a Wednesday store-day
  profile, the first of 2,000 draws within 15 % of the target TE, else
  the closest.

Selections are named lists in ``lists.csv`` (``S1_realistic``, ``S1_full``,
...) next to the warehouse's lists, S3 orders templates
(``templates/S3_realistic.csv``, ``templates/S3_full.csv``), all in the
confidential canonical folder. The variants ``scenario<k>`` name the
realistic level, ``scenario<k>_full`` the full one.

The fit (``scripts/ijpe/fit.py``) reads the tables next.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import yaml

from casim.sources.grid_layout import GridLayout
from scenarios.ijpe.source import store_slot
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

    MENGE_IST counts single units, not packages (docs/ijpe/scenarios.md, Section B).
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
AREA_SHARE = 0.32      # the partner's share of the area in the warehouse's picks
LEVELS = {"realistic": AREA_SHARE, "full": 1.0}   # share of the mail's TE in the area
ACCEPT = 0.15
STORE_SCENARIOS = {  # day, departure hour of the selected stores' slot, TE of the mail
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


def te_m3(lines: pd.DataFrame) -> float:
    """m³ per TE: the mean goods volume of the area's orders over 2.6 TE."""
    return float(lines.groupby("order_id")["volume"].sum().mean() / TE_PER_ORDER)


def fill(te: pd.Series, target: float, order) -> list:
    chosen, total = [], 0.0
    for store in order:
        if total >= target:
            break
        chosen.append(store)
        total += te[store]
    return chosen


def store_selections(orders: pd.DataFrame, lines: pd.DataFrame):
    volume = lines.groupby("order_id")["volume"].sum()
    orders = orders.assign(te=orders["order_id"].map(volume) / te_m3(lines))
    rows, report = [], []
    for name, (day, hour, mail) in STORE_SCENARIOS.items():
        today = orders[orders["day"] == day]
        te = today.groupby("customer")["te"].sum()
        pool = te[slot_hour(te.index.to_series()) == hour].sort_values(ascending=False)
        for level, share in LEVELS.items():
            target = share * mail
            stores = fill(pool, target, pool.index)
            ids = today.loc[today["customer"].isin(stores), "order_id"]
            rows += [(f"{name}_{level}", int(i)) for i in ids]
            report.append({"scenario": name, "level": level, "target TE": target,
                           "pool TE": pool.sum(), "stores": len(stores), "orders": len(ids),
                           "lines": int(lines["order_id"].isin(ids).sum()),
                           "TE": pool[stores].sum(),
                           "deviation": pool[stores].sum() / target - 1})
    return rows, pd.DataFrame(report)


def s3_templates(orders: pd.DataFrame, lines: pd.DataFrame, rng) -> pd.DataFrame:
    cal = fit(orders, lines)
    day, mail = S3
    profiles = cal["day_profiles"][day]
    report, unit = [], te_m3(lines)
    for level, share in LEVELS.items():
        target = share * mail * unit
        best, best_error = None, np.inf
        effect = rng.normal(0.0, np.sqrt(cal["store_share"]))
        for _ in range(2000):
            zone, n_lines = profiles[rng.integers(len(profiles))][0]
            rows = zone_order(cal, rng, zone, int(n_lines), effect)
            error = abs(sum(r[4] for r in rows) - target) / target
            if error < best_error:
                best, best_error = rows, error
            if error <= ACCEPT:
                break
        frame = pd.DataFrame(best, columns=["article", "quantity", "x", "y", "volume"])
        frame.to_csv(CANONICAL / "templates" / f"S3_{level}.csv", index=False)
        report.append({"scenario": "S3", "level": level, "target TE": target / unit,
                       "orders": 1, "lines": len(frame), "TE": frame["volume"].sum() / unit,
                       "deviation": frame["volume"].sum() / target - 1})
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
    print(f"1 TE = {te_m3(lines):.3f} m3 of goods")
    print(report.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


def main() -> None:
    if not CACHE.exists():
        convert(EXPORT, CACHE)
        print(f"cached {EXPORT.name} in {CACHE}")
    canonical()
    selections()


if __name__ == "__main__":
    main()
