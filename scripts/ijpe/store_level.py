"""Store-level diagnostic (docs/ijpe/store_level_diagnostic.md): aggregates only.

Groups zone orders by store and day, compares the recorded completion spread
with the EDD-pull baseline runs of Part II, and checks how EDD breaks ties
between orders of one store. Writes nothing below order level.

    python -m scripts.ijpe.store_level
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.ijpe import CACHE
from scripts.ijpe import wms_export as export

CANON = "scenarios/ijpe/data/canonical"
RUNS = "scenarios/ijpe_week/outputs/part2/main__EDD__base__s{}"
Q = [0.25, 0.5, 0.75, 0.9]


def spread(frame: pd.DataFrame, end: str) -> pd.DataFrame:
    """Per store-day with two or more orders: spread and carrier-weighted wait."""
    g = frame.groupby(["customer", "day"])
    out = g.agg(n=(end, "size"), first=(end, "min"), last=(end, "max"))
    frame = frame.join(out["last"], on=["customer", "day"])
    frame["wait_ch"] = (frame["last"] - frame[end]) / 3600 * frame["carriers"]
    out["wait_ch"] = frame.groupby(["customer", "day"])["wait_ch"].sum()
    out["spread_min"] = (out["last"] - out["first"]) / 60
    return out[out.n > 1]


def main() -> None:
    orders = pd.read_csv(f"{CANON}/orders.csv", dtype={"order_id": str})
    lines = pd.read_csv(f"{CANON}/lines.csv", dtype={"order_id": str},
                        parse_dates=["end"])
    carriers = export.lines(CACHE).groupby("order")["pallet"].nunique()
    carriers.index = carriers.index.astype(str)
    epoch = pd.Timestamp("2026-04-11")
    rec = lines.groupby("order_id")["end"].max()
    o = orders.set_index("order_id")
    o["carriers"] = carriers.reindex(o.index).fillna(1)
    o["rec_end"] = (rec - epoch).dt.total_seconds()
    print("orders", len(o), "store-days", o.groupby(["customer", "day"]).ngroups)
    print("zone orders per store-day:",
          o.groupby(["customer", "day"]).size().value_counts().sort_index().to_dict())
    h = spread(o.reset_index(), "rec_end")
    print("recorded spread min", h.spread_min.quantile(Q).round(0).to_dict(),
          "carrier-h per day", round(h.wait_ch.sum() / 6))
    rows = []
    for seed in range(10):
        s = pd.read_csv(RUNS.format(seed) + "/facts/orders.csv", dtype={"order_id": str})
        s = s.set_index("order_id").join(o[["customer", "day", "carriers"]])
        sp = spread(s.reset_index(), "completion")
        due = s.groupby(["customer", "day"])["due_date"].agg(["min", "max"])
        ready = s.groupby(["customer", "day"])["completion"].max()
        late_store = (ready > due["min"])
        late_order = (s.completion > s.due_date)
        # tie order: rank gap of tour start between orders of one store-day
        s["rank"] = s.tour_start.rank(method="first")
        gap = s.groupby(["customer", "day"])["rank"].agg(lambda r: r.max() - r.min())
        n = s.groupby(["customer", "day"]).size()
        rows.append({"seed": seed, "spread_med": sp.spread_min.median(),
                     "spread_p75": sp.spread_min.quantile(.75),
                     "spread_p90": sp.spread_min.quantile(.9),
                     "carrier_h_day": sp.wait_ch.sum() / 6,
                     "due_shared": float((due["min"] == due["max"]).mean()),
                     "stores_late": float(late_store.mean()),
                     "orders_late": float(late_order.mean()),
                     "sibling_start_rank_gap_med": float(gap[n > 1].median()),
                     "siblings_started_adjacent": float((gap[n > 1] == n[n > 1] - 1).mean())})
    r = pd.DataFrame(rows)
    print(r.describe().loc[["mean", "min", "max"]].round(3).T.to_string())


if __name__ == "__main__":
    main()
