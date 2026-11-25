"""Audit a fixed, synthetic store dispatch plan against the WMS export.

The assignment uses only the store identifier and a schedule fixed before
looking at pick completion times. It is a scenario assumption, not a recovered
truck plan. Only day-level aggregates are printed.
"""

from __future__ import annotations

import pandas as pd

from scenarios.ijpe.source import DEPARTURE_HOURS, STAGING_MINUTES, STUDY_DAYS, day_lines, store_slot


def audit() -> pd.DataFrame:
    rows = []
    for day in STUDY_DAYS:
        lines, _ = day_lines(day)
        orders = lines.groupby("order").agg(customer=("customer", "first"),
                                            completion=("end", "max"))
        if (lines.groupby("order")["customer"].nunique() != 1).any():
            raise ValueError("an order belongs to several stores")
        orders["departure_hour"] = orders["customer"].map(
            lambda store: DEPARTURE_HOURS[store_slot(store, len(DEPARTURE_HOURS))])
        orders["due"] = (pd.Timestamp(day) +
                         pd.to_timedelta(orders["departure_hour"], unit="h") -
                         pd.Timedelta(minutes=STAGING_MINUTES))
        late_min = ((orders["completion"] - orders["due"]).dt.total_seconds()
                    .div(60).clip(lower=0))
        rows.append({"day": day, "stores": int(orders["customer"].nunique()),
                     "orders": len(orders), "late_orders": int((late_min > 0).sum()),
                     "late_rate": float((late_min > 0).mean()),
                     "mean_tardiness_min": float(late_min.mean()),
                     "max_tardiness_min": float(late_min.max())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(audit().to_string(index=False, float_format=lambda x: f"{x:.3f}"))
