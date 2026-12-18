"""Counts and membership digests of the selected cohorts."""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from casim.run import compose_scenario


scenario = Path("scenarios/ijpe")
data = scenario / "data/canonical"
orders = pd.read_csv(data / "orders.csv").set_index("order_id")
lines = pd.read_csv(data / "lines.csv", usecols=["order_id", "quantity"])
quantities = lines.groupby("order_id").quantity.agg(["size", "sum"])
lists = pd.read_csv(data / "lists.csv")
named = {name: set(g.order_id.astype(int)) for name, g in lists.groupby("list")}
variants = {"S1": "scenario1", "S1_full": "scenario1_full",
            "S2": "scenario2", "S2_full": "scenario2_full",
            "S3": "scenario3", "S3_full": "scenario3_full",
            "S4": "scenario4", "S4_full": "scenario4_full",
            "S24": "scenario2_and_4", "S24_full": "scenario2_and_4_full"}
rows = []
for case, variant in variants.items():
    cfg = compose_scenario(scenario, [f"variants={variant}"])
    selected_by_rule = {}
    for event, rule in cfg.source.disruptions.items():
        if rule.type == "order_injection":
            ids = {int(rule.first_id) + i for i in range(int(rule.copies))}
            template = pd.read_csv(data / "templates" / f"{rule.template}.csv")
            count, qty = len(template) * len(ids), int(template.quantity.sum()) * len(ids)
            stores = {str(rule.attributes.customer): (len(ids), qty)}
        else:
            ids = named[str(rule.orders["list"])]
            assert ids <= set(orders.index)
            subset = orders.loc[sorted(ids)]
            q = quantities.loc[sorted(ids)]
            count, qty = int(q["size"].sum()), int(q["sum"].sum())
            stores = {str(store): (len(group), int(q.loc[group.index, "sum"].sum()))
                      for store, group in subset.groupby("customer")}
        selected_by_rule[event] = ids
        membership = json.dumps(sorted(ids)).encode()
        workload = json.dumps(sorted(stores.items())).encode()
        rows.append({"scenario": case, "event": event, "type": rule.type,
                     "selected_orders": len(ids), "selected_stores": len(stores),
                     "selected_lines": count, "selected_quantity": qty,
                     "selection_sha256": hashlib.sha256(membership).hexdigest(),
                     "store_workload_sha256": hashlib.sha256(workload).hexdigest(),
                     "event_at": str(rule.at), "departure_at": str(rule.departure),
                     "picking_deadline_at": (
                         datetime.fromisoformat(str(rule.departure))
                         - timedelta(minutes=30)).isoformat(sep=" ")})
    if "scenario2" in selected_by_rule and "scenario4" in selected_by_rule:
        assert not selected_by_rule["scenario2"] & selected_by_rule["scenario4"]
frame = pd.DataFrame(rows)
for case, count in (("S4", 14), ("S4_full", 72),
                    ("S24", 14), ("S24_full", 72)):
    assert int(frame[(frame.scenario == case)
                     & (frame.event == "scenario4")].selected_orders.iloc[0]) == count
output = scenario / "outputs/final_report"
output.mkdir(parents=True, exist_ok=True)
frame.to_csv(output / "scenario_membership.csv", index=False)
print(frame[["scenario", "event", "selected_orders", "selected_stores",
             "selected_lines", "selected_quantity", "event_at", "departure_at"]]
      .to_string(index=False), flush=True)
