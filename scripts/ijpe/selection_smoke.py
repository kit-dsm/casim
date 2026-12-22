"""Checks of the smoke runs of ``select_common`` (sweep ``select_common_smoke``, ``--audit``).

Per run: the audit's invariant violations; every order of the case accounted for (complete
or open, the same orders under every configuration of a case); every committed tour
started when it was committed (immediate commitment: no tour waits in a queue); every
assignment decision that solved evaluated the configuration's candidates (all three for
the selection). Writes ``outputs/report/selection/smoke_<sweep>.csv``.

    python -m scripts.ijpe.selection_smoke [sweep]     (default select_common_smoke)
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from scripts.ijpe import OUTPUTS
from scripts.ijpe.report import runs

SWEEP = sys.argv[1] if len(sys.argv) > 1 else "select_common_smoke"   # an outputs folder
EXPECTED = {"algo_edd": 1, "algo_edd_spt": 1, "algo_giveup": 1, "algo_selection": 3}


def check(path) -> dict:
    audit = path / "audit.json"     # absent in a run without --audit: no invariant check
    violations = ({kind: sum(counts.values()) for kind, counts in
                   json.loads(audit.read_text())["violations"].items()}
                  if audit.exists() else {"not_audited": 0})
    orders = pd.read_csv(path / "facts" / "orders.csv")
    tours = pd.read_csv(path / "facts" / "tours.csv")
    started = tours[tours["start"].notna()]
    wait = (started["start"] - started["commit_time"])
    log = json.loads((path / "decisions.json").read_text())["decision_log"]
    solved = [e for e in log if e["decision"] == "replan" and e["candidates"]]
    return {"violations": sum(violations.values()), **{f"v_{k}": v for k, v in violations.items()},
            "orders": len(orders), "orders_complete": int(orders["completion"].notna().sum()),
            "order_ids": hash(tuple(sorted(orders["order_id"]))),
            "tours_started": len(started), "tours_unstarted_committed":
                int((tours["start"].isna() & tours["commit_time"].notna()).sum()),
            "max_commit_to_start_s": float(wait.max()), "solved_replan": len(solved),
            "candidates_min": min(len(e["candidates"]) for e in solved),
            "candidates_max": max(len(e["candidates"]) for e in solved)}


def main() -> None:
    frame = runs(SWEEP)
    rows = [{"scenario": r.scenario, "decisions": r.decisions, **check(r.path)}
            for r in frame.itertuples()]
    table = pd.DataFrame(rows)
    table["candidates_expected"] = table["decisions"].map(EXPECTED)
    out = OUTPUTS / "report" / "selection"
    out.mkdir(parents=True, exist_ok=True)
    table.drop(columns="order_ids").to_csv(out / f"smoke_{SWEEP}.csv", index=False)
    print(table.drop(columns="order_ids").to_string(index=False))
    same_orders = (table.groupby("scenario")["order_ids"].nunique() == 1).all()
    ok = ((table["violations"] == 0).all() and same_orders
          and (table["max_commit_to_start_s"] <= 1e-6).all()
          and (table["candidates_min"] == table["candidates_expected"]).all()
          and (table["candidates_max"] == table["candidates_expected"]).all())
    print("orders the same under every configuration of a case:", same_orders)
    print("all checks pass" if ok else "A CHECK FAILED")


if __name__ == "__main__":
    main()
