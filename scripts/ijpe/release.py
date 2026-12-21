"""Write the public data set of the IJPE case: a generated week and binned time models.

The recorded week is confidential; a generated one may be published (the
partner's release, ``scripts.ijpe.generator``). This script writes, from the
confidential canonical tables and fits, a folder that ``scenarios/ijpe`` runs
without them (published separately with its own README):

- ``orders.csv``, ``lines.csv``: one week of generator G3 with ``--seed``; new
  store, order and article identifiers, each store named so that it keeps its
  departure slot in the synthetic dispatch plan (``slot_names``); each day keeps
  its stores, whose store-days are drawn from the same day and departure, so that
  every departure keeps its load (``generate(slot_of=...)``); no package
  volumes (they come from the partner's article master data and the simulation
  does not read them);
- ``lists.csv``, ``templates/S3_*.csv``: the disruption selections and
  Scenario 3's new store orders, drawn on the generated week by the same rules
  as on the recorded one (``scripts.ijpe.data``);
- ``layout.csv``: the warehouse layout, public since the submitted model;
- ``times.json``, ``times_without_long_gaps.json``: the fitted time models
  (``non_picking/week.json`` and ``week_without_long_gaps.json``) with every
  pool of observed seconds replaced by the means of equal-count bins of its
  sorted values (``binned``). The simulation draws a pool element uniformly by
  index (``casim.domain_objects.process_truth.drawn``), so a binned pool is the
  same distribution up to its resolution and needs no change of the model; no
  single observation is written. The fitted breaks are left out: the roster
  takes its breaks from ``scenario.yaml``.

Run against the release with
``source.tables=../release source.times.fit=../release/times.json``.

    python -m scripts.ijpe.release --seed 0

Prints aggregates only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd
import yaml

from scenarios.ijpe.source import store_slot
from scripts.ijpe import CANONICAL, DATA, SCENARIO
from scripts.ijpe.data import SEED, s3_templates, store_selections
from scripts.ijpe.generator import fit, generate, load, statistics

OUT = SCENARIO / "release"
FITS = {"times.json": "week.json", "times_without_long_gaps.json": "week_without_long_gaps.json"}
LINE_BIN = 20    # observations per published value: line times
SETUP_BIN = 5    # tour setups (757 observations)


def binned(pool, size: int) -> list[float]:
    """The sorted ``pool`` cut into bins of ``size`` or ``size + 1`` neighbouring
    values, each replaced by its mean, to 0.1 s. Every value averages at least
    ``size`` observations, and the mean of the pool is kept (unlike midpoint
    quantiles, which shrink a heavy tail)."""
    values = np.sort(np.asarray(pool, float))
    return [round(float(b.mean()), 1) for b in np.array_split(values, max(1, len(values) // size))]


def slot_names(stores) -> dict:
    """New store names (``S0001``, ...) that keep each recorded store's departure
    slot under every dispatch profile of ``scenario.yaml``: the slot is a hash of
    the name (``store_slot``), so plain new names would redraw the dispatch plan
    and with it the load of each departure."""
    rule = yaml.safe_load((SCENARIO / "scenario.yaml").read_text(encoding="utf-8"))["source"]["due_dates"]
    count = len(rule["hours"])
    cuts = [None, *(shares for shares in rule.get("profiles", {}).values() if shares)]
    def key(store):
        return tuple(store_slot(store, count, shares) for shares in cuts)
    spare, numbers, names = defaultdict(list), itertools.count(1), {}
    for store in stores:
        while not spare[key(store)]:
            name = f"S{next(numbers):04d}"
            spare[key(name)].append(name)
        names[store] = spare[key(store)].pop(0)
    return names


def release_fit(fitted: dict) -> dict:
    return {
        "quantity_bounds": fitted["quantity_bounds"],
        "line_s": [binned(pool, LINE_BIN) for pool in fitted["line_s"]],
        "setup_s": binned(fitted["setup_s"], SETUP_BIN),
        "order_sd": fitted.get("order_sd", 0.0),
    }


def main(seed: int) -> None:
    orders, lines = load()
    hours = yaml.safe_load((SCENARIO / "scenario.yaml").read_text(encoding="utf-8"))["source"]["due_dates"]["hours"]
    g_orders, g_lines = generate(fit(orders, lines), seed, name_stores=slot_names,
                                 slot_of=lambda store: store_slot(store, len(hours)))
    shutil.rmtree(OUT / "templates", ignore_errors=True)   # README.md stays
    (OUT / "templates").mkdir(parents=True)

    # Selections and templates on the generated week, by the rules of the recorded one.
    tables = g_lines.merge(g_orders[["order_id", "day", "customer"]], on="order_id")
    rows, report = store_selections(g_orders, tables)
    report = pd.concat([report, s3_templates(g_orders, tables, np.random.default_rng(SEED),
                                             out=OUT / "templates", volume=False)])
    pd.DataFrame(rows, columns=["list", "order_id"]).to_csv(OUT / "lists.csv", index=False)
    g_orders.to_csv(OUT / "orders.csv", index=False)
    g_lines.drop(columns="volume").to_csv(OUT / "lines.csv", index=False)
    shutil.copy2(CANONICAL / "layout.csv", OUT / "layout.csv")
    for name, source in FITS.items():
        fitted = json.loads((DATA / "non_picking" / source).read_text())
        (OUT / name).write_text(json.dumps(release_fit(fitted)))

    print(pd.DataFrame({"recorded": statistics(orders, lines.drop(columns=["day", "customer"])),
                        f"release (G3, seed {seed})": statistics(g_orders, g_lines)})
          .to_string(float_format=lambda v: f"{v:,.2f}"))
    print(report.drop(columns=["m3 per order"]).to_string(index=False,
                                                           float_format=lambda v: f"{v:,.1f}"))
    for name, source in FITS.items():
        fitted = json.loads((DATA / "non_picking" / source).read_text())
        public = json.loads((OUT / name).read_text())
        means = [f"{np.mean(a):.1f}/{np.mean(b):.1f}" for a, b in
                 zip(fitted["line_s"] + [fitted["setup_s"]], public["line_s"] + [public["setup_s"]])]
        print(f"{name}: mean line s per class and setup s, fitted/release: {', '.join(means)}")
    print(f"written to {OUT.relative_to(SCENARIO.parents[1])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args().seed)
