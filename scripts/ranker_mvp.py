"""The ranker test case (``scenarios/ranker_mvp``): each policy against the exact optimum.

Runs no simulation. Reads the run folders of the sweeps ``deterministic`` and
``expectation`` (and ``*_late``: the selection policies with the ranker's
late-count objective, shown as ``<policy> [late_orders]``; ``selection_*``: the
give-up rule and rolling selection scored as planned or in expectation over the
belief, ``[<objective>]`` as well) and computes, from the orders of ``scenario.yaml``:

- deterministic: the least total tardiness and the fewest late orders over every
  list schedule (each priority order of the orders, each started by the picker
  free first), and each policy's values;
- expected values over the ``2 ** n`` realizations of the line-time factors, each
  run weighted by its probability: each policy, the best fixed priority order
  (dispatched as pickers become free), and the optimal adaptive policy (dynamic
  programming over open orders and running tours; it sees a tour end when it
  happens and never leaves a picker idle while orders wait).

The planned tour time is the walk to the location and back, 2 x (aisle + location)
at ``walking_speed``, plus ``pick_time_s``; the deterministic runs are checked
against it.

    python -m scripts.ranker_mvp
"""

from __future__ import annotations

import sys
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

SCENARIO = Path(__file__).resolve().parents[1] / "scenarios" / "ranker_mvp"
OBJECTIVES = ("tardiness", "late")


def instance():
    source = OmegaConf.load(SCENARIO / "scenario.yaml").source
    walk = np.array([2 * (a + loc) / source.walking_speed for a, loc in
                     (order.line for order in source.orders)])
    due = np.array([order.due_s for order in source.orders])
    low, high = (walk + f * source.pick_time_s for f in source.factors)
    n = len(due)
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    weights = np.prod(np.where(bits, source.p_high, 1 - source.p_high), axis=1)
    durations = np.where(bits, high, low)
    planned = walk + source.pick_time_s
    return dict(due=due, low=low, high=high, p=source.p_high, n_pickers=source.n_pickers,
                durations=durations, weights=weights, planned=planned)


def cost(completion, due, objective):
    late = completion - due
    return np.maximum(late, 0.0) if objective == "tardiness" else (late > 1e-9) * 1.0


def list_schedule_costs(order, durations, due, n_pickers):
    """Cost per realization (rows of ``durations``) of dispatching in ``order``."""
    free = np.zeros((len(durations), n_pickers))
    rows = np.arange(len(durations))
    totals = {objective: np.zeros(len(durations)) for objective in OBJECTIVES}
    for job in order:
        picker = free.argmin(axis=1)
        end = free[rows, picker] + durations[:, job]
        free[rows, picker] = end
        for objective in OBJECTIVES:
            totals[objective] += cost(end, due[job], objective)
    return totals


def best_priority_order(durations, weights, due, n_pickers):
    best = {objective: np.inf for objective in OBJECTIVES}
    for order in permutations(range(len(due))):
        totals = list_schedule_costs(order, durations, due, n_pickers)
        for objective in OBJECTIVES:
            best[objective] = min(best[objective], float(weights @ totals[objective]))
    return best


def optimal_adaptive(inst, objective):
    due, low, high, p = inst["due"], inst["low"], inst["high"], inst["p"]

    @lru_cache(maxsize=None)
    def decide(open_jobs, running, n_free, now):
        if n_free and open_jobs:
            return min(
                decide(open_jobs & ~(1 << job), tuple(sorted((*running, (job, now, False)))),
                       n_free - 1, now)
                for job in range(len(due)) if open_jobs >> job & 1)
        return advance(open_jobs, running)

    @lru_cache(maxsize=None)
    def advance(open_jobs, running):
        if not running:
            return 0.0
        ends = [start + (high[job] if long else low[job]) for job, start, long in running]
        k = int(np.argmin(ends))
        job, start, long = running[k]
        rest = running[:k] + running[k + 1:]
        done = float(cost(ends[k], due[job], objective)) + decide(open_jobs, rest, 1, ends[k])
        if long:
            return done
        still = tuple(sorted((*rest, (job, start, True))))
        return (1 - p) * done + p * advance(open_jobs, still)

    return decide((1 << len(due)) - 1, (), inst["n_pickers"], 0.0)


def run_values(sweep, inst):
    rows = []
    folders = [(name, folder) for name in (sweep, f"{sweep}_late", f"selection_{sweep}",
                                             f"give_up_{sweep}")
               if (SCENARIO / "outputs" / name).exists()
               for folder in sorted((SCENARIO / "outputs" / name).iterdir())]
    for name, folder in folders:
        if not folder.is_dir():
            continue
        if not (folder / "facts" / "orders.csv").exists():
            continue   # a run still in progress
        parts = dict(part.split("=", 1) for part in folder.name.split(","))
        # A sweep with one decision leaves it out of its folder names.
        parts.setdefault("decisions", OmegaConf.load(
            SCENARIO / "sweep" / f"{name}.yaml").decisions[0])
        orders = pd.read_csv(folder / "facts" / "orders.csv").sort_values("order_id")
        completion = orders.completion.to_numpy()
        # A *_late sweep has one objective, which its folder names leave out.
        objective = parts.get("objective") or ("late_orders" if name.endswith("_late")
                                               else None)
        row = dict(policy=parts["decisions"] + (f" [{objective}]" if objective else ""),
                   outcome=int(parts.get("outcome", -1)))
        for objective in OBJECTIVES:
            row[objective] = float(cost(completion, inst["due"], objective).sum())
        if sweep == "deterministic":
            span = (orders.completion - orders.tour_start).to_numpy()
            assert np.allclose(span, inst["planned"]), (folder.name, span)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    inst = instance()
    pd.set_option("display.width", 120)
    planned = inst["planned"][None, :]
    print("Deterministic (realized = planned)")
    det = run_values("deterministic", inst).set_index("policy")[list(OBJECTIVES)]
    best = best_priority_order(planned, np.ones(1), inst["due"], inst["n_pickers"])
    det.loc["optimum (best list schedule)"] = [best[o] for o in OBJECTIVES]
    print(det.to_string())

    print("\nExpected values over the 2^n realizations")
    runs = run_values("expectation", inst)
    runs["weight"] = inst["weights"][runs.outcome]
    expected = runs.groupby("policy").apply(
        lambda g: pd.Series({o: float((g[o] * g.weight).sum()) for o in OBJECTIVES}
                            | {"runs": len(g)}), include_groups=False)
    best = best_priority_order(inst["durations"], inst["weights"], inst["due"],
                               inst["n_pickers"])
    expected.loc["best fixed priority order"] = [*(best[o] for o in OBJECTIVES), np.nan]
    expected.loc["optimal adaptive"] = [*(optimal_adaptive(inst, o) for o in OBJECTIVES),
                                        np.nan]
    print(expected.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
