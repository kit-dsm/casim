"""Per-run aggregates of what the Section 5 scripts otherwise read from raw run files.

``section5.py`` reduces the final runs to ``section5_runs.csv``; three results
still came from the confidential run files themselves. This script reduces them
to per-run aggregates, so that every number of Section 5 and the appendix can be
rebuilt from aggregate tables alone (and these tables can be published):

- ``section5_decisions.csv``: the decisions of the Selection runs
  (``algo_selection`` in ``final_rq2`` and ``final_rq2_s4_due_wed``), as read by
  ``extra5.py`` and ``pt2.py``: decisions with at least two candidates, those
  in which EDD's schedule has planned tardiness, how often each candidate was
  chosen and was best, and the planned tardiness Selection saved against EDD;
- ``section5_carryover.csv``: per run of ``final_rq1``, ``final_rq1_nogaps``,
  ``final_s4_due_wed`` and ``final_s4_due_wed_nogaps``, the orders due after
  the modeled shift (14:30) that are completed only after the next midnight
  (``extra5.py``, handover);
- ``section5_daily.csv``: per run of ``final_daily``, ``final_daily_algo`` and
  ``check_daily_minus2`` (each day simulated alone), the store deliveries and
  the late ones, by the measure of ``section5.py``.

Reads ``scenarios/ijpe/outputs`` and the canonical orders; writes to
``scenarios/ijpe/outputs/section5/``. Run from the checkout root:

    .venv/bin/python scripts/ijpe/section5/summarize_raw.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path('scenarios/ijpe/outputs')
SHIFT_END = 14.5 * 3600
SELECTION = ('final_rq2', 'final_rq2_s4_due_wed')
CARRYOVER = ('final_rq1', 'final_rq1_nogaps', 'final_s4_due_wed', 'final_s4_due_wed_nogaps')
DAILY = ('final_daily', 'final_daily_algo', 'check_daily_minus2')
CUSTOMER = None


def keys(p: Path) -> dict:
    k = dict(x.split('=', 1) for x in p.name.split(',') if '=' in x)
    k['case'] = k.pop('scenario', k.get('case'))
    k['seed'] = int(next(v for q, v in k.items() if 'seed' in q))
    return {q: v for q, v in k.items() if 'seed' not in q or q == 'seed'}


NAMES = {'EDD': 'edd', 'EDDThenSPT': 'spt', 'EDDGiveUp': 'giveup'}


def decisions(p: Path) -> dict:
    """The candidates' schedulers by pipeline index, from ``pipeline_components``
    (the pipeline names themselves do not name the scheduler; final_rq2_report.py)."""
    data = json.loads((p / 'decisions.json').read_text())
    scheduler = {key: NAMES[next(c for c in parts if c.endswith('Scheduler')).rsplit('.', 1)[-1]
                            .removesuffix('Scheduler')]
                 for key, parts in data['pipeline_components']['replan'].items()}

    def candidate(pipeline: str) -> str:
        return scheduler[pipeline.split(':')[0]]

    row = dict(n=0, edd_tardy=0, gain_s=0.0)
    for x in data['decision_log']:
        q = x['candidates']
        if len(q) < 2:
            continue
        row['n'] += 1
        score = {candidate(c['pipeline']): c['score'] for c in q}
        best = min(score.values())
        row['edd_tardy'] += score['edd'] > 1e-9
        for name in ('edd', 'spt', 'giveup'):   # the first best, in this order (extra5.py)
            if name in score and score[name] <= best + 1e-12:
                row[f'best_{name}'] = row.get(f'best_{name}', 0) + 1
                break
        chosen = candidate(x['chosen_pipeline'])
        row[f'chosen_{chosen}'] = row.get(f'chosen_{chosen}', 0) + 1
        row['gain_s'] += score['edd'] - x['chosen_score']
    return row


def carryover(p: Path) -> dict:
    o = pd.read_csv(p / 'facts/orders.csv', usecols=['affected', 'due_date', 'completion'])
    day = o.due_date // 86400
    after_shift = (o.due_date % 86400) > SHIFT_END
    carried = after_shift & (o.completion.fillna(np.inf) > (day + 1) * 86400)
    return dict(due_after_shift=int(after_shift.sum()), carried_over=int(carried.sum()))


def daily(p: Path) -> dict:
    o = pd.read_csv(p / 'facts/orders.csv', usecols=['order_id', 'due_date', 'completion'])
    o = o[(o.due_date % 86400) <= SHIFT_END].copy()
    o['c'] = o.order_id.astype(str).map(CUSTOMER).fillna('new')
    o['late'] = o.completion.fillna(np.inf) > o.due_date
    g = o.groupby([o.due_date // 86400, 'c', 'due_date']).late.any()
    return dict(n=len(g), late=int(g.sum()), late_ord=int(o.late.sum()))


def one(job):
    kind, s, p = job
    return dict(src=s, **keys(p), **{'decisions': decisions, 'carryover': carryover,
                                     'daily': daily}[kind](p))


def init():
    global CUSTOMER
    CUSTOMER = pd.read_csv('scenarios/ijpe/data/canonical/orders.csv',
                           dtype=str).set_index('order_id').customer


if __name__ == '__main__':
    jobs = {'decisions': [('decisions', s, p) for s in SELECTION for p in (OUT / s).iterdir()
                          if 'algo_selection' in p.name and (p / 'service.json').exists()],
            'carryover': [('carryover', s, p) for s in CARRYOVER for p in (OUT / s).iterdir()
                          if (p / 'service.json').exists()],
            'daily': [('daily', s, p) for s in DAILY for p in (OUT / s).iterdir()
                      if (p / 'service.json').exists()]}
    (OUT / 'section5').mkdir(exist_ok=True)
    with Pool(4, initializer=init) as pool:
        for kind, js in jobs.items():
            d = pd.DataFrame(pool.map(one, js, chunksize=20)).fillna(0)
            d.to_csv(OUT / f'section5/section5_{kind}.csv', index=False)
            print(kind, len(d), d.groupby('src').size().to_dict())
