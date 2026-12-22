"""Appendix table on frozen intervals: late store deliveries per week, measured as in section5.py.

F = 0 is EDD pull from final_rq1. The exact sweep runs full-volume S1 once with
processing times equal to their planning estimates.
"""
import pandas as pd
from multiprocessing import Pool
from section5 import OUT, one

SRC = [('final_frozen', 'ref', None), ('final_frozen_exact', 'exact', None)]

def named(p):
    """The exact sweep has one scenario and one seed, which the runner leaves out of the
    folder names; one() reads both from the name."""
    if 'scenario=' not in p.name:
        p = p.rename(p.with_name(f'scenario=S1_full,{p.name},seed=0'))
    return p


if __name__ == '__main__':
    for p in list((OUT / 'final_frozen_exact').iterdir()):
        named(p)
    J = [(p, s, t, pol) for s, t, pol in SRC for p in (OUT / s).iterdir() if (p / 'service.json').exists()]
    with Pool(8) as q:
        d = pd.DataFrame(q.map(one, J, chunksize=20))
    base = pd.read_csv(OUT / 'section5/section5_runs.csv')
    base = base[(base.src == 'final_rq1') & (base.time == 'ref') & (base.pol == 'edd_pull')]
    d = pd.concat([base.assign(pol='F0'), d.assign(pol=d.pol.str.replace('rolling_', ''))])
    d.to_csv(OUT / 'section5/frozen_runs.csv', index=False)
    t = d[d.time == 'ref'].groupby(['case', 'pol'])[['late', 'aff_late']].mean().unstack().round(2)
    print(t.reindex(['base', 'S1', 'S2', 'S3', 'S1_full', 'S2_full', 'S3_full']).to_string())
    print(d[d.time == 'exact'][['pol', 'late', 'aff_late']].to_string(index=False))
