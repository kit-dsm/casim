"""Late store deliveries per week for the final sweeps, with paired 95% CIs against EDD pull."""
import sys; import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
C=pd.read_csv('scenarios/ijpe/data/canonical/orders.csv',dtype=str).set_index('order_id').customer
def run(p):
    o=pd.read_csv(p/'facts/orders.csv',usecols=['order_id','affected','due_date','completion']); o=o[(o.due_date%86400)<=14.5*3600]
    o['c']=o.order_id.astype(str).map(C).fillna('new'); o['day']=o.due_date//86400; o['late']=o.completion.fillna(np.inf)>o.due_date
    g=o.groupby(['day','c','due_date']).agg(late=('late','any'),a=('affected','any'))
    wed=o[o.affected&((o.due_date%86400).round()==14.5*3600)]
    return dict(late=g.late.sum(),aff_late=(g.late&g.a).sum(),aff=g.a.sum(),other=(g.late&~g.a).sum(),moved=len(wed),moved_ok=(~wed.late).sum())
# The no-reaction and rebalance sweeps do not name the policy in their run folders.
POLICY={'final_noreact':'no_reaction','final_notice_rebalance':'replan_rebalance'}
for root,s in [(Path('.'),x) for x in sys.argv[1:]]:
    R=[]
    for p in (root/'scenarios/ijpe/outputs'/s).iterdir():
        if not (p/'service.json').exists(): continue
        k=dict(x.split('=',1) for x in p.name.split(',')); case=k.get('scenario') or k.get('case')
        R.append(dict(case=case+('|'+k['time'] if 'time' in k else ''),pol=k.get('decisions',POLICY.get(s,'no_reaction')),seed=int(next(v for q,v in k.items() if 'seed' in q)),**run(p)))
    d=pd.DataFrame(R); print(f'\n##### {s}: {len(d)} runs')
    pd.set_option('display.width',200); print(d.drop(columns='seed').groupby(['case','pol']).agg(n=('late','size'),**{c:(c,'mean') for c in ('late','aff_late','aff','other','moved','moved_ok')}).round(2).to_string())
    w=d.pivot(index=['case','seed'],columns='pol',values='late'); ref='edd_pull' if 'edd_pull' in w else 'algo_edd' if 'algo_edd' in w else None
    if ref:
        for q in [c for c in w if c!=ref]:
            for c,x in (w[q]-w[ref]).dropna().groupby('case'):
                if len(x)>1: h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; print(f'{c:22} {q} - {ref}: {x.mean():.2f} [{x.mean()-h:.2f}, {x.mean()+h:.2f}] n={len(x)}')
