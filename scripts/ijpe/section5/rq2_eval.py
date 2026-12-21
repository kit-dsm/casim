"""RQ2: late store deliveries by notice, volume, staffing, policy and setup times."""
import sys; import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
M=Path('scenarios/ijpe')
C=pd.read_csv(M/'data/canonical/orders.csv',dtype=str).set_index('order_id').customer
rows=[]
# The no-reaction and rebalance sweeps do not name the policy in their run folders.
POLICY={'final_noreact':'no_reaction','final_notice_rebalance':'submitted_rebalance'}
for S in ('final_notice','final_noreact','final_notice_rebalance'):
    if not (M/'outputs'/S).exists(): continue
    for p in (M/'outputs'/S).iterdir():
        if not (p/'service.json').exists(): continue
        k=dict(x.split('=',1) for x in p.name.split(',')); sc,vol,at,st=k['case'].split('_')
        o=pd.read_csv(p/'facts/orders.csv',usecols=['order_id','affected','due_date','completion']); o=o[(o.due_date%86400)<=14.5*3600]
        o['c']=o.order_id.astype(str).map(C).fillna('new'); o['day']=o.due_date//86400; o['late']=o.completion.fillna(np.inf)>o.due_date
        a=o[o.affected].groupby('c').late.any(); u=o[~o.affected].groupby(['day','c','due_date']).late.any()
        rows.append((sc,vol,at,st,k['time'],k.get("decisions",POLICY.get(S)),int(next(v for q,v in k.items() if 'seed' in q)),len(a),a.sum(),not a.any(),u.sum()))
d=pd.DataFrame(rows,columns='sc vol notice staff time pol seed stores late allready other'.split()); (M/'outputs/section5').mkdir(exist_ok=True); d.to_csv(M/'outputs/section5/rq2_runs.csv',index=False)
g=d.groupby(['sc','vol','time','pol','notice','staff']); t=g.agg(n=('seed','size'),stores=('stores','mean'),late=('late','mean'),all_ready=('allready','mean'),other_late=('other','mean'))
pd.set_option('display.width',200); print(t.round(2).to_string())
def ci(x): h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return f'{x.mean():.2f} [{x.mean()-h:.2f}, {x.mean()+h:.2f}] n={len(x)}'
w=d.pivot_table(index=['sc','vol','time','notice','staff','seed'],columns='pol',values='late')
for k,x in w.groupby(level=[0,1,2,3,4]):
    if {'submitted','edd'}<=set(x): 
        y=(x.submitted-x.edd).dropna()
        if len(y)>1: print(*k,'Replan - pull',ci(y))
