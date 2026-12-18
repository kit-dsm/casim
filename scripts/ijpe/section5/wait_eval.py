"""Delay of affected store deliveries beyond the picking deadline (min), capped at shift end."""
import numpy as np, pandas as pd
from pathlib import Path
C=pd.read_csv('scenarios/ijpe/data/canonical/orders.csv',dtype=str).set_index('order_id').customer
for lab,s in [('with long gaps','final_rq1'),('without long gaps','final_rq1_nogaps')]:
    R=[]
    for p in (Path('scenarios/ijpe/outputs')/s).iterdir():
        if not (p/'service.json').exists(): continue
        k=dict(x.split('=',1) for x in p.name.split(',') if '=' in x); case=k.get('scenario') or k.get('case'); pol=k.get('decisions','?')
        if case not in('S1','S1_full','S2','S2_full') or pol not in('no_reaction','submitted','submitted_rebalance','edd'): continue
        o=pd.read_csv(p/'facts/orders.csv',usecols=['order_id','affected','due_date','completion']); o=o[o.affected].copy()
        o['c']=o.order_id.astype(str).map(C); end=(o.due_date//86400)*86400+14.5*3600
        o['d']=(np.minimum(o.completion.fillna(np.inf),end)-o.due_date).clip(lower=0)/60
        g=o.groupby(['c','due_date']).d.max()
        R.append(dict(case=case,pol=pol,stores=len(g),late=(g>0).sum(),sum_min=g.sum(),per_store=g.mean(),last=g.max(),capped=(o.completion.fillna(np.inf)>end).sum()))
    d=pd.DataFrame(R); print('\n#####',lab,len(d)); print(d.groupby(['case','pol']).agg(n=('late','size'),**{c:(c,'mean') for c in ['stores','late','sum_min','per_store','last','capped']}).round(2).to_string())
