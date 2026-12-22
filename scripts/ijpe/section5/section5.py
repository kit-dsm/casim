"""All Section 5 numbers from one pass over the final runs."""
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
OUT=Path('scenarios/ijpe/outputs')
C=pd.read_csv('scenarios/ijpe/data/canonical/orders.csv',dtype=str).set_index('order_id').customer
SRC=[('final_rq1','ref',None),('final_rq1_nogaps','nogaps',None),('final_s4_due_wed','ref',None),('final_s4_due_wed_nogaps','nogaps',None),
('final_notice',None,None),('final_noreact',None,'no_reaction'),('final_notice_rebalance',None,'submitted_rebalance'),('final_notice_s1_0830',None,None),
('final_tight',None,None),('final_rq2','ref',None),('final_rq2_s4_due_wed','ref',None)]
def one(a):
    p,s,t,pol=a; k=dict(x.split('=',1) for x in p.name.split(',') if '=' in x)
    o=pd.read_csv(p/'facts/orders.csv',usecols=['order_id','affected','due_date','completion']); tod=o.due_date%86400
    o=o[tod<=14.5*3600].copy(); o['c']=o.order_id.astype(str).map(C).fillna('new'); o['day']=o.due_date//86400; done=o.completion.fillna(np.inf); o['late']=done>o.due_date
    o['d']=(np.minimum(done,o.day*86400+14.5*3600)-o.due_date).clip(lower=0)/60; o['cap']=done>o.day*86400+14.5*3600
    g=o.groupby(['day','c','due_date']).agg(late=('late','any'),a=('affected','any'))
    f=o[o.affected&((o.due_date%86400)<14.4*3600)]   # affected departures within the shift (S1-S3; S2 part of S2+S4)
    w=f[f.due_date==f.due_date.min()] if len(f) else f
    w2=f[((f.due_date%86400)==10.5*3600)] if 'S2' in (k.get('scenario') or k.get('case') or '') else f
    return dict(src=s,time=t or k['time'],case=k.get('scenario') or k.get('case'),pol=pol or k.get('decisions'),seed=int(next(v for q,v in k.items() if 'seed' in q)),
      n=len(g),late=g.late.sum(),aff_late=(g.late&g.a).sum(),other=(g.late&~g.a).sum(),late_ord=int(o.late.sum()),wait=w2.d.max() if len(w2) else np.nan,capped=int(w2.cap.sum()),aff_dl=';'.join(sorted({f'{int(x%86400)//60}' for x in f.due_date})),s2late=w2.groupby('c').late.any().sum() if len(w2) else np.nan)
if __name__=='__main__':
    J=[(p,s,t,pol) for s,t,pol in SRC if (OUT/s).is_dir() for p in (OUT/s).iterdir() if (p/'service.json').exists()]
    with Pool(8) as q: d=pd.DataFrame(q.map(one,J,chunksize=20))
    assert d.pol.notna().all(); assert not d.duplicated(['src','time','case','pol','seed']).any()
    (OUT/'section5').mkdir(exist_ok=True); d.to_csv(OUT/'section5/section5_runs.csv',index=False); print(len(d)); print(d.groupby('src').size()); print(d.groupby(['src','time','case','pol']).size().value_counts())
