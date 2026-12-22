"""Further Section 5 checks: handover past the shift, S4 propagation and selection details, from section5_runs.csv and the final runs."""
import json,collections,numpy as np,pandas as pd
from pathlib import Path
from scipy import stats
A=B=Path('scenarios/ijpe/outputs')
def ci(x): x=x.dropna(); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return f'{x.mean():.2f} [{x.mean()-h:.2f},{x.mean()+h:.2f}]'
d=pd.read_csv('scenarios/ijpe/outputs/section5/section5_runs.csv'); P=['no_reaction','replan','replan_rebalance','edd_pull']
r=d[d.src.isin(['final_rq1','final_rq1_nogaps','final_s4_due_wed','final_s4_due_wed_nogaps'])]; r=r[~(r.case.str.startswith(('S4','S24'))&r.src.isin(['final_rq1','final_rq1_nogaps']))]
q=d[d.src.isin(['final_notice','final_noreact','final_notice_rebalance'])].copy(); r=r.copy()
for x in (r,q,d): print('missing wait by case',x[x.wait.isna()].groupby(['time','case','pol']).size().to_dict() if x is not d else ''); 
for x in (r,q): x['wait']=x.wait.fillna(0); x['s2late']=x.s2late.fillna(0)
q[['sc','vol','at','st']]=q.case.str.split('_',expand=True); q['cfg']=np.where(q['at']==q.sc.map({'S1':'0630','S2':'0830'}),'+1h','plan')+'/'+q.st
pd.set_option('display.width',250)
CF=['plan/p0','+1h/p0','plan/plus2','+1h/plus2']
print(r.pivot_table(index='case',columns=['time','pol'],values='wait').round(1).to_string())
print(q.pivot_table(index=['sc','vol','pol'],columns=['time','cfg'],values='wait').reindex(columns=[(t,c) for t in('ref','nogaps') for c in CF]).round(1).to_string())
for k,x in q[q.vol=='full'].groupby(['time','sc']):
    for p in ('edd_pull','replan','no_reaction'):
        w=x[x.pol==p].pivot(index='seed',columns='cfg',values='wait'); print(k,p,{c:ci(w['plan/p0']-w[c]) for c in w if c!='plan/p0'})
    w=x[x.cfg=='plan/p0'].pivot(index='seed',columns='pol',values='wait'); print(k,'wait NR-Re',ci(w.no_reaction-w.replan),'Re-pull',ci(w.replan-w.edd_pull))
for t in('ref','nogaps'):
  for v in('','_full'):
    for m in('s2late','wait','late'):
      for p in P:
        a=r[(r.time==t)&(r.case=='S2'+v)&(r.pol==p)].set_index('seed')[m]; b=r[(r.time==t)&(r.case=='S24'+v)&(r.pol==p)].set_index('seed')[m]; print(t,'S2'+v,m,p,f'{a.mean():.2f} -> {b.mean():.2f}',ci(a-b))
z=d[d.src=='final_notice_s1_0830']
for k,x in z.groupby(['time','case']):
    for m in('aff_late','wait'):
        w=x.assign(wait=x.wait.fillna(0)).pivot(index='seed',columns='pol',values=m); print('0830',k,m,w.mean().round(2).to_dict(),'Re-pull',ci(w.replan-w.edd_pull))
# handover: orders due after the modeled shift and completed only after the next midnight
# (per run in section5_carryover.csv, summarize_raw.py)
co=pd.read_csv('scenarios/ijpe/outputs/section5/section5_carryover.csv')
def hand(s,case,pol):
    return co[(co.src==s)&(co.case==case)&(co.decisions==pol)].sort_values('seed').set_index('seed').carried_over
for t,(s1,s2) in {'ref':('final_rq1','final_s4_due_wed'),'nogaps':('final_rq1_nogaps','final_s4_due_wed_nogaps')}.items():
    for p in P:
        b=hand(s1,'base',p)
        for c in('S4','S4_full'): h=hand(s2,c,p); print('handover',t,c,p,round(b.mean(),2),'->',round(h.mean(),2),ci(h-b))
# planned tardiness of the Selection runs (per run in section5_decisions.csv, summarize_raw.py).
# The candidates' schedulers come from pipeline_components there: the pipeline names do not name
# the scheduler, so the former name-based mapping read every candidate as EDD.
dc=pd.read_csv('scenarios/ijpe/outputs/section5/section5_decisions.csv')
T=collections.Counter()
for c in ['base','S1','S2','S3','S4','S24','S1_full','S2_full','S3_full','S4_full','S24_full']:
    x=dc[(dc.case==c)&(dc.src==('final_rq2_s4_due_wed' if c.startswith(('S4','S24')) else 'final_rq2'))]
    n,pos=int(x.n.sum()),int(x.edd_tardy.sum()); ch={k:int(x.get(f'best_{k}',pd.Series(0)).sum()) for k in('edd','spt','giveup')}
    T['n']+=n;T['pos']+=pos; print('PT',c,n,pos,ch)
print(dict(T), 1-T['pos']/T['n'])
