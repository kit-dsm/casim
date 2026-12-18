"""Further Section 5 checks: handover past the shift, S4 propagation and selection details, from section5_runs.csv and the final runs."""
import json,collections,numpy as np,pandas as pd
from pathlib import Path
from scipy import stats
A=B=Path('scenarios/ijpe/outputs')
def ci(x): x=x.dropna(); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return f'{x.mean():.2f} [{x.mean()-h:.2f},{x.mean()+h:.2f}]'
d=pd.read_csv('scenarios/ijpe/outputs/section5/section5_runs.csv'); P=['no_reaction','submitted','submitted_rebalance','edd']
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
    for p in ('edd','submitted','no_reaction'):
        w=x[x.pol==p].pivot(index='seed',columns='cfg',values='wait'); print(k,p,{c:ci(w['plan/p0']-w[c]) for c in w if c!='plan/p0'})
    w=x[x.cfg=='plan/p0'].pivot(index='seed',columns='pol',values='wait'); print(k,'wait NR-Re',ci(w.no_reaction-w.submitted),'Re-pull',ci(w.submitted-w.edd))
for t in('ref','nogaps'):
  for v in('','_full'):
    for m in('s2late','wait','late'):
      for p in P:
        a=r[(r.time==t)&(r.case=='S2'+v)&(r.pol==p)].set_index('seed')[m]; b=r[(r.time==t)&(r.case=='S24'+v)&(r.pol==p)].set_index('seed')[m]; print(t,'S2'+v,m,p,f'{a.mean():.2f} -> {b.mean():.2f}',ci(a-b))
z=d[d.src=='final_notice_s1_0830']
for k,x in z.groupby(['time','case']):
    for m in('aff_late','wait'):
        w=x.assign(wait=x.wait.fillna(0)).pivot(index='seed',columns='pol',values=m); print('0830',k,m,w.mean().round(2).to_dict(),'Re-pull',ci(w.submitted-w.edd))
# handover
def hand(root,s,case,pol,time=None):
    o1=[];o2=[]
    for i in range(50):
        p=root/s/f'scenario={case},decisions={pol},seed={i}'; o=pd.read_csv(p/'facts/orders.csv',usecols=['affected','due_date','completion']); day=o.due_date//86400; l=(o.due_date%86400)>14.5*3600; h=l&(o.completion.fillna(np.inf)>(day+1)*86400)
        o1.append(h.sum()); o2.append((h&(day==sorted(day.unique())[4 if False else 0])).sum())
    return np.array(o1)
for t,(r1,s1,r2,s2) in {'ref':(B,'final_rq1',A,'final_s4_due_wed'),'nogaps':(A,'final_rq1_nogaps',A,'final_s4_due_wed_nogaps')}.items():
    for p in P:
        b=hand(r1,s1,'base',p)
        for c in('S4','S4_full'): h=hand(r2,s2,c,p); print('handover',t,c,p,round(b.mean(),2),'->',round(h.mean(),2),ci(pd.Series(h-b)))
# planned tardiness
T=collections.Counter(); 
for c in ['base','S1','S2','S3','S4','S24','S1_full','S2_full','S3_full','S4_full','S24_full']:
    R=A/'final_rq2_s4_due_wed' if c.startswith(('S4','S24')) else B/'final_rq2'
    n=pos=0; ch=collections.Counter()
    for f in R.glob(f'scenario={c},decisions=select_F0_mean,seed=*'):
        for x in json.load(open(f/'decisions.json'))['decision_log']:
            if len(x['candidates'])<2: continue
            n+=1; sc={}
            for y in x['candidates']: sc['GiveUp' if 'GiveUp' in y['pipeline'] else 'SPT' if 'SPT' in y['pipeline'] else 'EDD']=y['score']
            pos+=sc.get('EDD',0)>1e-9; b=min(sc.values()); ch['EDD' if sc['EDD']<=b+1e-12 else 'SPT' if sc.get('SPT',9e9)<=b+1e-12 else 'GiveUp']+=1
    T['n']+=n;T['pos']+=pos; print('PT',c,n,pos,dict(ch))
print(T, 1-T['pos']/T['n'])
