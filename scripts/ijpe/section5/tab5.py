"""Section 5 tables (T1 to T3 and their paired 95% intervals) from section5/section5_runs.csv. Run section5.py first."""
import pandas as pd,numpy as np
from scipy import stats
pd.set_option('display.width',250,'display.max_rows',500,'display.max_columns',50)
d=pd.read_csv('scenarios/ijpe/outputs/section5/section5_runs.csv'); P=['no_reaction','replan','replan_rebalance','edd_pull']
def ci(x): x=x.dropna(); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5; return f'{x.mean():.2f} [{x.mean()-h:.2f},{x.mean()+h:.2f}]'
r=d[d.src.isin(['final_rq1','final_rq1_nogaps','final_s4_due_wed','final_s4_due_wed_nogaps'])].copy()
r=r[~(r.case.str.startswith(('S4','S24'))&r.src.isin(['final_rq1','final_rq1_nogaps']))]
for m in ('late','aff_late','other','wait','capped','n'):
    print('\n== T1',m); print(r.pivot_table(index='case',columns=['time','pol'],values=m).reindex(columns=[(t,p) for t in('ref','nogaps') for p in P]).round(2).to_string())
print('\n== CI T1 late: consecutive policies')
for t in('ref','nogaps'):
    for c in sorted(r.case.unique()):
        w=r[(r.time==t)&(r.case==c)].pivot(index='seed',columns='pol',values='late'); print(t,c,'NR-Re',ci(w.no_reaction-w.replan),'Re-RR',ci(w.replan-w.replan_rebalance),'RR-pull',ci(w.replan_rebalance-w.edd_pull),'Re-pull',ci(w.replan-w.edd_pull))
q=d[d.src.isin(['final_notice','final_noreact','final_notice_rebalance'])].copy(); q[['sc','vol','at','st']]=q.case.str.split('_',expand=True)
early={'S1':'0630','S2':'0830'}; q['cfg']=np.where(q['at']==q.sc.map(early),'+1h','plan')+'/'+q.st
for m in ('aff_late','other','wait','late'):
    print('\n== T2',m); print(q.pivot_table(index=['sc','vol','pol'],columns=['time','cfg'],values=m).reindex(columns=[(t,c) for t in('ref','nogaps') for c in('plan/p0','+1h/p0','plan/plus2','+1h/plus2')]).round(2).to_string())
print('\n== T2 consistency with T1'); 
for (sc,vol) in [('S1','real'),('S1','full'),('S2','real'),('S2','full')]:
    for t in('ref','nogaps'):
        a=q[(q.sc==sc)&(q.vol==vol)&(q.time==t)&(q.cfg=='plan/p0')].groupby('pol').late.mean(); b=r[(r.case==(sc if vol=='real' else sc+'_full'))&(r.time==t)].groupby('pol').late.mean(); print(sc,vol,t,(a-b).round(3).to_dict())
print('\n== CI T2 (aff_late, wait), effect vs plan/p0')
for k,x in q.groupby(['time','sc','vol','pol']):
    if k[2]!='full' or k[3] not in('edd_pull','replan','no_reaction'): continue
    for m in('aff_late','wait'):
        w=x.pivot(index='seed',columns='cfg',values=m); print(k,m,{c:ci(w['plan/p0']-w[c]) for c in w if c!='plan/p0'}, 'h-vs-2p' , ci(w['plan/plus2']-w['+1h/p0']) if '+1h/p0' in w else '')
print('\n== policies within T2 cells wait Replan-pull')
for k,x in q[q.vol=='full'].groupby(['time','sc','cfg']):
    w=x.pivot(index='seed',columns='pol',values='wait'); v=x.pivot(index='seed',columns='pol',values='aff_late'); print(k,'wait',ci(w.replan-w.edd_pull),'late',ci(v.replan-v.edd_pull),'late RR-pull',ci(v.replan_rebalance-v.edd_pull))
print('\n== T3'); print(d[d.src=='final_tight'].pivot_table(index=['time','case'],columns='pol',values=['late','n']).round(2).to_string())
print('\n== S1 0830'); z=d[d.src=='final_notice_s1_0830']; print(z.pivot_table(index=['case'],columns=['time','pol'],values=['aff_late']).round(2).to_string()); print(z.pivot_table(index=['case'],columns=['time','pol'],values=['wait']).round(1).to_string()); print(z.pivot_table(index=['case'],columns=['time','pol'],values=['late']).round(2).to_string())
print('\n== early release S2 vs S2+S4')
for t in('ref','nogaps'):
  for v in('','_full'):
    for m in('s2late','wait'):
      for p in P:
        a=r[(r.time==t)&(r.case=='S2'+v)&(r.pol==p)].set_index('seed')[m]; b=r[(r.time==t)&(r.case=='S24'+v)&(r.pol==p)].set_index('seed')[m]; print(t,'S2'+v,m,p,f'{a.mean():.2f} -> {b.mean():.2f}',ci(a-b))
print('\n== append, rolling'); print(d[(d.time=='ref')&d.pol.isin(['append_only','frozen_F10','frozen_F30','frozen_F60','rolling','edd_pull'])].pivot_table(index=['src','case'],columns='pol',values=['late','aff_late']).round(2).to_string()); print(sorted(d.pol.unique()))
s=d[d.pol.str.startswith('algo_')]; s=s[~((s.src=='final_rq2')&s.case.str.startswith(('S4','S24')))]
for m in('late','aff_late','wait'): print('\n== algos',m); print(s.pivot_table(index='case',columns='pol',values=m).round(2).to_string())
for c,x in s.groupby('case'):
    w=x.pivot(index='seed',columns='pol',values='late'); ww=x.pivot(index='seed',columns='pol',values='wait'); print(c,*[f'{p}: {ci(w[p]-w.algo_edd)}' for p in w if p!='algo_edd'],'| wait sel',ci(ww.algo_selection-ww.algo_edd) if 'algo_selection' in ww else '')
