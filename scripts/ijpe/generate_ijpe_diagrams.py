"""Generate manuscript Figures 1, 2 and 4 as vector PDFs.
Usage: python scripts/ijpe/generate_ijpe_diagrams.py --output-dir Images
Needs only matplotlib.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from ijpe_figure_style import *

apply_style()

def canvas(w, h):
    fig = plt.figure(figsize=(w,h))
    ax = fig.add_axes([0,0,1,1], xlim=(0,w), ylim=(0,h))
    ax.set_axis_off()
    return fig, ax

def label(ax,x,y,t,*,size=9,ha='center',va='center',color=INK,weight='normal',family=None):
    ax.text(x,y,t,fontsize=size,ha=ha,va=va,color=color,weight=weight,
            family=family or 'DejaVu Sans',linespacing=1.15,zorder=5)

def rect(ax,x,y,w,h,*,fill=WHITE,edge=RULE,lw=.7,ls='-',z=2):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge,
                           linewidth=lw,linestyle=ls,zorder=z))

def line(ax,points,color=GRAY,lw=.8,ls='-',z=3):
    ax.plot(*zip(*points),color=color,lw=lw,ls=ls,zorder=z,solid_capstyle='round')

def arrow(ax,points,color=GRAY,lw=.9):
    if len(points)>2: line(ax,points[:-1],color,lw)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
                               mutation_scale=8,linewidth=lw,color=color,
                               shrinkA=0,shrinkB=0,zorder=4))

def save(fig,out,name):
    fig.savefig(out/name,metadata={'Creator':'generate_ijpe_diagrams.py','CreationDate':None,'ModDate':None})
    plt.close(fig)

def decision_cycle(out):
    w,h=6.05,2.52
    f,a=canvas(w,h)
    # Engine boundaries separate the simulation state from decision methods.
    rect(a,.07,1.58,5.91,.86,fill=LIGHT,edge=RULE,z=0)
    label(a,.17,2.30,'SimulationEngine',ha='left',size=9,weight='bold',family='DejaVu Sans Mono')
    # simulation nodes
    boxes=[(.20,1.75,1.62,.36,'Process events'),(2.16,1.75,1.70,.36,'Warehouse state'),(4.20,1.75,1.62,.36,'Apply changes and\nschedule events')]
    for x,y,bw,bh,t in boxes:
        rect(a,x,y,bw,bh,fill=WHITE,edge=GRAY)
        label(a,x+bw/2,y+bh/2,t,size=8.7)
    arrow(a,[(1.82,1.93),(2.16,1.93)])
    arrow(a,[(4.20,1.93),(3.86,1.93)])
    # decision engine
    rect(a,.07,.07,5.91,1.30,fill=WHITE,edge=RULE,z=0)
    label(a,1.00,1.24,'DecisionEngine',ha='left',size=9,weight='bold',family='DejaVu Sans Mono')
    data=[(.20,1.17,'StateAdapter','Adapted state\nsnapshot'),
          (1.58,1.23,'ConditionPolicy','Solve?'),
          (3.13,1.40,'candidates',''),
          (4.72,1.10,'CommitmentPolicy','Commit tours')]
    for x,bw,name,desc in data:
        rect(a,x,.52,bw,.53,fill=BLUE_LIGHT if name=='CommitmentPolicy' else LIGHT,edge=GRAY)
        if name=='candidates':
            label(a,x+bw/2,.93,'CoSySolver: generate',size=7.4)
            label(a,x+bw/2,.785,'Validate feasibility',size=7.4)
            label(a,x+bw/2,.64,'SolutionRanker: rank',size=7.4)
        else:
            label(a,x+bw/2,.91,name,size=7.5 if name in ('ConditionPolicy','CommitmentPolicy') else 8.0,family='DejaVu Sans Mono',weight='bold')
            label(a,x+bw/2,.66,desc,size=7.6)
    # snapshot and triggered decision to StateAdapter; apply back to simulation.
    arrow(a,[(3.01,1.75),(3.01,1.46),(.785,1.46),(.785,1.05)],BLUE)
    label(a,1.86,1.52,'Triggered decision',size=7.7,color=BLUE)
    arrow(a,[(1.37,.785),(1.58,.785)])
    arrow(a,[(2.81,.785),(3.13,.785)])
    label(a,2.97,.91,'Yes',size=7.1)
    arrow(a,[(4.53,.785),(4.72,.785)])
    # No-solve bypass explicitly preserves prior plan for commitment.
    arrow(a,[(2.195,.52),(2.195,.29),(5.27,.29),(5.27,.52)],BLUE)
    label(a,3.72,.16,'No: use existing tour plan',size=7.8,color=BLUE)
    arrow(a,[(5.27,1.05),(5.27,1.75)],BLUE)
    label(a,5.37,1.47,'Apply',ha='left',size=7.7,color=BLUE)
    save(f,out,'casim_decision_cycle.pdf')

def lifecycle(out):
    w,h=6.05,2.83
    f,a=canvas(w,h)
    a.set_ylim(-.23,2.60)
    label(a,.10,2.46,'(a) Tour lifecycle',ha='left',weight='bold')
    states=['Provisional','Committed','Setup','In execution','Completed']
    xs=[.10,1.35,2.59,3.83,5.07]; bw=.86
    for i,(x,t) in enumerate(zip(xs,states)):
        rect(a,x,1.90,bw,.27,fill=WHITE if i in (0,4) else BLUE_LIGHT if i==1 else LIGHT,
             edge=GRAY,ls='--' if i==0 else '-')
        label(a,x+bw/2,2.035,t,size=8.2)
        if i<4:
            arrow(a,[(x+bw,2.035),(xs[i+1],2.035)])
            label(a,(x+bw+xs[i+1])/2,2.25,['Commit','Dispatch','Setup ends','Return'][i],size=7.5)
    line(a,[(.10,1.82),(.10,1.77),(2.21,1.77),(2.21,1.82)],RULE)
    line(a,[(2.59,1.82),(2.59,1.77),(5.93,1.77),(5.93,1.82)],RULE)
    label(a,1.155,1.67,'Revisable if permitted',size=8)
    label(a,4.26,1.67,'Not revised after dispatch',size=8)
    label(a,.10,1.45,'(b) Deadline of tour C is advanced',ha='left',weight='bold')
    for x,t in [(2.28,'Before change'),(3.92,'After response'),(5.43,'Next dispatch')]:
        label(a,x,1.22,t,size=8.3)
    def tile(x,y,t,kind,urgent=False):
        col={'dispatched':LIGHT,'committed':BLUE_LIGHT,'provisional':WHITE}[kind]
        rect(a,x-.13,y-.13,.26,.26,fill=col,edge=AMBER if urgent else GRAY,
             lw=1.3 if urgent else .7,ls='--' if kind=='provisional' else '-')
        label(a,x,y,t,size=9,color=AMBER if urgent else INK,weight='bold' if urgent else 'normal')
    for y,name,status,after,nxt in [
        (.96,'Retain queue','committed','ABC','B'),
        (.63,'Revise queue','committed','ACB','C'),
        (.30,'Assign at dispatch','provisional','ABC','C')]:
        label(a,.10,y,name,ha='left',size=8.6)
        for j,t in enumerate('ABC'):
            tile(1.96+j*.32,y,t,'dispatched' if j==0 else status)
        arrow(a,[(2.76,y),(3.41,y)])
        for j,t in enumerate(after):
            tile(3.60+j*.32,y,t,'dispatched' if j==0 else status,t=='C')
        arrow(a,[(4.40,y),(5.20,y)])
        tile(5.43,y,nxt,'dispatched',nxt=='C')
    for x,kind,txt in [(.22,'dispatched','Dispatched'),(1.72,'committed','Committed'),(3.15,'provisional','Provisional')]:
        rect(a,x-.07,-.10,.14,.14,fill={'dispatched':LIGHT,'committed':BLUE_LIGHT,'provisional':WHITE}[kind],edge=GRAY,ls='--' if kind=='provisional' else '-')
        label(a,x+.14,-.03,txt,ha='left',size=8)
    rect(a,4.62,-.10,.14,.14,fill=WHITE,edge=AMBER,lw=1.3)
    label(a,4.83,-.03,'Advanced deadline',ha='left',size=8)
    save(f,out,'casim_plan_revision.pdf')

def scenarios(out):
    w,h=6.05,2.65
    f,a=canvas(w,h)
    # In-day scenarios share one scale: 05:30 to 14:30.
    left,right=2.12,5.82
    def X(hour): return left+(hour-5.5)/9*(right-left)
    def dot(x,y,old=False):
        a.scatter([x],[y],s=22,facecolors=WHITE if old else BLUE,edgecolors=BLUE,linewidths=.9,zorder=6)
    def square(x,y,old=False,unchanged=False):
        a.scatter([x],[y],s=30,marker='s',facecolors=WHITE if old or unchanged else AMBER_LIGHT,edgecolors=GRAY if old or unchanged else AMBER,linewidths=1.15,zorder=6)
    def title(y,code,text,day):
        label(a,.09,y+.10,code,ha='left',weight='bold',size=9)
        label(a,.41,y+.10,text,ha='left',weight='bold',size=8.7)
        label(a,.41,y-.08,day,ha='left',size=8,color=GRAY)
    # compact legend; shapes remain distinguishable in grayscale.
    dot(.19,2.50);label(a,.30,2.50,'Notification / release',ha='left',size=8)
    dot(1.91,2.50,True);label(a,2.02,2.50,'Original release',ha='left',size=8)
    square(3.30,2.50,True);label(a,3.41,2.50,'Original / retained deadline',ha='left',size=8)
    square(5.12,2.50);label(a,5.23,2.50,'New deadline',ha='left',size=8)
    label(a,left,2.27,'05:30',size=7.6,color=GRAY)
    label(a,right,2.27,'14:30',size=7.6,color=GRAY)
    for y,code,name,day,notice,new in [(1.98,'S1','Driver absence','Monday',7.5,9.5),
                                      (1.48,'S2','Early delivery request','Thursday',9.5,10.5)]:
        title(y,code,name,day)
        line(a,[(left,y),(right,y)],RULE)
        dot(X(notice),y); square(X(new),y);square(X(13.5),y,True)
        arrow(a,[(X(13.5),y+.08),(X(13.5),y+.18),(X(new),y+.18),(X(new),y+.08)],AMBER)
        for hh,txt in [(notice,f'{int(notice):02}:30'),(new,f'{int(new):02}:30'),(13.5,'13:30')]:
            label(a,X(hh),y-.13,txt,size=8)
    y=.98
    title(y,'S3','Urgent replenishment','Wednesday')
    line(a,[(left,y),(right,y)],RULE)
    dot(X(8.5),y);square(X(9.5),y)
    line(a,[(X(8.5)+.07,y),(X(9.5)-.08,y)],BLUE,lw=1.4)
    label(a,X(8.5),y-.13,'08:30',size=8);label(a,X(9.5),y-.13,'09:30',size=8)
    # Early release, distinct Wednesday/Thursday intervals, no change to deadline.
    y=.34
    title(y,'S4','Early release','Wed. / Thu.')
    line(a,[(left,y),(4.09,y)],RULE);line(a,[(4.36,y),(right,y)],RULE)
    for z in [4.17,4.25]:line(a,[(z-.035,y-.055),(z+.035,y+.055)],GRAY)
    xearly=2.38; xorig=4.47; xdeadline=5.70
    dot(xearly,y);dot(xorig,y,True);square(xdeadline,y,True)
    arrow(a,[(xorig,y+.08),(xorig,y+.18),(xearly,y+.18),(xearly,y+.08)],BLUE)
    label(a,(xearly+xorig)/2,y+.30,'Earlier release',size=8,color=BLUE)
    label(a,xearly,y-.13,'Wed 06:30',size=8)
    label(a,xorig,y-.13,'Thu 05:30',size=8)
    label(a,xdeadline,y-.13,'Thu 09:30',size=8)
    label(a,xdeadline,y+.15,'Unchanged',size=8,color=GRAY)
    save(f,out,'Scenarios_Visual_2.pdf')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    decision_cycle(args.output_dir);lifecycle(args.output_dir);scenarios(args.output_dir)

if __name__=='__main__':main()
